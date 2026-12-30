"""Canary ASR prompts, teacher forcing and autoregressive sampling."""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from utils.data_utils import Audio

STUDENT = "nvidia/canary-180m-flash"
TEACHER = "nvidia/canary-1b-v2"
LANGUAGES = ("en", "de", "es", "fr")


def load_model(name, device, frozen=False):
    from nemo.collections.asr.models import EncDecMultiTaskModel

    from checkpoints import local_source

    name = local_source(str(name))
    if Path(name).is_dir():
        from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

        connector = SaveRestoreConnector()
        connector.model_extracted_dir = str(Path(name).resolve())
        model = EncDecMultiTaskModel.restore_from(
            connector.model_extracted_dir, map_location=device, save_restore_connector=connector
        )
    elif name.endswith(".nemo"):
        model = EncDecMultiTaskModel.restore_from(name, map_location=device)
    else:
        model = EncDecMultiTaskModel.from_pretrained(name, map_location=device)
    model.to(device)
    if model.cfg.prompt_format != "canary2":
        raise ValueError("Expected a Canary 2 ASR checkpoint")
    if frozen:
        model.eval().requires_grad_(False)
    return model


def prompt_ids(model, language):
    language = language.lower().strip()
    language = {"english": "en", "german": "de", "spanish": "es", "french": "fr"}.get(language, language)
    if language not in LANGUAGES:
        raise ValueError(f"Canary Flash ASR 支持 {LANGUAGES}，收到 {language!r}")
    prompt = model.prompt
    slots = prompt.get_default_dialog_slots()[0]["slots"].copy()
    slots.update(source_lang=language, target_lang=language)
    slots[prompt.PROMPT_LANGUAGE_SLOT] = "spl_tokens"
    return prompt.encode_dialog([{"role": "user", "slots": slots}])["input_ids"].long()


def encode(model, batch):
    _, _, states, mask = model(input_signal=batch.signal, input_signal_length=batch.lengths)
    return states, mask


def decode(model, memory, ids, lengths):
    states, mask = memory
    valid = torch.arange(ids.shape[1], device=ids.device) < lengths[:, None]
    hidden = model.transf_decoder(input_ids=ids, decoder_mask=valid.long(),
                                  encoder_embeddings=states, encoder_mask=mask)
    return model.log_softmax(hidden_states=hidden).float(), hidden


@dataclass
class Scores:
    logp: torch.Tensor
    hidden: torch.Tensor
    tokens: list[list[int]]

    @property
    def nll(self):
        losses = []
        for row, ids in zip(self.logp, self.tokens):
            index = row.new_tensor(ids, dtype=torch.long)[:, None]
            losses.append(-row[:len(ids)].gather(1, index).squeeze(1))
        return losses


def score(model, batch, texts=None, memory=None):
    tok = model.tokenizer
    sequences, starts, targets = [], [], []
    for text, lang in zip(batch.texts if texts is None else texts, batch.languages):
        prefix = prompt_ids(model, lang)
        if hasattr(tok, "tokenizers_dict"):
            ids = tok.text_to_ids(text, lang)
        else:
            ids = tok.text_to_ids(text)
        answer = list(ids) + [tok.eos_id]
        targets.append(answer)
        starts.append(len(prefix) - 1)
        sequences.append(torch.cat([prefix, prefix.new_tensor(answer[:-1])]))
    ids = pad_sequence(sequences, batch_first=True, padding_value=tok.pad_id).to(batch.signal.device)
    lengths = ids.new_tensor([len(s) for s in sequences])
    logp, hidden = decode(model, memory or encode(model, batch), ids, lengths)
    # Shift once: last prompt position predicts the first answer token.
    positions = torch.arange(max(map(len, targets)), device=ids.device)
    columns = (positions + ids.new_tensor(starts)[:, None]).clamp_max(ids.size(1) - 1)
    rows = torch.arange(len(targets), device=ids.device)[:, None]
    return Scores(logp[rows, columns], hidden[rows, columns], targets)


@dataclass
class Rollout:
    ids: torch.Tensor
    start: int
    mask: torch.Tensor
    texts: list[str]
    temperature: float

    def logps(self, model, memory):
        lengths = self.start + self.mask.sum(1) - 1
        logp, _ = decode(model, memory, self.ids[:, :-1], lengths)
        probs = distribution(model, logp[:, self.start - 1:], self.temperature)
        selected = probs.gather(-1, self.ids[:, self.start:, None]).squeeze(-1)
        return selected.masked_fill(~self.mask, 0)


def distribution(model, logp, temperature):
    tokenizer = model.tokenizer
    logits = logp[..., :tokenizer.vocab_size] / temperature
    allowed = torch.ones(logits.size(-1), device=logp.device, dtype=torch.bool)
    if hasattr(tokenizer, "token_id_offset"):
        start = tokenizer.token_id_offset["spl_tokens"]
        allowed[start:start + len(tokenizer.tokenizers_dict["spl_tokens"].vocab)] = False
    allowed[tokenizer.pad_id] = False
    allowed[tokenizer.eos_id] = True
    return logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)


@torch.no_grad()
def generate(model, batch, memory, max_tokens, temperature=1.0, greedy=False):
    from rewards import completion_mask

    tok = model.tokenizer
    ids = torch.stack([prompt_ids(model, lang) for lang in batch.languages]).to(batch.signal.device)
    start = ids.size(1)
    finished = torch.zeros(len(ids), device=ids.device, dtype=torch.bool)
    for _ in range(max_tokens):
        logp, _ = decode(model, memory, ids, ids.new_full((len(ids),), ids.size(1)))
        probs = distribution(model, logp[:, -1], temperature)
        token = probs.argmax(-1) if greedy else torch.multinomial(probs.exp(), 1).squeeze(1)
        token = token.masked_fill(finished, tok.pad_id)
        ids = torch.cat([ids, token[:, None]], dim=1)
        finished |= token.eq(tok.eos_id)
        if finished.all():
            break
    answers = ids[:, start:]
    mask = completion_mask(answers, tok.eos_id, tok.pad_id)
    texts = [tok.ids_to_text(row[m & row.ne(tok.eos_id)].tolist()).strip()
             for row, m in zip(answers, mask)]
    return Rollout(ids, start, mask, texts, temperature)


def save_student(model, source, destination):
    """Keep the original tokenizer artifacts for an unpacked NeMo checkpoint."""
    import tarfile
    from uuid import uuid4

    from adapters import merged_weights
    from checkpoints import local_source

    source = Path(local_source(str(source)))
    with merged_weights(model):
        if not source.is_dir():
            model.save_to(str(destination.resolve()))
            return

        # An extracted checkpoint already contains the complete, portable config
        # and tokenizer files. Only the ASR state changes during training.
        weights = destination.with_name(uuid4().hex + ".ckpt")
        try:
            torch.save(model.state_dict(), weights)
            with tarfile.open(destination, "w") as archive:
                archive.add(source / "model_config.yaml", "./model_config.yaml")
                for path in source.glob("*_tokenizer.*"):
                    archive.add(path, "./" + path.name)
                for path in source.glob("*_vocab.txt"):
                    archive.add(path, "./" + path.name)
                archive.add(weights, "./model_weights.ckpt")
        finally:
            weights.unlink(missing_ok=True)
