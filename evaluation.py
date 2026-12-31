"""Canary ASR corpus evaluation and per-utterance predictions."""
import json

import torch

from canary import load_model, encode, generate, score
from rewards import normalize_text, edit_distance
from training import batches, loader, parse_args, preview


def units(text, metric):
    text = normalize_text(text)
    return text.split() if metric == "wer" else "".join(text.split())


def counts(ref, hyp, metric):
    ref, hyp = units(ref, metric), units(hyp, metric)
    return edit_distance(ref, hyp), len(ref)


@torch.no_grad()
def run(teacher=False, argv=None):
    args = parse_args("teacher_loss" if teacher else "evaluation", argv)
    if preview(args, argv):
        return
    device = torch.device(args.device)
    model = load_model(args.teacher_model if teacher else args.student_model, device, frozen=True)
    rows = []
    for batch in batches(loader(args.train_data, args), device):
        memory = encode(model, batch)
        losses = score(model, batch, memory=memory).nll
        if teacher:
            preds = [None] * len(losses)
        else:
            preds = generate(model, batch, memory, args.max_new_tokens, greedy=True).texts
        for ref, hyp, lang, loss in zip(batch.texts, preds, batch.languages, losses):
            rows.append(dict(reference=ref, prediction=hyp, language=lang, nll=loss.sum().item(), tokens=len(loss)))
    total = sum(r["tokens"] for r in rows)
    key = "teacher_loss_threshold" if teacher else "loss"
    result = {"samples": len(rows), "tokens": total, key: sum(r["nll"] for r in rows) / total}
    if not teacher:
        for metric in (("wer", "cer") if args.metric == "both" else (args.metric,)):
            errors, lengths = zip(*(counts(r["reference"], r["prediction"], metric) for r in rows))
            result[metric] = sum(errors) / max(sum(lengths), 1)
    if not teacher and args.result_path:
        predictions = args.result_path
        metrics = predictions.with_suffix(".metrics.json")
    else:
        predictions = args.output_dir / "predictions.jsonl"
        metrics = args.output_dir / "metrics.json"
    predictions.parent.mkdir(parents=True, exist_ok=True)
    with predictions.open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    summary = json.dumps(result, ensure_ascii=False, indent=2)
    metrics.write_text(summary, encoding="utf8")
    print(summary)


if __name__ == "__main__":
    run()
