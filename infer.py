"""Canary Flash ASR for individual files, including long recordings."""
import argparse

import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd

from canary import LANGUAGES, STUDENT, load_model, prompt_ids


@torch.inference_mode()
def transcribe_file(model, path, language="en", chunk_seconds=30):
    target = int(model.cfg.sample_rate)
    results = []
    prompt = prompt_ids(model, language)[None].to(model.device)
    with sf.SoundFile(path) as audio:
        divisor = gcd(target, audio.samplerate)
        for block in audio.blocks(blocksize=chunk_seconds * audio.samplerate, dtype="float32", always_2d=True):
            waveform = resample_poly(block.mean(axis=1), target // divisor, audio.samplerate // divisor)
            signal = torch.as_tensor(waveform, dtype=torch.float32, device=model.device)[None]
            _, _, hidden, mask = model(input_signal=signal, input_signal_length=prompt.new_tensor([signal.size(1)]))
            result = model.decoding.decode_predictions_tensor(
                encoder_hidden_states=hidden, encoder_input_mask=mask,
                decoder_input_ids=prompt, return_hypotheses=False,
            )[0]
            results.append(result.text.strip())
    return " ".join(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--model", "--base_model", default=STUDENT)
    parser.add_argument("--language", default="en", choices=LANGUAGES)
    parser.add_argument("--beam_size", type=int, default=1)
    args = parser.parse_args()
    model = load_model(args.model, "cuda" if torch.cuda.is_available() else "cpu", frozen=True)
    config = model.cfg.decoding
    config.beam.beam_size = args.beam_size
    model.change_decoding_strategy(config)
    for path in args.audio:
        print(f"{path}\t{transcribe_file(model, path, args.language)}")


if __name__ == "__main__":
    main()
