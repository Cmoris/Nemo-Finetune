"""Score predictions.jsonl emitted by evaluation.py. Rates are fractions."""
import argparse
import json
from pathlib import Path

from evaluation import counts


def main(output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--bad_cases", type=Path, help="Write per-example errors in descending WER order")
    parser.add_argument("--summary", type=Path, help="Append a Markdown table row for this result")
    args = parser.parse_args()
    if output == "summary" and not args.summary:
        args.summary = args.predictions.parent / "summary.md"
    if output == "bad_cases" and not args.bad_cases:
        args.bad_cases = args.predictions.parent / "bad_cases.jsonl"
    totals = {"wer": [0, 0], "cer": [0, 0]}
    cases = []
    with args.predictions.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for name, pair in totals.items():
                errors, length = counts(row["reference"], row["prediction"], name)
                row[name] = errors / max(1, length)
                pair[0] += errors
                pair[1] += length
            cases.append(row)
    if not cases:
        parser.error("Empty predictions")
    rates = {key: x / max(y, 1) for key, (x, y) in totals.items()}
    print(json.dumps(rates))
    if args.bad_cases:
        args.bad_cases.parent.mkdir(parents=True, exist_ok=True)
        with args.bad_cases.open("w", encoding="utf8") as f:
            for row in sorted(cases, key=lambda x: (-x["wer"], -x["cer"])):
                if row["wer"] or row["cer"]:
                    print(json.dumps(row, ensure_ascii=False), file=f)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("a", encoding="utf8") as f:
            if not f.tell():
                print("| Run | WER | CER |\n|---|---:|---:|", file=f)
            print(f"| {args.predictions.parent.name} | {rates['wer']:.3%} | {rates['cer']:.3%} |", file=f)


if __name__ == "__main__":
    main()
