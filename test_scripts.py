"""Validate each native Bash preset against its actual Canary command line."""
import os
from pathlib import Path
import re
import runpy
import shlex
import unittest
from unittest.mock import patch

import torch

import training
from canary import STUDENT, TEACHER


ROOT = Path(__file__).resolve().parent


def preset(script, env=None):
    # Read the literal command and Bash parameter defaults without launching
    # a process group or requiring the data and pretrained models.
    env = env or {}
    text = script.read_text(encoding="utf8").replace("\\\n", " ")
    line, = (line for line in text.splitlines() if re.search(r"\w+\.py\s+--", line))
    words = shlex.split(line)
    entry = next(i for i, word in enumerate(words) if word.endswith(".py"))
    if words[-1] != "$@":
        raise AssertionError(f"{script} must forward command line arguments")

    def expand(word):
        m = re.fullmatch(r"\$\{(\w+)(:?-)(.*)\}", word)
        if not m:
            return word
        key, operator, default = m.groups()
        if key not in env or (operator == ":-" and not env[key]):
            return default
        return env[key]

    return words[entry], [expand(word) for word in words[entry+1:-1]]


class LaunchTests(unittest.TestCase):
    def test_training_presets(self):
        covered = set()
        with patch.dict(os.environ, {}, clear=True):
            for script in sorted((ROOT / "scripts").glob("*.sh")):
                if script.name.startswith("eval"):
                    continue
                with self.subTest(script=script.name):
                    entry, flags = preset(script)
                    covered.add(entry)
                    with patch.object(training, "main") as start:
                        runpy.run_path(str(ROOT / entry), run_name="__main__")
                    start.assert_called_once()
                    mode = start.call_args.args[0] if start.call_args.args else "sft"
                    args = training.parse_args(mode, flags)
                    self.assertEqual(args.student_model, STUDENT)
                    self.assertEqual("--teacher_model" in flags, mode not in ("sft", "grpo"))
                    self.assertEqual(args.teacher_model, TEACHER)
                    self.assertEqual(bool(args.reward_data), args.policy)
                    if args.policy:
                        self.assertTrue(set(args.reward_data).isdisjoint(args.train_data + args.test_data))
                    self.assertEqual("CommonVoice" in args.train_data[0], script.stem.endswith("_commonvoice"))
                    if args.policy or mode == "rad":
                        self.assertNotIn("torchrun", script.read_text(encoding="utf8"))
        expected = {p.name for p in ROOT.glob("train_*.py")} | {"train.py", "finetune.py"}
        self.assertEqual(covered, expected)

    def test_overrides(self):
        env = dict(TRAIN_DATA="samples with spaces/train.json", TEST_DATA="", BATCH_SIZE="3")
        _, flags = preset(ROOT / "scripts/finetune.sh", env)
        args = training.parse_args("sft", flags + ["--batch_size", "7"])
        self.assertEqual(args.train_data, [env["TRAIN_DATA"]])
        self.assertEqual(args.per_device_train_batch_size, 7)
        self.assertIsNone(args.test_data)

    def test_evaluation_presets(self):
        for name, dataset, size in (("eval", "LibriSpeech", 16), ("eval_commonvoice", "CommonVoice", 8)):
            with self.subTest(script=name):
                entry, flags = preset(ROOT / "scripts" / (name + ".sh"))
                self.assertEqual(entry, "evaluation.py")
                args = training.parse_args("evaluation", flags)
                self.assertEqual(args.student_model, STUDENT)
                self.assertEqual(args.train_data, [f"dataset/testset/{dataset}"])
                self.assertEqual(args.per_device_eval_batch_size, size)
                self.assertEqual(args.metric, "wer")
                self.assertEqual(args.result_path.suffix, ".jsonl")

    def test_shell_layout(self):
        for file in (ROOT / "scripts").glob("*.sh"):
            with self.subTest(script=file.name):
                raw = file.read_bytes()
                self.assertNotIn(b"\r", raw)
                self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\nset -e\n"))
                self.assertNotIn(b"launch.py", raw)
                self.assertIn(b'cd "$(dirname "$0")/.."', raw)
                self.assertTrue(raw.endswith(b'    "$@"\n'))
                flags = [line for line in raw.splitlines() if line.startswith(b"    --")]
                self.assertTrue(flags)
                self.assertTrue(all(line.endswith(b" \\") for line in flags))


class PolicyTests(unittest.TestCase):
    def test_token_policies(self):
        from types import SimpleNamespace
        from distillation import Terms
        from reinforcement import build_policy, policy_distribution

        config = SimpleNamespace(cfg=SimpleNamespace(head=SimpleNamespace(hidden_size=8)))
        feat = torch.randn(2, 3, 8)
        valid = torch.tensor([[True, False, False], [True, True, True]])
        costs = torch.rand(2, 3)
        ctx = Terms(costs, costs, valid, feat, feat, torch.ones(2), aligned=valid)
        for mode in ("v3", "v3_3", "v3_4", "v3_5"):
            with self.subTest(mode=mode):
                args = training.parse_args(mode, [
                    "--train_data", "train", "--reward_data", "heldout",
                    "--max_tokens", "4", "--qformer_hidden_size", "8",
                    "--qformer_layers", "1", "--qformer_ffn_dim", "16",
                ])
                args.progress = 0.
                policy = build_policy(args, config, config, "cpu")
                dist = policy_distribution(policy, ctx, args)
                self.assertEqual(dist.mean.shape, valid.shape)
                dist.log_prob(dist.sample()).mean().backward()
                self.assertTrue(torch.isfinite(policy.policy_head.bias.grad).all())


if __name__ == "__main__":
    unittest.main()
