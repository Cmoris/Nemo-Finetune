"""Check every shell preset against its real Canary entry and argument parser."""
import os
import runpy
import shlex
import unittest
from unittest.mock import patch

import torch

import training
from canary import STUDENT, TEACHER
from scripts.launch import ROOT, command


class LaunchTests(unittest.TestCase):
    def test_all_presets(self):
        covered = set()
        with patch.dict(os.environ, {}, clear=True):
            for script in sorted((ROOT / "scripts").glob("*.sh")):
                with self.subTest(script=script.name):
                    raw = script.read_bytes()
                    self.assertNotIn(b"\r", raw)
                    text = raw.decode()
                    self.assertTrue(text.startswith("#!/usr/bin/env bash\nset -eu\n"))
                    self.assertTrue(text.endswith('    "$@"\n'))
                    lines = text.split('launch.py" ')[1].split('    "$@"')[0]
                    self.assertTrue(all(line.endswith(" \\") for line in lines.splitlines()))
                    entry, dataset, *preset = shlex.split(lines.replace("\\\n", " "))
                    covered.add(entry)
                    cmd = command(entry, dataset, preset)
                    with patch.object(training, "main") as start:
                        runpy.run_path(str(ROOT / entry), run_name="__main__")
                    start.assert_called_once()
                    mode = start.call_args.args[0] if start.call_args.args else "sft"
                    args = training.parse_args(mode, cmd[2:])
                    self.assertEqual(args.student_model, STUDENT)
                    self.assertEqual("--teacher_model" in cmd, mode not in ("sft", "grpo"))
                    self.assertEqual(args.teacher_model, TEACHER)
                    self.assertEqual(bool(args.reward_data), args.policy)
                    if args.policy:
                        self.assertTrue(set(args.reward_data).isdisjoint(args.train_data + args.test_data))
                    self.assertEqual(dataset == "CommonVoice", script.stem.endswith("_commonvoice"))
        entries = {p.name for p in ROOT.glob("train_*.py")} | {"train.py", "finetune.py"}
        self.assertEqual(covered, entries)

    def test_overrides_and_processes(self):
        env = dict(NPROC_PER_NODE="2", TRAIN_DATA="samples with spaces/train.json", TEST_DATA="")
        with patch.dict(os.environ, env, clear=True):
            cmd = command("finetune.py", "CommonVoice", ["--batch_size", "7"])
            self.assertIn("--nproc_per_node=2", cmd)
            args = training.parse_args("sft", cmd[cmd.index("finetune.py") + 1:])
            self.assertEqual(args.train_data, [env["TRAIN_DATA"]])
            self.assertEqual(args.per_device_train_batch_size, 7)
            self.assertIsNone(args.test_data)
            with self.assertRaises(ValueError):
                command("train_grpo_distill_v3.py", "LibriSpeech", [])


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
