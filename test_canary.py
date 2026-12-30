import unittest
from types import SimpleNamespace

import torch

from canary import STUDENT, TEACHER
from distillation import TextBridge, ada_weight
from rewards import completion_mask, grpo_loss, transcript_reward
from training import parse_args


class Pieces:
    def __init__(self, vocab):
        self.vocab = vocab
        self.eos_id = vocab.index("</s>")

    def ids_to_text(self, ids):
        return "".join(self.vocab[i] for i in ids).replace("▁", " ").strip()


class CanaryTests(unittest.TestCase):
    def test_virtual_update_restores_parameters_on_failure(self):
        from reinforcement import virtual_reward

        param = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.AdamW([param], lr=.1)

        def terms():
            return SimpleNamespace(loss=lambda w: (param * w).square())

        def check():
            self.assertLess(param.item(), 1.)
            raise RuntimeError("reward failure")

        with self.assertRaisesRegex(RuntimeError, "reward failure"):
            virtual_reward(terms, .5, optimizer, check)
        self.assertEqual(param.item(), 1.)
        self.assertIsNone(param.grad)
        self.assertFalse(optimizer.state)

    def test_freeze_teacher(self):
        from unittest.mock import patch
        from training import Trainer
        from canary import STUDENT, TEACHER

        called = []

        def load(name, device, frozen=False):
            called.append((name, frozen))
            module = torch.nn.Linear(3, 2).requires_grad_(not frozen)
            module.tokenizer = object()
            return module

        with patch("training.load_model", side_effect=load), patch("training.TextBridge"):
            for mode, expected in [("sft", [(STUDENT, False)]),
                                   ("grpo", [(STUDENT, False), (STUDENT, True)]),
                                   ("distil", [(STUDENT, False), (TEACHER, True)])]:
                called.clear()
                args = parse_args(mode, ["--train_data", "train.jsonl"])
                trainer = Trainer(args, torch.device("cpu"))
                self.assertEqual(called, expected)
                self.assertEqual(set(trainer.params), set(trainer.student.parameters()))


    def test_defaults(self):
        for mode in ("sft", "grpo", "distil", "rad"):
            args = parse_args(mode, ["--train_data", "train.jsonl"])
            self.assertEqual(args.student_model, STUDENT)
            self.assertEqual(args.teacher_model, TEACHER)

    def test_unrelated_vocab_ids_and_different_token_counts(self):
        student = Pieces(["▁hel", "lo", "▁world", "</s>"])
        teacher = Pieces(["</s>", "▁world", "▁hello"])
        bridge = TextBridge(student, teacher, "cpu")
        x = torch.randn(1, 4, 4, requires_grad=True)
        s = SimpleNamespace(tokens=[[0, 1, 2, 3]], logp=x.log_softmax(-1))
        t = SimpleNamespace(tokens=[[2, 1, 0]], logp=torch.randn(1, 3, 3).log_softmax(-1))
        _, si, ti, kd = bridge.align(s, t, 1.5)
        self.assertEqual(set(zip(si.tolist(), ti.tolist())), {(0, 0), (2, 1), (3, 2)})
        self.assertTrue(torch.isfinite(kd).all())
        kd.mean().backward()
        self.assertEqual(x.grad[0, 1].abs().sum(), 0.)
        self.assertGreater(x.grad.abs().sum(), 0.)

    def test_same_text_distribution_under_permutation(self):
        a, b = Pieces(["</s>", "hi"]), Pieces(["hi", "</s>"])
        bridge = TextBridge(a, b, "cpu")
        x = torch.tensor([[[0., 1.], [2., 1.]]]).log_softmax(-1)
        s = SimpleNamespace(tokens=[[1, 0]], logp=x)
        t = SimpleNamespace(tokens=[[0, 1]], logp=x.flip(-1))
        kd = bridge.align(s, t, 1.5)[-1]
        torch.testing.assert_close(kd, torch.zeros_like(kd), atol=1e-6, rtol=0)

    def test_group_reward_and_eos(self):
        mask = completion_mask(torch.tensor([[3, 2, 0], [4, 5, 2]]), 2, 0)
        self.assertEqual(mask.tolist(), [[True, True, False], [True, True, True]])
        logp = torch.zeros(2, 3, requires_grad=True)
        reward = torch.tensor([transcript_reward("hello", text, "wer") for text in ("Hello!", "bad")])
        for kind in ("grpo", "cispo"):
            loss, _ = grpo_loss(logp, logp.detach(), None, reward, mask, 2, loss_type=kind)
            grad, = torch.autograd.grad(loss, logp)
            self.assertLess(grad[0, 0], 0)
            self.assertGreater(grad[1, 0], 0)
            self.assertEqual(grad[0, 2], 0)

    def test_curriculum(self):
        args = parse_args("ada", ["--train_data", "train.jsonl"])
        args.progress = 0.
        start = ada_weight(torch.tensor([.1, 3.]), args)
        args.progress = 1.
        end = ada_weight(torch.tensor([.1, 3.]), args)
        self.assertGreater(start[0], start[1])
        self.assertLess(end[0], end[1])


if __name__ == "__main__":
    unittest.main()
