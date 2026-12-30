"""Common paths and single-node launch settings for the Canary shell scripts."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from canary import STUDENT, TEACHER


def manifests(dataset, policy):
    train = Path("dataset/trainset") / dataset
    dev = Path("dataset/devset") / dataset
    if dataset == "manifest":
        return "dataset/train.json", None, "dataset/test.json"
    if dataset == "CommonVoice":
        if policy:
            return train / "train_80.json", train / "val_20.json", dev / "dev.json"
        return train / "train.json", None, dev
    if dataset != "LibriSpeech":
        raise ValueError(f"Unknown dataset: {dataset}")
    if policy:
        return train, dev / "dev-clean.json", dev / "dev-other.json"
    return train, None, dev


def command(entry, dataset, extra):
    name = Path(entry).stem
    if (entry != name + ".py" or not name.startswith(("finetune", "train"))
            or not (ROOT / entry).is_file()):
        raise ValueError(f"Unknown training entry: {entry}")
    policy = (name.startswith(("train_counterfactual_", "train_grpo_distill_"))
              or name == "train_grpo_encoder_distil")
    train, reward, test = manifests(dataset, policy)
    run = name.removeprefix("train_")
    cmd = [sys.executable]
    processes = int(os.environ.get("NPROC_PER_NODE", "1"))
    if processes < 1:
        raise ValueError("NPROC_PER_NODE must be positive")
    if processes > 1:
        if policy or name == "train_rad":
            raise ValueError(f"{entry} requires NPROC_PER_NODE=1")
        cmd.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={processes}"])

    cmd.extend([entry, "--student_model", os.environ.get("STUDENT_MODEL") or STUDENT])
    if name not in ("finetune", "train", "train_grpo"):
        cmd.extend(["--teacher_model", os.environ.get("TEACHER_MODEL") or TEACHER])
    cmd.extend(["--train_data", os.environ.get("TRAIN_DATA") or str(train)])
    if reward:
        cmd.extend(["--reward_data", os.environ.get("REWARD_DATA") or str(reward)])
    test = os.getenv("TEST_DATA", str(test))
    if test:
        cmd.extend(["--test_data", test])
    cmd.extend([
        "--output_dir", os.getenv("OUTPUT_DIR") or str(Path("outputs") / dataset / run),
        "--language", os.getenv("LANGUAGE_CODE") or "en",
        "--per_device_train_batch_size", os.getenv("BATCH_SIZE") or ("1" if name == "train_rad" else "2"),
        "--per_device_eval_batch_size", os.getenv("EVAL_BATCH_SIZE") or "2",
        "--num_train_epochs", os.getenv("EPOCHS") or "3",
        "--num_workers", os.getenv("NUM_WORKERS") or "0",
        "--logging_steps", "10", "--save_steps", "1000", "--eval_steps", "1000",
    ])
    # Last occurrence wins in argparse, including options with multiple paths.
    return cmd + extra


def main():
    entry, dataset, *extra = sys.argv[1:]
    dry_run = "--dry-run" in extra
    if dry_run:
        extra.remove("--dry-run")
    cmd = command(entry, dataset, extra)
    if dry_run:
        print(shlex.join(cmd))
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    sys.exit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
