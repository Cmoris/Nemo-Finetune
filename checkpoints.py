"""Loading .nemo archives on Windows without NeMo's temporary directories."""
import os
from pathlib import Path
import shutil
import tarfile
from uuid import NAMESPACE_URL, uuid4, uuid5


def unpack(path):
    """Reuse an extracted model when loading a GRPO reference on Windows."""
    path = Path(path).resolve()
    cache = Path(".canary_cache").resolve()
    cache.mkdir(exist_ok=True)
    stat = path.stat()
    name = str(uuid5(NAMESPACE_URL, f"{path}:{stat.st_size}:{stat.st_mtime_ns}"))
    target = cache / name
    if target.is_dir():
        return target
    staging = cache / uuid4().hex
    staging.mkdir()
    try:
        with tarfile.open(path, "r:*") as src:
            for item in src:
                if item.isdir():
                    continue
                if not item.isreg():
                    raise ValueError(f"Unsupported NeMo archive member {item.name!r}")
                src.extract(item, staging, filter="data")
        for file in ("model_config.yaml", "model_weights.ckpt"):
            if not (staging / file).is_file():
                raise ValueError(f"Missing {file} in {path}")
        try:
            staging.rename(target)
        except FileExistsError:
            # Another local rank finished extracting the same checkpoint.
            if not target.is_dir():
                raise
        return target
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def local_source(name):
    path = Path(name)
    if os.name != "nt" or path.is_dir():
        return name
    if path.suffix.lower() != ".nemo":
        from huggingface_hub import hf_hub_download, try_to_load_from_cache

        filename = name.split("/")[-1] + ".nemo"
        cached = try_to_load_from_cache(name, filename)
        path = cached if isinstance(cached, str) else hf_hub_download(name, filename)
    return str(unpack(path))
