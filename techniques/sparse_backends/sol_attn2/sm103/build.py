"""Compile a native CUDA entry with a content-addressed, process-safe cache."""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch
from torch.utils.cpp_extension import load

SUPPORTED_CAPS = ((10, 0), (10, 3))
BASE_FLAGS = ["-O3", "--use_fast_math"]
FLAGS = [*BASE_FLAGS, "-gencode=arch=compute_103a,code=sm_103a"]
_LOG = logging.getLogger(__name__)


def gencode_flag(cap=None):
    """Return the nvcc -gencode flag for SM100a (B200) or SM103a (B300)."""
    if cap is None:
        cap = torch.cuda.get_device_capability()
    if cap == (10, 0):
        return "-gencode=arch=compute_100a,code=sm_100a"
    if cap == (10, 3):
        return "-gencode=arch=compute_103a,code=sm_103a"
    raise RuntimeError(f"Unsupported CUDA compute capability {cap}; expected (10, 0) [SM100a] or (10, 3) [SM103a].")


def compile_cuda(entry, *, headers=False, cache_root=None, ldflags=None, extra_flags=None, cap=None):
    files = [entry]
    if headers:
        files += sorted(p for p in entry.parent.rglob("*") if p.suffix in {".cuh", ".inl"})
    flags = [*BASE_FLAGS, gencode_flag(cap)] + list(extra_flags or ())
    inputs = {str(f.relative_to(entry.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    build = dict(files=inputs, flags=flags, ldflags=list(ldflags or ()), torch=str(torch.__version__),
                 cuda=torch.version.cuda, nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip())
    key = hashlib.sha256(json.dumps(build, sort_keys=True).encode()).hexdigest()
    name = "sol2_" + key[:20]
    cache = Path(cache_root or os.environ["TORCH_EXTENSIONS_DIR"]) / name
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    start = time.monotonic()
    with (cache / "source.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for rel, expected in inputs.items():
            dst = cache / "source" / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                temp = dst.with_suffix(".tmp")
                shutil.copyfile(entry.parent / rel, temp)
                temp.replace(dst)
            if hashlib.sha256(dst.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"invalid source cache at {dst}")
        _LOG.info("Building %s (%s)", entry.name, name)
        ext = load(name, [str(cache / "source" / entry.name)], extra_cuda_cflags=flags,
                   extra_ldflags=list(ldflags) if ldflags else None, build_directory=str(cache))
    _LOG.info("Built %s in %.2fs", name, time.monotonic() - start)
    return ext, key
