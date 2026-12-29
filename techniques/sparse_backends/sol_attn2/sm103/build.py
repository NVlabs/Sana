"""Compile a native CUDA entry with a content-addressed, process-safe cache."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch
from torch.utils.cpp_extension import load

FLAGS = ["-O3", "--use_fast_math", "-gencode=arch=compute_103a,code=sm_103a"]


def compile_cuda(entry, *, headers=False, cache_root=None, ldflags=None):
    files = [entry]
    if headers:
        files += sorted(p for p in entry.parent.rglob("*") if p.suffix in {".cuh", ".inl"})
    inputs = {str(f.relative_to(entry.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    build = dict(files=inputs, flags=FLAGS, ldflags=list(ldflags or ()), torch=str(torch.__version__),
                 cuda=torch.version.cuda, nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip())
    key = hashlib.sha256(json.dumps(build, sort_keys=True).encode()).hexdigest()
    name = "sol2_" + key[:20]
    cache = Path(cache_root or os.environ["TORCH_EXTENSIONS_DIR"]) / name
    cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (cache / "source.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for rel, expected in inputs.items():
            dst = cache / "source" / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                temp = dst.with_suffix(".tmp")
                shutil.copyfile(entry.parent / rel, temp)
                temp.replace(dst)
            if hashlib.sha256(dst.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"invalid source cache at {dst}")
        print("BUILD", entry, name, flush=True)
        ext = load(name, [str(cache / "source" / entry.name)], extra_cuda_cflags=FLAGS,
                   extra_ldflags=list(ldflags) if ldflags else None, build_directory=str(cache))
    print("BUILT", name, round(time.monotonic() - start, 2), "s", flush=True)
    return ext, key
