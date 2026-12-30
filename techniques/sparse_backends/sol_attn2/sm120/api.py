"""Noncausal Full4 SM120a attention. All kernels use PyTorch's current stream."""
import ctypes
from functools import lru_cache
import math
from numbers import Real
from typing import NamedTuple


class Packed(NamedTuple):
    q: object
    k: object
    v: object
    anchor: object
    kc: object
    vc: object
    stats: object
    tq: int
    tk: int
    heads: int


class State(NamedTuple):
    """Mask words in increasing K64 order, row base in log2 units and decoded sum of P."""
    words: object
    basis: object
    denominator: object


@lru_cache(maxsize=3)
def library(name):
    from .build import resolve
    lib = ctypes.CDLL(str(resolve(name)[0]))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    if name == "prep":
        lib.prepare.argtypes = [ptr] * 12 + [integer] * 3 + [ptr]
        lib.prepare.restype = integer
    elif name == "dense_core":
        lib.configure_dense.argtypes = []
        lib.configure_dense.restype = integer
        lib.run_dense_core.argtypes = [ptr] * 5 + [integer] * 3 + [ptr]
        lib.run_dense_core.restype = integer
    else:
        lib.configure.argtypes = []
        lib.configure.restype = integer
        lib.run_core.argtypes = [ptr] * 11 + [integer] * 4 + [ctypes.c_float, ptr]
        lib.run_core.restype = integer
    return lib


@lru_cache(maxsize=None)
def _configure(device):
    import torch
    with torch.cuda.device(device):
        lib = library("core")
        rc = lib.configure()
    if rc:
        raise RuntimeError(f"SM120a shared-memory configuration error {rc}")
    return lib


@lru_cache(maxsize=None)
def _configure_dense(device):
    import torch
    with torch.cuda.device(device):
        lib = library("dense_core")
        rc = lib.configure_dense()
    if rc:
        raise RuntimeError(f"SM120a dense shared-memory configuration error {rc}")
    return lib


def load(*, training=False):
    """Compile the CUDA libraries and configure the current device before capture.

    SM120a uses the same compiled ``core`` library for deployment and frozen-mask
    training (``return_state=True`` / autograd), so ``training`` is accepted for API
    parity with SM103a.
    """
    import torch
    _ = bool(training)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("SM120a CUDA device required")
    library("prep")
    _configure(torch.cuda.current_device())
    _configure_dense(torch.cuda.current_device())


def _arguments(beta, prefix, tk):
    if type(prefix) is not int or not 0 <= prefix <= tk:
        raise ValueError("prefix must be an integer in [0, Tk]")
    if (isinstance(beta, bool) or not isinstance(beta, Real)
            or abs(beta) > 1.e10 or not math.isfinite(beta)):
        raise ValueError("beta must be finite, scalar, with abs(beta) <= 1e10")


def _check(q, k, v):
    import torch
    if not all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in (q, k, v)):
        raise ValueError("expected rank-four tensors")
    h, tq, tk = q.size(2), q.size(1), k.size(1)
    if min(h, tq, tk) < 1 or h > 65535 or max(tq, tk) > 2**31 - 256:
        raise ValueError("invalid shape")
    for x, t in ((q, tq), (k, tk), (v, tk)):
        if (x.shape != (1, t, h, 128) or x.dtype != torch.bfloat16 or not x.is_cuda
                or x.device != q.device or not x.is_contiguous() or x.data_ptr() % 16):
            raise ValueError("expected 16-byte aligned, contiguous BF16 [1,T,H,128] on one CUDA device")
    if torch.cuda.get_device_capability(q.device) != (12, 0):
        raise ValueError("SM120a CUDA device required")
    return tq, tk, h


def _prepare(q, k, v, decode=False, shape=None):
    import torch
    tq, tk, h = shape or _check(q, k, v)
    nq = (tq + 127) // 128
    nb = (tk + 63) // 64
    nc = (nb + 127) // 128 * 2

    def alloc(*dims, dtype=torch.uint8):
        return torch.empty((h, *dims), device=q.device, dtype=dtype)

    q4, anc = alloc(nq * 8, 1152), alloc(nq, 1152)
    k4, v4 = alloc(nb, 4608), alloc(nb, 4608)
    kc4, vc4 = alloc(nc, 4608), alloc(nc, 4608)
    q2 = alloc(nq, 2, 128, dtype=torch.float32)
    km = alloc(nb, 128, dtype=torch.float32)
    vm = alloc(nb, 128, dtype=torch.bfloat16)
    args = (q, k, v, q4, k4, v4, anc, kc4, vc4, q2, km, vm)
    rc = library("prep").prepare(*(x.data_ptr() for x in args), tq, tk, h,
                                 torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"SM120a preparation launch error {rc}")
    # Statistics are computed from the decoded anchors and K centers, including
    # partial populations. A [H, Q128, K64] score matrix is never materialized.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        qc = q2[:, :, 0] + q2[:, :, 1]
        mu = km.mean(1, keepdim=True)
        centered = km - mu
        cov = torch.bmm(centered.mT, centered).div_(nb)
        stats = torch.stack(((qc * mu).sum(-1),
                             torch.bmm(qc, cov).mul_(qc).sum(-1).clamp_min_(0).sqrt_()), -1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    packed = Packed(q4, k4, v4, anc, kc4, vc4, stats, tq, tk, h)
    return (packed, (qc, km, vm)) if decode else packed


def prepare(q, k, v):
    """Pack post-RoPE BF16 tensors and compute per-Q128 routing moments."""
    import torch
    shape = _check(q, k, v)
    with torch.cuda.device(q.device), torch.no_grad(), torch.autocast("cuda", enabled=False):
        return _prepare(q, k, v, shape=shape)


def _state(p):
    import torch
    nq = (p.tq + 127) // 128
    words = torch.empty((p.heads, nq, (p.tk + 2047) // 2048), dtype=torch.uint32, device=p.q.device)
    stats = torch.empty((2, p.heads, p.tq), dtype=torch.float32, device=p.q.device)
    return State(words, *stats.unbind(0))


def _output(p):
    import torch
    return torch.empty((1, p.tq, p.heads, 128), dtype=torch.bfloat16, device=p.q.device)


def _launch(p, beta, prefix, out, state=None):
    import torch
    stream = torch.cuda.current_stream(p.q.device).cuda_stream
    if state is None and (prefix + 63) // 64 >= (p.tk + 63) // 64:
        lib = _configure_dense(p.q.device.index)
        rc = lib.run_dense_core(p.q.data_ptr(), p.k.data_ptr(), p.v.data_ptr(), p.kc.data_ptr(),
                                out.data_ptr(), p.tq, p.tk, p.heads, stream)
        if rc:
            raise RuntimeError(f"SM120a Dense Core launch error {rc}")
        return out
    lib = _configure(p.q.device.index)
    tensors = (*p[:7], out)
    ptrs = (None,) * 3 if state is None else tuple(x.data_ptr() for x in state)
    rc = lib.run_core(*(x.data_ptr() for x in tensors), *ptrs, p.tq, p.tk, p.heads, prefix,
                      float(beta), stream)
    if rc:
        raise RuntimeError(f"SM120a Core launch error {rc}")
    return out


def _frozen_gradients(saved, dout, mixed):
    q, k, v, words = saved

    def head_first(x):
        return x[0].transpose(0, 1).float()

    _, dq, dk, dv = mixed(head_first(q), head_first(k), head_first(v), words, head_first(dout))
    return (*(x.transpose(0, 1).unsqueeze(0).to(q.dtype) for x in (dq, dk, dv)), None, None)


def _track(q, k, v, out, words):
    import torch
    from .fixed import mixed

    class Frozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, out, words):
            ctx.save_for_backward(q, k, v, words)
            return out

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, g):
            with torch.autocast("cuda", enabled=False):
                return _frozen_gradients(ctx.saved_tensors, g, mixed)

    return Frozen.apply(q, k, v, out, words)


def attention(q, k, v, beta, *, prefix=0, return_state=False):
    """Return BF16 [1,Tq,H,128] attention with frozen-mask surrogate gradients.

    Supply contiguous finite post-RoPE BF16 tensors on one SM120a device with
    TF32 disabled. Prefix counts initial K/V tokens rounded up to whole K64
    blocks. Set return_state=True to receive (output, State).
    """
    import torch
    shape = _check(q, k, v)
    _arguments(beta, prefix, shape[1])
    grad = torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v))
    with torch.cuda.device(q.device), torch.no_grad(), torch.autocast("cuda", enabled=False):
        p = _prepare(q, k, v, shape=shape)
        state = _state(p) if grad or return_state else None
        out = _launch(p, beta, prefix, _output(p), state)
    if grad:
        out = _track(q, k, v, out, state.words)
    return (out, state) if return_state else out
