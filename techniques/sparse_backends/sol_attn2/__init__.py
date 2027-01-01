"""Sol-Attn2: Native 4-bit Approx-as-Smoothing Sparse Attention for NVIDIA Blackwell.

Importing ``sol_attn2`` never initializes CUDA. Backend selection dispatches lazily by
CUDA compute capability:
  - SM100a ``(10, 0)`` (NVIDIA B200 / GB200)             -> ``sol_attn2.sm103`` (compiled for ``sm_100a``)
  - SM103a ``(10, 3)`` (NVIDIA B300 / GB300)             -> ``sol_attn2.sm103`` (compiled for ``sm_103a``)
  - SM120a ``(12, 0)`` (NVIDIA RTX PRO 6000 / RTX 5090)  -> ``sol_attn2.sm120``
"""
from __future__ import annotations


def get_backend(device=None):
    """Return the native 4-bit Sol-Attn2 backend module matching the active GPU."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Sol-Attn2 requires a CUDA GPU with SM100a (B200), SM103a (B300), or SM120a (RTX PRO 6000 / RTX 5090)."
        )
    cap = torch.cuda.get_device_capability(device)
    if cap in ((10, 0), (10, 3)):
        from . import sm103
        return sm103
    if cap == (12, 0):
        from . import sm120
        return sm120
    raise RuntimeError(
        f"Unsupported CUDA compute capability {cap}; expected (10, 0) [SM100a], (10, 3) [SM103a], or (12, 0) [SM120a]."
    )


def load(*, device=None, training: bool = False):
    """Compile or retrieve native CUDA kernels for the active Blackwell GPU."""
    backend = get_backend(device)
    return backend.load(training=training)


def attention(
    q, k, v, beta, *,
    prefix: int = 0, return_state: bool = False, perm=None, p_pin: int = 0,
    q_norm_weight=None, k_norm_weight=None, q_norm_eps: float = 1e-6, k_norm_eps: float = 1e-6,
    cos=None, sin=None, rotary_dim=None, apply_norm=None,
):
    """Run 4-bit Sol-Attn2 on contiguous CUDA BF16 ``[1, T, H, 128]``.

    Pass ``prefix=k.size(1)`` (with finite ``beta``, e.g. ``0.0``) for 0%-sparsity
    dense 4-bit attention (dispatches to the 0-spill dense core on SM120a and the
    all-block exact path on SM100a/SM103a).

    Passing ``perm`` (int32 ``[H, T - p_pin]``) and ``p_pin`` (multiple of 128) fuses
    token permutation zero-copy into Prep & Core on SM100a/SM103a.

    Passing ``q_norm_weight``/``k_norm_weight`` and/or ``cos``/``sin``
    (``rotary_dim`` in ``{32, 64, 96, 128}``) fuses per-head ``D=128`` QK-RMSNorm
    and Partial/Full RoPE directly into SM100a/SM103a Prep kernels.
    """
    backend = get_backend(q.device)
    wants_fuse = (
        q_norm_weight is not None
        or k_norm_weight is not None
        or cos is not None
        or sin is not None
        or rotary_dim is not None
        or apply_norm is not None
    )
    if perm is not None and not hasattr(backend, "load_perm"):
        raise NotImplementedError(
            "Zero-copy perm-fused attention is currently implemented for SM100a (B200) and SM103a (B300)."
        )
    if wants_fuse and not hasattr(backend.api, "qknorm_rope"):
        raise NotImplementedError(
            "Fused QK-Norm + RoPE prep is currently implemented for SM100a (B200) and SM103a (B300)."
        )
    if perm is not None or wants_fuse:
        return backend.attention(
            q, k, v, beta,
            prefix=prefix, return_state=return_state, perm=perm, p_pin=p_pin,
            q_norm_weight=q_norm_weight, k_norm_weight=k_norm_weight,
            q_norm_eps=q_norm_eps, k_norm_eps=k_norm_eps,
            cos=cos, sin=sin, rotary_dim=rotary_dim, apply_norm=apply_norm,
        )
    return backend.attention(q, k, v, beta, prefix=prefix, return_state=return_state)


def make_cube444_perm(T: int, p_pin: int, prefix: int, *, grid_hw=(24, 42), device="cuda"):
    """Static 3D 4x4x4 spatio-temporal cube ordering for video tokens ``[p_pin:T]``."""
    from .sm103.k64bar_perm import make_cube444_perm as _fn
    return _fn(T, p_pin, prefix, grid_hw=grid_hw, device=device)


def make_u10_schedule(base_density: float = 0.10, n_sparse_calls: int = 39) -> list[float]:
    """U-shaped density schedule (1.5x on first 4 & last 6 sparse calls, exact mean == base_density)."""
    from .sm103.k64bar_perm import make_u10_schedule as _fn
    return _fn(base_density=base_density, n_sparse_calls=n_sparse_calls)


def make_front_schedule(
    base_density: float = 0.20,
    n_sparse_calls: int = 39,
    *,
    front_calls: int = 8,
    factor: float = 1.5,
) -> list[float]:
    """Front-loaded density schedule with exact mean == base_density."""
    from .sm103.k64bar_perm import make_front_schedule as _fn
    return _fn(
        base_density=base_density,
        n_sparse_calls=n_sparse_calls,
        front_calls=front_calls,
        factor=factor,
    )


def K64BarPermState(T: int, H: int, p_pin: int, *, device="cuda"):
    """Construct an SM100a/SM103a tcgen05 FP8 hierarchical K256->K64 online self-refinement workspace."""
    from .sm103.k64bar_perm import K64BarPermState as _cls
    return _cls(T, H, p_pin, device=device)


__all__ = [
    "K64BarPermState",
    "attention",
    "get_backend",
    "load",
    "make_cube444_perm",
    "make_front_schedule",
    "make_u10_schedule",
]
