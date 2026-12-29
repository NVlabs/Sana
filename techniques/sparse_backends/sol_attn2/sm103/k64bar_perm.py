"""Zero-tree online K64_bar self-refinement & zero-copy perm-fused Full4 helpers (SM103a)."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@lru_cache(maxsize=1)
def load_perm():
    """Compile or retrieve the zero-copy perm-fused Full4 Prep+Core module."""
    from .build import compile_cuda
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or Path.home() / ".cache" / "torch_extensions"
    path = Path(__file__).with_name("core_perm.cu")
    return compile_cuda(path, cache_root=root, ldflags=["-lcuda"])[0]


@lru_cache(maxsize=1)
def load_k64bar():
    """Compile or retrieve the native sm_103a tcgen05 FP8 K64_bar self-refinement module."""
    from .build import compile_cuda
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or Path.home() / ".cache" / "torch_extensions"
    path = Path(__file__).with_name("k64bar_perm.cu")
    return compile_cuda(path, cache_root=root, ldflags=["-lcuda"])[0]


def make_cube444_perm(T: int, p_pin: int, prefix: int, *, grid_hw=(24, 42), device="cuda") -> torch.Tensor:
    """Static 3D 4x4x4 spatio-temporal cube ordering for video tokens [p_pin:T]."""
    import torch
    if p_pin < prefix or p_pin >= T:
        raise ValueError("expected prefix <= p_pin < T")
    H_dim, W_dim = grid_hw
    v = torch.arange(p_pin - prefix, T - prefix, dtype=torch.long)
    f = v // (H_dim * W_dim)
    rem = v % (H_dim * W_dim)
    y = rem // W_dim
    x = rem % W_dim
    hb, wb = (H_dim + 3) // 4, (W_dim + 3) // 4
    ck = ((f // 4) * hb * wb + (y // 4) * wb + (x // 4)) * 64 + (f % 4) * 16 + (y % 4) * 4 + (x % 4)
    return torch.argsort(ck, stable=True).to(device=device, dtype=torch.int32).contiguous()


def make_u10_schedule(base_density: float = 0.10, n_sparse_calls: int = 39) -> list[float]:
    """U-shaped density schedule (1.5x on first 4 & last 6 sparse calls, exact mean == base_density)."""
    if n_sparse_calls <= 10:
        return [base_density] * n_sparse_calls
    edge = 1.5 * base_density
    mid = (n_sparse_calls - 10 * 1.5) / (n_sparse_calls - 10) * base_density
    out = [edge if (i < 4 or i >= n_sparse_calls - 6) else mid for i in range(n_sparse_calls)]
    assert abs(fmean(out) - base_density) < 1e-9
    return out


def make_front_schedule(
    base_density: float = 0.20,
    n_sparse_calls: int = 39,
    *,
    front_calls: int = 8,
    factor: float = 1.5,
) -> list[float]:
    """Front-loaded density schedule with exact mean == base_density."""
    if n_sparse_calls <= front_calls or front_calls <= 0:
        return [float(base_density)] * max(0, n_sparse_calls)
    front = min(1.0, float(factor) * float(base_density))
    tail = (n_sparse_calls * float(base_density) - front_calls * front) / (n_sparse_calls - front_calls)
    if tail <= 0.0:
        raise ValueError("front_calls * factor exceeds total density budget")
    out = [front if i < front_calls else tail for i in range(n_sparse_calls)]
    assert abs(fmean(out) - base_density) < 1e-9
    return out


class K64BarPermState:
    """Pre-allocated per-layer workspace for online 1-pass tcgen05 FP8 K64_bar self-refinement.

    Supports both:
      - `hierarchical=True` (default): single-kernel fused K256 -> K64 (fine4 / fine8) with optional
        zero-copy fused `K + alpha_q * Q` (0.319 / 0.684 ms pure-K; 0.454 / 0.902 ms K+0.25Q).
      - `hierarchical=False`: flat full-NB v9 tcgen05 FP8 path (0.332 / 1.084 ms).

    Usage:
        state = K64BarPermState(T, H, p_pin, device=k.device)
        state.init_cube444(prefix, grid_hw=(24, 42))
        perm = state.step(k, q=q, alpha_q=0.25, hierarchical=True, fine_topk=1)
        out = sol_attn2.attention(q, k, v, beta, prefix=prefix, perm=perm, p_pin=p_pin)
    """

    def __init__(self, T: int, H: int, p_pin: int, *, device="cuda"):
        import torch
        if p_pin % 128 != 0 or not (0 <= p_pin < T):
            raise ValueError("p_pin must be a multiple of 128 in [0, T)")
        self.T, self.H, self.p_pin = T, H, p_pin
        self.N_v = T - p_pin
        self.nb = self.N_v // 64
        self.nb_pad = ((self.nb + 127) // 128) * 128
        self.ng = (self.nb + 3) // 4
        self.ng_pad = ((self.ng + 127) // 128) * 128
        self.device = torch.device(device)
        self._ext = load_k64bar()

        self.perm = torch.arange(self.N_v, device=self.device, dtype=torch.int32).unsqueeze(0).expand(H, self.N_v).contiguous()
        self._perm_tmp = torch.empty_like(self.perm)
        self.lam = torch.zeros((H, self.nb), device=self.device, dtype=torch.float32)
        self._c_fp8 = torch.empty((H, self.nb_pad, 128), device=self.device, dtype=torch.float8_e4m3fn)
        self._c64_fp8 = torch.empty((H, self.nb, 128), device=self.device, dtype=torch.float8_e4m3fn)
        self._cg_fp8 = torch.empty((H, self.ng_pad, 128), device=self.device, dtype=torch.float8_e4m3fn)
        self._cn2 = torch.empty((H, self.nb), device=self.device, dtype=torch.float32)
        self._bias = torch.empty((H, self.nb), device=self.device, dtype=torch.float32)
        self._bias_g = torch.empty((H, self.ng), device=self.device, dtype=torch.float32)
        self._q_scale = torch.empty((H,), device=self.device, dtype=torch.float32)
        self._iner = torch.empty((H,), device=self.device, dtype=torch.float32)
        self._empty_f = torch.empty((0,), device=self.device, dtype=torch.float32)
        self._empty_bf = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
        self._assign = torch.empty((H, self.N_v), device=self.device, dtype=torch.int16)
        self._cnt = torch.empty((H, self.nb), device=self.device, dtype=torch.int32)
        self._off = torch.empty((H, self.nb), device=self.device, dtype=torch.int32)

    def init_cube444(self, prefix: int, *, grid_hw=(24, 42)) -> torch.Tensor:
        base = make_cube444_perm(self.T, self.p_pin, prefix, grid_hw=grid_hw, device=self.device)
        self.perm.copy_(base.unsqueeze(0).expand(self.H, self.N_v))
        self.lam.zero_()
        return self.perm

    def reset(self) -> torch.Tensor:
        import torch
        self.perm.copy_(torch.arange(self.N_v, device=self.device, dtype=torch.int32).unsqueeze(0))
        self.lam.zero_()
        return self.perm

    def step(
        self,
        k_bthd: torch.Tensor,
        *,
        q_bthd: torch.Tensor | None = None,
        alpha_q: float = 0.25,
        hierarchical: bool = True,
        fine_topk: int = 1,
        inertia: float = 0.0,
        dual_lr: float = 0.35,
    ) -> torch.Tensor:
        """Run one fused tcgen05 FP8 self-refinement pass and update `self.perm` & `self.lam`."""
        import torch
        use_q = (q_bthd is not None) and (alpha_q != 0.0)
        if hierarchical:
            if fine_topk not in (1, 2):
                raise ValueError("fine_topk must be 1 (fine4) or 2 (fine8)")
            if use_q:
                # Subsampled per-head RMS ratio (~256 tokens -> 0.01 ms!) so alpha_q is dimensionless
                step_s = max(1, self.N_v // 256)
                ks = k_bthd[0, self.p_pin::step_s].float()
                qs = q_bthd[0, self.p_pin::step_s].float()
                kr = ks.pow(2).mean(dim=(0, 2)).sqrt()
                qr = qs.pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6)
                self._q_scale.copy_(kr / qr * float(alpha_q))
                q_arg, qs_arg = q_bthd, self._q_scale
            else:
                q_arg, qs_arg = self._empty_bf, self._empty_f
            self._ext.build_hier_c(
                k_bthd, q_arg, qs_arg, self.perm, self.lam,
                self._c64_fp8, self._cn2, self._bias, self._cg_fp8, self._bias_g,
                self.p_pin, use_q,
            )
            self._cnt.zero_()
            self._ext.flash_hier_argmax(
                k_bthd, q_arg, qs_arg, self.perm,
                self._c64_fp8, self._cg_fp8, self._bias_g, self._bias,
                self._assign, self._cnt, self.p_pin, use_q, int(fine_topk),
            )
            est_std = (self._cn2.mean(dim=-1).clamp_min(1.0) * 0.6).sqrt()
        else:
            x_in = k_bthd
            if use_q:
                step_s = max(1, self.N_v // 256)
                ks = k_bthd[0, self.p_pin::step_s].float()
                qs = q_bthd[0, self.p_pin::step_s].float()
                ratio = ks.pow(2).mean(dim=(0, 2)).sqrt() / qs.pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6) * float(alpha_q)
                x_in = (k_bthd.float() + q_bthd.float() * ratio[None, None, :, None]).to(torch.bfloat16).contiguous()
            self._ext.build_fp8_c(x_in, self.perm, self.lam, self._c_fp8, self._cn2, self._bias, self.p_pin)
            est_std = (self._cn2.mean(dim=-1).clamp_min(1.0) * 0.6).sqrt()
            use_iner = inertia > 0.0
            if use_iner:
                self._iner.copy_(est_std * float(inertia))
            self._cnt.zero_()
            self._ext.flash_argmax(
                x_in, self.perm, self._c_fp8, self._bias,
                self._iner if use_iner else self._empty_f,
                self._assign, self._cnt, self.p_pin, use_iner,
            )

        self.lam.addcmul_(est_std[:, None] * (float(dual_lr) / 64.0), self._cnt.float().sub_(64.0))
        self.lam.sub_(self.lam.mean(dim=-1, keepdim=True))
        self._ext.scatter_perm(self._assign, self.perm, self._cnt, self._off, self._perm_tmp)
        self.perm, self._perm_tmp = self._perm_tmp, self.perm
        return self.perm
