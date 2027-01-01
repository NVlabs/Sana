"""MiniMax-H3 Transformer attention hook integrating SM100a/SM103a/SM120a 4-bit Sol-Attn2 & K64_bar reordering."""
from __future__ import annotations

import logging
from pathlib import Path
import math
from statistics import fmean
import sys
import time

import torch
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)


def _import_sol_attn2():
    try:
        import sol_attn2
        return sol_attn2
    except ImportError:
        sparse_root = Path(__file__).resolve().parents[3] / "techniques" / "sparse_backends"
        if (sparse_root / "sol_attn2").is_dir() and str(sparse_root) not in sys.path:
            sys.path.insert(0, str(sparse_root))
        import sol_attn2
        return sol_attn2


def clip_geometry(num_frames: int) -> tuple[int, int]:
    """Return ``(num_latent_frames, num_audio_latents)`` for MiniMax-H3 (24 fps, 17f -> 5 latent).

    Standard durations:
      - 124 frames (~5.2 s)  -> (37, 207)
      - 243 frames (~10.1 s) -> (72, 405)
      - 345 frames (~14.4 s) -> (102, 575)
    """
    if num_frames < 5 or (num_frames - 5) % 17 != 0:
        raise ValueError(
            f"MiniMax-H3 num_frames must satisfy (num_frames - 5) % 17 == 0 "
            f"(e.g. 124, 243, 345), got {num_frames}"
        )
    return (num_frames - 5) // 17 * 5 + 2, int(round(num_frames / 24.0 * 40.0))


def make_refresh_calls(mode: str, *, dense_calls: int = 10, total_calls: int = 49) -> set[int]:
    """Return the set of denoising call indices that trigger a K64_bar permutation refresh."""
    sparse_range = list(range(dense_calls, total_calls))
    if not sparse_range:
        return set()
    if mode == "ev4":
        # Warmup first 3 sparse calls (3-pass online EM convergence), then refresh every 4 calls.
        warm = sparse_range[:3]
        rest = [c for c in sparse_range[3:] if (c - dense_calls) % 4 == 0]
        return set(warm + rest)
    if mode == "online":
        warm = sparse_range[:4]
        rest = [c for c in sparse_range[4:] if (c - dense_calls) % 8 == 0]
        return set(warm + rest)
    if mode == "first":
        return {sparse_range[0]}
    if mode == "every":
        return set(sparse_range)
    raise ValueError(f"Unknown refresh mode: {mode}")


def _prefix_backfill(q, k, v, out, prefix: int):
    if prefix:
        out[:, :prefix].copy_(
            F.scaled_dot_product_attention(
                q[:, :prefix].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
        )
    return out


def _feedback_update_beta(beta: float, ed: float, goal: float, gain: float = 0.85) -> float:
    """Proportional log-density feedback step for async cross-step beta control."""
    ratio = max(float(ed), 1e-4) / max(float(goal), 1e-4)
    return max(-4.0, min(8.0, float(beta) + float(gain) * math.log(ratio)))


def _sm120_video_density(words: torch.Tensor, nb: int, skip: int, sink: int) -> float:
    """Compute exact video-query x video-key density on SM120a (matching SM103a accounting)."""
    _import_sol_attn2()
    from sol_attn2.sm120.fixed import unpack

    mask = unpack(words, nb)
    if mask.size(1) > skip and nb > sink:
        sub = mask[:, skip:, sink:]
        return float(sub.sum().item()) / float(sub.numel())
    return float(mask.sum().item()) / float(mask.numel())


def _extract_rmsnorm(norm) -> tuple[torch.Tensor | None, float] | None:
    """Return ``(weight_or_None, eps)`` if ``norm`` is a per-head D=128 RMSNorm, else ``None``."""
    if norm is None:
        return None
    if "rmsnorm" not in type(norm).__name__.lower():
        return None
    if getattr(norm, "bias", None) is not None:
        return None
    w = getattr(norm, "weight", None)
    if w is not None and (tuple(w.shape) != (128,) or w.dtype not in (torch.bfloat16, torch.float32)):
        return None
    eps = getattr(norm, "eps", 1e-6)
    return w, float(1e-6 if eps is None else eps)


def _compose_order_perm(
    order_i32: torch.Tensor,
    perm: torch.Tensor | None,
    p_pin: int,
    H: int,
) -> torch.Tensor:
    """Compose 1D prefix/video reorder ``order_i32[T]`` with video ``perm[H, T-p_pin]`` into ``[H, T]``."""
    T = int(order_i32.numel())
    if perm is None:
        return order_i32.unsqueeze(0).expand(H, T).contiguous()
    out = torch.empty((H, T), dtype=torch.int32, device=order_i32.device)
    if p_pin > 0:
        out[:, :p_pin] = order_i32[:p_pin].unsqueeze(0)
    if p_pin < T:
        out[:, p_pin:] = order_i32[p_pin + perm.long()]
    return out


class SolAttn2H3Operator:
    """Per-trajectory MiniMax-H3 attention operator for Sol-Attn2 4-bit Blackwell kernels.

    Arms:
      - ``dense_4bit``  : 0%-sparsity 4-bit attention (``prefix=T_k``, 0-spill dense core on SM120a)
      - ``raster``      : 4-bit Sol-Attn2 without token reordering (SM103a & SM120a)
      - ``cube444``     : Static 3D 4x4x4 spatio-temporal cube reordering + zero-copy FusedPerm (SM103a)
      - ``k64bar_flat`` : Online flat tcgen05 FP8 K64_bar self-refinement + FusedPerm (SM103a)
      - ``k64bar_hier`` : Online hierarchical K256->K64 self-refinement + FusedPerm (SM103a)

    Calibration modes (``calibration``):
      - ``feedback`` (default): 1-pass per layer with async GPU density accumulation and
        step-boundary beta updates (0 per-layer CPU-GPU syncs on SM103a).
      - ``bisect``   : exact 18-step per-call binary search on ``beta`` (offline evaluation).
      - ``fixed``    : fixed ``fixed_beta`` with zero density-control overhead.
    """

    VALID_ARMS = ("dense_4bit", "raster", "cube444", "k64bar_flat", "k64bar_hier")
    VALID_CALIBRATIONS = ("feedback", "bisect", "fixed")

    def __init__(
        self,
        arm: str,
        *,
        dense_calls: int = 10,
        total_calls: int = 49,
        target_density: float | None = 0.20,
        fixed_beta: float = 1.35,
        calibration: str = "feedback",
        feedback_gain: float = 0.85,
        prefix_bf16: bool | None = None,
        fuse_qknorm_rope: bool | None = None,
        profile_reorder: bool = False,
        schedule: str = "front",
        refresh_mode: str = "ev4",
        alpha_q: float = 0.25,
        fine_topk: int = 1,
        inertia: float = 0.0,
        init_passes: int = 1,
        grid_hw: tuple[int, int] = (24, 42),
    ):
        if arm not in self.VALID_ARMS:
            raise ValueError(f"Unknown Sol-Attn2 H3 arm '{arm}'; expected one of {self.VALID_ARMS}")
        if calibration not in self.VALID_CALIBRATIONS:
            raise ValueError(
                f"Unknown calibration mode '{calibration}'; expected one of {self.VALID_CALIBRATIONS}"
            )
        self._sol = _import_sol_attn2()
        self.arm = arm
        self.dense_calls = dense_calls
        self.total_calls = total_calls
        self.calibration = "fixed" if (arm == "dense_4bit" or target_density is None) else calibration
        self.target_density = None if self.calibration == "fixed" else target_density
        self.fixed_beta = float(fixed_beta)
        self.feedback_gain = float(feedback_gain)
        self.profile_reorder = bool(profile_reorder)
        self.schedule = schedule
        self.refresh_calls = make_refresh_calls(refresh_mode, dense_calls=dense_calls, total_calls=total_calls)
        self.alpha_q = float(alpha_q)
        self.fine_topk = int(fine_topk)
        self.inertia = float(inertia)
        self.init_passes = int(init_passes)
        self.grid_hw = grid_hw

        n_sparse = max(1, total_calls - dense_calls)
        if self.target_density is not None:
            if schedule == "front":
                self.targets = self._sol.make_front_schedule(self.target_density, n_sparse)
            elif schedule == "u10":
                self.targets = self._sol.make_u10_schedule(self.target_density, n_sparse)
            elif schedule == "flat":
                self.targets = [float(self.target_density)] * n_sparse
            else:
                raise ValueError(f"Unknown density schedule: {schedule}")
        else:
            self.targets = None

        self.cap = torch.cuda.get_device_capability()
        self.backend = self._sol.get_backend()
        is_sm10x = self.cap in ((10, 0), (10, 3))
        # SM100a/SM103a core runs prefix query tiles (2 * qm < sink_blks64) 100% Exact 4-bit in-core,
        # eliminating the redundant BF16 prefix SDPA backfill by default.
        self.prefix_bf16 = (not is_sm10x) if prefix_bf16 is None else bool(prefix_bf16)
        self.fuse_qknorm_rope = is_sm10x if fuse_qknorm_rope is None else bool(fuse_qknorm_rope)
        self.uses_perm = arm in ("cube444", "k64bar_flat", "k64bar_hier")
        if self.uses_perm and not is_sm10x:
            raise RuntimeError(
                f"Arm '{arm}' uses SM100a/SM103a zero-copy perm/tcgen05 kernels; active GPU is SM{self.cap[0]}{self.cap[1]}."
            )

        self._mod_perm = self.backend.load_perm() if self.uses_perm else None
        self._mod_plain = self.backend.load() if not self.uses_perm else None

        self.states: dict[int, object] = {}
        self.perms: dict[int, torch.Tensor] = {}
        self._composed_perms: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._order_perm: torch.Tensor | None = None
        self._order_ref: torch.Tensor | None = None
        self._rotary_cache: tuple | None = None
        self.records: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._betas: dict[int, float] = {}
        self._bufs: dict | None = None
        self._ec_gpu: torch.Tensor | None = None
        self._pending: list[tuple[int, int, float, float, int, int]] = []
        self._pending_call: int | None = None
        self.reorder_s = 0.0

    def _ensure_perm_mod(self):
        if self._mod_perm is None:
            self._mod_perm = self.backend.load_perm()
        return self._mod_perm

    def clear_workspace(self):
        """Release reusable scratch buffers (call before VAE decode if VRAM is tight)."""
        self._flush_feedback()
        self._bufs = None
        self._ec_gpu = None
        self._order_perm = None
        self._order_ref = None
        self._rotary_cache = None
        self._composed_perms.clear()

    def can_fuse_qknorm_rope(self, q, k, q_norm, k_norm, rotary_emb) -> bool:
        """Return True iff QK-RMSNorm + Partial/Full RoPE can fuse directly into SM100a/SM103a Prep."""
        if not (self.cap in ((10, 0), (10, 3)) and self.fuse_qknorm_rope):
            return False
        if q.ndim != 4 or k.ndim != 4 or q.shape[0] != 1 or q.shape[1] != k.shape[1] or q.shape[3] != 128:
            return False
        if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or not q.is_cuda:
            return False
        if (q_norm is None) != (k_norm is None):
            return False
        if q_norm is not None:
            if _extract_rmsnorm(q_norm) is None or _extract_rmsnorm(k_norm) is None:
                return False
        if rotary_emb is not None:
            if not isinstance(rotary_emb, (tuple, list)) or len(rotary_emb) != 2:
                return False
            cos, sin = rotary_emb
            if not (isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
                return False
            if cos.dtype != sin.dtype or cos.dtype not in (torch.float32, torch.bfloat16):
                return False
            if int(cos.shape[-1]) not in (32, 64, 96, 128):
                return False
        return (q_norm is not None) or (rotary_emb is not None)

    def _prepare_rotary_tables(self, cos, sin, T: int, device):
        """Cache lossless half-width (cos, sin) tables once per step across all 50 H3 layers."""
        key = (cos.data_ptr(), sin.data_ptr(), tuple(cos.shape), cos.dtype, device)
        if self._rotary_cache is not None and self._rotary_cache[0] == key:
            return self._rotary_cache[1]
        c2 = cos.reshape(T, -1)
        s2 = sin.reshape(T, -1)
        rd = int(c2.shape[-1])
        half = rd // 2
        if torch.equal(c2[:, :half], c2[:, half:]) and torch.equal(s2[:, :half], s2[:, half:]):
            c_opt = c2[:, :half].contiguous()
            s_opt = s2[:, :half].contiguous()
        else:
            c_opt = c2.contiguous()
            s_opt = s2.contiguous()
        packed = (c_opt, s_opt, rd)
        # Retain (cos, sin) until next step so the caching allocator cannot alias their data_ptr.
        self._rotary_cache = (key, packed, cos, sin)
        return packed

    def _build_qk_fuse(self, q, k, q_norm, k_norm, rotary_emb):
        apply_norm = q_norm is not None
        if apply_norm:
            qw, q_eps = _extract_rmsnorm(q_norm)
            kw, k_eps = _extract_rmsnorm(k_norm)
        else:
            qw = kw = None
            q_eps = k_eps = 1e-6
        if rotary_emb is not None:
            cos, sin, rd = self._prepare_rotary_tables(rotary_emb[0], rotary_emb[1], q.size(1), q.device)
        else:
            cos = sin = None
            rd = None
        return self.backend.api._check_qknorm_rope(
            q, k, qw, kw, q_eps, k_eps, cos, sin, apply_norm, torch, rotary_dim=rd
        )

    def _flush_feedback(self):
        """Transfer accumulated per-step GPU block counts once at step boundary and update betas."""
        if not self._pending:
            return
        n = len(self._pending)
        totals = self._ec_gpu[:n].cpu().tolist()
        for raw, (ci, layer, beta_used, goal, sink_offset, denom) in zip(totals, self._pending):
            ed = float(raw - sink_offset) / float(denom) if denom > 0 else 1.0
            self.records[(ci, layer)] = (ed, beta_used, goal)
            self._betas[layer] = _feedback_update_beta(beta_used, ed, goal, self.feedback_gain)
        self._pending.clear()
        self._pending_call = None

    def _queue_feedback(
        self,
        ec_gpu: torch.Tensor,
        *,
        skip: int,
        sink: int,
        count: int,
        nb64: int,
        call_index: int,
        layer: int,
        beta_used: float,
        goal: float,
    ):
        slot = len(self._pending)
        if self._ec_gpu is None or slot >= self._ec_gpu.numel() or self._ec_gpu.device != ec_gpu.device:
            cap = max(64, (slot + 1) * 2)
            new_buf = torch.empty((cap,), dtype=torch.int32, device=ec_gpu.device)
            if self._ec_gpu is not None and slot > 0:
                new_buf[:slot].copy_(self._ec_gpu[:slot])
            self._ec_gpu = new_buf
        torch.sum(ec_gpu[:, skip:], dim=(0, 1), dtype=torch.int32, out=self._ec_gpu[slot])
        self._pending.append((call_index, layer, beta_used, goal, count * sink, count * (nb64 - sink)))
        self._pending_call = call_index

    def _get_perm(self, q, k, *, prefix: int, layer: int, call_index: int) -> tuple[torch.Tensor | None, int]:
        if not self.uses_perm:
            return None, 0
        T, H = q.size(1), q.size(2)
        p_pin = ((prefix + 127) // 128) * 128

        if self.arm == "cube444":
            if layer not in self.perms:
                base = self._sol.make_cube444_perm(T, p_pin, prefix, grid_hw=self.grid_hw, device=q.device)
                pm = base.unsqueeze(0).expand(H, T - p_pin).contiguous()
                self.backend.api._check_perm(pm, p_pin, q, k, torch, prefix=prefix, check_bounds=True)
                self.perms[layer] = pm
            return self.perms[layer], p_pin

        if call_index in self.refresh_calls or layer not in self.states:
            ts = time.perf_counter() if self.profile_reorder else 0.0
            first = layer not in self.states
            if first:
                st = self._sol.K64BarPermState(T, H, p_pin, device=q.device)
                st.init_cube444(prefix, grid_hw=self.grid_hw)
                self.states[layer] = st
            else:
                st = self.states[layer]
            n_passes = self.init_passes if first else 1
            hier = self.arm == "k64bar_hier"
            for _ in range(n_passes):
                pm = st.step(
                    k,
                    q_bthd=q if self.alpha_q != 0.0 else None,
                    alpha_q=self.alpha_q,
                    hierarchical=hier,
                    fine_topk=self.fine_topk,
                    inertia=self.inertia,
                )
            self.backend.api._check_perm(pm, p_pin, q, k, torch, prefix=prefix, check_bounds=True)
            self.perms[layer] = pm
            if self.profile_reorder:
                torch.cuda.synchronize()
                self.reorder_s += time.perf_counter() - ts
        return self.perms[layer], p_pin

    def _maybe_backfill(self, q, k, v, out, prefix: int):
        return _prefix_backfill(q, k, v, out, prefix) if self.prefix_bf16 else out

    def _run_sm103_sparse(
        self, mod, q_in, k_in, v_in, *, p: int, perm, p_pin: int, layer: int, call_index: int, qk_fuse=None
    ):
        beta_init = self._betas.get(layer, self.fixed_beta) if self.calibration == "feedback" else self.fixed_beta
        self.backend.api._check(q_in, k_in, v_in, beta_init, p, torch)
        if perm is not None:
            self.backend.api._check_perm(perm, p_pin, q_in, k_in, torch, prefix=p, check_bounds=False)
        with torch.cuda.device(q_in.device), torch.autocast("cuda", enabled=False), torch.no_grad():
            b = self.backend.api._prepare(
                mod, q_in, k_in, v_in, p, perm=perm, p_pin=p_pin, bufs=self._bufs, fresh_o=True, qk_fuse=qk_fuse
            )
            self._bufs = b
            sink = (p + 63) // 64
            if self.targets is None:
                self.backend.runtime.run_core(
                    mod, b, 64 * sink, self.fixed_beta, True, False, perm=perm, p_pin=p_pin
                )
                return b["o"]

            goal = self.targets[min(len(self.targets) - 1, max(0, call_index - self.dense_calls))]
            skip = (p + 127) // 128
            count = q_in.size(2) * (b["NQ"] - skip)
            if self.calibration == "feedback":
                beta = self._betas.get(layer, self.fixed_beta)
                self.backend.runtime.run_core(mod, b, 64 * sink, beta, True, False, perm=perm, p_pin=p_pin)
                self._queue_feedback(
                    b["ec"],
                    skip=skip,
                    sink=sink,
                    count=count,
                    nb64=b["NB64"],
                    call_index=call_index,
                    layer=layer,
                    beta_used=beta,
                    goal=goal,
                )
                return b["o"]

            def run(z: float):
                self.backend.runtime.run_core(mod, b, 64 * sink, z, True, False, perm=perm, p_pin=p_pin)

            def frac() -> float:
                return (b["ec"][:, skip:].sum(dtype=torch.int32).item() - count * sink) / (count * (b["NB64"] - sink))

            lo, hi, best = -8.0, 16.0, (1.0, 0.0, 0.0)
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                run(mid)
                ed = frac()
                best = min(best, (abs(ed - goal), mid, ed))
                if best[0] <= 5e-5:
                    break
                if ed > goal:
                    lo = mid
                else:
                    hi = mid
            run(best[1])
            self.records[(call_index, layer)] = (frac(), best[1], goal)
            return b["o"]

    def __call__(
        self,
        q,
        k,
        v,
        *,
        prefix_tokens: int,
        layer: int,
        call_index: int,
        q_norm=None,
        k_norm=None,
        rotary_emb=None,
        order=None,
        order_i64=None,
        inverse_order=None,
    ):
        p = int(prefix_tokens)
        if self._pending and self._pending_call != call_index:
            self._flush_feedback()

        qk_fuse = (
            self._build_qk_fuse(q, k, q_norm, k_norm, rotary_emb)
            if (q_norm is not None or k_norm is not None or rotary_emb is not None)
            else None
        )

        if self.arm == "dense_4bit":
            if self.cap in ((10, 0), (10, 3)):
                tk = k.size(1)
                self.backend.api._check(q, k, v, 0.0, tk, torch)
                with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False), torch.no_grad():
                    if not self.prefix_bf16:
                        # 4-bit Dense attention is permutation-equivariant: skip order/inverse_order copies entirely.
                        b = self.backend.api._prepare(
                            self._mod_plain, q, k, v, tk, bufs=self._bufs, fresh_o=True, qk_fuse=qk_fuse
                        )
                        self._bufs = b
                        self.backend.runtime.run_core(self._mod_plain, b, ((tk + 63) // 64) * 64, 0.0, True, False)
                        return b["o"]
                    if qk_fuse is not None:
                        apply_norm, qw, kw, q_eps, k_eps, cos_2d, sin_2d, rot_dim = qk_fuse
                        q_ord = self.backend.api.qknorm_rope(
                            q, weight=qw, eps=q_eps, cos=cos_2d, sin=sin_2d, rotary_dim=rot_dim,
                            apply_norm=apply_norm, order=order, module=self._mod_plain, check_bounds=False,
                        )
                        k_ord = self.backend.api.qknorm_rope(
                            k, weight=kw, eps=k_eps, cos=cos_2d, sin=sin_2d, rotary_dim=rot_dim,
                            apply_norm=apply_norm, order=order, module=self._mod_plain, check_bounds=False,
                        )
                        v_ord = v.index_select(1, order_i64).contiguous() if order_i64 is not None else v
                    else:
                        q_ord, k_ord, v_ord = q, k, v
                    b = self.backend.api._prepare(self._mod_plain, q_ord, k_ord, v_ord, tk, bufs=self._bufs, fresh_o=True)
                    self._bufs = b
                    self.backend.runtime.run_core(self._mod_plain, b, ((tk + 63) // 64) * 64, 0.0, True, False)
                    out = self._maybe_backfill(q_ord, k_ord, v_ord, b["o"], p)
                    return out.index_select(1, inverse_order) if inverse_order is not None else out
            out = self._sol.attention(q, k, v, 0.0, prefix=k.size(1))
            return self._maybe_backfill(q, k, v, out, p)

        if self.cap in ((10, 0), (10, 3)):
            H = q.size(2)
            needs_refresh = self.arm in ("k64bar_flat", "k64bar_hier") and (
                call_index in self.refresh_calls or layer not in self.states
            )
            needs_backfill = self.prefix_bf16 and p > 0

            if qk_fuse is not None:
                apply_norm, qw, kw, q_eps, k_eps, cos_2d, sin_2d, rot_dim = qk_fuse
                if needs_refresh or needs_backfill:
                    mod_qr = self._mod_perm if self.uses_perm else self._mod_plain
                    k_ord = self.backend.api.qknorm_rope(
                        k, weight=kw, eps=k_eps, cos=cos_2d, sin=sin_2d, rotary_dim=rot_dim,
                        apply_norm=apply_norm, order=order, module=mod_qr, check_bounds=False,
                    )
                    need_q_ord = needs_backfill or (needs_refresh and self.alpha_q != 0.0)
                    q_ord = (
                        self.backend.api.qknorm_rope(
                            q, weight=qw, eps=q_eps, cos=cos_2d, sin=sin_2d, rotary_dim=rot_dim,
                            apply_norm=apply_norm, order=order, module=mod_qr, check_bounds=False,
                        )
                        if need_q_ord
                        else None
                    )
                    perm, p_pin = self._get_perm(
                        q_ord if q_ord is not None else k_ord, k_ord, prefix=p, layer=layer, call_index=call_index
                    )
                    if order is not None and perm is not None:
                        comp = _compose_order_perm(order, perm, p_pin, H)
                        self.backend.api._check_perm(comp, 0, q, k, torch, prefix=p, check_bounds=True)
                        self._composed_perms[layer] = (order, comp)
                    if not needs_backfill:
                        if order is not None:
                            # Composed perm reads raw Q/K/V/COS/SIN and scatters raw O directly (0 V/O copies).
                            del k_ord, q_ord
                            comp = self._composed_perms[layer][1]
                            return self._run_sm103_sparse(
                                self._mod_perm, q, k, v, p=p, perm=comp, p_pin=0,
                                layer=layer, call_index=call_index, qk_fuse=qk_fuse,
                            )
                        if q_ord is not None:
                            return self._run_sm103_sparse(
                                self._mod_perm, q_ord, k_ord, v, p=p, perm=perm, p_pin=p_pin,
                                layer=layer, call_index=call_index, qk_fuse=None,
                            )
                        del k_ord
                        return self._run_sm103_sparse(
                            self._mod_perm, q, k, v, p=p, perm=perm, p_pin=p_pin,
                            layer=layer, call_index=call_index, qk_fuse=qk_fuse,
                        )
                    v_ord = v.index_select(1, order_i64).contiguous() if order_i64 is not None else v
                    mod = self._mod_perm if self.uses_perm else self._mod_plain
                    out = self._run_sm103_sparse(
                        mod, q_ord, k_ord, v_ord, p=p, perm=perm, p_pin=p_pin,
                        layer=layer, call_index=call_index, qk_fuse=None,
                    )
                    out = _prefix_backfill(q_ord, k_ord, v_ord, out, p)
                    return out.index_select(1, inverse_order) if inverse_order is not None else out

                # Hot path (100% of raster/cube444 calls and ~75% of k64bar calls):
                # fuse QK-RMSNorm + Partial/Full RoPE + token order/perm directly into Prep & Core.
                if order is not None:
                    mod = self._ensure_perm_mod()
                    if self.arm == "raster":
                        if (
                            self._order_perm is None
                            or self._order_ref is not order
                            or self._order_perm.shape != (H, q.size(1))
                        ):
                            comp = _compose_order_perm(order, None, 0, H)
                            self.backend.api._check_perm(comp, 0, q, k, torch, prefix=p, check_bounds=True)
                            self._order_perm = comp
                            self._order_ref = order
                        comp = self._order_perm
                    else:
                        cached = self._composed_perms.get(layer)
                        if cached is None or cached[0] is not order or cached[1].shape != (H, q.size(1)):
                            perm, p_pin = self._get_perm(q, k, prefix=p, layer=layer, call_index=call_index)
                            comp = _compose_order_perm(order, perm, p_pin, H)
                            self.backend.api._check_perm(comp, 0, q, k, torch, prefix=p, check_bounds=True)
                            self._composed_perms[layer] = (order, comp)
                        else:
                            comp = cached[1]
                    return self._run_sm103_sparse(
                        mod, q, k, v, p=p, perm=comp, p_pin=0,
                        layer=layer, call_index=call_index, qk_fuse=qk_fuse,
                    )

                perm, p_pin = self._get_perm(q, k, prefix=p, layer=layer, call_index=call_index)
                mod = self._mod_perm if self.uses_perm else self._mod_plain
                return self._run_sm103_sparse(
                    mod, q, k, v, p=p, perm=perm, p_pin=p_pin,
                    layer=layer, call_index=call_index, qk_fuse=qk_fuse,
                )

            perm, p_pin = self._get_perm(q, k, prefix=p, layer=layer, call_index=call_index)
            mod = self._mod_perm if self.uses_perm else self._mod_plain
            out = self._run_sm103_sparse(
                mod, q, k, v, p=p, perm=perm, p_pin=p_pin, layer=layer, call_index=call_index, qk_fuse=None
            )
            return self._maybe_backfill(q, k, v, out, p)

        # SM120a calibration path
        if self.targets is None:
            out = self._sol.attention(q, k, v, self.fixed_beta, prefix=p)
            return self._maybe_backfill(q, k, v, out, p)

        goal = self.targets[min(len(self.targets) - 1, max(0, call_index - self.dense_calls))]
        nb = (k.size(1) + 63) // 64
        sink = (p + 63) // 64
        skip = (p + 127) // 128
        if self.calibration == "feedback":
            beta = self._betas.get(layer, self.fixed_beta)
            out, st = self.backend.attention(q, k, v, beta, prefix=p, return_state=True)
            ed = _sm120_video_density(st.words, nb, skip, sink)
            self.records[(call_index, layer)] = (ed, beta, goal)
            self._betas[layer] = _feedback_update_beta(beta, ed, goal, self.feedback_gain)
            return self._maybe_backfill(q, k, v, out, p)

        with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False), torch.no_grad():
            prep = self.backend.api.prepare(q, k, v)
            y = self.backend.api._output(prep)
            st = self.backend.api._state(prep)
            lo, hi, best = -8.0, 16.0, (1.0, self.fixed_beta, 0.0)
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                self.backend.api._launch(prep, mid, p, y, st)
                ed = _sm120_video_density(st.words, nb, skip, sink)
                best = min(best, (abs(ed - goal), mid, ed))
                if best[0] <= 5e-5:
                    break
                if ed > goal:
                    lo = mid
                else:
                    hi = mid
            out = self.backend.api._launch(prep, best[1], p, y)
        self.records[(call_index, layer)] = (best[2], best[1], goal)
        return self._maybe_backfill(q, k, v, out, p)

    def summary(self) -> dict:
        self._flush_feedback()
        if not self.records:
            return dict(calls=0, reorder_s=round(self.reorder_s, 3))
        eds = [v[0] for v in self.records.values()]
        return dict(
            calls=len(eds),
            ed=round(fmean(eds), 6),
            max_delta=round(max(abs(v[0] - v[2]) for v in self.records.values()), 6),
            reorder_s=round(self.reorder_s, 3),
        )


class _H3AttentionProcessor:
    def __init__(self, orig, op, layer: int, state: dict, dense_calls: int, dense_layers: int):
        self.orig = orig
        self.op = op
        self.layer = layer
        self.state = state
        self.dense_calls = frozenset(range(dense_calls))
        self.dense_layers = frozenset(range(dense_layers))

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        ci = self.state["call_index"]
        if (
            self.op is None
            or self.layer in self.dense_layers
            or ci in self.dense_calls
            or attention_mask is not None
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
        ):
            return self.orig(attn, hidden_states, rotary_emb=rotary_emb, attention_mask=attention_mask)

        q, k, v = (proj(hidden_states).unflatten(-1, (attn.heads, -1)) for proj in (attn.to_q, attn.to_k, attn.to_v))
        if q.shape[0] != 1 or q.shape[-1] != 128 or k.shape[-1] != 128 or v.shape[-1] != 128:
            return self.orig(attn, hidden_states, rotary_emb=rotary_emb, attention_mask=attention_mask)
        order = self.state["order"] if self.state["reordered"] else None
        order_i32 = self.state["order_i32"] if self.state["reordered"] else None
        inv_order = self.state["inverse_order"] if self.state["reordered"] else None
        if self.op.can_fuse_qknorm_rope(q, k, attn.norm_q, attn.norm_k, rotary_emb):
            q, k, v = (x if x.is_contiguous() else x.contiguous() for x in (q, k, v))
            attended = self.op(
                q,
                k,
                v,
                prefix_tokens=self.state["prefix_tokens"],
                layer=self.layer,
                call_index=ci,
                q_norm=attn.norm_q,
                k_norm=attn.norm_k,
                rotary_emb=rotary_emb,
                order=order_i32,
                order_i64=order,
                inverse_order=inv_order,
            )
            return attn.to_out[1](attn.to_out[0](attended.flatten(2, 3).to(q.dtype)))

        from diffusers.models.transformers import transformer_minimax_h3 as h3

        q, k = attn.norm_q(q), attn.norm_k(k)
        if rotary_emb is not None:
            q = h3._apply_rotary_emb(q, *rotary_emb)
            k = h3._apply_rotary_emb(k, *rotary_emb)
        if self.state["reordered"]:
            q, k, v = (x.index_select(1, order).contiguous() for x in (q, k, v))
        else:
            q, k, v = (x.contiguous() for x in (q, k, v))
        attended = self.op(q, k, v, prefix_tokens=self.state["prefix_tokens"], layer=self.layer, call_index=ci)
        if self.state["reordered"]:
            attended = attended.index_select(1, inv_order)
        return attn.to_out[1](attn.to_out[0](attended.flatten(2, 3).to(q.dtype)))


def install_h3_hooks(pipe, op, *, dense_calls: int = 10, dense_layers: int = 2, label: str = ""):
    """Attach pre-hook & attention processors to a MiniMax-H3 pipeline; returns ``(state, restore_fn)``."""
    state = dict(
        call_index=-1, prefix_tokens=0, order=None, order_i32=None, inverse_order=None, reordered=False
    )
    blocks = pipe.transformer.transformer_blocks
    orig = [b.attn.processor for b in blocks]
    t0 = time.perf_counter()

    def pre_hook(_module, _args, kwargs):
        state["call_index"] += 1
        ci = state["call_index"]
        if ci == 0:
            tokens = int(kwargs["token_tags"].numel())
            vidx = kwargs["video_indices"].detach().cpu().long().flatten()
            pfx = torch.ones(tokens, dtype=torch.bool)
            pfx[vidx] = False
            pidx = torch.arange(tokens)[pfx]
            order = torch.cat((pidx, vidx))
            if order.numel() != tokens or int(order.min().item()) < 0 or int(order.max().item()) >= tokens:
                raise ValueError(f"invalid token reorder indices for tokens={tokens}")
            dev = kwargs["hidden_states"].device
            order_dev = order.to(dev)
            state.update(
                prefix_tokens=int(pidx.numel()),
                order=order_dev,
                order_i32=order_dev.to(torch.int32).contiguous(),
                inverse_order=order.argsort().to(dev),
                reordered=not torch.equal(order, torch.arange(tokens)),
            )
            _LOG.info("[H3] %s: tokens=%d prefix=%d video=%d", label, tokens, len(pidx), len(vidx))
        elif ci in (dense_calls, dense_calls + 6, 32, 48):
            _LOG.info("[H3] %s: call=%d elapsed=%.1fs", label, ci, time.perf_counter() - t0)

    if op is not None:
        for i, blk in enumerate(blocks):
            blk.attn.processor = _H3AttentionProcessor(orig[i], op, i, state, dense_calls, dense_layers)
    handle = pipe.transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)

    def restore():
        handle.remove()
        for i, blk in enumerate(blocks):
            blk.attn.processor = orig[i]
        if op is not None and hasattr(op, "clear_workspace"):
            op.clear_workspace()

    return state, restore
