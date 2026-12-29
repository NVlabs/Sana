"""MiniMax-H3 Transformer attention hook integrating SM103a/SM120a 4-bit Sol-Attn2 & K64_bar reordering."""
from __future__ import annotations

from pathlib import Path
from statistics import fmean
import sys
import time

import torch
import torch.nn.functional as F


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


class SolAttn2H3Operator:
    """Per-trajectory MiniMax-H3 attention operator for Sol-Attn2 4-bit Blackwell kernels.

    Arms:
      - ``dense_4bit``  : 0%-sparsity 4-bit attention (``prefix=T_k``, 0-spill dense core on SM120a)
      - ``raster``      : 4-bit Sol-Attn2 without token reordering (SM103a & SM120a)
      - ``cube444``     : Static 3D 4x4x4 spatio-temporal cube reordering + zero-copy FusedPerm (SM103a)
      - ``k64bar_flat`` : Online flat tcgen05 FP8 K64_bar self-refinement + FusedPerm (SM103a)
      - ``k64bar_hier`` : Online hierarchical K256->K64 self-refinement + FusedPerm (SM103a)

    Supports both:
      - Exact calibrated density (``target_density is not None``, binary-searching ``beta`` per call)
      - Fixed ``beta`` (``target_density is None``, zero calibration overhead for deployment)
    """

    VALID_ARMS = ("dense_4bit", "raster", "cube444", "k64bar_flat", "k64bar_hier")

    def __init__(
        self,
        arm: str,
        *,
        dense_calls: int = 10,
        total_calls: int = 49,
        target_density: float | None = 0.20,
        fixed_beta: float = 1.35,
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
        self._sol = _import_sol_attn2()
        self.arm = arm
        self.dense_calls = dense_calls
        self.total_calls = total_calls
        self.target_density = None if arm == "dense_4bit" else target_density
        self.fixed_beta = float(fixed_beta)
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
        self.uses_perm = arm in ("cube444", "k64bar_flat", "k64bar_hier")
        if self.uses_perm and self.cap != (10, 3):
            raise RuntimeError(
                f"Arm '{arm}' uses SM103a zero-copy perm/tcgen05 kernels; active GPU is SM{self.cap[0]}{self.cap[1]}."
            )

        self._mod_perm = self.backend.load_perm() if self.uses_perm else None
        self._mod_plain = self.backend.load() if not self.uses_perm else None
        if self.cap == (10, 3):
            self.backend.api._anchors()

        self.states: dict[int, object] = {}
        self.perms: dict[int, torch.Tensor] = {}
        self.records: dict[tuple[int, int], tuple[float, float, float]] = {}
        self.reorder_s = 0.0

    def _get_perm(self, q, k, *, prefix: int, layer: int, call_index: int) -> tuple[torch.Tensor | None, int]:
        if not self.uses_perm:
            return None, 0
        T, H = q.size(1), q.size(2)
        p_pin = ((prefix + 127) // 128) * 128

        if self.arm == "cube444":
            if layer not in self.perms:
                base = self._sol.make_cube444_perm(T, p_pin, prefix, grid_hw=self.grid_hw, device=q.device)
                self.perms[layer] = base.unsqueeze(0).expand(H, T - p_pin).contiguous()
            return self.perms[layer], p_pin

        if call_index in self.refresh_calls or layer not in self.states:
            ts = time.perf_counter()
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
            self.perms[layer] = pm
            torch.cuda.synchronize()
            self.reorder_s += time.perf_counter() - ts
        return self.perms[layer], p_pin

    def __call__(self, q, k, v, *, prefix_tokens: int, layer: int, call_index: int):
        p = int(prefix_tokens)
        if self.arm == "dense_4bit":
            out = self._sol.attention(q, k, v, 0.0, prefix=k.size(1))
            return _prefix_backfill(q, k, v, out, p)

        perm, p_pin = self._get_perm(q, k, prefix=p, layer=layer, call_index=call_index)

        if self.targets is None:
            out = self._sol.attention(q, k, v, self.fixed_beta, prefix=p, perm=perm, p_pin=p_pin)
            return _prefix_backfill(q, k, v, out, p)

        goal = self.targets[min(len(self.targets) - 1, max(0, call_index - self.dense_calls))]
        if self.cap == (10, 3):
            mod = self._mod_perm if self.uses_perm else self._mod_plain
            b = self.backend.api._prepare(mod, q, k, v, p, perm=perm, p_pin=p_pin)
            sink, skip = (p + 63) // 64, (p + 127) // 128
            count = q.size(2) * (b["NQ"] - skip)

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
            return _prefix_backfill(q, k, v, b["o"], p)

        # SM120a exact density calibration path
        from sol_attn2.sm120.fixed import unpack

        prep = self.backend.api.prepare(q, k, v)
        lo, hi, best = -8.0, 16.0, (1.0, self.fixed_beta, 0.0)
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            _, st = self.backend.attention(q, k, v, mid, prefix=p, return_state=True)
            mask = unpack(st.words, (prep.tk + 63) // 64)
            ed = float(mask.sum().item()) / float(mask.numel())
            best = min(best, (abs(ed - goal), mid, ed))
            if best[0] <= 5e-5:
                break
            if ed > goal:
                lo = mid
            else:
                hi = mid
        out = self.backend.attention(q, k, v, best[1], prefix=p)
        self.records[(call_index, layer)] = (best[2], best[1], goal)
        return _prefix_backfill(q, k, v, out, p)

    def summary(self) -> dict:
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
        if self.op is None or self.layer in self.dense_layers or ci in self.dense_calls:
            return self.orig(attn, hidden_states, rotary_emb=rotary_emb, attention_mask=attention_mask)
        from diffusers.models.transformers import transformer_minimax_h3 as h3

        q, k, v = (proj(hidden_states).unflatten(-1, (attn.heads, -1)) for proj in (attn.to_q, attn.to_k, attn.to_v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if rotary_emb is not None:
            q = h3._apply_rotary_emb(q, *rotary_emb)
            k = h3._apply_rotary_emb(k, *rotary_emb)
        order = self.state["order"]
        if self.state["reordered"]:
            q, k, v = (x.index_select(1, order).contiguous() for x in (q, k, v))
        else:
            q, k, v = (x.contiguous() for x in (q, k, v))
        attended = self.op(q, k, v, prefix_tokens=self.state["prefix_tokens"], layer=self.layer, call_index=ci)
        if self.state["reordered"]:
            attended = attended.index_select(1, self.state["inverse_order"])
        return attn.to_out[1](attn.to_out[0](attended.flatten(2, 3).to(q.dtype)))


def install_h3_hooks(pipe, op, *, dense_calls: int = 10, dense_layers: int = 2, label: str = ""):
    """Attach pre-hook & attention processors to a MiniMax-H3 pipeline; returns ``(state, restore_fn)``."""
    state = dict(call_index=-1, prefix_tokens=0, order=None, inverse_order=None, reordered=False)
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
            dev = kwargs["hidden_states"].device
            state.update(
                prefix_tokens=int(pidx.numel()),
                order=order.to(dev),
                inverse_order=order.argsort().to(dev),
                reordered=not torch.equal(order, torch.arange(tokens)),
            )
            print(f"  [H3] {label}: tokens={tokens} prefix={len(pidx)} video={len(vidx)}", flush=True)
        elif ci in (dense_calls, dense_calls + 6, 32, 48):
            print(f"  [H3] {label}: call={ci} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    if op is not None:
        for i, blk in enumerate(blocks):
            blk.attn.processor = _H3AttentionProcessor(orig[i], op, i, state, dense_calls, dense_layers)
    handle = pipe.transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)

    def restore():
        handle.remove()
        for i, blk in enumerate(blocks):
            blk.attn.processor = orig[i]

    return state, restore
