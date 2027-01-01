"""CPU-only unit tests for models/minimax_h3/Sol-Attn2 integration."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attention_hook import (  # noqa: E402
    SolAttn2H3Operator,
    _H3AttentionProcessor,
    _compose_order_perm,
    _extract_rmsnorm,
    _feedback_update_beta,
    _prefix_backfill,
    _sm120_video_density,
    clip_geometry,
    install_h3_hooks,
    make_refresh_calls,
)
from metrics import psnr_val, rel_l2, ssim_val, stability_stats  # noqa: E402


class _FakeAttn:
    def __init__(self):
        self.processor = lambda attn, hs, rotary_emb=None, attention_mask=None: hs


class _FakeBlock:
    def __init__(self):
        self.attn = _FakeAttn()


class _FakeTransformer(torch.nn.Module):
    def __init__(self, n_layers: int = 4):
        super().__init__()
        self.transformer_blocks = [_FakeBlock() for _ in range(n_layers)]

    def forward(self, *, hidden_states, token_tags, video_indices):
        return hidden_states


class _FakePipe:
    def __init__(self, n_layers: int = 4):
        self.transformer = _FakeTransformer(n_layers)


class TestMiniMaxH3SolAttn2(unittest.TestCase):
    def test_clip_geometry_standard_durations(self):
        self.assertEqual(clip_geometry(124), (37, 207))
        self.assertEqual(clip_geometry(243), (72, 405))
        self.assertEqual(clip_geometry(345), (102, 575))
        with self.assertRaises(ValueError):
            clip_geometry(100)

    def test_refresh_call_schedules(self):
        ev4 = make_refresh_calls("ev4", dense_calls=10, total_calls=49)
        self.assertTrue({10, 11, 12, 14, 18, 46}.issubset(ev4))
        self.assertNotIn(13, ev4)
        self.assertEqual(make_refresh_calls("first", dense_calls=10, total_calls=49), {10})
        self.assertEqual(len(make_refresh_calls("every", dense_calls=10, total_calls=49)), 39)
        self.assertEqual(make_refresh_calls("ev4", dense_calls=10, total_calls=10), set())
        with self.assertRaises(ValueError):
            make_refresh_calls("unknown")

    def test_invalid_arm_rejected(self):
        with self.assertRaises(ValueError):
            SolAttn2H3Operator("not_a_real_arm")
        with self.assertRaises(ValueError):
            SolAttn2H3Operator("raster", calibration="not_a_mode")

    def test_feedback_beta_controller_direction_and_clamping(self):
        # Density above target -> raise beta; density below target -> lower beta.
        self.assertGreater(_feedback_update_beta(1.0, ed=0.30, goal=0.20), 1.0)
        self.assertLess(_feedback_update_beta(1.0, ed=0.10, goal=0.20), 1.0)
        self.assertAlmostEqual(_feedback_update_beta(1.35, ed=0.20, goal=0.20), 1.35, places=6)
        self.assertEqual(_feedback_update_beta(7.9, ed=0.90, goal=0.05), 8.0)
        self.assertEqual(_feedback_update_beta(-3.9, ed=0.01, goal=0.90), -4.0)

    def test_async_feedback_queue_and_flush_on_cpu(self):
        op = object.__new__(SolAttn2H3Operator)
        op._betas = {}
        op._ec_gpu = None
        op._pending = []
        op._pending_call = None
        op.records = {}
        op.feedback_gain = 0.85
        # 2 heads x 4 query tiles (skip=1), NB64=10, sink=2 -> count=6, denom=48, sink_offset=12
        ec = torch.full((2, 4), 4, dtype=torch.int32)  # video sum = 2*3*4 = 24 -> ed = (24-12)/48 = 0.25
        op._queue_feedback(
            ec, skip=1, sink=2, count=6, nb64=10, call_index=10, layer=3, beta_used=1.0, goal=0.20
        )
        self.assertEqual(len(op._pending), 1)
        op._flush_feedback()
        self.assertEqual(len(op._pending), 0)
        ed, b_used, goal = op.records[(10, 3)]
        self.assertAlmostEqual(ed, 0.25, places=6)
        self.assertEqual(b_used, 1.0)
        self.assertEqual(goal, 0.20)
        self.assertGreater(op._betas[3], 1.0)

    def test_install_and_restore_hooks_tracks_prefix_order(self):
        pipe = _FakePipe(n_layers=3)
        orig_procs = [b.attn.processor for b in pipe.transformer.transformer_blocks]
        state, restore = install_h3_hooks(pipe, op=object(), dense_calls=1, dense_layers=1, label="unit")
        try:
            # Non-contiguous prefix (tokens 0, 1, 5) + video (tokens 2, 3, 4)
            hs = torch.zeros(1, 6, 8)
            tags = torch.zeros(6, dtype=torch.long)
            vidx = torch.tensor([2, 3, 4], dtype=torch.long)
            pipe.transformer(hidden_states=hs, token_tags=tags, video_indices=vidx)
            self.assertEqual(state["call_index"], 0)
            self.assertEqual(state["prefix_tokens"], 3)
            self.assertTrue(state["reordered"])
            self.assertEqual(state["order"].tolist(), [0, 1, 5, 2, 3, 4])
            # Applying order then inverse_order recovers original sequence.
            seq = torch.arange(6)
            self.assertTrue(torch.equal(seq[state["order"]][state["inverse_order"]], seq))
        finally:
            restore()
        for blk, orig in zip(pipe.transformer.transformer_blocks, orig_procs):
            self.assertIs(blk.attn.processor, orig)

    def test_prefix_backfill_overwrites_prefix_only(self):
        torch.manual_seed(0)
        q = torch.randn(1, 16, 2, 16)
        k = torch.randn(1, 16, 2, 16)
        v = torch.randn(1, 16, 2, 16)
        out = torch.full_like(q, 42.0)
        res = _prefix_backfill(q, k, v, out, prefix=4)
        self.assertTrue(torch.all(res[:, 4:] == 42.0))
        self.assertTrue(torch.isfinite(res[:, :4]).all())

    def test_extract_rmsnorm_and_compose_order_perm(self):
        class _RMSNorm(torch.nn.Module):
            def __init__(self, dim=128, dtype=torch.bfloat16, affine=True, eps=1e-6):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(dim, dtype=dtype)) if affine else None
                self.eps = eps

        w, eps = _extract_rmsnorm(_RMSNorm(128, torch.bfloat16, True, 1e-5))
        self.assertEqual(tuple(w.shape), (128,))
        self.assertAlmostEqual(eps, 1e-5)
        self.assertEqual(_extract_rmsnorm(_RMSNorm(128, torch.float32, False, 1e-6)), (None, 1e-6))
        self.assertIsNone(_extract_rmsnorm(_RMSNorm(64)))
        self.assertIsNone(_extract_rmsnorm(torch.nn.LayerNorm(128)))

        T, H, p_pin = 300, 3, 128
        order = torch.randperm(T, dtype=torch.int32)
        comp_id = _compose_order_perm(order, None, 0, H)
        self.assertEqual(comp_id.shape, (H, T))
        self.assertTrue(torch.equal(comp_id[0], order))

        perm = torch.stack([torch.randperm(T - p_pin, dtype=torch.int32) for _ in range(H)], dim=0)
        comp = _compose_order_perm(order, perm, p_pin, H)
        self.assertEqual(comp.shape, (H, T))
        for h in range(H):
            self.assertTrue(torch.equal(comp[h].sort().values, torch.arange(T, dtype=torch.int32)))
            self.assertTrue(torch.equal(comp[h, :p_pin], order[:p_pin]))
            self.assertTrue(torch.equal(comp[h, p_pin:], order[p_pin + perm[h].long()]))

    def test_h3_processor_fallback_guards(self):
        orig_calls = []

        def orig(attn, hs, rotary_emb=None, attention_mask=None):
            orig_calls.append((hs.shape, attention_mask is not None))
            return hs + 1.0

        def fail_op(*args, **kwargs):
            raise AssertionError("Sol-Attn2 operator should not be invoked on fallback cases")

        class _DummyAttn:
            def __init__(self, heads, head_dim):
                self.heads = heads
                dim = heads * head_dim
                self.to_q = torch.nn.Linear(dim, dim, bias=False)
                self.to_k = torch.nn.Linear(dim, dim, bias=False)
                self.to_v = torch.nn.Linear(dim, dim, bias=False)

        state = dict(call_index=20, prefix_tokens=0, order=None, order_i32=None, inverse_order=None, reordered=False)
        proc = _H3AttentionProcessor(orig, fail_op, layer=5, state=state, dense_calls=10, dense_layers=2)

        # 1) attention_mask provided -> fallback
        a128 = _DummyAttn(heads=2, head_dim=128)
        hs1 = torch.zeros(1, 8, 256)
        out = proc(a128, hs1, attention_mask=torch.ones(1, 1, 8, 8))
        self.assertTrue(torch.equal(out, hs1 + 1.0))

        # 2) batch size != 1 -> fallback
        hs2 = torch.zeros(2, 8, 256)
        out = proc(a128, hs2)
        self.assertTrue(torch.equal(out, hs2 + 1.0))

        # 3) head_dim != 128 -> fallback
        a64 = _DummyAttn(heads=2, head_dim=64)
        hs64 = torch.zeros(1, 8, 128)
        out = proc(a64, hs64)
        self.assertTrue(torch.equal(out, hs64 + 1.0))

        self.assertEqual(len(orig_calls), 3)

    def test_sm120_video_density_excludes_prefix_and_sink(self):
        # 1 head, 3 query tiles (skip=1 prefix tile), 6 key blocks (sink=2 prefix blocks).
        # Prefix tile (q=0): all 6 bits set (0b111111 = 63).
        # Video tiles (q=1,2): sink bits 0,1 set + 1 video bit set out of 4 -> video density = 1/4 = 0.25.
        words = torch.tensor([[[0b111111], [0b000111], [0b001011]]], dtype=torch.uint32)
        self.assertAlmostEqual(_sm120_video_density(words, nb=6, skip=1, sink=2), 0.25, places=6)

    def test_fused_order_cache_invalidation_and_k64bar_non_refresh_guard(self):
        from types import SimpleNamespace

        T, H, p = 256, 2, 128
        q = torch.zeros(1, T, H, 128, dtype=torch.bfloat16)
        k = torch.zeros_like(q)
        v = torch.zeros_like(q)
        qk_fuse = (True, None, None, 1e-6, 1e-6, None, None, 0)
        seen_perms = []

        def _make_op(arm: str, cap=(10, 3)):
            op = SolAttn2H3Operator.__new__(SolAttn2H3Operator)
            op.arm = arm
            op.cap = cap
            op.dense_calls = 0
            op.prefix_bf16 = False
            op.uses_perm = arm != "raster"
            op.refresh_calls = set()
            op.states = {0: object()}
            op.perms = {0: torch.arange(T - p, dtype=torch.int32).unsqueeze(0).expand(H, -1).contiguous()}
            op._composed_perms = {}
            op._order_perm = None
            op._order_ref = None
            op._mod_perm = object()
            op._mod_plain = object()
            op._pending = []
            op._pending_call = None
            op.backend = SimpleNamespace(
                api=SimpleNamespace(_check_perm=lambda *a, **kw: None)
            )
            op._build_qk_fuse = lambda *a, **kw: qk_fuse
            op._ensure_perm_mod = lambda: op._mod_perm
            op._get_perm = lambda q_, k_, *, prefix, layer, call_index: (op.perms[layer], p)
            op._run_sm103_sparse = lambda mod, q_, k_, v_, *, p, perm, p_pin, layer, call_index, qk_fuse: (
                seen_perms.append(perm.clone()) or q_
            )
            return op

        # 1) raster: holds strong tensor reference (_order_ref) and rebuilds when a distinct order tensor is passed.
        op_raster = _make_op("raster")
        order_a = torch.arange(T, dtype=torch.int32)
        order_b = torch.arange(T - 1, -1, -1, dtype=torch.int32)
        op_raster(q, k, v, prefix_tokens=p, layer=0, call_index=1, q_norm=object(), order=order_a)
        self.assertIs(op_raster._order_ref, order_a)
        op_raster(q, k, v, prefix_tokens=p, layer=0, call_index=2, q_norm=object(), order=order_b)
        self.assertIs(op_raster._order_ref, order_b)
        self.assertTrue(torch.equal(seen_perms[-2][0], order_a))
        self.assertTrue(torch.equal(seen_perms[-1][0], order_b))

        # 2) k64bar_hier non-refresh step when _composed_perms[layer] is missing or order changed must not KeyError.
        for cap in ((10, 3), (10, 0)):
            op_k64 = _make_op("k64bar_hier", cap=cap)
            op_k64(q, k, v, prefix_tokens=p, layer=0, call_index=1, q_norm=object(), order=order_a)
            self.assertIn(0, op_k64._composed_perms)
            self.assertIs(op_k64._composed_perms[0][0], order_a)
            op_k64(q, k, v, prefix_tokens=p, layer=0, call_index=2, q_norm=object(), order=order_b)
            self.assertIs(op_k64._composed_perms[0][0], order_b)
            self.assertTrue(torch.equal(seen_perms[-1][0], order_b))

    def test_cpu_metrics_smoke(self):
        x = torch.rand(6, 3, 32, 32)
        self.assertEqual(psnr_val(x, x), 99.0)
        self.assertAlmostEqual(ssim_val(x, x), 1.0, places=4)
        self.assertEqual(rel_l2(x, x), 0.0)
        st = stability_stats({"frames": x})
        self.assertIn("luma_mean", st)
        self.assertIn("luma_max_step", st)


if __name__ == "__main__":
    unittest.main()
