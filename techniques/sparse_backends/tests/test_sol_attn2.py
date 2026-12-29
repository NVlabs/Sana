"""CPU and optional Blackwell GPU unit tests for the Sol-Attn2 4-bit sparse-attention backend."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from statistics import fmean
import pytest
import torch
import torch.nn.functional as F

import sol_attn2
from sol_attn2.sm103 import api as sm103_api
from sol_attn2.sm103 import fixed as sm103_fixed
from sol_attn2.sm103 import runtime as sm103_runtime
from sol_attn2.sm120 import api as sm120_api
from sol_attn2.sm120 import build as sm120_build
from sol_attn2.sm120 import fixed as sm120_fixed

_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
_HAS_BLACKWELL = _CAP in ((10, 3), (12, 0))
_HAS_SM103 = _CAP == (10, 3)


def test_import_does_not_initialize_cuda():
    if torch.cuda.is_available():
        pytest.skip("CUDA-present host")
    assert not torch.cuda.is_initialized()
    with pytest.raises(RuntimeError, match="SM103a"):
        sol_attn2.get_backend()


def test_sm103_native_source_integrity():
    sm103_api.source(sm103_api.DEFAULT_ARM, training=False)
    sm103_api.source(sm103_api.DEFAULT_ARM, training=True)
    anchors = Path(sm103_api.__file__).with_name("anchors.cu")
    assert sha256(anchors.read_bytes()).hexdigest() == sm103_api.ANCHOR_SHA
    assert Path(sm103_api.__file__).with_name("core_perm.cu").is_file()
    assert Path(sm103_api.__file__).with_name("k64bar_perm.cu").is_file()


def test_sm120_native_source_integrity():
    sm120_build.verify()
    assert "dense_core.cu" in sm120_build.NATIVE


def test_cube444_perm_is_bijection():
    T, prefix, p_pin = 4096, 479, 512
    perm = sol_attn2.make_cube444_perm(T, p_pin, prefix, grid_hw=(8, 8), device="cpu")
    assert perm.dtype == torch.int32
    assert perm.shape == (T - p_pin,)
    assert torch.equal(perm.sort().values, torch.arange(T - p_pin, dtype=torch.int32))

    with pytest.raises(ValueError, match="prefix"):
        sol_attn2.make_cube444_perm(T, 256, prefix, grid_hw=(8, 8), device="cpu")


def test_density_schedules_preserve_exact_mean():
    u10 = sol_attn2.make_u10_schedule(base_density=0.10, n_sparse_calls=39)
    assert len(u10) == 39
    assert abs(fmean(u10) - 0.10) < 1e-9
    assert u10[0] == pytest.approx(0.15)
    assert u10[-1] == pytest.approx(0.15)

    front = sol_attn2.make_front_schedule(base_density=0.20, n_sparse_calls=39, front_calls=8, factor=1.5)
    assert len(front) == 39
    assert abs(fmean(front) - 0.20) < 1e-9
    assert front[0] == pytest.approx(0.30)
    assert front[-1] < front[0]


def test_full_stats_scopes_tf32_without_mutating_caller():
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        qc = torch.randn(2, 4, 128, dtype=torch.float32)
        kc = torch.randn(2, 16, 128, dtype=torch.float32)
        out = torch.empty(2, 4, 2, dtype=torch.float32)
        sm103_runtime.full_stats(qc, kc, out)
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.isfinite(out).all()
        assert (out[..., 1] >= 0).all()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def test_fixed_mask_unpack_matches_across_backends():
    nb = 70
    words = torch.tensor([[[0x00000005, 0x80000001, 0x00000003]]], dtype=torch.uint32)
    m103 = sm103_fixed.unpack(words, nb)
    m120 = sm120_fixed.unpack(words, nb)
    assert m103.shape == (1, 1, nb)
    assert torch.equal(m103, m120)
    assert m103[0, 0, 0].item() and m103[0, 0, 2].item()
    assert m103[0, 0, 32].item() and m103[0, 0, 63].item()
    assert m103[0, 0, 64].item() and m103[0, 0, 65].item()
    assert not m103[0, 0, 1].item()


def test_argument_validation_rejects_bad_beta_and_prefix():
    q = torch.zeros(1, 128, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="beta"):
        sm103_api._check(q, q, q, float("inf"), 0, torch)
    with pytest.raises(ValueError, match="beta"):
        sm103_api._check(q, q, q, -1e12, 0, torch)
    with pytest.raises(ValueError, match="prefix"):
        sm103_api._check(q, q, q, 1.0, 256, torch)
    with pytest.raises(ValueError, match="beta"):
        sm120_api._arguments(float("nan"), 0, 128)
    with pytest.raises(ValueError, match="prefix"):
        sm120_api._arguments(1.0, -1, 128)


def _structured_qkv(T: int, H: int, *, seed: int = 7):
    """Build block-correlated BF16 Q/K/V at realistic post-QK-norm DiT scale."""
    torch.manual_seed(seed)
    nb = (T + 63) // 64
    base_q = torch.randn(1, nb, 1, H, 128, device="cuda", dtype=torch.float32) * 0.16
    base_k = torch.randn(1, nb, 1, H, 128, device="cuda", dtype=torch.float32) * 0.16
    base_v = torch.randn(1, nb, 1, H, 128, device="cuda", dtype=torch.float32) * 0.25
    q = (base_q + 0.12 * torch.randn(1, nb, 64, H, 128, device="cuda")).reshape(1, nb * 64, H, 128)[:, :T]
    k = (base_k + 0.12 * torch.randn(1, nb, 64, H, 128, device="cuda")).reshape(1, nb * 64, H, 128)[:, :T]
    v = (base_v + 0.15 * torch.randn(1, nb, 64, H, 128, device="cuda")).reshape(1, nb * 64, H, 128)[:, :T]
    return tuple(x.to(torch.bfloat16).contiguous() for x in (q, k, v))


@pytest.mark.skipif(not _HAS_BLACKWELL, reason="requires SM103a (B300) or SM120a (RTX PRO 6000 / 5090)")
def test_blackwell_dense_and_sparse_forward_and_backward():
    T, H = 2048, 4
    q, k, v = _structured_qkv(T, H, seed=7)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        sol_attn2.load()
        out_dense = sol_attn2.attention(q, k, v, 0.0, prefix=T)
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    rel_l2 = (out_dense.float() - ref.float()).norm().item() / ref.float().norm().item()
    cos = F.cosine_similarity(out_dense.float().flatten(), ref.float().flatten(), dim=0).item()
    assert out_dense.shape == q.shape and out_dense.dtype == torch.bfloat16
    assert torch.isfinite(out_dense).all()
    assert rel_l2 < 0.12 and cos > 0.99, f"4-bit dense mismatch: rel_l2={rel_l2:.4f}, cos={cos:.5f}"

    out_sp, state = sol_attn2.attention(q, k, v, 1.0, prefix=128, return_state=True)
    assert torch.isfinite(out_sp).all()
    assert state.words.shape[:2] == (H, (T + 127) // 128)

    qg, kg, vg = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    out_g = sol_attn2.attention(qg, kg, vg, 1.0, prefix=128)
    out_g.float().pow(2).mean().backward()
    for g in (qg.grad, kg.grad, vg.grad):
        assert g is not None and g.shape == q.shape and torch.isfinite(g).all()


@pytest.mark.skipif(not _HAS_SM103, reason="requires SM103a (B300) for zero-copy FusedPerm & tcgen05 K64_bar")
def test_sm103_fused_perm_and_k64bar_step():
    T, H, prefix, p_pin = 4096, 4, 256, 256
    q, k, v = _structured_qkv(T, H, seed=11)

    st = sol_attn2.K64BarPermState(T, H, p_pin, device=q.device)
    st.init_cube444(prefix, grid_hw=(8, 8))
    perm = st.step(k, q_bthd=q, alpha_q=0.25, hierarchical=True, fine_topk=1)
    assert perm.shape == (H, T - p_pin) and perm.dtype == torch.int32
    assert torch.equal(perm[0].sort().values.cpu(), torch.arange(T - p_pin, dtype=torch.int32))

    out = sol_attn2.attention(q, k, v, 1.0, prefix=prefix, perm=perm, p_pin=p_pin)
    assert out.shape == q.shape and torch.isfinite(out).all()


@pytest.mark.skipif(not _HAS_SM103, reason="requires SM103a (B300)")
def test_sm103_e53_moments_and_in_core_exact_prefix():
    T, H, prefix = 4096, 4, 256
    q, k, v = _structured_qkv(T, H, seed=19)

    mod = sm103_api.load(training=False)
    assert hasattr(mod, "decode_mean") and hasattr(mod, "center_keys") and hasattr(mod, "moment_dots")

    # 1) Fused E53 decode_mean + center_keys + moment_dots parity vs legacy anchors.cu + full_stats
    b = sm103_api._prepare(mod, q, k, v, prefix)
    anchors, centres, counts = sm103_api._inputs(b)
    qc_ref = anchors.sum(2) / counts
    kc_ref = centres[:, : b["NB64"]]
    ref_mu = torch.empty_like(b["q8mu"])
    sm103_runtime.full_stats(qc_ref, kc_ref, ref_mu)
    assert torch.allclose(b["q8mu"], ref_mu, atol=1e-5, rtol=1e-5)

    # 2) Prefix query tiles (2 * qm < sink_blks64) select 100% of K64 blocks exact in-core
    out_sp, state = sm103_api.attention(q, k, v, 3.0, prefix=prefix, return_state=True)
    mask = sm103_fixed.unpack(state.words, b["NB64"])
    skip = (prefix + 127) // 128
    assert mask[:, :skip, :].all(), "prefix query tiles must attend 100% Exact 4-bit to all key blocks"
    ref = F.scaled_dot_product_attention(
        q[:, :prefix].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    pfx_rel = (out_sp[:, :prefix].float() - ref.float()).norm().item() / ref.float().norm().item()
    pfx_cos = F.cosine_similarity(out_sp[:, :prefix].float().flatten(), ref.float().flatten(), dim=0).item()
    assert pfx_rel < 0.12 and pfx_cos > 0.99, f"in-core exact prefix mismatch: rel={pfx_rel:.4f}, cos={pfx_cos:.5f}"
