"""CPU and optional Blackwell GPU unit tests for the Sol-Attn2 4-bit sparse-attention backend."""
from __future__ import annotations

from hashlib import sha256
import inspect
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import pytest
import torch
import torch.nn.functional as F

import sol_attn2
from sol_attn2.sm103 import api as sm103_api
from sol_attn2.sm103 import build as sm103_build
from sol_attn2.sm103 import fixed as sm103_fixed
from sol_attn2.sm103 import k64bar_perm as sm103_k64bar
from sol_attn2.sm103 import runtime as sm103_runtime
from sol_attn2.sm120 import api as sm120_api
from sol_attn2.sm120 import build as sm120_build
from sol_attn2.sm120 import fixed as sm120_fixed

_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
_HAS_BLACKWELL = _CAP in ((10, 0), (10, 3), (12, 0))
_HAS_SM10X = _CAP in ((10, 0), (10, 3))
_HAS_SM103 = _HAS_SM10X


def test_import_does_not_initialize_cuda():
    sparse_root = str(Path(sol_attn2.__file__).resolve().parents[1])
    code = (
        f"import sys; sys.path.insert(0, {sparse_root!r}); "
        "import torch, sol_attn2; "
        "assert not torch.cuda.is_initialized(), 'import sol_attn2 initialized CUDA'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="SM103a"):
            sol_attn2.get_backend()


def test_sm103_native_source_integrity():
    deploy = sm103_api.source(sm103_api.DEFAULT_ARM, training=False)
    sm103_api.source(sm103_api.DEFAULT_ARM, training=True)
    assert "reduce_max16" in deploy and "tcgen05.ld.red" in deploy
    assert sm103_build.gencode_flag((10, 0)) == "-gencode=arch=compute_100a,code=sm_100a"
    assert sm103_build.gencode_flag((10, 3)) == "-gencode=arch=compute_103a,code=sm_103a"
    with pytest.raises(RuntimeError, match="Unsupported CUDA compute capability"):
        sm103_build.gencode_flag((9, 0))
    root = Path(sm103_api.__file__).parent
    assert sha256((root / "anchors.cu").read_bytes()).hexdigest() == sm103_api.ANCHOR_SHA
    assert sha256((root / "k64bar_perm.cu").read_bytes()).hexdigest() == sm103_api.K64BAR_SHA
    assert not (root / "core_perm.cu").exists(), "core_perm.cu is unified into core.cu via -DSOL2_PERM"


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
    with pytest.raises(ValueError, match="eps"):
        sm103_api._check_qknorm_rope(q, q, None, None, -1.0, 1e-6, None, None, True, torch)
    with pytest.raises(ValueError, match="cos and sin"):
        sm103_api._check_qknorm_rope(q, q, None, None, 1e-6, 1e-6, torch.zeros(128, 96), None, False, torch)
    with pytest.raises(ValueError, match="RMSNorm weight"):
        sm103_api._check_qknorm_rope(q, q, torch.ones(64), None, 1e-6, 1e-6, None, None, True, torch)

    # _check_perm validates p_pin alignment, prefix <= p_pin when p_pin > 0, and tensor properties.
    q512 = torch.zeros(1, 512, 4, 128, dtype=torch.bfloat16)
    p_cpu = torch.zeros(4, 256, dtype=torch.int32)
    with pytest.raises(ValueError, match="p_pin"):
        sm103_api._check_perm(p_cpu, 64, q512, q512, torch, prefix=0)
    with pytest.raises(ValueError, match="prefix <= p_pin"):
        sm103_api._check_perm(p_cpu, 256, q512, q512, torch, prefix=300)
    with pytest.raises(ValueError, match="contiguous CUDA int32"):
        sm103_api._check_perm(p_cpu, 256, q512, q512, torch, prefix=128)

    # K64BarPermState rejects invalid H / N_v < 64 / nb > 2048 up front before compiling CUDA.
    with pytest.raises(ValueError, match="H"):
        sm103_k64bar.K64BarPermState(512, 0, 128, device="cpu")
    with pytest.raises(ValueError, match="at least 64"):
        sm103_k64bar.K64BarPermState(160, 4, 128, device="cpu")
    with pytest.raises(ValueError, match="<= 2048"):
        sm103_k64bar.K64BarPermState(2049 * 64 + 128, 4, 128, device="cpu")

    # Both backends accept load(training=...) explicitly without TypeError fallback.
    assert "training" in inspect.signature(sm103_api.load).parameters
    assert "training" in inspect.signature(sm120_api.load).parameters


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


@pytest.mark.skipif(not _HAS_BLACKWELL, reason="requires SM100a (B200), SM103a (B300), or SM120a (RTX PRO 6000 / 5090)")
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


@pytest.mark.skipif(not _HAS_SM10X, reason="requires SM100a (B200) or SM103a (B300) for zero-copy FusedPerm & tcgen05 K64_bar")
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

    # Reject out-of-bounds perm entries before launching any GPU kernel.
    bad_neg = perm.clone()
    bad_neg[0, 0] = -1
    with pytest.raises(ValueError, match="perm entries"):
        sol_attn2.attention(q, k, v, 1.0, prefix=prefix, perm=bad_neg, p_pin=p_pin)
    bad_hi = perm.clone()
    bad_hi[0, 0] = T - p_pin
    with pytest.raises(ValueError, match="perm entries"):
        sol_attn2.attention(q, k, v, 1.0, prefix=prefix, perm=bad_hi, p_pin=p_pin)

    # Non-multiple-of-64 N_v (like 5s MiniMax-H3) preserves strict bijection in both modes.
    T_tail = 4111
    qt, kt, vt = _structured_qkv(T_tail, H, seed=13)
    st_tail = sol_attn2.K64BarPermState(T_tail, H, p_pin, device=qt.device)
    for hier in (True, False):
        st_tail.init_cube444(prefix, grid_hw=(8, 8))
        pm_t = st_tail.step(kt, q_bthd=qt, alpha_q=0.25, hierarchical=hier, fine_topk=1)
        expected = torch.arange(T_tail - p_pin, dtype=torch.int32)
        for h in range(H):
            assert torch.equal(pm_t[h].sort().values.cpu(), expected)
    out_t = sol_attn2.attention(qt, kt, vt, 1.0, prefix=prefix, perm=pm_t, p_pin=p_pin)
    assert out_t.shape == qt.shape and torch.isfinite(out_t).all()


@pytest.mark.skipif(not _HAS_SM10X, reason="requires SM100a (B200) or SM103a (B300)")
def test_sm103_fused_moments_and_in_core_exact_prefix():
    T, H, prefix = 4096, 4, 256
    q, k, v = _structured_qkv(T, H, seed=19)

    mod = sm103_api.load(training=False)
    assert hasattr(mod, "decode_mean") and hasattr(mod, "center_keys") and hasattr(mod, "moment_dots")

    # 1) Fused decode_mean + center_keys + moment_dots parity vs anchors.cu + full_stats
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

    # 3) prefix=T_k runs 100% exact 4-bit dense attention via the unified kernel
    out_dense_all = sm103_api.attention(q, k, v, 0.0, prefix=T)
    ref_full = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    d_rel = (out_dense_all.float() - ref_full.float()).norm().item() / ref_full.float().norm().item()
    d_cos = F.cosine_similarity(out_dense_all.float().flatten(), ref_full.float().flatten(), dim=0).item()
    assert d_rel < 0.12 and d_cos > 0.99, f"dense 4-bit mismatch: rel={d_rel:.4f}, cos={d_cos:.5f}"


def _ref_rmsnorm_rope(x: torch.Tensor, w: torch.Tensor | None, eps: float, cos: torch.Tensor | None, sin: torch.Tensor | None):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.float()
    if cos is not None:
        rd = cos.shape[-1]
        half = rd // 2
        xr = y[..., :rd]
        rot = torch.cat((-xr[..., half:], xr[..., :half]), dim=-1)
        c = cos.float().view(1, x.shape[1], 1, rd)
        s = sin.float().view(1, x.shape[1], 1, rd)
        y = torch.cat((xr * c + rot * s, y[..., rd:]), dim=-1)
    return y.to(torch.bfloat16).contiguous()


@pytest.mark.skipif(not _HAS_SM10X, reason="requires SM100a (B200) or SM103a (B300)")
def test_sm103_fused_qknorm_rope_parity():
    # Non-multiple-of-64 length exercises tail-row padding and warp-uniform shuffles.
    T, H, prefix, p_pin = 2117, 4, 256, 256
    q, k, v = _structured_qkv(T, H, seed=29)
    qw = (1.0 + 0.25 * torch.randn(128, device="cuda")).to(torch.bfloat16)
    kw = (1.0 + 0.25 * torch.randn(128, device="cuda")).to(torch.bfloat16)
    eps = 1e-6

    # 1) Standalone qknorm_rope & fused plain/perm prep bitwise parity across all supported rotary_dims
    for rot_dim in (0, 32, 64, 96, 128):
        if rot_dim > 0:
            ang = torch.randn(T, rot_dim // 2, device="cuda", dtype=torch.float32)
            ang = torch.cat((ang, ang), dim=-1)
            cos, sin = ang.cos().contiguous(), ang.sin().contiguous()
        else:
            cos = sin = None

        q_ref = _ref_rmsnorm_rope(q, qw, eps, cos, sin)
        k_ref = _ref_rmsnorm_rope(k, kw, eps, cos, sin)
        q_cu = sm103_api.qknorm_rope(q, weight=qw, eps=eps, cos=cos, sin=sin)
        k_cu = sm103_api.qknorm_rope(k, weight=kw, eps=eps, cos=cos, sin=sin)
        assert (q_cu.float() - q_ref.float()).abs().max().item() <= 2e-2
        assert (k_cu.float() - k_ref.float()).abs().max().item() <= 2e-2

        out_two = sol_attn2.attention(q_cu, k_cu, v, 1.0, prefix=prefix)
        out_fus = sol_attn2.attention(
            q, k, v, 1.0, prefix=prefix, q_norm_weight=qw, k_norm_weight=kw,
            q_norm_eps=eps, k_norm_eps=eps, cos=cos, sin=sin,
        )
        assert torch.equal(out_fus, out_two), f"plain fused vs standalone mismatch for rot_dim={rot_dim}"

        if rot_dim > 0:
            ch = cos[:, : rot_dim // 2].contiguous()
            sh = sin[:, : rot_dim // 2].contiguous()
            q_cu_h = sm103_api.qknorm_rope(q, weight=qw, eps=eps, cos=ch, sin=sh, rotary_dim=rot_dim)
            assert torch.equal(q_cu_h, q_cu), f"half-width standalone mismatch for rot_dim={rot_dim}"
            out_fus_h = sol_attn2.attention(
                q, k, v, 1.0, prefix=prefix, q_norm_weight=qw, k_norm_weight=kw,
                q_norm_eps=eps, k_norm_eps=eps, cos=ch, sin=sh, rotary_dim=rot_dim,
            )
            assert torch.equal(out_fus_h, out_fus), f"half-width plain fused mismatch for rot_dim={rot_dim}"

            cb, sb = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
            cbh, sbh = ch.to(torch.bfloat16), sh.to(torch.bfloat16)
            out_bf_full = sol_attn2.attention(
                q, k, v, 1.0, prefix=prefix, q_norm_weight=qw, k_norm_weight=kw,
                q_norm_eps=eps, k_norm_eps=eps, cos=cb, sin=sb,
            )
            out_bf_half = sol_attn2.attention(
                q, k, v, 1.0, prefix=prefix, q_norm_weight=qw, k_norm_weight=kw,
                q_norm_eps=eps, k_norm_eps=eps, cos=cbh, sin=sbh, rotary_dim=rot_dim,
            )
            assert torch.equal(out_bf_half, out_bf_full), f"half-width bf16 fused mismatch for rot_dim={rot_dim}"

    # 2) Fused perm + composed order (p_pin=0) bitwise parity on MiniMax-H3 rot_dim=96 (full & half-width)
    ang = torch.randn(T, 48, device="cuda", dtype=torch.float32)
    ang = torch.cat((ang, ang), dim=-1)
    cos96, sin96 = ang.cos().contiguous(), ang.sin().contiguous()
    order = torch.randperm(T, device="cuda", dtype=torch.int64)
    inv_order = order.argsort()
    base_perm = sol_attn2.make_cube444_perm(T, p_pin, prefix, grid_hw=(6, 6), device="cuda")
    perm = base_perm.unsqueeze(0).expand(H, T - p_pin).contiguous()

    q_ord = sm103_api.qknorm_rope(q, weight=qw, eps=eps, cos=cos96, sin=sin96, order=order)
    k_ord = sm103_api.qknorm_rope(k, weight=kw, eps=eps, cos=cos96, sin=sin96, order=order)
    v_ord = v.index_select(1, order).contiguous()
    out_ord = sol_attn2.attention(q_ord, k_ord, v_ord, 1.0, prefix=prefix, perm=perm, p_pin=p_pin)
    out_expected = out_ord.index_select(1, inv_order)

    order_i32 = order.to(torch.int32)
    composed = torch.empty((H, T), dtype=torch.int32, device="cuda")
    composed[:, :p_pin] = order_i32[:p_pin].unsqueeze(0)
    composed[:, p_pin:] = order_i32[p_pin + perm.long()]
    out_zero_copy = sol_attn2.attention(
        q, k, v, 1.0, prefix=prefix, perm=composed, p_pin=0,
        q_norm_weight=qw, k_norm_weight=kw, q_norm_eps=eps, k_norm_eps=eps, cos=cos96, sin=sin96,
    )
    assert torch.equal(out_zero_copy, out_expected), "zero-copy composed order+perm+qknorm+rope must be bitwise exact"
    out_zero_copy_h = sol_attn2.attention(
        q, k, v, 1.0, prefix=prefix, perm=composed, p_pin=0,
        q_norm_weight=qw, k_norm_weight=kw, q_norm_eps=eps, k_norm_eps=eps,
        cos=cos96[:, :48].contiguous(), sin=sin96[:, :48].contiguous(), rotary_dim=96,
    )
    assert torch.equal(out_zero_copy_h, out_expected), "half-width composed order+perm+qknorm+rope must be bitwise exact"

    # 3) Two-stage H3-style BF16 RMSNorm -> BF16 rotary parity (two BF16 roundings vs fused single rounding)
    def _h3_two_stage_bf16(x: torch.Tensor, w: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor):
        norm = torch.nn.RMSNorm(128, eps=eps, elementwise_affine=True, device=x.device, dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(w)
        xn = norm(x)
        rd = cos_t.shape[-1]
        half = rd // 2
        xr = xn[..., :rd].float()
        rot = torch.cat((-xr[..., half:], xr[..., :half]), dim=-1)
        c = cos_t.float().view(1, x.shape[1], 1, rd)
        s = sin_t.float().view(1, x.shape[1], 1, rd)
        return torch.cat(((xr * c + rot * s).to(torch.bfloat16), xn[..., rd:]), dim=-1).contiguous()

    q_h3 = _h3_two_stage_bf16(q, qw, cos96, sin96)
    k_h3 = _h3_two_stage_bf16(k, kw, cos96, sin96)
    q_fused_96 = sm103_api.qknorm_rope(q, weight=qw, eps=eps, cos=cos96, sin=sin96)
    k_fused_96 = sm103_api.qknorm_rope(k, weight=kw, eps=eps, cos=cos96, sin=sin96)
    for got, ref, tag in ((q_fused_96, q_h3, "Q"), (k_fused_96, k_h3, "K")):
        rel = ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
        cos_s = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert (got.float() - ref.float()).abs().max().item() <= 5e-2
        assert rel < 5e-3 and cos_s > 0.9999, f"H3 two-stage {tag} mismatch: rel={rel:.5f}, cos={cos_s:.6f}"
    # Exact BF16 SDPA isolates single vs two-stage BF16 rounding; 4-bit attention verifies end-to-end parity.
    sdpa_staged = F.scaled_dot_product_attention(q_h3.transpose(1, 2), k_h3.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    sdpa_fused = F.scaled_dot_product_attention(
        q_fused_96.transpose(1, 2), k_fused_96.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    sdpa_rel = ((sdpa_fused.float() - sdpa_staged.float()).norm() / sdpa_staged.float().norm().clamp_min(1e-6)).item()
    sdpa_cos = F.cosine_similarity(sdpa_fused.float().flatten(), sdpa_staged.float().flatten(), dim=0).item()
    assert sdpa_rel < 5e-3 and sdpa_cos > 0.9999, f"H3 SDPA rounding delta too large: rel={sdpa_rel:.5f}, cos={sdpa_cos:.6f}"
    out_h3_staged = sol_attn2.attention(q_h3, k_h3, v, 0.0, prefix=T)
    out_h3_fused = sol_attn2.attention(
        q, k, v, 0.0, prefix=T, q_norm_weight=qw, k_norm_weight=kw,
        q_norm_eps=eps, k_norm_eps=eps, cos=cos96, sin=sin96,
    )
    rel_fused_sdpa = ((out_h3_fused.float() - sdpa_staged.float()).norm() / sdpa_staged.float().norm().clamp_min(1e-6)).item()
    rel_staged_sdpa = ((out_h3_staged.float() - sdpa_staged.float()).norm() / sdpa_staged.float().norm().clamp_min(1e-6)).item()
    h3_rel = ((out_h3_fused.float() - out_h3_staged.float()).norm() / out_h3_staged.float().norm().clamp_min(1e-6)).item()
    h3_cos = F.cosine_similarity(out_h3_fused.float().flatten(), out_h3_staged.float().flatten(), dim=0).item()
    assert abs(rel_fused_sdpa - rel_staged_sdpa) < 0.01, (
        f"fused vs staged accuracy drift vs SDPA: fused={rel_fused_sdpa:.4f}, staged={rel_staged_sdpa:.4f}"
    )
    assert h3_rel < 0.10 and h3_cos > 0.995, f"H3 two-stage BF16 4-bit parity failed: rel={h3_rel:.4f}, cos={h3_cos:.5f}"

    # 4) Contiguous-but-misaligned norm weight slice must be cloned to 16-byte alignment cleanly
    w_buf = torch.zeros(130, device="cuda", dtype=torch.bfloat16)
    w_buf[1:129] = qw
    qw_misaligned = w_buf[1:129]
    assert qw_misaligned.is_contiguous() and (qw_misaligned.data_ptr() % 16) != 0
    q_mis = sm103_api.qknorm_rope(q, weight=qw_misaligned, eps=eps, cos=cos96, sin=sin96)
    assert torch.equal(q_mis, q_fused_96)

    # 5) Negative Python & C++ binding checks (alias with order, bad weight dtype/len, mismatched cos/sin, token cap)
    with pytest.raises(ValueError, match="alias"):
        sm103_api.qknorm_rope(q, weight=qw, eps=eps, cos=cos96, sin=sin96, order=order, out=q)

    mod = sm103_api.load()
    empty_bf = torch.empty((0,), dtype=torch.bfloat16, device="cuda")
    empty_i32 = torch.empty((0,), dtype=torch.int32, device="cuda")
    out_tmp = torch.empty_like(q)
    with pytest.raises(RuntimeError):
        mod.qknorm_rope(q, q, order_i32, True, qw, eps, cos96, sin96, 96)
    with pytest.raises(RuntimeError):
        mod.qknorm_rope(q, out_tmp, empty_i32, True, qw.to(torch.float16), eps, cos96, sin96, 96)
    with pytest.raises(RuntimeError):
        mod.qknorm_rope(q, out_tmp, empty_i32, True, qw[:64].contiguous(), eps, cos96, sin96, 96)
    with pytest.raises(RuntimeError):
        mod.qknorm_rope(q, out_tmp, empty_i32, True, qw, eps, cos96, sin96.to(torch.bfloat16), 96)
    with pytest.raises(RuntimeError):
        mod.qknorm_rope(q, out_tmp, empty_i32, True, empty_bf, eps, cos96, empty_bf, 96)
    from sol_attn2.sm103.runtime import alloc_true512_bufs
    bufs = alloc_true512_bufs(T, T, H, q.device, route_output=False)
    with pytest.raises(RuntimeError):
        mod.prep_qknorm_rope(
            q, k, v, bufs["q4"], bufs["k64"], bufs["sfk64"], bufs["sfk256"], bufs["v64t"],
            bufs["k64b"], bufs["v64b"], bufs["kc256"], bufs["vc4t"], bufs["kmean"], bufs["kvar"],
            bufs["q8mu"], bufs["rdev"], bufs["hdev"], prefix, True,
            True, qw.to(torch.float16), kw, eps, eps, cos96, sin96, 96,
        )
    with pytest.raises(RuntimeError):
        mod.prep_qknorm_rope(
            q, k, v, bufs["q4"], bufs["k64"], bufs["sfk64"], bufs["sfk256"], bufs["v64t"],
            bufs["k64b"], bufs["v64b"], bufs["kc256"], bufs["vc4t"], bufs["kmean"], bufs["kvar"],
            bufs["q8mu"], bufs["rdev"], bufs["hdev"], prefix, True,
            True, qw, kw, eps, eps, cos96, sin96.to(torch.bfloat16), 96,
        )
    with pytest.raises(ValueError, match="524280"):
        x_huge = torch.empty((1, 524281, 1, 128), dtype=torch.bfloat16, device="cuda")
        sm103_api.qknorm_rope(x_huge, weight=qw, eps=eps)
