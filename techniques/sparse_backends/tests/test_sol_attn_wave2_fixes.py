"""Regression tests for Sol-Attn exact covariance, validation, grid, and adapter guards."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import sol_attn_backend as backend
from sol_attn.interface import _validate_inputs
from sol_attn.mps.metal import sol_attn_tiled_mps


_SPARSE_ROOT = Path(__file__).resolve().parents[1]
_SOL_ATTN_ROOT = _SPARSE_ROOT / "sol_attn"
_HAS_SM80_CUDA = (
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
)


@pytest.fixture(autouse=True)
def _reset_sol_context():
    """Keep global Sol-Attn adapter context isolated across tests."""
    prev_dense_steps = backend._SOL_CTX.dense_steps
    prev_dense_layers = backend._SOL_CTX.dense_layers
    prev_tau = backend._SOL_CTX.tau
    prev_thresh_type = backend._SOL_CTX.thresh_type
    prev_kv_splits = backend._SOL_CTX.kv_splits
    prev_video_len = backend._SOL_CTX.video_len
    prev_grid = backend._SOL_CTX.grid
    prev_morton = backend._SOL_CTX.morton
    backend.reset_sol_attn_state()
    try:
        yield
    finally:
        backend._SOL_CTX.dense_steps = prev_dense_steps
        backend._SOL_CTX.dense_layers = prev_dense_layers
        backend._SOL_CTX.tau = prev_tau
        backend._SOL_CTX.thresh_type = prev_thresh_type
        backend._SOL_CTX.kv_splits = prev_kv_splits
        backend._SOL_CTX.video_len = prev_video_len
        backend._SOL_CTX.grid = prev_grid
        backend._SOL_CTX.morton = prev_morton
        backend.reset_sol_attn_state()


@contextmanager
def _import_with_optional_triton_stub(module_name: str):
    """Import a Triton-dependent Sol-Attn module on CPU even when Triton is absent."""
    try:
        import triton  # noqa: F401
    except ImportError:
        stubbed = True
    else:
        stubbed = False

    if not stubbed:
        yield importlib.import_module(module_name)
        return

    saved = dict(sys.modules)
    triton_mod = types.ModuleType("triton")
    triton_mod.autotune = lambda *args, **kwargs: (lambda fn: fn)
    triton_mod.jit = lambda fn: fn
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.next_power_of_2 = lambda n: 1 << (n - 1).bit_length() if n > 0 else 1
    triton_mod.Config = lambda *args, **kwargs: (args, kwargs)

    tl_mod = types.ModuleType("triton.language")
    tl_mod.constexpr = object
    triton_mod.language = tl_mod

    tools_mod = types.ModuleType("triton.tools")
    desc_mod = types.ModuleType("triton.tools.tensor_descriptor")
    desc_mod.TensorDescriptor = type(
        "TensorDescriptor",
        (),
        {"from_tensor": staticmethod(lambda tensor, block_shape: (tensor, block_shape))},
    )
    tools_mod.tensor_descriptor = desc_mod
    triton_mod.tools = tools_mod

    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = tl_mod
    sys.modules["triton.tools"] = tools_mod
    sys.modules["triton.tools.tensor_descriptor"] = desc_mod
    try:
        yield importlib.import_module(module_name)
    finally:
        for key in list(sys.modules):
            if key not in saved:
                sys.modules.pop(key, None)


# ---------------------------------------------------------------------------
# Bug 2: dense_steps=0 must not silently bypass Sol-Attn when step == -1
# ---------------------------------------------------------------------------


def test_use_dense_layer_does_not_bypass_when_dense_steps_zero():
    backend.reset_sol_attn_state()
    backend._SOL_CTX.dense_steps = 0
    backend._SOL_CTX.dense_layers = frozenset()
    assert backend._SOL_CTX.step == -1

    assert backend._use_dense_layer() is False
    assert backend._use_dense_layer() is False
    stats = backend.get_sol_attn_stats()
    assert stats["dispatch_calls"] == 2
    assert stats["dense_guard_calls"] == 0


def test_use_dense_layer_honors_positive_dense_steps_and_dense_layers():
    backend.reset_sol_attn_state()
    backend._SOL_CTX.dense_steps = 2
    backend._SOL_CTX.dense_layers = frozenset({1})

    # Before step 0, dense_steps > 0 keeps dense guard active.
    assert backend._use_dense_layer() is True

    # Step 0 and step 1 are dense.
    backend.sol_attn_begin_forward()
    assert backend._use_dense_layer() is True
    backend.sol_attn_begin_forward()
    assert backend._use_dense_layer() is True

    # Step 2 uses sparse except for explicit dense_layers={1}.
    backend.sol_attn_begin_forward()
    assert backend._use_dense_layer() is False  # layer 0
    assert backend._use_dense_layer() is True  # layer 1
    assert backend._use_dense_layer() is False  # layer 2


# ---------------------------------------------------------------------------
# Bug 3: Empty B/T/H validation & arch is None guard in triton_ref/fwd.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [
        (0, 64, 2, 128),
        (1, 0, 2, 128),
        (1, 64, 0, 128),
        (1, 64, 2, 64),
    ],
)
def test_validate_inputs_rejects_empty_batch_tokens_heads_and_bad_dim(shape):
    tensor = SimpleNamespace(
        ndim=4,
        shape=shape,
        dtype=torch.bfloat16,
        device=torch.device("mps"),
        is_contiguous=lambda: True,
    )
    with pytest.raises(ValueError, match="B > 0, T > 0, H > 0"):
        _validate_inputs(tensor, tensor, tensor, "diag")


@pytest.mark.parametrize(
    "shape",
    [
        (0, 64, 2, 128),
        (1, 0, 2, 128),
        (1, 64, 0, 128),
    ],
)
def test_sol_attn_supported_rejects_zero_sized_dimensions(monkeypatch, shape):
    monkeypatch.setattr(torch.mps, "compile_shader", object(), raising=False)
    tensor = SimpleNamespace(
        ndim=4,
        shape=shape,
        dtype=torch.bfloat16,
        device=torch.device("mps"),
    )
    assert backend.sol_attn_supported(tensor) is False


def test_triton_ref_fwd_rejects_mps_tensor_with_runtime_error():
    tensor = SimpleNamespace(
        ndim=4,
        shape=(1, 64, 2, 128),
        dtype=torch.bfloat16,
        device=torch.device("mps"),
        is_contiguous=lambda: True,
    )
    with _import_with_optional_triton_stub("sol_attn.triton_ref.fwd") as fwd:
        with pytest.raises(RuntimeError, match="CUDA tensor"):
            fwd.sol_attn(tensor, tensor, tensor)


# ---------------------------------------------------------------------------
# Bug 5: Contiguity & tokens bounds validation in triton_ref/preprocess.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("noncontig_arg", ["q", "k", "v"])
def test_triton_ref_prepare_rejects_non_contiguous_inputs(noncontig_arg):
    base = [torch.randn(1, 64, 2, 128, dtype=torch.bfloat16) for _ in range(3)]
    idx = {"q": 0, "k": 1, "v": 2}[noncontig_arg]
    base[idx] = base[idx].transpose(1, 2).contiguous().transpose(1, 2)
    assert not base[idx].is_contiguous()

    with _import_with_optional_triton_stub("sol_attn.triton_ref.preprocess") as prep:
        with pytest.raises(ValueError, match="contiguous"):
            prep.prepare(*base, tau=1.0, scale=128**-0.5)


@pytest.mark.parametrize("bad_tokens", [0, -1, 65])
def test_triton_ref_prepare_rejects_out_of_bounds_tokens(bad_tokens):
    q, k, v = (torch.randn(1, 64, 2, 128, dtype=torch.bfloat16) for _ in range(3))
    with _import_with_optional_triton_stub("sol_attn.triton_ref.preprocess") as prep:
        with pytest.raises(ValueError, match="tokens"):
            prep.prepare(q, k, v, tau=1.0, scale=128**-0.5, tokens=bad_tokens)


@pytest.mark.parametrize("shape", [(0, 64, 2, 128), (1, 0, 2, 128), (1, 64, 0, 128)])
def test_triton_ref_prepare_rejects_zero_sized_tensors(shape):
    q, k, v = (torch.empty(shape, dtype=torch.bfloat16) for _ in range(3))
    with _import_with_optional_triton_stub("sol_attn.triton_ref.preprocess") as prep:
        with pytest.raises(ValueError, match="B > 0, T > 0, and H > 0"):
            prep.prepare(q, k, v, tau=1.0, scale=128**-0.5)


# ---------------------------------------------------------------------------
# Bug 4: Runtime & static checks for torch.cuda.device(q.device) wrapping
# ---------------------------------------------------------------------------


def test_prepare_wrappers_enter_cuda_device_context(monkeypatch):
    entered_devices: list[torch.device] = []

    @contextmanager
    def _fake_cuda_device(dev):
        entered_devices.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    q, k, v = (torch.randn(1, 64, 2, 128, dtype=torch.bfloat16) for _ in range(3))

    with _import_with_optional_triton_stub("sol_attn.triton_ref.preprocess") as ptr_prep:
        monkeypatch.setattr(ptr_prep, "_reduce_kv", lambda *a, **kw: (k, v))
        monkeypatch.setattr(ptr_prep, "_compute_diag_threshold", lambda *a, **kw: q[:, :1, :, 0])
        ptr_prep.prepare(q, k, v, tau=1.0, scale=128**-0.5, thresh_type="diag")

    with _import_with_optional_triton_stub("sol_attn.preprocess") as tma_prep:
        monkeypatch.setattr(tma_prep, "_reduce_kv", lambda *a, **kw: (k, v))
        monkeypatch.setattr(tma_prep, "_compute_diag_threshold", lambda *a, **kw: q[:, :1, :, 0])
        tma_prep.prepare(q, k, v, tau=1.0, scale=128**-0.5, thresh_type="diag")

    assert entered_devices == [q.device, q.device]


# ---------------------------------------------------------------------------
# Bug 7: Adapter dtype/device eligibility guards & MPS contiguous output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mismatch",
    ["key_dtype", "value_dtype", "key_device", "value_device"],
)
def test_make_sol_attn_dispatch_delegates_on_dtype_or_device_mismatch(
    monkeypatch, mismatch
):
    monkeypatch.setattr(backend, "sol_attn_supported", lambda q: True)
    fallback_calls = []
    sentinel = object()

    def original_dispatch(*args, **kwargs):
        fallback_calls.append((args, kwargs))
        return sentinel

    dispatch = backend.make_sol_attn_dispatch(original_dispatch, dense_steps=0)
    q = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)

    if mismatch == "key_dtype":
        k = k.float()
    elif mismatch == "value_dtype":
        v = v.float()
    elif mismatch == "key_device":
        k = torch.empty_like(k, device="meta")
    elif mismatch == "value_device":
        v = torch.empty_like(v, device="meta")

    assert dispatch(q, k, v) is sentinel
    assert len(fallback_calls) == 1
    assert backend.get_sol_attn_stats()["dispatch_calls"] == 0


def test_make_sol_attn_dispatch_uses_custom_op_when_eligible(monkeypatch):
    monkeypatch.setattr(backend, "sol_attn_supported", lambda q: True)
    called_sol = []

    def _fake_run(q, k, v, **kwargs):
        called_sol.append((q.shape, k.dtype, v.device))
        return torch.zeros_like(q)

    monkeypatch.setattr(backend, "_run_sol_attn_bthd", _fake_run)

    def original_dispatch(*args, **kwargs):
        raise AssertionError("eligible call should not delegate to original_dispatch")

    dispatch = backend.make_sol_attn_dispatch(original_dispatch, dense_steps=0)
    q, k, v = (torch.randn(1, 64, 2, 128, dtype=torch.bfloat16) for _ in range(3))
    out = dispatch(q, k, v)
    assert out.shape == q.shape
    assert len(called_sol) == 1
    assert backend.get_sol_attn_stats()["dispatch_calls"] == 1
    assert backend.get_sol_attn_stats()["dense_guard_calls"] == 0


@pytest.mark.parametrize(
    "mismatch",
    ["key_dtype", "value_dtype", "key_device", "value_device", "mask_device"],
)
def test_make_mmdit_sol_attn_dispatch_delegates_on_dtype_or_device_mismatch(
    monkeypatch, mismatch
):
    monkeypatch.setattr(backend, "sol_attn_supported", lambda q: True)
    fallback_calls = []
    sentinel = object()

    def original_dispatch(*args, **kwargs):
        fallback_calls.append((args, kwargs))
        return sentinel

    dispatch = backend.make_mmdit_sol_attn_dispatch(
        original_dispatch, video_len=64, dense_steps=0
    )
    q = torch.randn(1, 80, 2, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 80, 2, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 80, 2, 128, dtype=torch.bfloat16)
    attn_mask = torch.ones(1, 80, dtype=torch.bool)

    if mismatch == "key_dtype":
        k = k.float()
    elif mismatch == "value_dtype":
        v = v.float()
    elif mismatch == "key_device":
        k = torch.empty_like(k, device="meta")
    elif mismatch == "value_device":
        v = torch.empty_like(v, device="meta")
    elif mismatch == "mask_device":
        attn_mask = torch.empty_like(attn_mask, device="meta")

    assert dispatch(q, k, v, attn_mask=attn_mask) is sentinel
    assert len(fallback_calls) == 1
    assert backend.get_sol_attn_stats()["dispatch_calls"] == 0


def test_mps_tiled_forward_allocates_contiguous_bthd_output(monkeypatch):
    import sol_attn.mps.metal as metal

    captured = {}

    def _fake_summary_kernel(*args, **kwargs):
        pass

    def _fake_attn_kernel(*args, **kwargs):
        captured["output"] = args[7]

    fake_lib = SimpleNamespace(
        sol_reduce_summaries_bf16_d128=_fake_summary_kernel,
        sol_attn_tiled_bf16_d128_bq64=_fake_attn_kernel,
    )
    monkeypatch.setattr(metal, "_get_library", lambda: fake_lib)

    # BHSD-transposed to BTHD: stride(-1) == 1, so metal.py skips .contiguous()
    # on inputs, yet the Metal kernel writes contiguous BTHD into O.
    q = torch.randn(2, 3, 64, 128, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(2, 3, 64, 128, dtype=torch.bfloat16).transpose(1, 2)
    v = torch.randn(2, 3, 64, 128, dtype=torch.bfloat16).transpose(1, 2)
    assert q.stride(-1) == 1 and not q.is_contiguous()

    out = sol_attn_tiled_mps(q, k, v)
    assert out is captured["output"]
    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert out.device == q.device
    assert out.is_contiguous()

    # Empty-token early return must also return a contiguous BTHD tensor.
    q_empty = torch.empty(2, 3, 0, 128, dtype=torch.bfloat16).transpose(1, 2)
    out_empty = sol_attn_tiled_mps(q_empty, q_empty, q_empty)
    assert out_empty.shape == q_empty.shape
    assert out_empty.is_contiguous()


# ---------------------------------------------------------------------------
# Bugs 1, 4, 6: Static / AST verification of Triton kernels and launches
# ---------------------------------------------------------------------------


def _parse_ast(rel_path: str) -> ast.Module:
    return ast.parse((_SOL_ATTN_ROOT / rel_path).read_text(encoding="utf-8"))


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name!r} not found")


@pytest.mark.parametrize(
    ("rel_path", "func_name"),
    [
        ("triton_ref/fwd.py", "sol_attn"),
        ("triton_ref/preprocess.py", "prepare"),
        ("preprocess.py", "prepare"),
    ],
)
def test_triton_entrypoints_enter_torch_cuda_device(rel_path, func_name):
    fn = _find_function(_parse_ast(rel_path), func_name)
    has_cuda_device_with = False
    for node in ast.walk(fn):
        if isinstance(node, ast.With):
            for item in node.items:
                src = ast.unparse(item.context_expr)
                if src == "torch.cuda.device(q.device)":
                    has_cuda_device_with = True
    assert has_cuda_device_with, f"{rel_path}:{func_name} missing with torch.cuda.device(q.device):"


@pytest.mark.parametrize(
    "rel_path",
    [
        "triton_ref/preprocess.py",
        "preprocess.py",
        "triton_ref/fwd.py",
    ],
)
def test_triton_kernels_bind_batch_head_to_grid_dim_x_and_widen_int64(rel_path):
    tree = _parse_ast(rel_path)

    # 1. Every @triton.jit kernel must read batch_head from tl.program_id(0)
    #    and widen batch/batch_head to tl.int64 for pointer arithmetic.
    jit_kernels = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = any(
            ast.unparse(dec) == "triton.jit" for dec in node.decorator_list
        )
        if not is_jit:
            continue
        jit_kernels.append(node.name)
        src = ast.unparse(node)
        assert "tl.program_id(0)" in src, f"{rel_path}:{node.name} missing program_id(0)"
        assert ".to(tl.int64)" in src, f"{rel_path}:{node.name} missing int64 pointer widening"

        # Verify batch_head is assigned from program_id(0), never program_id(1/2).
        bound_to_pid0 = False
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, ast.Name) and target.id == "batch_head":
                    assert ast.unparse(stmt.value) == "tl.program_id(0)"
                    bound_to_pid0 = True
                elif isinstance(target, ast.Tuple) and isinstance(stmt.value, ast.Tuple):
                    for t_el, v_el in zip(target.elts, stmt.value.elts):
                        if isinstance(t_el, ast.Name) and t_el.id == "batch_head":
                            assert ast.unparse(v_el) == "tl.program_id(0)", (
                                f"{rel_path}:{node.name} binds batch_head to {ast.unparse(v_el)}"
                            )
                            bound_to_pid0 = True
        assert bound_to_pid0, f"{rel_path}:{node.name} did not bind batch_head to tl.program_id(0)"

    assert jit_kernels, f"expected @triton.jit kernels in {rel_path}"

    # 2. Every kernel subscript launch grid must place batch*heads / batch_heads at index 0.
    launch_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in jit_kernels:
                launch_count += 1
                grid_node = node.slice
                if isinstance(grid_node, ast.Name):
                    # Resolve local `grid = ...` assignment in the same file.
                    resolved = None
                    for assign in ast.walk(tree):
                        if (
                            isinstance(assign, ast.Assign)
                            and len(assign.targets) == 1
                            and isinstance(assign.targets[0], ast.Name)
                            and assign.targets[0].id == grid_node.id
                        ):
                            resolved = assign.value
                    assert resolved is not None, f"unresolved grid {grid_node.id} in {rel_path}"
                    grid_node = resolved.body if isinstance(resolved, ast.Lambda) else resolved
                assert isinstance(grid_node, ast.Tuple) and len(grid_node.elts) >= 1
                grid_x = ast.unparse(grid_node.elts[0])
                assert grid_x in ("batch * heads", "batch_heads"), (
                    f"{rel_path}:{node.value.id} launch gridDim.x is {grid_x!r}, expected batch*heads"
                )
    assert launch_count >= len(jit_kernels)


@pytest.mark.parametrize("rel_path", ["triton_ref/preprocess.py", "preprocess.py"])
def test_exact_threshold_uses_fp32_centered_covariance(rel_path):
    source = (_SOL_ATTN_ROOT / rel_path).read_text(encoding="utf-8")
    assert "kc_second_moment" not in source
    assert "raw_second_moment" not in source
    assert "kc_centered = kc_bh.float() - kc_mean.unsqueeze(2)" in source
    assert "kc_cov =" in source
    assert "raw_variance =" in source


@pytest.mark.parametrize(
    "module_name",
    ["sol_attn.triton_ref.preprocess", "sol_attn.preprocess"],
)
def test_compute_exact_threshold_passes_zero_centered_cov_and_grid_dim_x(
    monkeypatch, module_name
):
    captured = {}

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                captured[self.name] = (grid, args, kwargs)

            return _launch

    q = torch.ones((2, 128, 3, 128), dtype=torch.bfloat16)
    kc = torch.full((2, 2, 3, 128), 1.5078125, dtype=torch.bfloat16)

    with _import_with_optional_triton_stub(module_name) as prep:
        monkeypatch.setattr(prep, "_pool_query_kernel", _FakeKernel("pool"))
        monkeypatch.setattr(prep, "_exact_fused_threshold_kernel", _FakeKernel("exact"))
        prep._compute_exact_threshold(q, kc, tau=1.0, scale=128**-0.5)

    pool_grid, _, _ = captured["pool"]
    exact_grid, exact_args, _ = captured["exact"]
    assert pool_grid[0] == 2 * 3
    assert exact_grid[0] == 2 * 3

    kc_cov = exact_args[2]
    assert kc_cov.dtype == torch.bfloat16
    assert kc_cov.shape == (2, 3, 128, 128)
    assert torch.equal(kc_cov, torch.zeros_like(kc_cov))


# ---------------------------------------------------------------------------
# CUDA regression tests (SM80+)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_SM80_CUDA, reason="requires CUDA with compute capability >= 8.0")
@torch.inference_mode()
def test_cuda_exact_threshold_avoids_bf16_catastrophic_cancellation():
    from sol_attn.triton_ref.preprocess import prepare as prepare_ptr

    shape = (1, 512, 1, 128)
    q = torch.ones(shape, device="cuda", dtype=torch.bfloat16)
    # 1.5078125 is exact in BF16, but 1.5078125**2 rounds up in BF16, causing
    # ~1,437x std inflation under the uncentered E[X^2] - E[X]^2 formula.
    k = torch.full(shape, 1.5078125, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(q)
    scale = shape[-1] ** -0.5

    _, _, th_diag = prepare_ptr(q, k, v, tau=1.0, scale=scale, thresh_type="diag")
    _, _, th_exact = prepare_ptr(q, k, v, tau=1.0, scale=scale, thresh_type="exact")
    torch.testing.assert_close(th_exact, th_diag, atol=1e-4, rtol=1e-4)

    if torch.cuda.get_device_capability()[0] >= 9:
        from sol_attn.preprocess import prepare as prepare_tma

        _, _, th_tma_diag = prepare_tma(q, k, v, tau=1.0, scale=scale, thresh_type="diag")
        _, _, th_tma_exact = prepare_tma(q, k, v, tau=1.0, scale=scale, thresh_type="exact")
        torch.testing.assert_close(th_tma_exact, th_tma_diag, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not _HAS_SM80_CUDA, reason="requires CUDA with compute capability >= 8.0")
@torch.inference_mode()
def test_cuda_exact_sol_attn_routes_outlier_block_matching_oracle():
    from sol_attn import sol_attn

    shape = (1, 512, 1, 128)
    q = torch.ones(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.full(shape, 1.5078125, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(q)
    # Block 6 centroid is 1.515625 (1 BF16 ULP above 1.5078125), with one
    # high-score / high-value token. Under the old uncentered BF16 formula,
    # inflated std prevented block 6 from routing exact (~9.98 output error).
    k[:, 6 * 64] = 3.0078125
    k[:, 6 * 64 + 1] = 0.5078125
    v[:, 6 * 64] = 10.0

    actual = sol_attn(q, k, v, tau=1.0, thresh_type="exact")
    # Every block except block 6 has constant k and zero v, so exact routing of
    # block 6 makes dense SDPA an exact mathematical oracle for every query row.
    oracle = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
    ).transpose(1, 2)

    torch.testing.assert_close(actual.float(), oracle, atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(not _HAS_SM80_CUDA, reason="requires CUDA with compute capability >= 8.0")
@torch.inference_mode()
def test_cuda_make_sol_attn_dispatch_runs_kernel_when_dense_steps_zero():
    backend.reset_sol_attn_state()
    fallback_calls = []

    def original_dispatch(*args, **kwargs):
        fallback_calls.append(args)
        raise AssertionError("original_dispatch should not be called for eligible inputs")

    dispatch = backend.make_sol_attn_dispatch(
        original_dispatch, tau=1.0, thresh_type="diag", dense_steps=0
    )
    q, k, v = (
        torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    # Intentionally do NOT call sol_attn_begin_forward(): step stays -1.
    out = dispatch(q, k, v)
    stats = backend.get_sol_attn_stats()

    assert out.shape == q.shape
    assert not fallback_calls
    assert stats["dispatch_calls"] == 1
    assert stats["dense_guard_calls"] == 0
    assert stats["kernel_calls"] == 1
