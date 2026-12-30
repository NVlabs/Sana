"""Dense-step clock, cross-device Triton launch, and Metal output layout."""

import pytest
import torch

import sol_attn_backend as backend


@pytest.fixture(autouse=True)
def _restore_context():
    saved = backend._SOL_CTX.dense_steps, backend._SOL_CTX.dense_layers
    backend.reset_sol_attn_state()
    yield
    backend._SOL_CTX.dense_steps, backend._SOL_CTX.dense_layers = saved
    backend.reset_sol_attn_state()


def test_dense_steps_zero_is_sparse_before_first_forward():
    backend._SOL_CTX.dense_steps = 0
    backend._SOL_CTX.dense_layers = frozenset()
    assert backend._SOL_CTX.step == -1
    assert not backend._use_dense_layer()
    assert backend.get_sol_attn_stats()["dense_guard_calls"] == 0


def test_positive_dense_steps_and_layers_are_kept():
    backend._SOL_CTX.dense_steps = 1
    backend._SOL_CTX.dense_layers = frozenset({1})
    assert backend._use_dense_layer()  # before the first forward
    backend.sol_attn_begin_forward()
    assert backend._use_dense_layer()  # step 0
    backend.sol_attn_begin_forward()
    assert not backend._use_dense_layer()  # step 1, layer 0
    assert backend._use_dense_layer()  # step 1, layer 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices",
)
@pytest.mark.parametrize("thresh_type", ["diag", "exact"])
def test_triton_runs_on_a_non_current_device(monkeypatch, thresh_type):
    from sol_attn import interface

    monkeypatch.setattr(interface, "_backend_for_arch", lambda arch: "triton")
    generator = torch.Generator(device="cuda:1").manual_seed(0)
    q, k, v = (
        torch.randn((1, 1000, 2, 128), device="cuda:1", generator=generator).bfloat16()
        for _ in range(3)
    )
    with torch.cuda.device(1):
        expected = interface.sol_attn(q, k, v, thresh_type=thresh_type)
    with torch.cuda.device(0):
        actual = interface.sol_attn(q, k, v, thresh_type=thresh_type)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")),
    reason="requires MPS compile_shader",
)
def test_metal_output_is_bthd_for_strided_inputs():
    from sol_attn.mps.metal import sol_attn_tiled_mps

    torch.manual_seed(0)
    q, k, v = (torch.randn((1, 2, 130, 128), device="mps", dtype=torch.bfloat16) for _ in range(3))
    strided = [x.transpose(1, 2) for x in (q, k, v)]
    expected = sol_attn_tiled_mps(*[x.contiguous() for x in strided])
    actual = sol_attn_tiled_mps(*strided)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
