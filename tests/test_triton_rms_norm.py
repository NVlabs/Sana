# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def triton_rms_norm_api():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and Triton")
    try:
        import triton  # noqa: F401
    except ImportError:
        pytest.skip("requires Triton")

    try:
        from diffusion.model.dc_ae.efficientvit.models.nn.norm import TritonRMSNorm2d
        from diffusion.model.dc_ae.efficientvit.models.nn.triton_rms_norm import TritonRMSNorm2dFunc

        return TritonRMSNorm2dFunc, TritonRMSNorm2d
    except ImportError:
        repo_root = Path(__file__).resolve().parent.parent
        triton_path = (
            repo_root / "diffusion" / "model" / "dc_ae" / "efficientvit" / "models" / "nn" / "triton_rms_norm.py"
        )
        spec = importlib.util.spec_from_file_location("_sana_triton_rms_norm_standalone", triton_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module.TritonRMSNorm2dFunc, None


def _skip_unsupported_dtype(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support bfloat16")


def _tolerances(dtype):
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 1e-2, 1e-2
    return 2e-2, 2e-2


def _reference_rms_norm(x, weight, bias, eps):
    x_f32 = x.float()
    rrms = torch.rsqrt(x_f32.square().mean(dim=1, keepdim=True) + eps)
    y = x_f32 * rrms
    view_shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
    if weight is not None:
        y = y * weight.float().view(view_shape)
    if bias is not None:
        y = y + bias.float().view(view_shape)
    return y.to(x.dtype)


def _make_affine(channels, dtype, has_weight=True, has_bias=True):
    weight = (
        (torch.randn(channels, device="cuda", dtype=dtype) * 0.5 + 1.0).requires_grad_(True) if has_weight else None
    )
    bias = (torch.randn(channels, device="cuda", dtype=dtype) * 0.25).requires_grad_(True) if has_bias else None
    return weight, bias


def _clone_leaf(tensor):
    if tensor is None:
        return None
    return tensor.detach().clone().requires_grad_(tensor.requires_grad)


def _assert_outputs_and_grads_close(y, y_ref, pairs, rtol, atol):
    torch.cuda.synchronize()
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)
    for name, actual, expected in pairs:
        if expected is None:
            assert actual is None, f"{name}: expected None gradient"
        else:
            assert actual is not None, f"{name}: expected non-None gradient"
            assert actual.dtype == expected.dtype, f"{name}: dtype mismatch {actual.dtype} != {expected.dtype}"
            assert actual.shape == expected.shape, f"{name}: shape mismatch {actual.shape} != {expected.shape}"
            assert torch.isfinite(actual).all(), f"{name}: non-finite gradient"
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_contiguous_nchw_forward_backward(triton_rms_norm_api, dtype):
    _skip_unsupported_dtype(dtype)
    func, _ = triton_rms_norm_api
    torch.manual_seed(0)

    eps = 1e-5
    x = torch.randn(2, 16, 16, 16, device="cuda", dtype=dtype, requires_grad=True)
    w, b = _make_affine(16, dtype)
    dy = torch.randn_like(x)

    x_ref, w_ref, b_ref = _clone_leaf(x), _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x, w, b, eps)
    y.backward(dy)

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    y_ref.backward(dy)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", x.grad, x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 16, 32, 32), (3, 12, 17, 19)])
def test_reduction_backward_zero_stride_grad_output(triton_rms_norm_api, reduction, dtype, shape):
    """Regression test for issue #617: .sum()/.mean().backward() passes a 0-stride 1-element dy."""
    _skip_unsupported_dtype(dtype)
    func, _ = triton_rms_norm_api
    torch.manual_seed(1)

    eps = 1e-5
    x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w, b = _make_affine(shape[1], dtype)
    x_ref, w_ref, b_ref = _clone_leaf(x), _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x, w, b, eps)
    loss = y.sum() if reduction == "sum" else y.mean()
    loss.backward()

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    loss_ref = y_ref.sum() if reduction == "sum" else y_ref.mean()
    loss_ref.backward()

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", x.grad, x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize(
    "x_channels_last, dy_channels_last",
    [
        (False, True),
        (True, False),
        (True, True),
    ],
    ids=["nchw_x-nhwc_dy", "nhwc_x-nchw_dy", "nhwc_x-nhwc_dy"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_channels_last_forward_and_backward_func(triton_rms_norm_api, x_channels_last, dy_channels_last, dtype):
    """Regression test for issue #617: channels_last x or dy must not corrupt outputs or gradients."""
    _skip_unsupported_dtype(dtype)
    func, _ = triton_rms_norm_api
    torch.manual_seed(2)

    eps = 1e-5
    shape = (2, 12, 17, 19)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    if x_channels_last:
        x = x.to(memory_format=torch.channels_last)
        assert x.is_contiguous(memory_format=torch.channels_last)
        assert not x.is_contiguous()
    x = x.detach().requires_grad_(True)
    w, b = _make_affine(shape[1], dtype)

    dy = torch.randn(shape, device="cuda", dtype=dtype)
    if dy_channels_last:
        dy = dy.to(memory_format=torch.channels_last)
        assert dy.is_contiguous(memory_format=torch.channels_last)
        assert not dy.is_contiguous()

    x_ref, w_ref, b_ref = _clone_leaf(x), _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x, w, b, eps)
    y.backward(dy)

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    y_ref.backward(dy)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", x.grad, x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize("mode", ["sum", "mean", "nhwc_dy", "nhwc_x", "nhwc_both"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_channels_last_and_reduction_backward_module(triton_rms_norm_api, mode, dtype):
    _, norm_cls = triton_rms_norm_api
    if norm_cls is None:
        pytest.skip("TritonRMSNorm2d requires full diffusion package dependencies")
    torch.manual_seed(3)

    eps = 1e-5
    shape = (2, 12, 17, 19)
    norm = norm_cls(shape[1], eps=eps).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(shape[1], device="cuda", dtype=dtype) * 0.5 + 1.0)
        norm.bias.copy_(torch.randn(shape[1], device="cuda", dtype=dtype) * 0.25)

    x = torch.randn(shape, device="cuda", dtype=dtype)
    if mode in ("nhwc_x", "nhwc_both"):
        x = x.to(memory_format=torch.channels_last)
        assert x.is_contiguous(memory_format=torch.channels_last)
        assert not x.is_contiguous()
    x = x.detach().requires_grad_(True)

    x_ref = _clone_leaf(x)
    w_ref = _clone_leaf(norm.weight)
    b_ref = _clone_leaf(norm.bias)

    y = norm(x)
    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)

    if mode == "sum":
        y.sum().backward()
        y_ref.sum().backward()
    elif mode == "mean":
        y.mean().backward()
        y_ref.mean().backward()
    else:
        dy = torch.randn(shape, device="cuda", dtype=dtype)
        if mode in ("nhwc_dy", "nhwc_both"):
            dy = dy.to(memory_format=torch.channels_last)
            assert not dy.is_contiguous()
        y.backward(dy)
        y_ref.backward(dy)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", x.grad, x_ref.grad), ("dw", norm.weight.grad, w_ref.grad), ("db", norm.bias.grad, b_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize(
    "case",
    ["x_sliced", "x_transposed", "x_expanded", "dy_sliced", "dy_transposed", "dy_expanded"],
)
def test_strided_sliced_transposed_and_expanded_inputs(triton_rms_norm_api, case):
    func, _ = triton_rms_norm_api
    torch.manual_seed(4)

    eps = 1e-5
    dtype = torch.float32
    channels = 8

    if case == "x_sliced":
        base_x = torch.randn(2, 16, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
        base_x_ref = _clone_leaf(base_x)
        x_in = base_x[:, ::2, :, :]
        x_ref = base_x_ref[:, ::2, :, :]
        dy_in = torch.randn(2, channels, 17, 19, device="cuda", dtype=dtype)
        assert not x_in.is_contiguous()
    elif case == "x_transposed":
        base_x = torch.randn(2, channels, 19, 17, device="cuda", dtype=dtype, requires_grad=True)
        base_x_ref = _clone_leaf(base_x)
        x_in = base_x.transpose(2, 3)
        x_ref = base_x_ref.transpose(2, 3)
        dy_in = torch.randn(2, channels, 17, 19, device="cuda", dtype=dtype)
        assert not x_in.is_contiguous()
    elif case == "x_expanded":
        base_x = torch.randn(1, channels, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
        base_x_ref = _clone_leaf(base_x)
        x_in = base_x.expand(3, channels, 17, 19)
        x_ref = base_x_ref.expand(3, channels, 17, 19)
        dy_in = torch.randn(3, channels, 17, 19, device="cuda", dtype=dtype)
        assert not x_in.is_contiguous()
    elif case == "dy_sliced":
        base_x = torch.randn(2, channels, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
        base_x_ref = _clone_leaf(base_x)
        x_in, x_ref = base_x, base_x_ref
        dy_in = torch.randn(2, 16, 17, 19, device="cuda", dtype=dtype)[:, ::2, :, :]
        assert not dy_in.is_contiguous()
    elif case == "dy_transposed":
        base_x = torch.randn(2, channels, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
        base_x_ref = _clone_leaf(base_x)
        x_in, x_ref = base_x, base_x_ref
        dy_in = torch.randn(2, channels, 19, 17, device="cuda", dtype=dtype).transpose(2, 3)
        assert not dy_in.is_contiguous()
    else:
        base_x = torch.randn(2, channels, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
        base_x_ref = _clone_leaf(base_x)
        x_in, x_ref = base_x, base_x_ref
        dy_in = torch.randn(1, channels, 17, 19, device="cuda", dtype=dtype).expand(2, channels, 17, 19)
        assert not dy_in.is_contiguous()

    w, b = _make_affine(channels, dtype)
    w_ref, b_ref = _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x_in, w, b, eps)
    y.backward(dy_in)

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    y_ref.backward(dy_in)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", base_x.grad, base_x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (2, 8, 3, 17, 19),  # 5D video tensor (B, C, T, H, W)
        (4, 16),  # 2D tensor (B, C), N=1
        (2, 6, 33),  # 3D tensor, N < 256
        (3, 12, 17, 19),  # 4D non-multiple-of-256 spatial (N=323)
        (2, 8, 1, 513),  # 4D multi-block tail (N=513)
    ],
    ids=["5d-video", "2d-n1", "3d-n33", "4d-17x19", "4d-n513"],
)
def test_arbitrary_ranks_and_non_multiple_of_256_spatial(triton_rms_norm_api, shape):
    func, _ = triton_rms_norm_api
    torch.manual_seed(5)

    eps = 1e-5
    dtype = torch.float32
    x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w, b = _make_affine(shape[1], dtype)
    dy = torch.randn_like(x)
    x_ref, w_ref, b_ref = _clone_leaf(x), _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x, w, b, eps)
    y.backward(dy)

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    y_ref.backward(dy)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", x.grad, x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)],
        rtol,
        atol,
    )

    # Also verify .sum().backward() for each rank / non-multiple-of-256 shape.
    x2 = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w2, b2 = _make_affine(shape[1], dtype)
    x2_ref, w2_ref, b2_ref = _clone_leaf(x2), _clone_leaf(w2), _clone_leaf(b2)

    y2 = func.apply(x2, w2, b2, eps)
    y2.sum().backward()

    y2_ref = _reference_rms_norm(x2_ref, w2_ref, b2_ref, eps)
    y2_ref.sum().backward()

    _assert_outputs_and_grads_close(
        y2,
        y2_ref,
        [("dx", x2.grad, x2_ref.grad), ("dw", w2.grad, w2_ref.grad), ("db", b2.grad, b2_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize(
    "has_weight, has_bias",
    [
        (False, False),
        (True, False),
        (False, True),
    ],
    ids=["no_affine", "weight_only", "bias_only"],
)
def test_optional_weight_and_bias(triton_rms_norm_api, has_weight, has_bias):
    func, _ = triton_rms_norm_api
    torch.manual_seed(6)

    eps = 1e-5
    dtype = torch.float32
    x = torch.randn(2, 10, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
    w, b = _make_affine(10, dtype, has_weight=has_weight, has_bias=has_bias)
    dy = torch.randn_like(x)
    x_ref, w_ref, b_ref = _clone_leaf(x), _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x, w, b, eps)
    y.backward(dy)

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    y_ref.backward(dy)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [
            ("dx", x.grad, x_ref.grad),
            ("dw", w.grad if w is not None else None, w_ref.grad if w_ref is not None else None),
            ("db", b.grad if b is not None else None, b_ref.grad if b_ref is not None else None),
        ],
        rtol,
        atol,
    )


def test_non_contiguous_weight_and_bias(triton_rms_norm_api):
    func, _ = triton_rms_norm_api
    torch.manual_seed(7)

    eps = 1e-5
    dtype = torch.float32
    channels = 12
    x = torch.randn(2, channels, 17, 19, device="cuda", dtype=dtype, requires_grad=True)
    base_w = (torch.randn(channels * 2, device="cuda", dtype=dtype) * 0.5 + 1.0).requires_grad_(True)
    base_b = (torch.randn(channels * 2, device="cuda", dtype=dtype) * 0.25).requires_grad_(True)
    dy = torch.randn_like(x)

    x_ref, base_w_ref, base_b_ref = _clone_leaf(x), _clone_leaf(base_w), _clone_leaf(base_b)
    w_view, b_view = base_w[::2], base_b[::2]
    assert not w_view.is_contiguous()
    assert not b_view.is_contiguous()

    y = func.apply(x, w_view, b_view, eps)
    y.backward(dy)

    y_ref = _reference_rms_norm(x_ref, base_w_ref[::2], base_b_ref[::2], eps)
    y_ref.backward(dy)

    rtol, atol = _tolerances(dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [
            ("dx", x.grad, x_ref.grad),
            ("dw", base_w.grad, base_w_ref.grad),
            ("db", base_b.grad, base_b_ref.grad),
        ],
        rtol,
        atol,
    )


@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_preserves_parameter_grad_dtypes(triton_rms_norm_api, x_dtype):
    """Under AMP, x is fp16/bf16 while weight/bias remain fp32; dw/db must preserve fp32 dtype."""
    _skip_unsupported_dtype(x_dtype)
    func, _ = triton_rms_norm_api
    torch.manual_seed(8)

    eps = 1e-5
    shape = (4, 8, 32, 32)
    x = torch.randn(shape, device="cuda", dtype=x_dtype, requires_grad=True)
    w, b = _make_affine(shape[1], torch.float32)
    dy = torch.randn(shape, device="cuda", dtype=x_dtype)
    x_ref, w_ref, b_ref = _clone_leaf(x), _clone_leaf(w), _clone_leaf(b)

    y = func.apply(x, w, b, eps)
    y.backward(dy)

    y_ref = _reference_rms_norm(x_ref, w_ref, b_ref, eps)
    y_ref.backward(dy)

    assert y.dtype == x_dtype
    assert x.grad.dtype == x_dtype
    assert w.grad.dtype == torch.float32
    assert b.grad.dtype == torch.float32

    rtol, atol = _tolerances(x_dtype)
    _assert_outputs_and_grads_close(
        y,
        y_ref,
        [("dx", x.grad, x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)],
        rtol,
        atol,
    )


@pytest.mark.parametrize("shape", [(0, 8, 4, 4), (2, 8, 0, 4), (2, 0, 4, 4)], ids=["B=0", "H=0", "C=0"])
@pytest.mark.parametrize("with_affine", [True, False], ids=["affine", "no_affine"])
def test_empty_tensors(triton_rms_norm_api, shape, with_affine):
    func, _ = triton_rms_norm_api

    eps = 1e-5
    x = torch.empty(shape, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.ones(shape[1], device="cuda", dtype=torch.float32, requires_grad=True) if with_affine else None
    b = torch.zeros(shape[1], device="cuda", dtype=torch.float32, requires_grad=True) if with_affine else None

    y = func.apply(x, w, b, eps)
    assert y.shape == x.shape
    assert y.numel() == 0

    y.sum().backward()
    torch.cuda.synchronize()

    assert x.grad is not None and x.grad.shape == x.shape and x.grad.numel() == 0
    if with_affine:
        assert w.grad is not None and w.grad.shape == w.shape
        assert b.grad is not None and b.grad.shape == b.shape
        torch.testing.assert_close(w.grad, torch.zeros_like(w), rtol=0, atol=0)
        torch.testing.assert_close(b.grad, torch.zeros_like(b), rtol=0, atol=0)
