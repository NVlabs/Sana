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
import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("requires CUDA and Triton", allow_module_level=True)
pytest.importorskip("triton")

from diffusion.model.nets.fastlinear.modules import TritonLiteMLA, TritonLiteMLAFwd, TritonMBConvPreGLU
from diffusion.model.nets.fastlinear.modules.mb_conv_pre_glu import MBConvPreGLU
from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.linear_relu_fwd import linear_relu_fwd


def lite_mla_ref(x, qkv_weight, proj_weight, proj_bias, num_heads, eps):
    B, N, C = x.shape
    q, k, v = F.linear(x, qkv_weight).view(B, N, 3, num_heads, C // num_heads).unbind(2)
    q, k = F.relu(q), F.relu(k)
    v = F.pad(v, (0, 1), value=1.0)
    out = torch.einsum("bnhi,bnhj,bmhj->bmhi", v, k, q)
    out = out[..., :-1] / (out[..., -1:] + eps)
    return F.linear(out.reshape(B, N, C), proj_weight, proj_bias)


@pytest.mark.parametrize("cls", [TritonLiteMLA, TritonLiteMLAFwd])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_lite_mla_forward_backward(cls, dtype):
    torch.manual_seed(0)
    module = cls(256, num_heads=8, eps=1e-8).cuda().to(dtype)
    x = torch.randn(2, 64, 256, device="cuda", dtype=dtype, requires_grad=True)
    y = module(x)
    grad_y = torch.randn_like(y)
    y.backward(grad_y)

    params = [p.detach().float().requires_grad_() for p in (module.qkv.weight, module.proj.weight, module.proj.bias)]
    x_ref = x.detach().float().requires_grad_()
    y_ref = lite_mla_ref(x_ref, *params, module.num_heads, module.eps)
    y_ref.backward(grad_y.float())

    tol = dict(atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(y.float(), y_ref, **tol)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, **tol)
    for p, p_ref in zip((module.qkv.weight, module.proj.weight, module.proj.bias), params):
        torch.testing.assert_close(p.grad.float(), p_ref.grad, **tol)
    assert cls.__name__ in module.module_str


def test_linear_relu_fwd_non_contiguous_input():
    torch.manual_seed(0)
    x = torch.randn(64, 2, 256, device="cuda", dtype=torch.float16).transpose(0, 1)
    w = torch.randn(768, 256, device="cuda", dtype=torch.float16) / 16
    y, _ = linear_relu_fwd(x, w)
    y_ref = F.linear(x.float(), w.float())
    y_ref[..., :512] = F.relu(y_ref[..., :512])
    torch.testing.assert_close(y.float(), y_ref, atol=2e-2, rtol=2e-2)


@torch.no_grad()
def test_triton_mb_conv_pre_glu_forward():
    torch.manual_seed(0)
    kwargs = dict(use_bias=(True, True, False), norm=None, act=("silu", "silu", None))
    module = TritonMBConvPreGLU(64, 96, **kwargs).cuda().half()
    ref = MBConvPreGLU(64, 96, **kwargs).cuda().half()
    ref.load_state_dict(module.state_dict())
    x = torch.randn(2, 16 * 16, 64, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(module(x).float(), ref(x).float(), atol=2e-2, rtol=2e-2)
