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

from __future__ import annotations

import importlib
import importlib.util
import pickle
import sys
import types
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
FASTLINEAR_DIR = REPO_ROOT / "diffusion" / "model" / "nets" / "fastlinear"

_HAS_TRITON = importlib.util.find_spec("triton") is not None
_HAS_CUDA_TRITON = torch.cuda.is_available() and _HAS_TRITON

requires_cuda_triton = pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires CUDA and Triton")


class _StubConfig:
    """Picklable stand-in for triton.Config used in CPU CustomAutotuner tests."""

    def __init__(self, kwargs: dict, num_warps: int = 4, num_stages: int = 2, pre_hook=None):
        self.kwargs = dict(kwargs)
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.pre_hook = pre_hook

    def all_kwargs(self) -> dict:
        return {**self.kwargs, "num_warps": self.num_warps, "num_stages": self.num_stages}

    def __hash__(self):
        return hash((tuple(sorted(self.kwargs.items())), self.num_warps, self.num_stages))

    def __eq__(self, other):
        return (
            isinstance(other, _StubConfig)
            and self.kwargs == other.kwargs
            and self.num_warps == other.num_warps
            and self.num_stages == other.num_stages
        )


def _load_custom_autotune_with_stub(
    monkeypatch,
    rel_path: str,
    *,
    triton_version: str = "3.8.0",
    triton2_mode: bool = False,
):
    """Load a custom_autotune.py module against a synthetic Triton 2.x or 3.x Autotuner base."""
    init_kwargs_log: list[dict] = []

    class _FakeAutotuner:
        def __init__(
            self,
            fn,
            arg_names,
            configs,
            key,
            reset_to_zero,
            restore_value,
            pre_hook=None,
            post_hook=None,
            prune_configs_by=None,
            warmup=None,
            rep=None,
            use_cuda_graph=False,
        ):
            init_kwargs_log.append(
                {
                    "warmup": warmup,
                    "rep": rep,
                    "pre_hook": pre_hook,
                    "post_hook": post_hook,
                    "use_cuda_graph": use_cuda_graph,
                }
            )
            self.fn = fn
            self.base_fn = fn
            self.arg_names = list(arg_names)
            self.configs = list(configs)
            self.cache: dict = {}
            self.nargs = None
            self.pre_hook_calls: list[tuple] = []
            if triton2_mode:
                self.key_idx = [self.arg_names.index(k) for k in key]
            else:
                self.keys = list(key)
            if pre_hook is not None:
                self.user_defined_pre_hook = True
                self.pre_hook = pre_hook
            else:
                self.user_defined_pre_hook = False

                def _default_pre_hook(nargs, reset_only=False):
                    assert isinstance(nargs, dict), f"Expected dict full_nargs, got {type(nargs)}"
                    self.pre_hook_calls.append((dict(nargs), reset_only))

                self.pre_hook = _default_pre_hook

        def prune_configs(self, kwargs):
            return list(self.configs)

        def _bench(self, *args, config, **kwargs):
            return float(config.kwargs.get("BLOCK", 64))

    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = triton_version
    fake_runtime = types.ModuleType("triton.runtime")
    fake_autotuner_mod = types.ModuleType("triton.runtime.autotuner")
    fake_autotuner_mod.Autotuner = _FakeAutotuner
    fake_runtime.autotuner = fake_autotuner_mod
    fake_triton.runtime = fake_runtime

    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", fake_autotuner_mod)

    file_path = FASTLINEAR_DIR / rel_path
    mod_name = f"_test_custom_autotune_{abs(hash((rel_path, triton_version, triton2_mode)))}"
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, init_kwargs_log


def _import_fastlinear_module_cpu(monkeypatch, rel_module: str):
    """Import a fastlinear submodule (e.g. 'modules.triton_lite_mla') cleanly on CPU."""
    if _HAS_TRITON:
        try:
            return importlib.import_module(f"diffusion.model.nets.fastlinear.{rel_module}")
        except ModuleNotFoundError:
            pass

    if not _HAS_TRITON:

        class _DummyAutotuner:
            def __init__(self, fn, *args, **kwargs):
                self.fn = fn
                self.base_fn = fn
                self.arg_names = getattr(fn, "arg_names", [])
                self.configs = []
                self.cache = {}

        class _DummyJit:
            def __init__(self, fn):
                self.fn = fn
                self.__name__ = fn.__name__
                self.arg_names = list(fn.__code__.co_varnames[: fn.__code__.co_argcount])

            def __getitem__(self, grid):
                return self.fn

        fake_triton = types.ModuleType("triton")
        fake_triton.__version__ = "3.8.0-stub"
        fake_triton.Config = _StubConfig
        fake_triton.jit = lambda fn: _DummyJit(fn)
        fake_triton.autotune = lambda **kwargs: (lambda fn: fn)
        fake_triton.cdiv = lambda a, b: (a + b - 1) // b
        fake_triton.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()

        fake_tl = types.ModuleType("triton.language")
        fake_tl.constexpr = object
        fake_tl.dtype = object
        fake_tl.float32 = "fp32"
        fake_tl.float16 = "fp16"
        fake_tl.bfloat16 = "bf16"

        fake_runtime = types.ModuleType("triton.runtime")
        fake_autotuner_mod = types.ModuleType("triton.runtime.autotuner")
        fake_autotuner_mod.Autotuner = _DummyAutotuner
        fake_runtime.autotuner = fake_autotuner_mod
        fake_triton.runtime = fake_runtime
        fake_triton.language = fake_tl

        monkeypatch.setitem(sys.modules, "triton", fake_triton)
        monkeypatch.setitem(sys.modules, "triton.language", fake_tl)
        monkeypatch.setitem(sys.modules, "triton.runtime", fake_runtime)
        monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", fake_autotuner_mod)

    monkeypatch.syspath_prepend(str(FASTLINEAR_DIR))
    for name in list(sys.modules):
        if name == "modules" or name.startswith("modules."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    mod = importlib.import_module(rel_module)
    for name in list(sys.modules):
        if name == "modules" or name.startswith("modules."):
            monkeypatch.setitem(sys.modules, name, sys.modules[name])
    return mod


# ---------------------------------------------------------------------------
# 1. CPU tests: CustomAutotuner (Triton 3.x / 2.x, pre_hook, cache safety)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "modules/utils/custom_autotune.py",
        "modules/triton_lite_mla_kernels/custom_autotune.py",
    ],
)
def test_custom_autotuner_triton3_keys_prehook_and_atomic_cache(monkeypatch, tmp_path, rel_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    mod, init_log = _load_custom_autotune_with_stub(monkeypatch, rel_path, triton_version="3.8.0", triton2_mode=False)

    recorded_runs: list[tuple] = []

    class _FakeFn:
        __name__ = "fake_kernel_v3"
        arg_names = ["a_ptr", "M", "N", "K"]

        def run(self, *args, **kwargs):
            recorded_runs.append((args, kwargs))
            return kwargs["BLOCK"]

    cfg_slow = _StubConfig({"BLOCK": 128})
    cfg_fast = _StubConfig({"BLOCK": 32})

    tuner = mod.custom_autotune(configs=[cfg_slow, cfg_fast], key=["M", "N", "K"])(_FakeFn())

    # Default warmup/rep must be None (no Triton 3.x deprecation warning).
    assert init_log[-1]["warmup"] is None
    assert init_log[-1]["rep"] is None
    # Cache path is scoped by triton.__version__.
    assert "3.8.0" in tuner.best_config_cache_path

    # Pass M, N positionally and K as keyword argument; tensor dtype must enter key.
    a = torch.zeros(4, dtype=torch.float16)
    res = tuner.run(a, 16, 32, K=64)
    assert res == 32
    assert len(recorded_runs) == 1
    assert tuner.best_config == cfg_fast

    # pre_hook must be invoked with dict full_nargs and reset_only=True.
    assert len(tuner.pre_hook_calls) == 1
    hook_nargs, reset_only = tuner.pre_hook_calls[0]
    assert reset_only is True
    assert hook_nargs["M"] == 16
    assert hook_nargs["N"] == 32
    assert hook_nargs["K"] == 64
    assert hook_nargs["BLOCK"] == 32

    # Atomic write must leave valid pickle and no lingering temp files.
    cache_path = Path(tuner.best_config_cache_path)
    assert cache_path.is_file()
    leftover_tmp = [p for p in cache_path.parent.iterdir() if p.name.startswith(".tmp_")]
    assert leftover_tmp == []
    with open(cache_path, "rb") as f:
        disk_cache = pickle.load(f)
    expected_key = (16, 32, 64, str(torch.float16))
    assert disk_cache[expected_key] == cfg_fast

    # A second instance must reload the cached config from disk without re-benchmarking.
    tuner2 = mod.custom_autotune(configs=[cfg_slow, cfg_fast], key=["M", "N", "K"])(_FakeFn())
    assert expected_key in tuner2.cache
    assert tuner2.run(a, 16, 32, K=64) == 32
    assert tuner2.pre_hook_calls == []


@pytest.mark.parametrize(
    "rel_path",
    [
        "modules/utils/custom_autotune.py",
        "modules/triton_lite_mla_kernels/custom_autotune.py",
    ],
)
def test_custom_autotuner_triton2_fallback_user_prehook_and_corrupt_cache(monkeypatch, tmp_path, rel_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    # 1) Triton 2.x key_idx fallback + dict lookup when an earlier arg is passed as kwarg.
    mod2, _ = _load_custom_autotune_with_stub(monkeypatch, rel_path, triton_version="2.3.1", triton2_mode=True)

    class _FakeFn2:
        __name__ = "fake_kernel_v2"
        arg_names = ["a_ptr", "opt_arg", "M", "N"]

        def run(self, *args, **kwargs):
            return kwargs["BLOCK"]

    cfg_a = _StubConfig({"BLOCK": 64})
    cfg_b = _StubConfig({"BLOCK": 16})
    tuner2 = mod2.custom_autotune(configs=[cfg_a, cfg_b], key=["M", "N"])(_FakeFn2())
    assert not hasattr(tuner2, "keys") and hasattr(tuner2, "key_idx")
    # Omit opt_arg from positional args and pass M, N via kwargs -> dict lookup must resolve M, N.
    a = torch.zeros(2, dtype=torch.bfloat16)
    assert tuner2.run(a, M=8, N=12) == 16
    assert (8, 12, str(torch.bfloat16)) in tuner2.cache

    # 2) user_defined_pre_hook=True must NOT be called with reset_only=True.
    mod3, _ = _load_custom_autotune_with_stub(monkeypatch, rel_path, triton_version="3.8.0", triton2_mode=False)
    user_hook_calls: list[dict] = []

    def _strict_user_pre_hook(nargs):
        user_hook_calls.append(nargs)

    class _FakeFn3:
        __name__ = "fake_kernel_user_hook"
        arg_names = ["a_ptr", "M"]

        def run(self, *args, **kwargs):
            return kwargs["BLOCK"]

    tuner3 = mod3.custom_autotune(configs=[cfg_a, cfg_b], key=["M"], pre_hook=_strict_user_pre_hook)(_FakeFn3())
    assert tuner3.run(a, 10) == 16
    assert user_hook_calls == []

    # 3) Corrupt disk cache must be ignored gracefully rather than crashing __init__.
    corrupt_path = Path(tuner3.best_config_cache_path)
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"\x80\x04not_valid_pickle_payload")

    tuner3_reload = mod3.custom_autotune(configs=[cfg_a, cfg_b], key=["M"])(_FakeFn3())
    assert tuner3_reload.cache == {}
    assert tuner3_reload.run(a, 10) == 16


@pytest.mark.skipif(not _HAS_TRITON, reason="requires Triton")
def test_custom_autotune_real_triton_no_warmup_rep_deprecation(monkeypatch, tmp_path):
    import triton

    from diffusion.model.nets.fastlinear.modules.utils.custom_autotune import custom_autotune

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    @triton.jit
    def _noop_kernel(x_ptr, M, BLOCK: triton.language.constexpr):
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tuner = custom_autotune(
            configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 32})],
            key=["M"],
        )(_noop_kernel)

    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not any("warmup" in m or "rep" in m for m in dep_msgs), f"Unexpected deprecation warnings: {dep_msgs}"
    assert triton.__version__ in tuner.best_config_cache_path


# ---------------------------------------------------------------------------
# 2. CPU tests: MBConvPreGLU, TritonMBConvPreGLU, TritonLiteMLA*, module_str
# ---------------------------------------------------------------------------


def test_mb_conv_pre_glu_out_dim_neq_in_dim_cpu(monkeypatch):
    mb_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.mb_conv_pre_glu")
    MBConvPreGLU = mb_mod.MBConvPreGLU

    torch.manual_seed(0)
    mod = MBConvPreGLU(
        in_dim=16,
        out_dim=24,
        mid_dim=32,
        use_bias=(True, True, False),
        norm=(None, None, None),
        act=("silu", "silu", None),
    )

    # Square spatial grid (HW=None) and rectangular grid (HW=(2, 4))
    for shape, hw in [((2, 9, 16), None), ((2, 8, 16), (2, 4))]:
        x = torch.randn(*shape, requires_grad=True)
        y = mod(x, HW=hw)
        assert y.shape == (shape[0], shape[1], 24)
        y.sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape

    assert "in=16,mid=32,out=24" in mod.module_str


def test_triton_mb_conv_pre_glu_cpu_autograd_and_out_dim_neq_in_dim(monkeypatch):
    mb_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.mb_conv_pre_glu")
    triton_mb_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_mb_conv_pre_glu")
    MBConvPreGLU = mb_mod.MBConvPreGLU
    TritonMBConvPreGLU = triton_mb_mod.TritonMBConvPreGLU

    torch.manual_seed(1)
    kwargs = dict(
        in_dim=16,
        out_dim=24,
        mid_dim=32,
        use_bias=(True, True, False),
        norm=(None, None, None),
        act=("silu", "silu", None),
    )
    ref = MBConvPreGLU(**kwargs)
    tri = TritonMBConvPreGLU(**kwargs)
    tri.load_state_dict(ref.state_dict())

    x_ref = torch.randn(2, 8, 16, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref, HW=(2, 4))
    y_tri = tri(x_tri, HW=(2, 4))
    assert y_tri.shape == (2, 8, 24)
    assert y_tri.requires_grad
    torch.testing.assert_close(y_tri, y_ref, rtol=1e-5, atol=1e-5)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_tri.backward(grad_out)

    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for (name, p_ref), (_, p_tri) in zip(ref.named_parameters(), tri.named_parameters()):
        assert p_tri.grad is not None, f"Missing gradient for parameter {name}"
        torch.testing.assert_close(p_tri.grad, p_ref.grad, rtol=1e-5, atol=1e-5)


def test_triton_lite_mla_and_fwd_divisibility_and_module_str_cpu(monkeypatch):
    mla_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla")
    mla_fwd_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_fwd")

    for cls, expected_name in [
        (mla_mod.TritonLiteMLA, "TritonLiteMLA"),
        (mla_fwd_mod.TritonLiteMLAFwd, "TritonLiteMLAFwd"),
    ]:
        with pytest.raises(AssertionError):
            cls(dim=30, num_heads=4)

        m = cls(dim=64, num_heads=2, eps=1e-8)
        s = m.module_str
        assert s == f"{expected_name}(i=64,o=64,h=2,d=32,eps=1.0E-08)"
        assert s.endswith(")")


def test_triton_lite_mla_fwd_function_cpu_guards_and_autocast_dtypes(monkeypatch):
    mla_fwd_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_fwd")

    def _ref_linear_relu_fwd(a: torch.Tensor, b: torch.Tensor):
        assert a.dtype == b.dtype
        out = a @ b.T
        n_relu = 2 * b.shape[0] // 3
        mask = torch.ones_like(out, dtype=torch.bool)
        mask[..., :n_relu] = out[..., :n_relu] >= 0
        out = torch.where(mask, out, torch.zeros_like(out))
        return out, mask

    def _ref_pad_vk_mm_fwd(v: torch.Tensor, k: torch.Tensor, compute_dtype, output_dtype):
        vf = v.permute(0, 2, 3, 1).to(compute_dtype)
        kf = k.permute(0, 2, 1, 3).to(compute_dtype)
        vf_pad = F.pad(vf, (0, 0, 0, 1), value=1.0)
        return (vf_pad @ kf).to(output_dtype)

    def _ref_vk_q_mm_divide_fwd(vk: torch.Tensor, q: torch.Tensor, eps: float, compute_dtype, output_dtype):
        qf = q.permute(0, 2, 3, 1).to(compute_dtype)
        vk_q = (vk.to(compute_dtype) @ qf).permute(0, 3, 1, 2).contiguous()
        out = (vk_q[..., :-1] / (vk_q[..., -1:] + eps)).to(output_dtype)
        return out, vk_q

    monkeypatch.setattr(mla_fwd_mod, "linear_relu_fwd", _ref_linear_relu_fwd)
    monkeypatch.setattr(mla_fwd_mod, "pad_vk_mm_fwd", _ref_pad_vk_mm_fwd)
    monkeypatch.setattr(mla_fwd_mod, "vk_q_mm_divide_fwd", _ref_vk_q_mm_divide_fwd)

    torch.manual_seed(2)
    B, N, H, C = 2, 5, 2, 8
    dim = H * C

    # 1) proj_bias=None + non-contiguous x + simulated autocast (bfloat16) with fp32 weights.
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args, **kwargs: True)
    monkeypatch.setattr(torch, "get_autocast_gpu_dtype", lambda: torch.bfloat16)

    x_base = torch.randn(N, B, dim, dtype=torch.float32).transpose(0, 1)
    assert not x_base.is_contiguous()
    x = x_base.detach().requires_grad_(True)
    qkv_w = torch.randn(3 * dim, dim, dtype=torch.float32, requires_grad=True)
    proj_w = torch.randn(dim, dim, dtype=torch.float32, requires_grad=True)

    y = mla_fwd_mod.TritonLiteMLAFwdFunction.apply(x, qkv_w, proj_w, None, H, C, 1e-6)
    assert y.dtype == torch.bfloat16

    # Backward outside autocast must succeed and restore original fp32 parameter/input grad dtypes.
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args, **kwargs: False)
    y.float().sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.float32
    assert qkv_w.grad is not None and qkv_w.grad.dtype == torch.float32
    assert proj_w.grad is not None and proj_w.grad.dtype == torch.float32

    # 2) Partial ctx.needs_input_grad: only proj_w requires grad.
    x_ng = torch.randn(B, N, dim, dtype=torch.float32, requires_grad=False)
    qkv_w_ng = torch.randn(3 * dim, dim, dtype=torch.float32, requires_grad=False)
    proj_w_g = torch.randn(dim, dim, dtype=torch.float32, requires_grad=True)
    proj_b_g = torch.randn(dim, dtype=torch.float32, requires_grad=True)
    y2 = mla_fwd_mod.TritonLiteMLAFwdFunction.apply(x_ng, qkv_w_ng, proj_w_g, proj_b_g, H, C, 1e-6)
    y2.sum().backward()
    assert x_ng.grad is None and qkv_w_ng.grad is None
    assert proj_w_g.grad is not None and proj_b_g.grad is not None


def test_kernel_wrapper_contracts_and_strides_cpu(monkeypatch):
    """Verify wrapper-level stride handling, shapes, empty guards, and BLOCK_SIZE>=16 on CPU."""
    proj_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.proj_divide_bwd")
    lin_relu_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.linear_relu_fwd")
    mm_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.mm")
    glu_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_mb_conv_pre_glu_kernels.linear_glu_fwd")
    dw_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_mb_conv_pre_glu_kernels.depthwise_conv_fwd")
    vkq_bwd_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.vk_q_mm_relu_bwd")
    vk_bwd_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.vk_mm_relu_bwd")
    pad_vk_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.pad_vk_mm_fwd")
    vkq_fwd_mod = _import_fastlinear_module_cpu(monkeypatch, "modules.triton_lite_mla_kernels.vk_q_mm_divide_fwd")

    class _CaptureLauncher:
        def __init__(self):
            self.calls: list[tuple[tuple, dict]] = []

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self.calls.append((args, kwargs))

            return _launch

    # 1) proj_divide_bwd: zero-copy on contiguous, safe reshape on expanded, M==0 no-launch.
    proj_cap = _CaptureLauncher()
    monkeypatch.setattr(proj_mod, "proj_divide_bwd_kernel", proj_cap)
    w_proj = torch.randn(64, 64, dtype=torch.float16)
    vk_q_nc = torch.randn(5, 3, 2, 33, dtype=torch.float32).transpose(0, 1)
    gy_c = torch.randn(3, 5, 64, dtype=torch.float16)
    proj_mod.proj_divide_bwd(gy_c, w_proj, vk_q_nc, 1e-5)
    args_c, _ = proj_cap.calls[-1]
    assert args_c[0].data_ptr() == gy_c.data_ptr()  # zero-copy on contiguous
    assert args_c[0].shape == (15, 64) and args_c[2].shape == (15, 2, 33) and args_c[3].shape == (15, 2, 33)
    assert args_c[2].stride() == args_c[3].stride()

    gy_exp = torch.randn(1, 5, 64, dtype=torch.float16).expand(3, 5, 64)
    proj_mod.proj_divide_bwd(gy_exp, w_proj, vk_q_nc, 1e-5)
    args_exp, _ = proj_cap.calls[-1]
    assert args_exp[0].shape == (15, 64) and args_exp[9:11] == args_exp[0].stride()

    n_before = len(proj_cap.calls)
    out_empty = proj_mod.proj_divide_bwd(
        torch.empty(0, 5, 64, dtype=torch.float16), w_proj, torch.empty(0, 5, 2, 33, dtype=torch.float32), 1e-5
    )
    assert out_empty.shape == (0, 5, 2, 33) and len(proj_cap.calls) == n_before

    # 2) linear_relu_fwd: 3D expanded passes valid 2D strides; M==0 skips launch.
    lr_cap = _CaptureLauncher()
    monkeypatch.setattr(lin_relu_mod, "linear_relu_fwd_kernel", lr_cap)
    a_exp = torch.randn(1, 4, 16, dtype=torch.float16).expand(3, 4, 16)
    b_lr = torch.randn(48, 16, dtype=torch.float16)
    c_lr, m_lr = lin_relu_mod.linear_relu_fwd(a_exp, b_lr)
    assert c_lr.shape == (3, 4, 48) and m_lr.shape == (3, 4, 48)
    args_lr, _ = lr_cap.calls[-1]
    assert args_lr[0].shape == (12, 16) and args_lr[8:10] == args_lr[0].stride()
    assert args_lr[12:14] == args_lr[2].stride()

    # 3) mm.matmul & linear_glu_fwd: 1D input support + int M.
    mm_cap = _CaptureLauncher()
    monkeypatch.setattr(mm_mod, "matmul_kernel", mm_cap)
    out_mm_1d = mm_mod.matmul(
        torch.randn(32, dtype=torch.float16)[::2],
        torch.randn(16, 24, dtype=torch.float16),
        torch.float16,
        torch.float32,
    )
    assert out_mm_1d.shape == (24,)
    args_mm, _ = mm_cap.calls[-1]
    assert isinstance(args_mm[3], int) and args_mm[3] == 1 and args_mm[0].shape == (1, 16)

    glu_cap = _CaptureLauncher()
    monkeypatch.setattr(glu_mod, "linear_glu_fwd_kernel", glu_cap)
    out_glu_1d = glu_mod.linear_glu_fwd(
        torch.randn(16, dtype=torch.float16),
        torch.randn(48, 16, dtype=torch.float16),
        torch.randn(48, dtype=torch.float16),
    )
    assert out_glu_1d.shape == (24,)
    args_glu, _ = glu_cap.calls[-1]
    assert isinstance(args_glu[4], int) and args_glu[4] == 1 and args_glu[0].shape == (1, 16)

    # 4) depthwise_conv_fwd: odd K assert, deduplicated autotune configs, independent y strides.
    cfgs = dw_mod.get_cuda_autotune_config()
    cfg_keys = [(tuple(sorted(c.kwargs.items())), c.num_warps, c.num_stages) for c in cfgs]
    assert len(cfg_keys) == len(set(cfg_keys)), "Duplicate autotune configs in depthwise_conv_fwd"

    with pytest.raises(AssertionError):
        dw_mod.depthwise_conv_fwd(torch.randn(1, 4, 4, 8), torch.randn(8, 2, 2), torch.randn(8))

    dw_cap = _CaptureLauncher()
    monkeypatch.setattr(dw_mod, "depthwise_conv_fwd_kernel", dw_cap)
    x_exp = torch.randn(1, 4, 4, 8).expand(3, 4, 4, 8)
    y_dw = dw_mod.depthwise_conv_fwd(x_exp, torch.randn(8, 3, 3), torch.randn(8))
    args_dw, _ = dw_cap.calls[-1]
    assert args_dw[9:13] == x_exp.stride()
    assert args_dw[17:21] == y_dw.stride()
    assert x_exp.stride() != y_dw.stride()

    # 5) vk_q_mm_relu_bwd & vk_mm_relu_bwd & pad_vk_mm_fwd & vk_q_mm_divide_fwd: strides & BLOCK_SIZE>=16.
    vkq_bwd_cap = _CaptureLauncher()
    monkeypatch.setattr(vkq_bwd_mod, "vk_q_mm_relu_bwd_kernel", vkq_bwd_cap)
    q_s = torch.randn(2, 10, 2, 8, dtype=torch.float16)
    q_mask_s = torch.randint(0, 2, (2, 10, 3, 2, 8), dtype=torch.bool)[:, :, 0]
    vk_s = torch.randn(1, 2, 9, 8, dtype=torch.float32).expand(2, 2, 9, 8)
    gvkq_s = torch.randn(2, 10, 2, 9, dtype=torch.float32)
    gq_s = torch.empty(2, 10, 2, 8, dtype=torch.float16)
    gvk_s = vkq_bwd_mod.vk_q_mm_relu_bwd(gvkq_s, vk_s, q_s, q_mask_s, gq_s)
    args_vkq, kwargs_vkq = vkq_bwd_cap.calls[-1]
    assert args_vkq[22:26] == q_mask_s.stride() and args_vkq[26:30] == gvk_s.stride()
    assert kwargs_vkq["BLOCK_SIZE_C"] == 16 and kwargs_vkq["BLOCK_SIZE_C1"] == 16
    with pytest.raises(AssertionError):
        vkq_bwd_mod.vk_q_mm_relu_bwd(gvkq_s, vk_s, q_s, q_mask_s, torch.empty(2, 10, 2, 9, dtype=torch.float16))

    vk_bwd_cap = _CaptureLauncher()
    monkeypatch.setattr(vk_bwd_mod, "vk_mm_relu_bwd_kernel", vk_bwd_cap)
    k_s = torch.randn(2, 10, 2, 8, dtype=torch.float16)
    v_s = torch.randn(2, 10, 3, 2, 8, dtype=torch.float16)[:, :, 2]
    k_mask_s = torch.randint(0, 2, (2, 20, 2, 8), dtype=torch.bool)[:, ::2]
    gk_s = torch.empty(2, 10, 2, 8, dtype=torch.float16)
    gv_s = torch.empty(2, 10, 3, 2, 8, dtype=torch.float16)[:, :, 2]
    vk_bwd_mod.vk_mm_relu_bwd(torch.randn(2, 2, 9, 8), k_s, v_s, k_mask_s, gk_s, gv_s)
    args_vk, kwargs_vk = vk_bwd_cap.calls[-1]
    assert args_vk[18:22] == v_s.stride() and args_vk[22:26] == k_mask_s.stride() and args_vk[30:34] == gv_s.stride()
    assert kwargs_vk["BLOCK_SIZE_C"] == 16
    with pytest.raises(AssertionError):
        vk_bwd_mod.vk_mm_relu_bwd(
            torch.randn(2, 2, 9, 8), k_s, v_s, k_mask_s, gk_s, torch.empty(2, 10, 2, 9, dtype=torch.float16)
        )

    pad_cap = _CaptureLauncher()
    monkeypatch.setattr(pad_vk_mod, "pad_vk_mm_fwd_kernel_fp32_fp32", pad_cap)
    pad_vk_mod.pad_vk_mm_fwd(q_s, q_s, torch.float, torch.float)
    assert pad_cap.calls[-1][1]["BLOCK_SIZE_C1"] == 16

    vkqf_cap = _CaptureLauncher()
    monkeypatch.setattr(vkq_fwd_mod, "vk_q_mm_divide_fwd_kernel_fp32", vkqf_cap)
    vkq_fwd_mod.vk_q_mm_divide_fwd(vk_s, q_s, 1e-5, torch.float, torch.float16)
    assert vkqf_cap.calls[-1][1]["BLOCK_SIZE_C1"] == 16


# ---------------------------------------------------------------------------
# 3. CUDA + Triton regression tests covering every kernel & module fix
# ---------------------------------------------------------------------------


def _ref_linear_glu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    out = F.linear(x.float(), weight.float(), bias.float())
    a, b = torch.chunk(out, 2, dim=-1)
    return (a * b * torch.sigmoid(b)).to(x.dtype)


@requires_cuda_triton
def test_linear_glu_fwd_fp16_sigmoid_precedence_cuda():
    from diffusion.model.nets.fastlinear.modules.triton_mb_conv_pre_glu_kernels.linear_glu_fwd import linear_glu_fwd

    M, K, N = 16, 32, 32
    x = torch.zeros(M, K, device="cuda", dtype=torch.float16)
    weight = torch.zeros(2 * N, K, device="cuda", dtype=torch.float16)
    bias = torch.empty(2 * N, device="cuda", dtype=torch.float16)
    bias[:N] = 10000.0
    bias[N:] = -18.0

    out = linear_glu_fwd(x, weight, bias)
    expected = _ref_linear_glu(x, weight, bias)
    # Buggy `.to(fp16)` on `sigmoid(-18)` alone underflows to 0.0, wiping the entire product.
    assert torch.all(expected != 0)
    assert torch.all(out != 0)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-4)


@requires_cuda_triton
@pytest.mark.parametrize("layout", ["1d", "1d_sliced", "3d_expanded", "3d_permuted", "3d_sliced", "empty"])
def test_linear_glu_fwd_1d_and_non_contiguous_cuda(layout):
    from diffusion.model.nets.fastlinear.modules.triton_mb_conv_pre_glu_kernels.linear_glu_fwd import linear_glu_fwd

    torch.manual_seed(10)
    K, N = 32, 48
    weight = torch.randn(2 * N, K, device="cuda", dtype=torch.float16) * 0.1
    bias = torch.randn(2 * N, device="cuda", dtype=torch.float16) * 0.1

    if layout == "1d":
        x = torch.randn(K, device="cuda", dtype=torch.float16)
    elif layout == "1d_sliced":
        x = torch.randn(2 * K, device="cuda", dtype=torch.float16)[::2]
    elif layout == "3d_expanded":
        x = torch.randn(1, 5, K, device="cuda", dtype=torch.float16).expand(3, 5, K)
    elif layout == "3d_permuted":
        x = torch.randn(5, 3, K, device="cuda", dtype=torch.float16).transpose(0, 1)
    elif layout == "3d_sliced":
        x = torch.randn(3, 12, K, device="cuda", dtype=torch.float16)[:, ::2, :]
    else:
        x = torch.empty(0, 5, K, device="cuda", dtype=torch.float16)

    out = linear_glu_fwd(x, weight, bias)
    expected = _ref_linear_glu(x, weight, bias)
    assert out.shape == expected.shape
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@requires_cuda_triton
@pytest.mark.parametrize("layout", ["3d_contig", "3d_expanded", "3d_permuted", "3d_sliced", "empty"])
def test_linear_relu_fwd_non_contiguous_cuda(layout):
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.linear_relu_fwd import linear_relu_fwd

    torch.manual_seed(11)
    K, N = 32, 96
    b = torch.randint(-2, 3, (N, K), device="cuda", dtype=torch.float16)

    if layout == "3d_contig":
        a = torch.randint(-2, 3, (3, 5, K), device="cuda", dtype=torch.float16)
    elif layout == "3d_expanded":
        a = torch.randint(-2, 3, (1, 5, K), device="cuda", dtype=torch.float16).expand(3, 5, K)
    elif layout == "3d_permuted":
        a = torch.randint(-2, 3, (5, 3, K), device="cuda", dtype=torch.float16).transpose(0, 1)
    elif layout == "3d_sliced":
        a = torch.randint(-2, 3, (3, 12, K), device="cuda", dtype=torch.float16)[:, ::2, :]
    else:
        a = torch.empty(0, 5, K, device="cuda", dtype=torch.float16)

    out, mask = linear_relu_fwd(a, b)
    ref_raw = a.float() @ b.float().T
    ref_mask = torch.ones_like(ref_raw, dtype=torch.bool)
    ref_mask[..., : 2 * N // 3] = ref_raw[..., : 2 * N // 3] >= 0
    ref = torch.where(ref_mask, ref_raw, torch.zeros_like(ref_raw)).to(a.dtype)

    assert out.shape == ref.shape and mask.shape == ref_mask.shape
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert torch.equal(mask, ref_mask)


@requires_cuda_triton
@pytest.mark.parametrize("layout", ["1d", "1d_sliced", "3d_expanded", "3d_permuted", "3d_sliced", "empty"])
def test_mm_matmul_1d_and_non_contiguous_cuda(layout):
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.mm import matmul

    torch.manual_seed(12)
    K, N = 32, 48
    b = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.2

    if layout == "1d":
        a = torch.randn(K, device="cuda", dtype=torch.float16)
    elif layout == "1d_sliced":
        a = torch.randn(2 * K, device="cuda", dtype=torch.float16)[::2]
    elif layout == "3d_expanded":
        a = torch.randn(1, 5, K, device="cuda", dtype=torch.float16).expand(3, 5, K)
    elif layout == "3d_permuted":
        a = torch.randn(5, 3, K, device="cuda", dtype=torch.float16).transpose(0, 1)
    elif layout == "3d_sliced":
        a = torch.randn(3, 12, K, device="cuda", dtype=torch.float16)[:, ::2, :]
    else:
        a = torch.empty(0, 5, K, device="cuda", dtype=torch.float16)

    # Mismatched output_dtype forces the Triton matmul_kernel path.
    out = matmul(a, b, compute_dtype=torch.float16, output_dtype=torch.float32)
    expected = a.float() @ b.float()
    assert out.shape == expected.shape and out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@requires_cuda_triton
@pytest.mark.parametrize("layout", ["3d_contig", "3d_expanded", "3d_permuted", "3d_sliced", "noncontig_vkq", "empty"])
def test_proj_divide_bwd_non_contiguous_and_empty_cuda(layout):
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.proj_divide_bwd import proj_divide_bwd

    torch.manual_seed(13)
    B, N, H, C = 3, 5, 2, 32
    K = H * C
    eps = 1e-5
    proj_weight = torch.randn(K, K, device="cuda", dtype=torch.float16) * 0.1
    vk_q = torch.randn(B, N, H, C + 1, device="cuda", dtype=torch.float32)
    vk_q[..., -1] = vk_q[..., -1].abs() + 1.0

    if layout == "3d_contig":
        grad_y = torch.randn(B, N, K, device="cuda", dtype=torch.float16)
    elif layout == "3d_expanded":
        grad_y = torch.randn(1, N, K, device="cuda", dtype=torch.float16).expand(B, N, K)
    elif layout == "3d_permuted":
        grad_y = torch.randn(N, B, K, device="cuda", dtype=torch.float16).transpose(0, 1)
    elif layout == "3d_sliced":
        grad_y = torch.randn(B, 2 * N, K, device="cuda", dtype=torch.float16)[:, ::2, :]
    elif layout == "noncontig_vkq":
        grad_y = torch.randn(B, N, K, device="cuda", dtype=torch.float16)
        vk_q = vk_q.transpose(0, 1).contiguous().transpose(0, 1)
        assert not vk_q.is_contiguous()
    else:
        B = 0
        grad_y = torch.empty(0, N, K, device="cuda", dtype=torch.float16)
        vk_q = torch.empty(0, N, H, C + 1, device="cuda", dtype=torch.float32)

    out = proj_divide_bwd(grad_y, proj_weight, vk_q, eps)
    assert out.shape == vk_q.shape and out.is_contiguous()
    if B > 0:
        grad_proj_input = (grad_y.float() @ proj_weight.float()).view(B, N, H, C)
        denom = vk_q[..., -1:] + eps
        grad_num = grad_proj_input / denom
        grad_den = -(grad_num * vk_q[..., :-1]).sum(dim=-1, keepdim=True) / denom
        expected = torch.cat([grad_num, grad_den], dim=-1)
        torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@requires_cuda_triton
@pytest.mark.parametrize("layout", ["nhwc", "nchw_permuted", "expanded", "gapped"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_depthwise_conv_fwd_layouts_cuda(layout, dtype):
    from diffusion.model.nets.fastlinear.modules.triton_mb_conv_pre_glu_kernels.depthwise_conv_fwd import (
        depthwise_conv_fwd,
    )

    torch.manual_seed(14)
    B, H, W, C, K = 3, 8, 10, 16, 3
    weight = torch.randn(C, K, K, device="cuda", dtype=dtype) * 0.2
    bias = torch.randn(C, device="cuda", dtype=dtype) * 0.1

    if layout == "nhwc":
        x = (
            torch.randn(B, C, H, W, device="cuda", dtype=dtype)
            .to(memory_format=torch.channels_last)
            .permute(0, 2, 3, 1)
        )
    elif layout == "nchw_permuted":
        x = torch.randn(B, C, H, W, device="cuda", dtype=dtype).permute(0, 2, 3, 1)
    elif layout == "expanded":
        x = torch.randn(1, H, W, C, device="cuda", dtype=dtype).expand(B, H, W, C)
    else:
        x = torch.randn(B, 2 * H, 2 * W, 2 * C, device="cuda", dtype=dtype)[:, ::2, ::2, :C]

    out = depthwise_conv_fwd(x, weight, bias)
    expected = (
        F.conv2d(
            x.permute(0, 3, 1, 2).float(),
            weight.unsqueeze(1).float(),
            bias.float(),
            padding=K // 2,
            groups=C,
        )
        .permute(0, 2, 3, 1)
        .to(dtype)
    )
    assert out.shape == expected.shape
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@requires_cuda_triton
def test_depthwise_conv_fwd_fp16_mac_no_overflow_cuda():
    from diffusion.model.nets.fastlinear.modules.triton_mb_conv_pre_glu_kernels.depthwise_conv_fwd import (
        depthwise_conv_fwd,
    )

    # 300 * 300 = 90000 overflows fp16 (max 65504), so fp16 multiply yields (+inf) + (-inf) = NaN.
    # FP32 multiply-accumulate cancels cleanly to 0.0.
    x = torch.full((1, 4, 4, 4), 300.0, device="cuda", dtype=torch.float16)
    weight = torch.zeros((4, 3, 3), device="cuda", dtype=torch.float16)
    weight[:, 1, 1] = 300.0
    weight[:, 1, 2] = -300.0
    bias = torch.zeros(4, device="cuda", dtype=torch.float16)

    out = depthwise_conv_fwd(x, weight, bias)
    # Interior columns (w < 3) sum 300*300 + (-300)*300 == 0.0 without NaN.
    assert torch.isfinite(out[:, :, :3, :]).all()
    torch.testing.assert_close(out[:, :, :3, :], torch.zeros_like(out[:, :, :3, :]), rtol=0, atol=0)


@requires_cuda_triton
@pytest.mark.parametrize("C", [8, 32])
@pytest.mark.parametrize("vk_dtype", [torch.float32, torch.bfloat16])
def test_vk_q_mm_relu_bwd_mismatched_strides_and_small_c_cuda(C, vk_dtype):
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.vk_q_mm_relu_bwd import vk_q_mm_relu_bwd

    torch.manual_seed(15)
    B, N, H = 2, 40, 2
    grad_vk_q = torch.randn(B, N, H, C + 1, device="cuda", dtype=vk_dtype) * 0.2
    # Non-contiguous vk (expanded along batch -> vk.stride() != grad_vk.stride()).
    vk = (torch.randn(1, H, C + 1, C, device="cuda", dtype=vk_dtype) * 0.2).expand(B, H, C + 1, C)
    q = torch.randn(B, N, H, C, device="cuda", dtype=torch.float16) * 0.2
    # Mismatched strides between q, q_relu_mask, and grad_q.
    mask_buf = torch.randint(0, 2, (B, N, 3, H, C), device="cuda", dtype=torch.bool)
    q_relu_mask = mask_buf[:, :, 0]
    grad_q_buf = torch.empty(B, N, 3, H, C, device="cuda", dtype=torch.float16)
    grad_q = grad_q_buf[:, :, 0]
    assert q.stride() != q_relu_mask.stride()

    grad_vk = vk_q_mm_relu_bwd(grad_vk_q, vk, q, q_relu_mask, grad_q)

    ref_grad_q = (grad_vk_q.float().permute(0, 2, 1, 3) @ vk.float()).permute(0, 2, 1, 3)
    ref_grad_q = torch.where(q_relu_mask, ref_grad_q, torch.zeros_like(ref_grad_q)).to(grad_q.dtype)
    ref_grad_vk = (grad_vk_q.float().permute(0, 2, 3, 1) @ q.float().permute(0, 2, 1, 3)).to(vk.dtype)

    torch.testing.assert_close(grad_q, ref_grad_q, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(grad_vk, ref_grad_vk, rtol=3e-2, atol=3e-2)

    # Wrong grad_q shape must fail validation.
    with pytest.raises(AssertionError):
        vk_q_mm_relu_bwd(grad_vk_q, vk, q, q_relu_mask, torch.empty(B, N, H, C + 1, device="cuda", dtype=torch.float16))


@requires_cuda_triton
@pytest.mark.parametrize("C", [8, 32])
@pytest.mark.parametrize("vk_dtype", [torch.float32, torch.bfloat16])
def test_vk_mm_relu_bwd_mismatched_strides_and_small_c_cuda(C, vk_dtype):
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.vk_mm_relu_bwd import vk_mm_relu_bwd

    torch.manual_seed(16)
    B, N, H = 2, 40, 2
    grad_vk = torch.randn(B, H, C + 1, C, device="cuda", dtype=vk_dtype) * 0.2
    k = torch.randn(B, N, H, C, device="cuda", dtype=torch.float16) * 0.2
    v = torch.randn(B, N, 3, H, C, device="cuda", dtype=torch.float16)[:, :, 2] * 0.2
    k_relu_mask = torch.randint(0, 2, (B, 2 * N, H, C), device="cuda", dtype=torch.bool)[:, ::2]
    grad_k = torch.empty(B, N, H, C, device="cuda", dtype=torch.float16)
    grad_v = torch.empty(B, N, 3, H, C, device="cuda", dtype=torch.float16)[:, :, 2]
    assert k.stride() != v.stride() and k.stride() != k_relu_mask.stride() and grad_k.stride() != grad_v.stride()

    vk_mm_relu_bwd(grad_vk, k, v, k_relu_mask, grad_k, grad_v)

    ref_grad_v = (grad_vk.float() @ k.float().permute(0, 2, 3, 1)).permute(0, 3, 1, 2)[:, :, :, :-1].to(grad_v.dtype)
    ref_grad_k = ((v.float().permute(0, 2, 1, 3) @ grad_vk.float()[:, :, :-1]) + grad_vk.float()[:, :, -1:]).permute(
        0, 2, 1, 3
    )
    ref_grad_k = torch.where(k_relu_mask, ref_grad_k, torch.zeros_like(ref_grad_k)).to(grad_k.dtype)

    torch.testing.assert_close(grad_v, ref_grad_v, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(grad_k, ref_grad_k, rtol=3e-2, atol=3e-2)

    # Wrong grad_v shape must fail validation.
    with pytest.raises(AssertionError):
        vk_mm_relu_bwd(
            grad_vk, k, v, k_relu_mask, grad_k, torch.empty(B, N, H, C + 1, device="cuda", dtype=torch.float16)
        )


@requires_cuda_triton
def test_pad_vk_mm_and_vk_q_mm_divide_small_head_dim_cuda():
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.pad_vk_mm_fwd import pad_vk_mm_fwd
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_kernels.vk_q_mm_divide_fwd import vk_q_mm_divide_fwd

    torch.manual_seed(17)
    B, N, H, C = 2, 40, 2, 8  # C < 16 requires max(16, next_power_of_2(C))
    q = torch.randn(B, N, H, C, device="cuda", dtype=torch.float16).relu()
    k = torch.randn(B, N, H, C, device="cuda", dtype=torch.float16).relu()
    v = torch.randn(B, N, H, C, device="cuda", dtype=torch.float16)

    vk = pad_vk_mm_fwd(v, k, torch.float, torch.float)
    v_pad = F.pad(v.float().permute(0, 2, 3, 1), (0, 0, 0, 1), value=1.0)
    ref_vk = v_pad @ k.float().permute(0, 2, 1, 3)
    torch.testing.assert_close(vk, ref_vk, rtol=1e-2, atol=1e-2)

    eps = 1e-5
    out, vk_q = vk_q_mm_divide_fwd(vk, q, eps, torch.float, torch.float16)
    ref_vk_q = (ref_vk @ q.float().permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    ref_out = (ref_vk_q[..., :-1] / (ref_vk_q[..., -1:] + eps)).to(torch.float16)
    torch.testing.assert_close(vk_q, ref_vk_q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)


@requires_cuda_triton
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_triton_mb_conv_pre_glu_grad_autocast_and_out_dim_cuda(amp_dtype):
    from diffusion.model.nets.fastlinear.modules.mb_conv_pre_glu import MBConvPreGLU
    from diffusion.model.nets.fastlinear.modules.triton_mb_conv_pre_glu import TritonMBConvPreGLU

    torch.manual_seed(18)
    kwargs = dict(
        in_dim=32,
        out_dim=48,
        mid_dim=64,
        use_bias=(True, True, False),
        norm=(None, None, None),
        act=("silu", "silu", None),
    )
    ref = MBConvPreGLU(**kwargs).cuda()
    tri = TritonMBConvPreGLU(**kwargs).cuda()
    tri.load_state_dict(ref.state_dict())

    # 1) Training path with autograd enabled.
    x_ref = torch.randn(2, 16, 32, device="cuda", requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        y_ref = ref(x_ref)
        y_tri = tri(x_tri)
    assert y_tri.shape == (2, 16, 48) and y_tri.requires_grad
    torch.testing.assert_close(y_tri, y_ref, rtol=2e-2, atol=2e-2)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_tri.backward(grad_out)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=3e-2, atol=3e-2)
    for (name, p_ref), (_, p_tri) in zip(ref.named_parameters(), tri.named_parameters()):
        assert p_tri.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(p_tri.grad, p_ref.grad, rtol=3e-2, atol=3e-2)

    # 2) Inference path (no_grad) under autocast uses Triton linear_glu_fwd cleanly.
    x_inf = torch.randn(2, 16, 32, device="cuda", dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        y_ref_inf = ref(x_inf)
        y_tri_inf = tri(x_inf)
    assert y_tri_inf.shape == (2, 16, 48)
    torch.testing.assert_close(y_tri_inf, y_ref_inf, rtol=3e-2, atol=3e-2)


@requires_cuda_triton
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_triton_lite_mla_fwd_autocast_backward_cuda(amp_dtype):
    from diffusion.model.nets.fastlinear.modules.lite_mla import LiteMLA
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla_fwd import (
        TritonLiteMLAFwd,
        TritonLiteMLAFwdFunction,
    )

    torch.manual_seed(19)
    B, N, H, C = 2, 32, 2, 32
    dim = H * C
    eps = 1e-5

    tri = TritonLiteMLAFwd(dim=dim, num_heads=H, eps=eps).cuda()
    ref = LiteMLA(in_dim=dim, out_dim=dim, heads=H, dim=C, eps=eps).cuda()
    ref.fp32_attention = True
    with torch.no_grad():
        ref.qkv.weight.copy_(tri.qkv.weight)
        ref.proj.weight.copy_(tri.proj.weight)
        ref.proj.bias.copy_(tri.proj.bias)

    x_tri = torch.randn(B, N, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x_tri.detach().clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        y_tri = tri(x_tri)
        y_ref = ref(x_ref)

    assert y_tri.dtype == amp_dtype
    torch.testing.assert_close(y_tri.float(), y_ref.float(), rtol=3e-2, atol=3e-2)

    grad_y = torch.randn_like(y_tri)
    y_tri.backward(grad_y)
    y_ref.backward(grad_y)

    assert x_tri.grad is not None and x_tri.grad.dtype == torch.float32
    assert tri.qkv.weight.grad is not None and tri.qkv.weight.grad.dtype == torch.float32
    assert tri.proj.weight.grad is not None and tri.proj.weight.grad.dtype == torch.float32
    assert tri.proj.bias.grad is not None and tri.proj.bias.grad.dtype == torch.float32

    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tri.qkv.weight.grad, ref.qkv.weight.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tri.proj.weight.grad, ref.proj.weight.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tri.proj.bias.grad, ref.proj.bias.grad, rtol=5e-2, atol=5e-2)

    # Also verify proj_bias=None under autocast backward.
    x_nb = torch.randn(B, N, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    qkv_w = tri.qkv.weight.detach().clone().requires_grad_(True)
    proj_w = tri.proj.weight.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        y_nb = TritonLiteMLAFwdFunction.apply(x_nb, qkv_w, proj_w, None, H, C, eps)
    y_nb.sum().backward()
    assert x_nb.grad is not None and qkv_w.grad is not None and proj_w.grad is not None


@requires_cuda_triton
def test_triton_lite_mla_end_to_end_cuda():
    from diffusion.model.nets.fastlinear.modules.lite_mla import LiteMLA
    from diffusion.model.nets.fastlinear.modules.triton_lite_mla import TritonLiteMLA

    torch.manual_seed(20)
    B, N, H, C = 2, 32, 2, 32
    dim = H * C
    eps = 1e-5

    tri = TritonLiteMLA(dim=dim, num_heads=H, eps=eps).cuda()
    ref = LiteMLA(in_dim=dim, out_dim=dim, heads=H, dim=C, eps=eps).cuda()
    ref.fp32_attention = True
    with torch.no_grad():
        ref.qkv.weight.copy_(tri.qkv.weight)
        ref.proj.weight.copy_(tri.proj.weight)
        ref.proj.bias.copy_(tri.proj.bias)

    x_tri = torch.randn(B, N, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x_tri.detach().clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_tri = tri(x_tri)
        y_ref = ref(x_ref)

    torch.testing.assert_close(y_tri.float(), y_ref.float(), rtol=3e-2, atol=3e-2)

    grad_y = torch.randn_like(y_tri)
    y_tri.backward(grad_y)
    y_ref.backward(grad_y)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tri.qkv.weight.grad, ref.qkv.weight.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tri.proj.weight.grad, ref.proj.weight.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tri.proj.bias.grad, ref.proj.bias.grad, rtol=5e-2, atol=5e-2)
