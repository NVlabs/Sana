# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dpm_solver_module():
    """Import ``diffusion.model.dpm_solver`` without requiring optional GPU packages such as ``fla``."""
    try:
        from diffusion.model import dpm_solver as module

        return module
    except ModuleNotFoundError:
        pass

    stub_names = [
        "diffusion",
        "diffusion.guiders",
        "diffusion.guiders.adaptive_projected_guidance",
        "diffusion.model",
        "diffusion.model.nets",
        "diffusion.model.nets.sana_blocks",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for pkg_name in ["diffusion", "diffusion.guiders", "diffusion.model", "diffusion.model.nets"]:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(REPO_ROOT / Path(*pkg_name.split(".")))]
            sys.modules[pkg_name] = pkg

        apg_path = REPO_ROOT / "diffusion" / "guiders" / "adaptive_projected_guidance.py"
        apg_spec = importlib.util.spec_from_file_location("diffusion.guiders.adaptive_projected_guidance", apg_path)
        apg_module = importlib.util.module_from_spec(apg_spec)
        sys.modules["diffusion.guiders.adaptive_projected_guidance"] = apg_module
        apg_spec.loader.exec_module(apg_module)

        sana_blocks_stub = types.ModuleType("diffusion.model.nets.sana_blocks")
        for attr in (
            "PAGCFGIdentitySelfAttnProcessorLiteLA",
            "PAGIdentitySelfAttnProcessorLiteLA",
            "SelfAttnProcessorLiteLA",
            "SelfAttnProcessorLiteLAReLURope",
        ):
            setattr(sana_blocks_stub, attr, type(attr, (), {}))
        sys.modules["diffusion.model.nets.sana_blocks"] = sana_blocks_stub

        dpm_path = REPO_ROOT / "diffusion" / "model" / "dpm_solver.py"
        dpm_spec = importlib.util.spec_from_file_location("diffusion.model.dpm_solver", dpm_path)
        dpm_module = importlib.util.module_from_spec(dpm_spec)
        dpm_spec.loader.exec_module(dpm_module)
        return dpm_module
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


dpm_solver_mod = _load_dpm_solver_module()
DPM_Solver = dpm_solver_mod.DPM_Solver
NoiseScheduleFlow = dpm_solver_mod.NoiseScheduleFlow
NoiseScheduleVP = dpm_solver_mod.NoiseScheduleVP
model_wrapper = dpm_solver_mod.model_wrapper


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    ]
)
def device(request):
    return torch.device(request.param)


def _make_flow_solver(velocity_fn):
    noise_schedule = NoiseScheduleFlow(schedule="discrete_flow")
    model_fn = model_wrapper(
        velocity_fn,
        noise_schedule,
        model_type="flow",
        guidance_type="uncond",
    )
    return DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++")


def test_sample_mask_exists_and_matches_inpaint_pipeline_signature():
    assert hasattr(DPM_Solver, "sample_mask"), "DPM_Solver.sample_mask is missing (GitHub Issue #356)"

    sample_sig = inspect.signature(DPM_Solver.sample)
    sample_mask_sig = inspect.signature(DPM_Solver.sample_mask)

    for name, param in sample_sig.parameters.items():
        assert name in sample_mask_sig.parameters, f"sample_mask missing parameter {name!r} from sample()"
        assert sample_mask_sig.parameters[name].default == param.default

    for required in ("img_latent", "latent_mask"):
        assert required in sample_mask_sig.parameters
    assert "generator" in sample_mask_sig.parameters
    assert sample_mask_sig.parameters["generator"].default is None

    # Verify the exact call site in app/sana_pipeline_inpaint.py binds cleanly.
    pipeline_path = REPO_ROOT / "app" / "sana_pipeline_inpaint.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sample_mask"
    ]
    assert len(calls) == 1
    call_kwargs = {kw.arg: object() for kw in calls[0].keywords if kw.arg is not None}
    assert {"x", "img_latent", "latent_mask", "steps", "order", "skip_type", "method", "flow_shift"} <= set(call_kwargs)
    sample_mask_sig.bind_partial(object(), **call_kwargs)


def test_sample_mask_preserves_unmasked_and_inpaints_masked_region(device, monkeypatch):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(0)
    shape = (1, 4, 8, 8)
    noise = torch.randn(shape, generator=gen).to(device)
    img_latent = torch.randn(shape, generator=gen).to(device) * 2.0 + 1.0
    x_target = torch.randn(shape, generator=gen).to(device) * 2.0 - 1.5

    # Mask polarity: 1 = region to inpaint (right half), 0 = region to preserve (left half).
    latent_mask = torch.zeros(shape, device=device)
    latent_mask[..., 4:] = 1.0

    def velocity_fn(x, _t_input):
        return noise - x_target

    solver = _make_flow_solver(velocity_fn)
    noise_orig = noise.clone()
    img_latent_orig = img_latent.clone()
    mask_orig = latent_mask.clone()

    sample = solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=latent_mask,
        steps=20,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )

    assert sample.shape == shape
    assert solver.correcting_xt_fn is None
    torch.testing.assert_close(noise, noise_orig, rtol=0.0, atol=0.0)
    torch.testing.assert_close(img_latent, img_latent_orig, rtol=0.0, atol=0.0)
    torch.testing.assert_close(latent_mask, mask_orig, rtol=0.0, atol=0.0)

    # Preserved region (latent_mask == 0) recovers img_latent accurately.
    torch.testing.assert_close(sample[..., :4], img_latent[..., :4], rtol=1e-5, atol=1e-5)

    # Inpainted region (latent_mask == 1) converges to x_target (and exact flow ODE solution).
    t_init = solver.get_time_steps(
        skip_type="time_uniform_flow", t_T=1.0, t_0=1.0 / 1000, N=20, device=device, shift=3.0
    )[0]
    expected_inpaint = x_target[..., 4:] + (1.0 - t_init) * (noise[..., 4:] - x_target[..., 4:])
    torch.testing.assert_close(sample[..., 4:], expected_inpaint, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sample[..., 4:], x_target[..., 4:], rtol=1e-2, atol=5e-3)

    # Inpainted region must be independent of img_latent inside the masked region.
    img_latent_perturbed = img_latent.clone()
    img_latent_perturbed[..., 4:] += 100.0
    sample_perturbed = solver.sample_mask(
        x=noise,
        img_latent=img_latent_perturbed,
        latent_mask=latent_mask,
        steps=20,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )
    torch.testing.assert_close(sample_perturbed, sample, rtol=1e-6, atol=1e-6)


def test_sample_mask_injects_noised_img_latent_during_intermediate_steps(device, monkeypatch):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(7)
    shape = (1, 4, 6, 6)
    noise = torch.randn(shape, generator=gen).to(device)
    img_latent = torch.randn(shape, generator=gen).to(device)
    x_target = torch.randn(shape, generator=gen).to(device)

    latent_mask = torch.zeros(shape, device=device)
    latent_mask[..., 3:] = 1.0

    observed = []

    def velocity_fn(x, t_input):
        t_cont = t_input[0] / 1000.0
        observed.append((x.detach().clone(), t_cont.item()))
        return noise - x_target

    solver = _make_flow_solver(velocity_fn)
    solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=latent_mask,
        steps=8,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )

    assert len(observed) == 8
    for x_step, t_val in observed:
        expected_known = (1.0 - t_val) * img_latent[..., :3] + t_val * noise[..., :3]
        torch.testing.assert_close(x_step[..., :3], expected_known, rtol=1e-5, atol=1e-5)


def test_sample_mask_boundary_masks(device, monkeypatch):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(11)
    shape = (1, 4, 6, 6)
    noise = torch.randn(shape, generator=gen).to(device)
    img_latent = torch.randn(shape, generator=gen).to(device)
    x_target = torch.randn(shape, generator=gen).to(device)

    solver = _make_flow_solver(lambda _x, _t: noise - x_target)

    # All-preserve mask (zeros) recovers img_latent exactly.
    all_preserve = torch.zeros(shape, device=device)
    preserved = solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=all_preserve,
        steps=10,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )
    torch.testing.assert_close(preserved, img_latent, rtol=1e-6, atol=1e-6)

    # All-inpaint mask (ones) matches DPM_Solver.sample() exactly.
    all_inpaint = torch.ones(shape, device=device)
    inpainted = solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=all_inpaint,
        steps=10,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )
    baseline = solver.sample(
        x=noise,
        steps=10,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
    )
    torch.testing.assert_close(inpainted, baseline, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_sample_mask_orders_and_return_intermediate(device, monkeypatch, order):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(21 + order)
    shape = (1, 4, 6, 6)
    noise = torch.randn(shape, generator=gen).to(device)
    img_latent = torch.randn(shape, generator=gen).to(device)
    x_target = torch.randn(shape, generator=gen).to(device)

    latent_mask = torch.zeros(shape, device=device)
    latent_mask[..., 3:] = 1.0

    # Exact linear-flow vector field mapping any (x, t) straight to x_target at t = 0.
    def velocity_fn(x, t_input):
        t = (t_input / 1000.0).reshape(-1, 1, 1, 1)
        return (x - x_target) / t

    solver = _make_flow_solver(velocity_fn)
    steps = 10
    sample, intermediates = solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=latent_mask,
        steps=steps,
        order=order,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
        return_intermediate=True,
    )

    assert len(intermediates) == steps + 1
    torch.testing.assert_close(intermediates[-1], sample, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sample[..., :3], img_latent[..., :3], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sample[..., 3:], x_target[..., 3:], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("denoise_to_zero", [False, True])
def test_sample_mask_time_uniform_and_denoise_to_zero(device, monkeypatch, denoise_to_zero):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(33)
    shape = (1, 4, 4, 4)
    noise = torch.randn(shape, generator=gen).to(device)
    img_latent = torch.randn(shape, generator=gen).to(device)
    x_target = torch.randn(shape, generator=gen).to(device)
    latent_mask = torch.zeros(shape, device=device)
    latent_mask[..., 2:] = 1.0

    # NoiseScheduleFlow has alpha(1.0) == 0, so time_uniform requires t_start < 1.0.
    t_start = 0.999
    solver = _make_flow_solver(lambda _x, _t: noise - x_target)
    sample = solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=latent_mask,
        steps=10,
        t_start=t_start,
        order=2,
        skip_type="time_uniform",
        method="multistep",
        denoise_to_zero=denoise_to_zero,
        generator=torch.Generator(device="cpu").manual_seed(42),
    )

    torch.testing.assert_close(sample[..., :2], img_latent[..., :2], rtol=1e-5, atol=1e-5)
    tol = 5e-3
    torch.testing.assert_close(sample[..., 2:], x_target[..., 2:], rtol=1e-2, atol=tol)


@pytest.mark.parametrize("method", ["multistep", "singlestep", "singlestep_fixed"])
def test_sample_mask_vp_schedule_and_methods(device, monkeypatch, method):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(55)
    shape = (1, 4, 4, 4)
    noise = torch.randn(shape, generator=gen).to(device)
    img_latent = torch.randn(shape, generator=gen).to(device)
    x_target = torch.randn(shape, generator=gen).to(device)
    latent_mask = torch.zeros(shape, device=device)
    latent_mask[..., 2:] = 1.0

    noise_schedule = NoiseScheduleVP(schedule="linear")
    model_fn = model_wrapper(
        lambda _x, _t: x_target,
        noise_schedule,
        model_type="x_start",
        guidance_type="uncond",
    )
    solver = DPM_Solver(model_fn, noise_schedule, algorithm_type="dpmsolver++")

    sample = solver.sample_mask(
        x=noise,
        img_latent=img_latent,
        latent_mask=latent_mask,
        steps=6,
        order=2,
        skip_type="time_uniform",
        method=method,
        denoise_to_zero=True,
    )

    torch.testing.assert_close(sample[..., :2], img_latent[..., :2], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sample[..., 2:], x_target[..., 2:], rtol=1e-4, atol=1e-4)


def test_sample_mask_mixed_dtype_broadcast_and_generator_determinism(device, monkeypatch):
    monkeypatch.setenv("DPM_TQDM", "True")
    gen = torch.Generator(device="cpu").manual_seed(99)
    noise = torch.randn((2, 4, 4, 4), generator=gen, dtype=torch.float32).to(device)
    img_latent_bf16 = torch.randn((1, 4, 4, 4), generator=gen, dtype=torch.bfloat16).to(device)
    x_target = torch.randn((2, 4, 4, 4), generator=gen, dtype=torch.float32).to(device)
    latent_mask_1ch_bf16 = torch.zeros((1, 1, 4, 4), device=device, dtype=torch.bfloat16)
    latent_mask_1ch_bf16[..., 2:] = 1.0

    solver = _make_flow_solver(lambda _x, _t: noise - x_target)

    out1, inter1 = solver.sample_mask(
        x=noise,
        img_latent=img_latent_bf16,
        latent_mask=latent_mask_1ch_bf16,
        steps=6,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
        return_intermediate=True,
        generator=torch.Generator(device="cpu").manual_seed(1234),
    )
    out2, inter2 = solver.sample_mask(
        x=noise,
        img_latent=img_latent_bf16,
        latent_mask=latent_mask_1ch_bf16,
        steps=6,
        order=2,
        skip_type="time_uniform_flow",
        method="multistep",
        flow_shift=3.0,
        return_intermediate=True,
        generator=torch.Generator(device="cpu").manual_seed(1234),
    )

    assert out1.shape == (2, 4, 4, 4)
    assert out1.dtype == torch.float32
    torch.testing.assert_close(out1, out2, rtol=0.0, atol=0.0)
    for a, b in zip(inter1, inter2):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
    expected_known = img_latent_bf16.float().expand_as(noise)[..., :2]
    torch.testing.assert_close(out1[..., :2], expected_known, rtol=1e-5, atol=1e-5)
