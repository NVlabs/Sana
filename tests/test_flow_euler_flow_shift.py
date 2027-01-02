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
import logging
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from app import sana_pipeline
from diffusion.model import builder
from diffusion.utils import logger as sana_logger
from tools import download

ROOT = Path(__file__).resolve().parents[1]
STEPS = 4


class _Tokenizer:
    def encode(self, text):
        return text.split()

    def __call__(self, text, max_length, **_kwargs):
        input_ids = torch.ones(len(text) if isinstance(text, list) else 1, max_length)
        tokens = SimpleNamespace(input_ids=input_ids, attention_mask=input_ids)
        tokens.to = lambda *_a, **_k: tokens
        return tokens


def _text_encoder(input_ids, _attention_mask):
    return (torch.zeros(*input_ids.shape, 4),)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.timesteps = []

    def forward(self, latents, timestep, *_args, **_kwargs):
        self.timesteps.append(timestep[0].item())
        return torch.zeros_like(latents)


def _expected_timesteps(flow_shift):
    scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
    scheduler.set_timesteps(STEPS)
    return scheduler.timesteps.tolist()


def _run_script(monkeypatch, tmp_path, model, flow_shift):
    monkeypatch.setattr(builder, "get_vae", lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setattr(builder, "get_tokenizer_and_text_encoder", lambda *_a, **_k: (_Tokenizer(), _text_encoder))
    monkeypatch.setattr(builder, "build_model", lambda *_a, **_k: model)
    monkeypatch.setattr(builder, "vae_decode", lambda _vae_type, _vae, latents: latents[:, :3].float())
    monkeypatch.setattr(download, "find_model", lambda _path: {"state_dict": {}})
    monkeypatch.setattr(sana_logger, "get_root_logger", lambda *_a, **_k: logging.getLogger("sana-test"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(ROOT)
    txt_file = tmp_path / "prompts.txt"
    txt_file.write_text("a cat")
    argv = ["scripts/inference.py", "--config=configs/sana_config/1024ms/Sana_1600M_img1024.yaml"]
    argv += ["--model_path=output/checkpoints/model.pth", f"--txt_file={txt_file}", f"--work_dir={tmp_path}"]
    argv += ["--sampling_algo=flow_euler", f"--step={STEPS}", f"--scheduler.flow_shift={flow_shift}"]
    monkeypatch.setattr(sys, "argv", argv)
    with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(torch.is_grad_enabled()):
        runpy.run_path(str(ROOT / argv[0]), run_name="__main__")


def _run_pipeline(monkeypatch, _tmp_path, model, flow_shift):
    monkeypatch.setattr(sana_pipeline, "vae_decode", lambda _vae_type, _vae, sample: sample)
    pipe = sana_pipeline.SanaPipeline.__new__(sana_pipeline.SanaPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.config = pipe.args = SimpleNamespace(
        vae=SimpleNamespace(vae_downsample_rate=8, vae_latent_dim=4, vae_type="stub"),
        model=SimpleNamespace(attn_type="linear"),
        text_encoder=SimpleNamespace(chi_prompt=None, model_max_length=4),
    )
    pipe.device = torch.device("cpu")
    pipe.weight_dtype = pipe.vae_dtype = torch.float32
    pipe.tokenizer, pipe.text_encoder, pipe.model, pipe.vae = _Tokenizer(), _text_encoder, model, None
    pipe.base_ratios = {"1.0": [64, 64]}
    pipe.vis_sampler, pipe.flow_shift, pipe.guidance_type = "flow_euler", flow_shift, "classifier-free"
    pipe.image_size, pipe.max_sequence_length = 64, 4
    pipe.null_caption_embs = torch.zeros(1, 4, 4)
    pipe(prompt="a cat", height=64, width=64, num_inference_steps=STEPS, use_resolution_binning=False)


@pytest.mark.parametrize("flow_shift", [3.0, 6.0])
@pytest.mark.parametrize("run", [_run_script, _run_pipeline])
def test_flow_euler_uses_the_configured_flow_shift(monkeypatch, tmp_path, run, flow_shift):
    model = _Model()

    run(monkeypatch, tmp_path, model, flow_shift)

    assert model.timesteps == pytest.approx(_expected_timesteps(flow_shift))
