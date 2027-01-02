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
import json
import logging
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import diffusion
from diffusion.model import builder
from diffusion.utils import logger as sana_logger
from tools import download

ROOT = Path(__file__).resolve().parents[1]


class _Tokenizer:
    def encode(self, text):
        return text.split()

    def __call__(self, text, max_length, **_kwargs):
        input_ids = torch.ones(len(text) if isinstance(text, list) else 1, max_length)
        tokens = SimpleNamespace(input_ids=input_ids, attention_mask=input_ids)
        tokens.to = lambda *_a, **_k: tokens
        return tokens


class _Model(torch.nn.Module):
    def forward_with_dpmsolver(self):
        pass


@pytest.mark.parametrize("script", ["inference", "inference_dpg", "inference_image_reward"])
@pytest.mark.parametrize(
    "key, selections, expected",
    [
        ("cfg_scale", "[3.0, 4.5]", [(2, 3.0, "classifier-free"), (2, 4.5, "classifier-free")]),
        ("step", "[3, 5]", [(3, 4.5, "classifier-free"), (5, 4.5, "classifier-free")]),
        ("pag_scale", "[1.0, 2.0]", [(2, 4.5, "classifier-free"), (2, 4.5, "classifier-free_PAG")]),
    ],
)
def test_ablation_runs_every_selection(monkeypatch, tmp_path, script, key, selections, expected):
    runs = []

    class Solver:
        def __init__(self, _model, guidance_type, cfg_scale, **_kwargs):
            self.guidance = (cfg_scale, guidance_type)

        def sample(self, latents, steps, **_kwargs):
            assert isinstance(steps, int)
            runs.append((steps, *self.guidance))
            return latents

    def text_encoder(input_ids, _attention_mask):
        return (torch.zeros(*input_ids.shape, 4),)

    monkeypatch.setattr(diffusion, "DPMS", Solver)
    monkeypatch.setattr(builder, "get_vae", lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setattr(builder, "get_tokenizer_and_text_encoder", lambda *_a, **_k: (_Tokenizer(), text_encoder))
    monkeypatch.setattr(builder, "build_model", lambda *_a, **_k: _Model())
    monkeypatch.setattr(builder, "vae_decode", lambda _vae_type, _vae, latents: latents[:, :3].float())
    monkeypatch.setattr(download, "find_model", lambda _path: {"state_dict": {}})
    monkeypatch.setattr(sana_logger, "get_root_logger", lambda *_a, **_k: logging.getLogger("sana-test"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(ROOT)

    json_file = tmp_path / "prompts.json"
    json_file.write_text(json.dumps({"cat": {"prompt": "a cat"}}))
    argv = [f"scripts/{script}.py", "--config=configs/sana_config/1024ms/Sana_1600M_img1024.yaml"]
    argv += [f"--model_path={tmp_path}/checkpoints/model.pth", f"--json_file={json_file}"]
    argv += ["--sampling_algo=flow_dpm-solver", "--if_save_dirname=true"]
    argv += [f"--ablation_key={key}", f"--ablation_selections={selections}"]
    argv += [] if key == "step" else ["--step=2"]
    argv += ["--n_samples=1"] if script == "inference_dpg" else []
    argv += ["--sample_per_prompt=1"] if script == "inference_image_reward" else []
    monkeypatch.setattr(sys, "argv", argv)
    with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(torch.is_grad_enabled()):
        runpy.run_path(str(ROOT / argv[0]), run_name="__main__")

    assert runs == expected
    saved = {path.read_text() for path in (tmp_path / "metrics").iterdir()}
    assert saved == {path.name for path in (tmp_path / "vis").iterdir()}
    assert len(saved) == len(expected)
