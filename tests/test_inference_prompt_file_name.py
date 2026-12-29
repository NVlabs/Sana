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
from torchvision.utils import save_image

from diffusion.model import builder
from diffusion.utils import logger as sana_logger
from tools import download

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ["a cat on a sofa", "portrait of a woman, 85mm lens, f/1.8, soft light", "a red car"]
FILE_NAMES = ["a cat on a sofa", "portrait of a woman, 85mm lens, f_1.8, soft light", "a red car"]


class _Tokenizer:
    def encode(self, text):
        return text.split()

    def __call__(self, text, max_length, **_kwargs):
        input_ids = torch.ones(len(text) if isinstance(text, list) else 1, max_length)
        tokens = SimpleNamespace(input_ids=input_ids, attention_mask=input_ids)
        tokens.to = lambda *_a, **_k: tokens
        return tokens


class _Model(torch.nn.Module):
    def forward(self, latents, *_args, **_kwargs):
        return torch.zeros_like(latents)

    forward_with_dpmsolver = forward


@pytest.fixture
def run_script(monkeypatch):
    decoded = []

    def vae_decode(_vae_type, _vae, latents):
        decoded.append(len(latents))
        return latents[:, :3].float()

    def text_encoder(input_ids, _attention_mask):
        return (torch.zeros(*input_ids.shape, 4),)

    monkeypatch.setattr(builder, "get_vae", lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setattr(builder, "get_tokenizer_and_text_encoder", lambda *_a, **_k: (_Tokenizer(), text_encoder))
    monkeypatch.setattr(builder, "build_model", lambda *_a, **_k: _Model())
    monkeypatch.setattr(builder, "vae_encode", lambda _type, _vae, image, *_a: image[:, :, ::32, ::32])
    monkeypatch.setattr(builder, "vae_decode", vae_decode)
    monkeypatch.setattr(download, "find_model", lambda _path: {"state_dict": {}})
    monkeypatch.setattr(sana_logger, "get_root_logger", lambda *_a, **_k: logging.getLogger("sana-test"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(ROOT)

    def run(script, *args):
        decoded.clear()
        monkeypatch.setattr(sys, "argv", [script, "--model_path=output/checkpoints/model.pth", *args])
        with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(torch.is_grad_enabled()):
            runpy.run_path(str(ROOT / script), run_name="__main__")
        return sum(decoded)

    return run


@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize(
    "script, config",
    [
        ("scripts/inference.py", "configs/sana_config/1024ms/Sana_1600M_img1024.yaml"),
        (
            "scripts/inference_sana_sprint.py",
            "configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml",
        ),
    ],
)
def test_txt_prompt_with_slash_is_saved_and_resumed(run_script, tmp_path, script, config, bs):
    txt_file = tmp_path / "prompts.txt"
    txt_file.write_text("\n".join(PROMPTS))
    args = [f"--config={config}", f"--txt_file={txt_file}", f"--work_dir={tmp_path}", f"--bs={bs}", "--step=2"]

    assert run_script(script, *args) == len(PROMPTS)
    assert sorted(path.stem for path in tmp_path.rglob("*.jpg")) == sorted(FILE_NAMES)
    assert run_script(script, *args) == 0


def test_controlnet_prompt_with_slash_is_saved(run_script, tmp_path):
    control_map = tmp_path / "control.png"
    save_image(torch.zeros(3, 32, 32), control_map)
    json_file = tmp_path / "samples.json"
    json_file.write_text(json.dumps([{"prompt": p, "ref_controlmap_path": str(control_map)} for p in PROMPTS]))

    run_script(
        "tools/controlnet/inference_controlnet.py",
        "--config=configs/sana_controlnet_config/Sana_1600M_1024px_controlnet_bf16.yaml",
        f"--json_file={json_file}",
        f"--work_dir={tmp_path}",
        "--step=2",
    )

    assert sorted(path.stem for path in tmp_path.rglob("*.jpg")) == [f"{i}_{n}" for i, n in enumerate(FILE_NAMES)]
