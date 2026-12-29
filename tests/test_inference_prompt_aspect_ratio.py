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
from PIL import Image

from diffusion.model import builder
from diffusion.utils import logger as sana_logger
from tools import download

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    ("scripts/inference.py", "configs/sana_config/1024ms/Sana_1600M_img1024.yaml"),
    (
        "scripts/inference_sana_sprint.py",
        "configs/sana_sprint_config/1024ms/SanaSprint_1600M_1024px_allqknorm_bf16_scm_ladd.yaml",
    ),
]
STEPS = 2


class _Tokenizer:
    def encode(self, text):
        return text.split()

    def __call__(self, text, max_length, **_kwargs):
        input_ids = torch.ones(len(text) if isinstance(text, list) else 1, max_length)
        tokens = SimpleNamespace(input_ids=input_ids, attention_mask=input_ids)
        tokens.to = lambda *_a, **_k: tokens
        return tokens


@pytest.fixture(params=SCRIPTS, ids=lambda param: Path(param[0]).stem)
def run_script(request, monkeypatch, tmp_path):
    script, config = request.param

    def run(prompts):
        model_inputs = []

        class Model(torch.nn.Module):
            def forward(self, latents, *_args, **_kwargs):
                model_inputs.append(latents.clone())
                return torch.zeros_like(latents)

        def vae_decode(_vae_type, _vae, latents):
            return latents[:, :3].float().repeat_interleave(32, dim=2).repeat_interleave(32, dim=3)

        def text_encoder(input_ids, _attention_mask):
            return (torch.zeros(*input_ids.shape, 4),)

        monkeypatch.setattr(builder, "get_vae", lambda *_a, **_k: torch.nn.Identity())
        monkeypatch.setattr(builder, "get_tokenizer_and_text_encoder", lambda *_a, **_k: (_Tokenizer(), text_encoder))
        monkeypatch.setattr(builder, "build_model", lambda *_a, **_k: Model())
        monkeypatch.setattr(builder, "vae_decode", vae_decode)
        monkeypatch.setattr(download, "find_model", lambda _path: {"state_dict": {}})
        monkeypatch.setattr(sana_logger, "get_root_logger", lambda *_a, **_k: logging.getLogger("sana-test"))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.chdir(ROOT)

        txt_file = tmp_path / "prompts.txt"
        txt_file.write_text("\n".join(prompts))
        argv = [script, f"--config={config}", "--model_path=output/checkpoints/model.pth"]
        argv += [f"--txt_file={txt_file}", f"--work_dir={tmp_path}", f"--step={STEPS}"]
        monkeypatch.setattr(sys, "argv", argv)
        with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(torch.is_grad_enabled()):
            runpy.run_path(str(ROOT / script), run_name="__main__")
        return model_inputs, {path.stem: path for path in tmp_path.rglob("*.jpg")}

    return run


def test_aspect_ratio_in_prompt_sets_image_size(run_script):
    _, images = run_script(["a cat --ar 9:16", "a dog --ar 16:9", "a fox"])

    sizes = {name: Image.open(path).size for name, path in images.items()}
    assert sizes == {"a cat": (1344, 768), "a dog": (768, 1344), "a fox": (1024, 1024)}


def test_skipping_existing_image_keeps_noise_of_next_prompt(run_script):
    prompts = ["a cat --ar 9:16", "a fox"]
    full_run, images = run_script(prompts)
    images["a fox"].unlink()
    resumed_run, _ = run_script(prompts)

    assert len(resumed_run) == STEPS
    assert torch.equal(resumed_run[0], full_run[STEPS])
