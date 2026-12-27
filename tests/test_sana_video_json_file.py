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
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import accelerate
import torch
from transformers import BatchEncoding

from diffusion.model import builder
from tools import download

ROOT = Path(__file__).resolve().parents[1]


def test_json_file_uses_the_prompt_of_each_entry(monkeypatch, tmp_path):
    encoded = []

    def tokenizer(text, max_length, **_kwargs):
        encoded.append(text)
        ids = torch.ones(1, max_length, dtype=torch.long)
        return BatchEncoding({"input_ids": ids, "attention_mask": ids})

    def text_encoder(input_ids, _attention_mask):
        return (torch.zeros(*input_ids.shape, 3),)

    class Model(torch.nn.Module):
        def forward(self, latents, *_args, **_kwargs):
            return torch.zeros_like(latents)

    accelerator = SimpleNamespace(device=torch.device("cpu"), prepare=lambda *objects: objects)
    monkeypatch.setattr(accelerate, "Accelerator", lambda **_kwargs: accelerator)
    monkeypatch.setattr(os, "umask", lambda _mask: 0)
    monkeypatch.setattr(download, "find_model", lambda _path: {"state_dict": {}})
    monkeypatch.setattr(builder, "get_vae", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(builder, "vae_decode", lambda _type, _vae, latents: latents[:, :3])
    monkeypatch.setattr(builder, "get_tokenizer_and_text_encoder", lambda **_kwargs: (tokenizer, text_encoder))
    monkeypatch.setattr(builder, "build_model", lambda *_args, **_kwargs: Model())

    json_file = tmp_path / "prompts.json"
    json_file.write_text(json.dumps({"clip-001": {"prompt": "a red fox"}, "clip-002": {"prompt": "a blue whale"}}))
    argv = [
        "inference_sana_video.py",
        f"--config={ROOT}/configs/sana_video_config/Sana_2000M_256px_AdamW_fsdp.yaml",
        f"--json_file={json_file}",
        f"--work_dir={tmp_path}",
        "--text_encoder.chi_prompt=[]",
        "--negative_prompt=None",
        "--motion_score=-1",
        "--sampling_algo=flow_euler",
        "--step=1",
        "--num_frames=1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with torch.no_grad():  # the script turns gradients off globally, this restores them
        runpy.run_path(str(ROOT / "inference_video_scripts/inference_sana_video.py"), run_name="__main__")

    assert encoded == ["", ["a red fox"], ["a blue whale"]]
    assert sorted(path.name for path in tmp_path.rglob("*.mp4")) == ["000. clip-001.mp4", "001. clip-002.mp4"]
