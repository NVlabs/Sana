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

import numpy as np
import torch
from accelerate import init_empty_weights

from diffusion.data.datasets.video.sana_av_data import SanaAVDataset, save_av_clip
from diffusion.model.nets.sana_video25 import (
    AudioTransformerConfig,
    SanaVideo25,
    SanaVideo25Model,
    SanaVideo25Vision,
    add_lora,
    apply_fewstep_lora,
    enable_fewstep,
    merge_lora,
)
from diffusion.scheduler.sana_video25_sampler import (
    AVSamplerConfig,
    FewStepSamplerConfig,
    initial_noise,
    sample_av,
    sample_av_fewstep,
)
from diffusion.utils.av_prompt import format_av_prompt, parse_av_prompt


def tiny_model():
    torch.manual_seed(0)
    video = SanaVideo25Vision(
        text_channels=64,
        text_group_channels=32,
        depth=4,
        hidden_size=128,
        num_heads=2,
        in_channels=8,
        caption_channels=128,
        linear_head_dim=64,
        softmax_head_dim=128,
        attn_res_block_size=2,
    )
    video.set_cross_attention_xformers(False)
    return SanaVideo25Model(
        video, AudioTransformerConfig(hidden_size=64, depth=4, num_heads=2, video_hidden_size=128, text_channels=64)
    )


def tiny_inputs():
    text, mask = torch.randn(1, 12, 64), torch.arange(12)[None] < 7
    return (torch.randn(1, 8, 3, 2, 4), torch.randn(1, 20, 64), text * mask[..., None], mask, torch.tensor([24.0]))


def test_released_architecture_size():
    with init_empty_weights():
        model = SanaVideo25()
    assert sum(p.numel() for p in model.parameters()) == 16_917_427_648
    add_lora(model, 32, 32)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 261_468_160


def test_lora_merge_preserves_outputs():
    model = tiny_model().eval()
    video, audio, text, mask, fps = tiny_inputs()
    sigma = torch.tensor([0.6])
    add_lora(model, rank=4, alpha=4)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_b" in name:
                parameter.normal_(0, 0.02)
        expected = model(video, audio, sigma, sigma, text, mask, fps)
        merge_lora(model)
        actual = model(video, audio, sigma, sigma, text, mask, fps)
    assert not any(".lora_" in name for name, _ in model.named_parameters())
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_sampler_returns_finite_latents():
    model = tiny_model().eval()
    _, _, text, mask, _ = tiny_inputs()
    video, audio = initial_noise((1, 8, 3, 2, 4), (1, 20, 64), seed=1, device="cpu")
    null_text, null_mask = torch.zeros_like(text), torch.arange(12)[None] < 2
    video, audio = sample_av(model, video, audio, text, mask, null_text, null_mask, 24, AVSamplerConfig(steps=3))
    assert video.shape == (1, 8, 3, 2, 4) and audio.shape == (1, 20, 64)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()


def test_fewstep_time_gap_starts_as_base_model():
    model = tiny_model().eval()
    video, audio, text, mask, fps = tiny_inputs()
    sigma = torch.tensor([0.7])
    with torch.no_grad():
        expected = model(video, audio, sigma, sigma, text, mask, fps)
        enable_fewstep(model)
        actual = model(video, audio, sigma, sigma, text, mask, fps, torch.zeros(1), torch.zeros(1))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


def test_fewstep_lora_matches_its_definition():
    model = tiny_model().eval()
    enable_fewstep(model)
    base = {k: v.clone() for k, v in model.state_dict().items() if "delta_embedder" not in k}
    name = "audio.blocks.0.attn.q"
    lora = {
        name + ".lora_a.weight": torch.randn(2, 64),
        name + ".lora_b.weight": torch.randn(64, 2),
        "audio.proj_out.bias.diff": torch.randn(64),
        "video.delta_embedder.mlp.2.bias": torch.randn(128),
    }
    added = '["video.delta_embedder.mlp.2.bias"]'
    meta = {"format": "sana_video25_fewstep_lora", "rank": "2", "alpha": "2", "added": added}
    state = apply_fewstep_lora(dict(base), lora, meta)
    expected = base[name + ".weight"] + lora[name + ".lora_b.weight"] @ lora[name + ".lora_a.weight"]
    torch.testing.assert_close(state[name + ".weight"], expected)
    bias = "audio.proj_out.bias"
    torch.testing.assert_close(state[bias], base[bias] + lora[bias + ".diff"])
    assert torch.equal(state["video.delta_embedder.mlp.2.bias"], lora["video.delta_embedder.mlp.2.bias"])


def test_fewstep_sampler_returns_finite_latents():
    model = tiny_model().eval()
    enable_fewstep(model)
    _, _, text, mask, _ = tiny_inputs()
    for steps in (8, 4):
        video, audio = initial_noise((1, 8, 3, 2, 4), (1, 20, 64), seed=1, device="cpu")
        video, audio = sample_av_fewstep(model, video, audio, text, mask, 24, FewStepSamplerConfig(steps=steps))
        assert video.shape == (1, 8, 3, 2, 4) and audio.shape == (1, 20, 64)
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()


def test_prompt_format():
    assert format_av_prompt("A dog barks.") == "integrated_multimodal_description: A dog barks."
    fields = parse_av_prompt(
        "integrated_multimodal_description: A dog barks. overall_soundscape: Wind. non_diegetic_music: N/A"
    )
    assert fields == {
        "integrated_multimodal_description": "A dog barks.",
        "overall_soundscape": "Wind.",
        "non_diegetic_music": "N/A",
    }
    assert format_av_prompt(fields).split("\n\n")[1] == "overall_soundscape: Wind."


def test_dataset_aligns_audio_with_video(tmp_path):
    fps, sample_rate = 24, 32000
    frames = np.zeros((3 * fps, 64, 96, 3), dtype=np.uint8)
    frames[fps:] = 255  # The picture turns white at one second.
    waveform = np.zeros((2, 3 * sample_rate), dtype=np.float32)
    waveform[:, sample_rate:] = 0.5 * np.sin(np.arange(2 * sample_rate) * 2 * np.pi * 440 / sample_rate)
    save_av_clip(tmp_path / "clip.mp4", frames, waveform, fps)
    (tmp_path / "meta.jsonl").write_text(
        json.dumps({"video": "clip.mp4", "prompt": "A white flash with a tone."}) + "\n"
    )

    item = SanaAVDataset(tmp_path / "meta.jsonl", num_frames=2 * fps + 1, fps=fps, height=64, width=96)[0]
    assert item["video"].shape == (3, 2 * fps + 1, 64, 96) and item["waveform"].shape == (2, 2 * sample_rate)
    brightness = item["video"].mean(dim=(0, 2, 3))
    audio_onset = int((item["waveform"].abs().mean(0) > 0.1).float().argmax()) / sample_rate
    assert (brightness > 0).float().argmax() == fps
    assert abs(audio_onset - 1.0) < 1 / fps
    assert item["prompt"] == "integrated_multimodal_description: A white flash with a tone."
