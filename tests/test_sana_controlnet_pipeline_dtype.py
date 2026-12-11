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
from types import SimpleNamespace

import torch
from PIL import Image

from app import sana_controlnet_pipeline
from app.sana_controlnet_pipeline import SanaControlNetPipeline

SEQ_LEN = 4
LATENT_DIM = 4
DOWNSAMPLE = 8


class _Tokenizer:
    def __call__(self, text, **_kwargs):
        texts = text if isinstance(text, list) else [text]
        input_ids = torch.zeros(len(texts), SEQ_LEN)
        tokens = SimpleNamespace(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
        tokens.to = lambda *_a, **_k: tokens
        return tokens


def _text_encoder(input_ids, _attention_mask):
    return (input_ids[..., None].expand(-1, -1, 3).clone(),)


class _VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, LATENT_DIM, kernel_size=DOWNSAMPLE, stride=DOWNSAMPLE)
        self.config = SimpleNamespace(scaling_factor=1.0)

    def encode(self, x):
        return (self.conv(x),)


def _make_pipeline(weight_dtype, vae_dtype, control_dtypes):
    def model(latents, _timestep, _prompt_embeds, data_info=None, **_kwargs):
        control_dtypes.append(data_info["control_signal"].dtype)
        return torch.zeros_like(latents)

    pipe = SanaControlNetPipeline.__new__(SanaControlNetPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.config = pipe.args = SimpleNamespace(
        vae=SimpleNamespace(
            vae_downsample_rate=DOWNSAMPLE,
            vae_latent_dim=LATENT_DIM,
            vae_type="AutoencoderDC",
            sample_posterior=False,
        ),
        model=SimpleNamespace(attn_type="linear"),
        text_encoder=SimpleNamespace(chi_prompt=None, model_max_length=SEQ_LEN),
    )
    pipe.device = torch.device("cpu")
    pipe.weight_dtype = weight_dtype
    pipe.vae_dtype = vae_dtype
    pipe.vae = _VAE().to(vae_dtype)
    pipe.tokenizer, pipe.text_encoder, pipe.model = _Tokenizer(), _text_encoder, model
    pipe.null_caption_embs = _text_encoder(_Tokenizer()("").input_ids, None)[0]
    pipe.base_ratios = {"1.0": [64, 64]}
    pipe.image_size = 64
    pipe.max_sequence_length = SEQ_LEN
    pipe.vis_sampler = "flow_euler"
    pipe.flow_shift = 3.0
    pipe.guidance_type = "classifier-free"
    pipe.blend_alpha = 0.0
    return pipe


def test_control_signal_is_encoded_in_vae_dtype(monkeypatch):
    monkeypatch.setattr(sana_controlnet_pipeline, "get_scribble_map", lambda input_image, **_kwargs: input_image)
    monkeypatch.setattr(
        sana_controlnet_pipeline,
        "vae_decode",
        lambda _vae_type, _vae, sample: torch.zeros(sample.shape[0], 3, 64, 64, dtype=sample.dtype),
    )

    control_dtypes = []
    pipe = _make_pipeline(torch.bfloat16, torch.float32, control_dtypes)
    sample = pipe(
        prompt="a cat",
        ref_image=Image.new("RGB", (64, 64), color=(255, 255, 255)),
        num_inference_steps=1,
    )

    assert sample.shape == (1, 3, 64, 64)
    assert control_dtypes == [torch.bfloat16]
