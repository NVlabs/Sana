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

import math

import torch
from torch import nn

from .autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio


class StereoAudioVAE(nn.Module):
    """Frozen 32 kHz waveform VAE (40 latents/s per channel).

    The VAE is mono, so the left and right channels are encoded separately and
    packed into one 64-channel token per time step: ``[left_0..31, right_0..31]``.
    Latents are normalized with the per-channel statistics stored in the VAE config.
    """

    sample_rate = 32000
    hop_length = 800

    def __init__(self, vae: AutoencoderKLMiniMaxH3Audio):
        super().__init__()
        self.vae = vae.float().eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(vae.config.latents_mean, dtype=torch.float32)[None, :, None])
        self.register_buffer("std", torch.tensor(vae.config.latents_std, dtype=torch.float32)[None, :, None])

    @classmethod
    def from_pretrained(cls, path: str, subfolder: str = "audio_vae", device="cpu") -> "StereoAudioVAE":
        vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(path, subfolder=subfolder, torch_dtype=torch.float32)
        return cls(vae).to(device)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Stereo waveform (B, 2, S) at 32 kHz -> latents (B, ceil(S / 800), 64)."""
        b, _, n = waveform.shape
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            z = self.vae.encode(waveform.float().reshape(b * 2, 1, n)).latent_dist.mode()
            z = (z.float() - self.mean) / self.std
        return z.reshape(b, 2, 32, math.ceil(n / self.hop_length)).permute(0, 3, 1, 2).flatten(-2)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, num_samples: int = None) -> torch.Tensor:
        """Latents (B, T, 64) -> stereo waveform (B, 2, T * 800)."""
        b, t, _ = latents.shape
        z = latents.float().reshape(b, t, 2, 32).permute(0, 2, 3, 1).reshape(b * 2, 32, t)
        with torch.autocast(device_type=latents.device.type, enabled=False):
            waveform = self.vae.decode(z * self.std + self.mean).sample.reshape(b, 2, -1)
        return waveform[..., :num_samples].float()


__all__ = ["AutoencoderKLMiniMaxH3Audio", "StereoAudioVAE"]
