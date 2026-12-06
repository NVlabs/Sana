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

"""Joint video-audio sampler for SANA-Video 2.5.

Flow convention: ``x_sigma = (1 - sigma) * x0 + sigma * noise`` and the model predicts ``noise - x0``.
Both modalities share one denoising clock; each applies its own flow shift on top of it. Each step
re-noises the predicted clean latent (DDIM-style, ``eta``). Guidance uses one joint unconditional pass
(empty prompt for both streams), CFG rescale on video, and CFG only inside a sigma interval.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class AVSamplerConfig:
    steps: int = 30
    video_shift: float = 12.0
    audio_shift: float = 3.0
    video_cfg_high_noise: float = 3.0  # video CFG while video sigma > cfg_threshold
    video_cfg: float = 6.0
    cfg_threshold: float = 0.85
    audio_cfg: float = 7.0
    video_cfg_interval: tuple = (0.5, 1.0)  # CFG = 1 outside these sigma ranges
    audio_cfg_interval: tuple = (0.3, 1.0)
    video_cfg_rescale: float = 0.7
    eta: float = 0.6


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    return torch.where(sigma == 1, torch.ones_like(sigma), shift * sigma / (1 + (shift - 1) * sigma))


def initial_noise(video_shape, audio_shape, seed: int, device):
    """Independent, reproducible noise for both streams."""
    video_seed = int(seed) % 2**64
    audio_seed = (video_seed + 0x9E3779B97F4A7C15) % 2**64
    video = torch.randn(video_shape, device=device, generator=torch.Generator(device).manual_seed(video_seed))
    audio = torch.randn(audio_shape, device=device, generator=torch.Generator(device).manual_seed(audio_seed))
    return video, audio


def rescale_cfg(cond: torch.Tensor, guided: torch.Tensor, phi: float) -> torch.Tensor:
    dims = tuple(range(1, cond.ndim))
    ratio = cond.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
    return phi * (guided * ratio) + (1 - phi) * guided


@torch.no_grad()
def sample_av(model, video, audio, text, text_mask, null_text, null_mask, fps, cfg=AVSamplerConfig(), seed=0):
    """Denoise ``video`` (B, C, T, H, W) and ``audio`` (B, N, C) from pure noise. Returns clean latents."""
    device, batch = audio.device, audio.shape[0]
    clock = torch.linspace(1, 0, cfg.steps + 1, device=device)
    video_sigmas, audio_sigmas = shift_sigma(clock, cfg.video_shift), shift_sigma(clock, cfg.audio_shift)
    generator = torch.Generator(device).manual_seed(int(seed) + 7919)
    null_text, null_mask = null_text.expand_as(text), null_mask.expand_as(text_mask)
    fps = torch.full((batch,), float(fps), device=device)

    def in_range(sigma, interval):
        return interval[0] <= sigma <= interval[1]

    def step(x, velocity, s0, s1):
        x0, eps = x - s0 * velocity, x + (1 - s0) * velocity
        if s1 > 0:
            noise = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
            eps = math.sqrt(1 - cfg.eta**2) * eps + cfg.eta * noise
        return (1 - s1) * x0 + s1 * eps

    video, audio = video.float(), audio.float()
    for i in range(cfg.steps):
        sv, sa = float(video_sigmas[i]), float(audio_sigmas[i])
        wv = cfg.video_cfg_high_noise if sv > cfg.cfg_threshold else cfg.video_cfg
        wv = wv if in_range(sv, cfg.video_cfg_interval) else 1.0
        wa = cfg.audio_cfg if in_range(sa, cfg.audio_cfg_interval) else 1.0
        sigma_v, sigma_a = video_sigmas[i].expand(batch), audio_sigmas[i].expand(batch)

        v, a = model(video, audio, sigma_v, sigma_a, text, text_mask, fps)
        if wv != 1 or wa != 1:
            v_uncond, a_uncond = model(video, audio, sigma_v, sigma_a, null_text, null_mask, fps)
            if wv != 1:
                v = rescale_cfg(v, v_uncond + wv * (v - v_uncond), cfg.video_cfg_rescale)
            if wa != 1:
                a = a_uncond + wa * (a - a_uncond)
        video = step(video, v, sv, float(video_sigmas[i + 1]))
        audio = step(audio, a, sa, float(audio_sigmas[i + 1]))
    return video, audio


# ----------------------------------------------------------------------------- few-step sampling

# Video noise levels of the few-step model, sigma_k = shift_6(0.999 * (1 - k / steps)); the 4-step grid is every
# other point of the 8-step one. The model was distilled on exactly these points.
FEWSTEP_VIDEO_SIGMAS = {
    8: (0.9998332262, 0.9765623182, 0.9471688271, 0.9088703563, 0.8568977118, 0.7823363063, 0.6663702130, 0.4612543286),
    4: (0.9998332262, 0.9471688271, 0.8568977118, 0.6663702130),
}


@dataclass
class FewStepSamplerConfig:
    steps: int = 8  # 8 or 4
    audio_shift: float = 2.0
    # Video flow shift that places the audio noise level on the shared clock; it grows with the number of video
    # latent tokens (log-linear, then capped).
    shift_tokens: tuple = (4290, 41400)
    shift_range: tuple = (3.0, 22.141101)
    shift_max: float = 18.0


def fewstep_video_shift(tokens: int, cfg: FewStepSamplerConfig) -> float:
    (lo, hi), (a, b) = cfg.shift_tokens, cfg.shift_range
    ratio = min(1.0, max(0.0, (tokens - lo) / (hi - lo)))
    return min(math.exp(math.log(a) + (math.log(b) - math.log(a)) * ratio), cfg.shift_max)


@torch.no_grad()
def sample_av_fewstep(model, video, audio, text, text_mask, fps, cfg=FewStepSamplerConfig(), seed=0):
    """Few-step sampling without guidance. Each step predicts the clean latents (target sigma 0) and re-noises
    them to the next sigma with fresh noise; the last step returns the prediction. The audio sigma follows the
    video sigma on the shared training clock: unshift by the video flow shift, then shift by the audio one."""
    if cfg.steps not in FEWSTEP_VIDEO_SIGMAS:
        raise ValueError(f"The few-step model supports {sorted(FEWSTEP_VIDEO_SIGMAS)} steps.")
    device, batch = audio.device, audio.shape[0]
    video_shift = fewstep_video_shift(math.prod(video.shape[2:]), cfg)
    video_sigmas = torch.tensor(FEWSTEP_VIDEO_SIGMAS[cfg.steps] + (0.0,), dtype=torch.float64)
    audio_sigmas = shift_sigma(shift_sigma(video_sigmas, 1.0 / video_shift), cfg.audio_shift)
    video_sigmas, audio_sigmas = video_sigmas.float().to(device), audio_sigmas.float().to(device)
    generator = torch.Generator(device).manual_seed(int(seed) + 7919)
    fps = torch.full((batch,), float(fps), device=device)
    zero = torch.zeros(batch, device=device)
    video, audio = video.float(), audio.float()
    for i in range(cfg.steps):
        sv, sa = video_sigmas[i].expand(batch), audio_sigmas[i].expand(batch)
        v, a = model(video, audio, sv, sa, text, text_mask, fps, target_video_sigma=zero, target_audio_sigma=zero)
        video, audio = video - video_sigmas[i] * v, audio - audio_sigmas[i] * a
        if i < cfg.steps - 1:
            for x, sigma in ((video, video_sigmas[i + 1]), (audio, audio_sigmas[i + 1])):
                noise = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                x.mul_(1 - sigma).add_(sigma * noise)
    return video, audio
