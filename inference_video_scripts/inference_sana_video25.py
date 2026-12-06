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

"""Text to video with synchronized audio using SANA-Video 2.5.

python inference_video_scripts/inference_sana_video25.py \
    --config configs/sana_video25/SanaVideo25_768p.yaml \
    --prompt "A street drummer plays a fast rhythm on plastic buckets at a busy crossing"

Add --fewstep for the few-step LoRA (8 steps by default, or --steps 4, no guidance).
"""

import argparse
import gc
import os
import os.path as osp

import pyrallis
import torch
from accelerate import init_empty_weights
from safetensors import safe_open

from diffusion.data.datasets.video.sana_av_data import save_av_clip
from diffusion.model.audio_vae import StereoAudioVAE
from diffusion.model.builder import get_vae, vae_decode
from diffusion.model.nets.sana_video25 import (
    SanaVideo25,
    add_lora,
    apply_fewstep_lora,
    enable_fewstep,
    load_fewstep_lora,
    load_weights,
    merge_lora,
)
from diffusion.model.qwen.qwen3_vl_text import Qwen3VLTextEncoder
from diffusion.scheduler.sana_video25_sampler import (
    AVSamplerConfig,
    FewStepSamplerConfig,
    initial_noise,
    sample_av,
    sample_av_fewstep,
)
from diffusion.utils.av_prompt import REWRITERS, PromptRewriter, format_av_prompt
from diffusion.utils.config import SanaVideo25Config


def empty_cache():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/sana_video25/SanaVideo25_768p.yaml")
    parser.add_argument("--model_path", default=None, help="Overrides model.load_from in the config.")
    parser.add_argument("--lora_path", default=None, help="LoRA weights saved by train_sana_video25.py.")
    parser.add_argument(
        "--fewstep", action="store_true", help="Apply the few-step LoRA (model.fewstep_lora) and sample without CFG."
    )
    parser.add_argument("--fewstep_lora", default=None, help="Overrides model.fewstep_lora in the config.")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--txt_file", default=None, help="One prompt per line.")
    parser.add_argument(
        "--prompt_mode",
        choices=["rewrite", "fast"],
        default="rewrite",
        help="rewrite: expand prompts into the structured audio-video format with an LLM; fast: use them as given.",
    )
    parser.add_argument(
        "--rewriter",
        default="small",
        help=f"Prompt rewriter: {', '.join(f'{k} ({v})' for k, v in REWRITERS.items())}, or a Hugging Face model id.",
    )
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--duration", type=int, default=5, help="Seconds.")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--steps", type=int, default=None, help=f"Default {AVSamplerConfig.steps}, or 8 with --fewstep (8 or 4)."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", default="output/sana_video25_samples")
    args = parser.parse_args()

    config = pyrallis.parse(config_class=SanaVideo25Config, config_path=args.config, args=[])
    device = torch.device("cuda")
    prompts = [args.prompt] if args.prompt else [line.strip() for line in open(args.txt_file) if line.strip()]
    os.makedirs(args.work_dir, exist_ok=True)

    # 1. Prompts.
    if args.prompt_mode == "rewrite":
        rewriter = PromptRewriter(REWRITERS.get(args.rewriter, args.rewriter), device=device)
        prompts = rewriter(prompts, duration=args.duration)
        del rewriter
        empty_cache()
    else:
        prompts = [format_av_prompt(prompt) for prompt in prompts]

    # 2. Text features.
    text_encoder = Qwen3VLTextEncoder(config.model.text_encoder, max_length=config.model.text_max_length, device=device)
    null_text, null_mask = text_encoder("")  # unused by the few-step model, which needs no guidance
    features = []
    for prompt in prompts:
        if text_encoder.num_tokens(prompt) > config.model.text_max_length:
            print(f"Warning: prompt is truncated to {config.model.text_max_length} tokens: {prompt[:80]}...")
        features.append(text_encoder(prompt))
    del text_encoder
    empty_cache()

    # 3. Joint denoising.
    with init_empty_weights():
        model = SanaVideo25()
    state = load_weights(args.model_path or config.model.load_from)
    if args.fewstep:
        enable_fewstep(model)
        if "video.delta_embedder.mlp.0.weight" not in state:  # base model: apply the few-step LoRA
            lora, meta = load_fewstep_lora(args.fewstep_lora or config.model.fewstep_lora)
            apply_fewstep_lora(state, lora, meta, device=device)
            del lora
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if args.lora_path:
        with safe_open(args.lora_path, "pt") as f:
            meta, lora = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
        add_lora(model, int(meta["rank"]), float(meta["alpha"]))
        result = model.load_state_dict(lora, strict=False)
        missing = [k for k in result.missing_keys if ".lora_" in k]
        assert not missing and not result.unexpected_keys, "LoRA weights do not match the model."
        merge_lora(model)
    model = model.to(device, torch.bfloat16).eval()

    latent_shape = (1, 128, args.duration * args.fps // 8 + 1, args.height // 32, args.width // 32)
    audio_shape = (1, args.duration * 40, 64)
    latents = []
    for text, text_mask in features:
        video, audio = initial_noise(latent_shape, audio_shape, args.seed, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.fewstep:
                fewstep_cfg = FewStepSamplerConfig(steps=args.steps or 8)
                video, audio = sample_av_fewstep(model, video, audio, text, text_mask, args.fps, fewstep_cfg, args.seed)
                latents.append((video.cpu(), audio.cpu()))
                continue
            video, audio = sample_av(
                model,
                video,
                audio,
                text,
                text_mask,
                null_text,
                null_mask,
                args.fps,
                AVSamplerConfig(steps=args.steps or AVSamplerConfig.steps),
                args.seed,
            )
        latents.append((video.cpu(), audio.cpu()))
    del model
    empty_cache()

    # 4. Decode and save.
    sample_rate = StereoAudioVAE.sample_rate
    audio_vae = StereoAudioVAE.from_pretrained(config.model.audio_vae, device=device)
    waveforms = [audio_vae.decode(audio.to(device), args.duration * sample_rate)[0].cpu() for _, audio in latents]
    del audio_vae
    empty_cache()
    config.vae.use_causal_encode = False  # Decoding needs the full VAE.
    vae = get_vae(config.vae.vae_type, config.vae.vae_pretrained, device, torch.bfloat16, config=config.vae)
    for index, ((video, _), waveform, prompt) in enumerate(zip(latents, waveforms, prompts)):
        with torch.no_grad():
            frames = vae_decode(config.vae.vae_type, vae, video.to(device, torch.bfloat16))[0]
        # The VAE returns duration * fps + 1 frames; the last one closes the interval.
        frames = frames[:, :-1].float().add(1).div(2).clamp(0, 1).mul(255).byte().permute(1, 2, 3, 0).cpu()
        name = osp.join(args.work_dir, f"{index:04d}_seed{args.seed}")
        save_av_clip(f"{name}.mp4", frames.numpy(), waveform.numpy(), args.fps, sample_rate)
        with open(f"{name}.txt", "w") as f:
            f.write(prompt + "\n")
        print(f"Saved {name}.mp4")


if __name__ == "__main__":
    main()
