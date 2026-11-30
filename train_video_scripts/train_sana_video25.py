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

"""LoRA fine-tuning of SANA-Video 2.5 on clips with audio.

torchrun --nproc_per_node=8 train_video_scripts/train_sana_video25.py \
    --config_path=configs/sana_video25/SanaVideo25_768p.yaml
"""

import os
import os.path as osp
import time
from functools import partial

import pyrallis
import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors.torch import save_file
from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler

from diffusion.data.datasets.video.sana_av_data import SanaAVDataset
from diffusion.model.audio_vae import StereoAudioVAE
from diffusion.model.builder import get_vae, vae_encode
from diffusion.model.nets.sana_video2_blocks import SanaVideo2Block
from diffusion.model.nets.sana_video25 import AudioBlock, SanaVideo25, add_lora, load_weights
from diffusion.model.qwen.qwen3_vl_text import Qwen3VLTextEncoder
from diffusion.scheduler.sana_video25_sampler import shift_sigma
from diffusion.utils.config import SanaVideo25Config
from diffusion.utils.logger import get_root_logger


def save_lora(model, path, config, rank):
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    ):
        state = model.state_dict()
    if rank == 0:
        lora = {k: v.contiguous() for k, v in state.items() if ".lora_" in k}
        metadata = {"rank": str(config.train.lora_rank), "alpha": str(config.train.lora_alpha)}
        save_file(lora, path, metadata=metadata)
    dist.barrier()


@pyrallis.wrap()
def main(config: SanaVideo25Config):
    dist.init_process_group("nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(config.train.seed + rank)
    os.makedirs(osp.join(config.work_dir, "checkpoints"), exist_ok=True)
    logger = get_root_logger(osp.join(config.work_dir, "train_log.log"))
    if rank == 0:
        logger.info(config)
        with open(osp.join(config.work_dir, "config.yaml"), "w") as f:
            pyrallis.dump(config, f, sort_keys=False)

    # Frozen encoders.
    text_encoder = Qwen3VLTextEncoder(config.model.text_encoder, max_length=config.model.text_max_length, device=device)
    null_text, null_mask = text_encoder("")
    vae = get_vae(config.vae.vae_type, config.vae.vae_pretrained, device, torch.bfloat16, config=config.vae)
    audio_vae = StereoAudioVAE.from_pretrained(config.model.audio_vae, device=device)

    # Rank 0 loads the pretrained weights; FSDP broadcasts them to the other ranks.
    with init_empty_weights():
        model = SanaVideo25()
    if rank == 0:
        model.load_state_dict(load_weights(config.model.load_from), strict=True, assign=True)
        model.float()
    add_lora(model, config.train.lora_rank, config.train.lora_alpha)
    if rank == 0:
        lora_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Trainable LoRA parameters: {lora_params / 1e6:.1f}M")
    model.gradient_checkpointing = True
    model = FSDP(
        model,
        device_id=device,
        use_orig_params=True,
        sync_module_states=True,
        param_init_fn=(None if rank == 0 else lambda module: module.to_empty(device=device, recurse=False)),
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={SanaVideo2Block, AudioBlock}),
        # Keep noise levels in FP32; autocast handles the activations.
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_root_forward_inputs=False
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.train.lr, weight_decay=config.train.weight_decay)

    data = config.data
    dataset = SanaAVDataset(data.manifest, data.duration * data.fps + 1, data.fps, data.height, data.width)
    sampler = DistributedSampler(dataset, shuffle=True, seed=config.train.seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=data.num_workers, drop_last=True)
    if len(loader) == 0:
        raise ValueError(f"{data.manifest} needs at least one clip per GPU ({world_size}).")
    fps = torch.full((1,), float(data.fps), device=device)

    step, epoch, tic = 0, 0, time.time()
    while step < config.train.max_steps:
        sampler.set_epoch(epoch)
        for batch in loader:
            with torch.no_grad():
                video = vae_encode(config.vae.vae_type, vae, batch["video"].to(device, torch.bfloat16), False, device)
                video = video.float()
                audio = audio_vae.encode(batch["waveform"].to(device))
                text, text_mask = text_encoder(batch["prompt"])
            drop = torch.rand(len(text), device=device) < config.train.text_dropout
            text = torch.where(drop[:, None, None], null_text, text)
            text_mask = torch.where(drop[:, None], null_mask, text_mask)

            # One logit-normal clock shared by both streams; each stream applies its own shift.
            u = torch.sigmoid(torch.randn(len(text), device=device))
            sigma_v, sigma_a = shift_sigma(u, config.train.video_shift), shift_sigma(u, config.train.audio_shift)
            noise_v, noise_a = torch.randn_like(video), torch.randn_like(audio)
            sv, sa = sigma_v.view(-1, 1, 1, 1, 1), sigma_a.view(-1, 1, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_v, pred_a = model(
                    (1 - sv) * video + sv * noise_v,
                    (1 - sa) * audio + sa * noise_a,
                    sigma_v,
                    sigma_a,
                    text,
                    text_mask,
                    fps,
                )
            loss_v = F.mse_loss(pred_v, noise_v - video)
            loss_a = F.mse_loss(pred_a, noise_a - audio)
            optimizer.zero_grad(set_to_none=True)
            (loss_v + loss_a).backward()
            grad_norm = model.clip_grad_norm_(config.train.grad_clip)
            optimizer.step()
            step += 1

            if step % config.train.log_every == 0 and rank == 0:
                logger.info(
                    f"step {step}/{config.train.max_steps} video_loss {loss_v.item():.4f} audio_loss "
                    f"{loss_a.item():.4f} grad_norm {grad_norm.item():.3f} {(time.time() - tic) / config.train.log_every:.2f}s/it"
                )
                tic = time.time()
            if step % config.train.save_every == 0 or step == config.train.max_steps:
                path = osp.join(config.work_dir, "checkpoints", f"lora_step_{step:06d}.safetensors")
                save_lora(model, path, config, rank)
                if rank == 0:
                    logger.info(f"Saved {path}")
            if step >= config.train.max_steps:
                break
        epoch += 1
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
