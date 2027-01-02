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
import torch
from accelerate import Accelerator

from diffusion.utils.checkpoint import load_checkpoint, save_checkpoint, save_checkpoint_fsdp


def _training_state():
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    return model, optimizer, torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)


def test_training_resumes_from_its_own_checkpoint(tmp_path):
    null_embed_path = str(tmp_path / "null_embed.pth")
    torch.save({"uncond_prompt_embeds": torch.zeros(1, 1, 1)}, null_embed_path)
    model, optimizer, lr_scheduler = _training_state()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    lr_scheduler.step()
    path = save_checkpoint(
        str(tmp_path),
        epoch=3,
        step=20,
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        saved_info={"video_step": 15, "image_step": 5},
    )

    new_model, new_optimizer, new_lr_scheduler = _training_state()
    epoch, _, _, rng_state, saved_info = load_checkpoint(
        path, new_model, optimizer=new_optimizer, lr_scheduler=new_lr_scheduler, null_embed_path=null_embed_path
    )

    assert epoch == 3
    assert saved_info == {"video_step": 15, "image_step": 5}
    assert rng_state["numpy"][0] == "MT19937"
    assert torch.equal(new_model.weight, model.weight)
    assert torch.equal(
        new_optimizer.state[new_model.weight]["exp_avg"],
        optimizer.state[model.weight]["exp_avg"],
    )
    assert new_lr_scheduler.state_dict() == lr_scheduler.state_dict()


def test_fsdp_checkpoint_keeps_the_video_and_image_steps(tmp_path):
    model = torch.nn.Linear(2, 2)
    path = save_checkpoint_fsdp(
        str(tmp_path),
        epoch=3,
        step=20,
        accelerator=Accelerator(cpu=True),
        saved_info={"video_step": 15, "image_step": 5},
    )
    torch.save(model.state_dict(), f"{path}/model/pytorch_model_fsdp.bin")

    *_, saved_info = load_checkpoint(path, torch.nn.Linear(2, 2), FSDP=True)

    assert saved_info == {"video_step": 15, "image_step": 5}
