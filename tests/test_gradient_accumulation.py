# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
import logging
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator

from diffusion.utils.camctrl_config import (
    ModelVideoCamCtrlConfig,
    SanaVideoCamCtrlConfig,
    TrainVideoCamCtrlConfig,
    VideoDataCamCtrlConfig,
)
from diffusion.utils.config import (
    AEConfig,
    DataConfig,
    ModelConfig,
    ModelVideoConfig,
    SanaConfig,
    SanaVideoConfig,
    SchedulerConfig,
    TextEncoderConfig,
    TrainingConfig,
    TrainVideoConfig,
    VideoDataConfig,
)
from train_scripts import train as image_script
from train_video_scripts import train_sana_wm_stage1, train_video_ivjoint, train_video_ivjoint_chunk

VALUES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


class Model(torch.nn.Module):
    """The gradient of the loss is the value of the micro-batch."""

    f = h = w = 1

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return self.weight * x


class Batches(list):
    dataset = SimpleNamespace(shuffle_dataset=True)
    sampler = SimpleNamespace(step_start=0, set_epoch=lambda epoch: None, set_start=lambda start: None)


def training_losses(model, clean_images, timesteps, **kwargs):
    return {"loss": model(clean_images).flatten(1).mean(1)}


def optimizer_and_scheduler(model):
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)


def run_train(module, config, batches, monkeypatch):
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=config.train.gradient_accumulation_steps)
    model = Model()
    optimizer, lr_scheduler = optimizer_and_scheduler(model)
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
    script_globals = dict(
        start_epoch=0,
        start_step=0,
        start_video_step=0,
        start_image_step=0,
        train_dataloader_len=len(batches),
        train_dataloader_image_len=1,
        joint_training_interval=0,
        total_steps=len(batches),
        training_start_time=time.time(),
        num_replicas=1,
        rank=0,
        load_vae_feat=True,
        load_text_feat=True,
        model_instance=model,
    )
    for name, value in script_globals.items():
        monkeypatch.setattr(module, name, value, raising=False)
    image_batches = {train_video_ivjoint: ([],), train_video_ivjoint_chunk: (None,)}.get(module, ())
    module.train(
        config,  # debug=True: no checkpoint at the end
        replace(config, debug=False),
        accelerator,
        model,
        None,
        optimizer,
        lr_scheduler,
        batches,
        *image_batches,
        SimpleNamespace(training_losses=training_losses),
        logging.getLogger(__name__),
    )
    return accelerator.unwrap_model(model)


def run_main(module, config, batches, monkeypatch):
    model = Model()
    optimizer, lr_scheduler = optimizer_and_scheduler(model)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(module.os, "umask", lambda mask: 0)
    monkeypatch.setattr(module, "set_random_seed", lambda seed: None)
    monkeypatch.setattr(module, "_build_dataloader", lambda *args, **kwargs: batches)
    monkeypatch.setattr(module, "_ensure_null_embed", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(module, "build_optimizer", lambda *args, **kwargs: optimizer)
    monkeypatch.setattr(module, "build_lr_scheduler", lambda *args, **kwargs: lr_scheduler)
    monkeypatch.setattr(module, "Scheduler", lambda *args, **kwargs: SimpleNamespace(training_losses=training_losses))
    module.main.__wrapped__(config)
    return model


VIDEO = (run_train, SanaVideoConfig, VideoDataConfig, ModelVideoConfig, TrainVideoConfig)
SCRIPTS = {
    image_script: (run_train, SanaConfig, DataConfig, ModelConfig, TrainingConfig),
    train_video_ivjoint: VIDEO,
    train_video_ivjoint_chunk: VIDEO,
    train_sana_wm_stage1: (
        run_main,
        SanaVideoCamCtrlConfig,
        VideoDataCamCtrlConfig,
        ModelVideoCamCtrlConfig,
        TrainVideoCamCtrlConfig,
    ),
}


@pytest.mark.parametrize("accumulation_steps", [1, 2, 4])
@pytest.mark.parametrize("module", SCRIPTS, ids=lambda module: module.__name__.split(".")[-1])
def test_every_micro_batch_reaches_the_optimizer_step(monkeypatch, tmp_path, module, accumulation_steps):
    run, config_class, data_class, model_class, train_class = SCRIPTS[module]
    config = config_class(
        data=data_class(load_text_feat=True, load_vae_feat=True),
        model=model_class(multi_scale=False, mixed_precision="no"),
        vae=AEConfig(weight_dtype="float32", vae_stride=[1, 1, 1]),
        text_encoder=TextEncoderConfig(),
        scheduler=SchedulerConfig(),
        train=train_class(
            gradient_accumulation_steps=accumulation_steps,
            gradient_clip=1000.0,
            num_epochs=1,
            save_model_epochs=10,
            train_batch_size=1,
            ema_update=False,
            auto_lr=None,
        ),
        work_dir=str(tmp_path),
        report_to="none",
        debug=True,
    )
    shape = (1, 1, 1, 1) if module is image_script else (1, 1, 1, 1, 1)
    batches = Batches([torch.full(shape, x), torch.zeros(1), torch.zeros(1), {}, ["key"], ["caption"]] for x in VALUES)

    model = run(module, config, batches, monkeypatch)

    # Every value contributes 1 / accumulation_steps to one of the SGD updates with learning rate 1.
    assert model.weight.item() == pytest.approx(-sum(VALUES) / accumulation_steps)
