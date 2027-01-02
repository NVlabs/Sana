# Copyright 2027 NVIDIA CORPORATION & AFFILIATES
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
import random
import zipfile
from types import SimpleNamespace

from torch.utils.data import DistributedSampler

from diffusion.data.datasets.video.sana_wm_zip_latent_data import SanaWMZipLatentDataset

KEYS = [f"clip_{index:02d}" for index in range(40)]
SEED = 3407
NUM_REPLICAS = 4


def test_shuffled_dataset_is_split_without_overlap(tmp_path):
    for folder, extension in (("raw", ".json"), ("cache", ".npz")):
        (tmp_path / folder).mkdir()
        with zipfile.ZipFile(tmp_path / folder / "shard.zip", "w") as zip_file:
            for key in KEYS:
                zip_file.writestr(key + extension, json.dumps({}))

    orders, loaded = [], []
    for rank in range(NUM_REPLICAS):
        random.seed(SEED + rank)  # as in train_sana_wm_stage1.py
        dataset = SanaWMZipLatentDataset(
            data_dir=str(tmp_path / "raw"),
            vae_cache_dir=str(tmp_path / "cache"),
            min_latent_file_size=0,
            shuffle_dataset=True,
            config=SimpleNamespace(train=SimpleNamespace(seed=SEED)),
        )
        orders.append([item["key"] for item in dataset.dataset])
        sampler = DistributedSampler(dataset, num_replicas=NUM_REPLICAS, rank=rank, shuffle=True, drop_last=True)
        loaded += [orders[rank][index] for index in sampler]

    assert orders[0] != KEYS
    assert sorted(loaded) == KEYS
