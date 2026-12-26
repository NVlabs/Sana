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
import ast
import json
import logging
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

SOL_RL = Path(__file__).resolve().parents[1] / "train_scripts" / "sol_rl"
WORLD_SIZE = 2
NUM_PROMPTS = 8
BATCH_SIZE = 3  # Each rank gets 4 prompts, so its last batch is smaller.


def _load_functions(filename, names, namespace):
    # Importing the training script needs diffusers, wandb and a GPU stack, so load only what is tested.
    tree = ast.parse((SOL_RL / filename).read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(tree, filename, "exec"), namespace)


def _run_eval(rank, tmp_dir):
    dist.init_process_group("gloo", init_method=f"file://{tmp_dir}/store", rank=rank, world_size=WORLD_SIZE)
    logged = {}
    namespace = {
        "DataLoader": DataLoader,
        "DistributedSampler": DistributedSampler,
        "TEXT_ENCODER_MAX_SEQ_LEN": 300,
        "compute_text_embeddings": lambda prompts, *_args, **_kwargs: (prompts, None, None, None),
        "defaultdict": defaultdict,
        "dist": dist,
        "logger": logging.getLogger(__name__),
        "np": np,
        "pipeline_with_logprob_sana": lambda *_args, prompt_embeds, **_kwargs: (prompt_embeds, None, None),
        "random": random,
        "time": time,
        "torch": torch,
        "tqdm": lambda iterable, **_kwargs: iterable,
        "wandb": SimpleNamespace(log=lambda values, **_kwargs: logged.update(values)),
    }
    _load_functions("train_utils.py", {"gather_tensor_to_all", "is_main_process", "set_seed"}, namespace)
    _load_functions("train_sana.py", {"eval_fn"}, namespace)

    config = SimpleNamespace(
        seed=0,
        eval_sample_guidance_scale=1.0,
        sample=SimpleNamespace(eval_num_steps=1, test_batch_size=BATCH_SIZE),
        train=SimpleNamespace(ema=False),
    )
    test_dataloader = SimpleNamespace(
        dataset=list(range(NUM_PROMPTS)), collate_fn=lambda prompts: (prompts, [{}] * len(prompts))
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        namespace["eval_fn"](
            pipeline=None,
            eval_transformer=torch.nn.Identity(),
            vae=None,
            num_channels=1,
            latent_size=1,
            test_dataloader=test_dataloader,
            config=config,
            device=torch.device("cpu"),
            rank=rank,
            world_size=WORLD_SIZE,
            global_step=0,
            # The reward of prompt i is i, given as a list of scalar tensors like multi_score does.
            reward_fn=lambda _images, prompts, _metadata, only_strict: (
                {"avg": [torch.tensor(p) for p in prompts]},
                {},
            ),
            executor=executor,
            mixed_precision_dtype=None,
            ema=None,
            transformer_trainable_parameters=[],
        )
    if rank == 0:
        Path(tmp_dir, "logged.json").write_text(json.dumps({k: float(v) for k, v in logged.items()}))
    dist.destroy_process_group()


def test_sana_eval_reward_covers_all_ranks(tmp_path):
    mp.spawn(_run_eval, args=(str(tmp_path),), nprocs=WORLD_SIZE)

    logged = json.loads((tmp_path / "logged.json").read_text())
    assert logged["eval_reward_avg"] == pytest.approx(np.mean(range(NUM_PROMPTS)))
