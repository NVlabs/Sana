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


"""Merge the SANA-Video 2.5 few-step LoRA into the base model and save one few-step checkpoint.

python tools/merge_sana_video25_fewstep.py \
    --model_path hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5.safetensors \
    --fewstep_lora hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5_fewstep_lora.safetensors \
    --output output/SANA_Video_2.5_fewstep.safetensors

Sample from it with ``inference_sana_video25.py --model_path output/SANA_Video_2.5_fewstep.safetensors --fewstep``.
"""

import argparse
import os

import torch
from safetensors.torch import save_file

from diffusion.model.nets.sana_video25 import apply_fewstep_lora, load_fewstep_lora, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", required=True, help="Base model (local or hf://).")
    parser.add_argument("--fewstep_lora", required=True, help="Few-step LoRA (local or hf://).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    state = load_weights(args.model_path)
    lora, meta = load_fewstep_lora(args.fewstep_lora)
    apply_fewstep_lora(state, lora, meta, device=args.device)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, args.output, metadata={"fewstep": "true"})
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
