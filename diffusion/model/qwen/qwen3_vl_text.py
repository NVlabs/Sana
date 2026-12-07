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

from typing import List, Sequence, Tuple, Union

import torch
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

from sana.tools import resolve_hf_path


class Qwen3VLTextEncoder:
    """Text-only Qwen3-VL encoder returning concatenated hidden states of several decoder layers.

    The prompt is wrapped in a fixed chat template; the template prefix is removed from the
    output, and every prompt is left-padded to the same length so features are deterministic.
    """

    template = (
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
        "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
        layers: Sequence[int] = (6, 12, 18, 24, 30, 36),
        max_length: int = 1024,
        device="cuda",
    ):
        self.layers, self.max_length, self.device = tuple(layers), max_length, device
        model_path = resolve_hf_path(model_path)  # a local directory, a Hub id, or hf://<owner>/<repo>/<subfolder>
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "left"
        full_model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        self.model = full_model.model.language_model.eval().requires_grad_(False).to(device)
        del full_model
        self.prefix_length = len(self.tokenizer(self.template.split("{}")[0], add_special_tokens=False).input_ids)

    def num_tokens(self, prompt: str) -> int:
        return (
            len(self.tokenizer(self.template.format(prompt), add_special_tokens=False).input_ids) - self.prefix_length
        )

    @torch.no_grad()
    def __call__(self, prompts: Union[str, List[str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return features (B, max_length, hidden * len(layers)) and a boolean mask (B, max_length)."""
        prompts = [prompts] if isinstance(prompts, str) else prompts
        tokens = self.tokenizer(
            [self.template.format(p) for p in prompts],
            max_length=self.max_length + self.prefix_length,
            padding="max_length",
            truncation=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, output_hidden_states=True, use_cache=False
        ).hidden_states
        hidden = torch.cat([hidden[layer] for layer in self.layers], dim=-1)
        features = hidden.new_zeros(len(prompts), self.max_length, hidden.shape[-1])
        mask = torch.zeros(len(prompts), self.max_length, dtype=torch.bool, device=hidden.device)
        for i in range(len(prompts)):
            valid = hidden[i, tokens.attention_mask[i].bool()][self.prefix_length :]
            features[i, : len(valid)] = valid
            mask[i, : len(valid)] = True
        return features, mask
