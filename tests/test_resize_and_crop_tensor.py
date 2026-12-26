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
import pytest
import torch

from diffusion.data.datasets.utils import ASPECT_RATIO_1024_TEST
from diffusion.model.utils import resize_and_crop_tensor


@pytest.mark.parametrize(
    ("ratio", "height", "width"),
    [
        ("0.72", 960, 1280),
        ("0.72", 480, 640),
        ("0.5", 960, 1920),
        ("2.0", 1920, 960),
        ("0.57", 1080, 1920),
        ("1.0", 1024, 1024),
    ],
)
def test_output_has_the_requested_size(ratio, height, width):
    model_height, model_width = (int(size) for size in ASPECT_RATIO_1024_TEST[ratio])
    samples = torch.rand(1, 1, model_height, model_width)

    output = resize_and_crop_tensor(samples, width, height)

    assert output.shape == (1, 1, height, width)
