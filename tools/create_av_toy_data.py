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

"""Create a few synthetic video clips with audio in the dataset format read by train_sana_video25.py.

Each clip shows a bouncing ball whose tone follows its height, with a click at every bounce.

python tools/create_av_toy_data.py --output_dir data/av_toy_data
"""

import argparse
import json
import os

import numpy as np

from diffusion.data.datasets.video.sana_av_data import save_av_clip

COLORS = {"red": (220, 50, 50), "yellow": (240, 200, 40), "blue": (50, 90, 220), "green": (40, 170, 90)}
BACKGROUNDS = {"dark grey": (40, 40, 45), "pale beige": (225, 215, 190), "navy": (20, 30, 70)}


def make_clip(rng, seconds, fps, height, width, sample_rate):
    ball, background = rng.choice(list(COLORS)), rng.choice(list(BACKGROUNDS))
    radius, speed = int(height * 0.08), rng.uniform(0.3, 0.6) * width
    num_frames = seconds * fps + 1
    t = np.arange(num_frames) / fps
    x = (width * 0.1 + speed * t) % (width * 0.8) + width * 0.1
    bounce = np.abs(np.sin(np.pi * 1.5 * t))
    y = height - radius - bounce * height * 0.6

    rows, cols = np.mgrid[:height, :width]
    frames = np.empty((num_frames, height, width, 3), dtype=np.uint8)
    for i in range(num_frames):
        frames[i] = BACKGROUNDS[background]
        frames[i][(rows - y[i]) ** 2 + (cols - x[i]) ** 2 < radius**2] = COLORS[ball]

    ts = np.arange(seconds * sample_rate) / sample_rate
    height_curve = np.abs(np.sin(np.pi * 1.5 * ts))
    tone = 0.2 * np.sin(2 * np.pi * np.cumsum(220 + 440 * height_curve) / sample_rate)
    clicks = np.zeros_like(ts)
    for hit in np.arange(0, seconds, 1 / 1.5):
        start = int(hit * sample_rate)
        clicks[start : start + 800] += 0.6 * np.exp(-np.arange(len(clicks[start : start + 800])) / 120)
    noise = 0.02 * rng.standard_normal(len(ts))
    pan = 0.5 + 0.4 * (x[np.minimum((ts * fps).astype(int), num_frames - 1)] / width - 0.5)
    mono = tone + clicks + noise
    waveform = np.stack([mono * (1 - pan), mono * pan]).astype(np.float32)

    prompt = {
        "integrated_multimodal_description": (
            f"[Shot 1] 2D-animated, a static wide shot of a flat {background} background. A {ball} ball bounces "
            f"from left to right across the frame, rising and falling in a steady rhythm while its tone rises "
            f"with its height and a short click sounds every time it touches the floor."
        ),
        "overall_soundscape": "A soft hiss of background noise and sharp clicks at every bounce.",
        "non_diegetic_music": "N/A",
    }
    return frames, waveform, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="data/av_toy_data")
    parser.add_argument("--num_clips", type=int, default=8)
    parser.add_argument("--seconds", type=int, default=6)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--height", type=int, default=216)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    with open(os.path.join(args.output_dir, "metadata.jsonl"), "w") as manifest:
        for index in range(args.num_clips):
            frames, waveform, prompt = make_clip(rng, args.seconds, args.fps, args.height, args.width, 32000)
            name = f"{index:04d}.mp4"
            save_av_clip(os.path.join(args.output_dir, name), frames, waveform, args.fps)
            manifest.write(json.dumps({"video": name, "prompt": prompt}) + "\n")
    print(f"Wrote {args.num_clips} clips to {args.output_dir}")


if __name__ == "__main__":
    main()
