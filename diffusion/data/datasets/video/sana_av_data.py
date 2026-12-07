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

"""Video clips with audio for SANA-Video 2.5 training.

The dataset reads a JSON Lines manifest. Each line names an MP4 with an audio track and its prompt::

    {"video": "clips/0000.mp4", "prompt": "integrated_multimodal_description: ...\\n\\noverall_soundscape: ..."}

Relative paths are resolved against the manifest's directory.
"""

import json
import math
import os
from fractions import Fraction

import av
import numpy as np
import torch
from torch.utils.data import Dataset

from diffusion.utils.av_prompt import format_av_prompt


def load_av_clip(path, num_frames, fps, height, width, sample_rate=32000):
    """Decode ``num_frames`` RGB frames at ``fps`` and the matching stereo waveform, both starting at the
    first video frame. Frames are resized to cover ``height`` x ``width`` and center-cropped.

    Returns video (3, num_frames, height, width) in [-1, 1] and waveform (2, samples) at ``sample_rate``.
    """
    duration = (num_frames - 1) / fps
    frames, times, origin = [], [], None
    with av.open(path) as container:
        for frame in container.decode(video=0):
            time = float(frame.pts * frame.time_base)
            origin = time if origin is None else origin
            scale = max(height / frame.height, width / frame.width)
            image = frame.reformat(
                width=math.ceil(frame.width * scale), height=math.ceil(frame.height * scale), format="rgb24"
            ).to_ndarray()
            top, left = (image.shape[0] - height) // 2, (image.shape[1] - width) // 2
            frames.append(image[top : top + height, left : left + width])
            times.append(time - origin)
            if times[-1] >= duration:
                break
    if not frames or times[-1] < duration - 1.0 / fps:
        raise ValueError(f"{path} is shorter than {duration:.2f} seconds.")
    nearest = np.abs(np.asarray(times)[None] - (np.arange(num_frames) / fps)[:, None]).argmin(1)
    video = torch.from_numpy(np.stack([frames[i] for i in nearest])).permute(3, 0, 1, 2).float() / 127.5 - 1

    samples = round(duration * sample_rate)
    waveform = np.zeros((2, samples), dtype=np.float32)
    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError(f"{path} has no audio track.")
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sample_rate)

        def add(chunk):
            start = round((float(chunk.pts * chunk.time_base) - origin) * sample_rate)
            data = chunk.to_ndarray()
            lo, hi = max(start, 0), min(start + data.shape[1], samples)
            if hi > lo:
                waveform[:, lo:hi] = data[:, lo - start : hi - start]

        for frame in container.decode(audio=0):
            for chunk in resampler.resample(frame):
                add(chunk)
            if frame.time is not None and frame.time > origin + duration:
                break
        for chunk in resampler.resample(None):
            add(chunk)
    return video, torch.from_numpy(waveform)


def save_av_clip(path, frames, waveform, fps, sample_rate=32000):
    """Write uint8 frames (T, H, W, 3) and a stereo waveform (2, S) in [-1, 1] to an H.264/AAC MP4."""
    rate = Fraction(fps).limit_denominator(1000)
    with av.open(str(path), "w") as container:
        video_stream = container.add_stream("libx264", rate=rate)
        video_stream.width, video_stream.height = frames.shape[2], frames.shape[1]
        video_stream.pix_fmt, video_stream.options = "yuv420p", {"crf": "18"}
        audio_stream = container.add_stream("aac", rate=sample_rate)
        audio_stream.layout = "stereo"
        for index, image in enumerate(np.asarray(frames)):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = index, 1 / rate
            container.mux(video_stream.encode(frame))
        container.mux(video_stream.encode(None))
        waveform = np.asarray(waveform, dtype=np.float32).clip(-1, 1)
        for start in range(0, waveform.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(waveform[:, start : start + 1024]), format="fltp", layout="stereo"
            )
            frame.pts, frame.time_base, frame.sample_rate = (start, Fraction(1, sample_rate), sample_rate)
            container.mux(audio_stream.encode(frame))
        container.mux(audio_stream.encode(None))


class SanaAVDataset(Dataset):
    def __init__(self, manifest, num_frames=121, fps=24, height=768, width=1344, sample_rate=32000):
        root = os.path.dirname(os.path.abspath(manifest))
        with open(manifest) as f:
            self.items = [json.loads(line) for line in f if line.strip()]
        for item in self.items:
            item["video"] = os.path.join(root, item["video"])
        self.clip = dict(num_frames=num_frames, fps=fps, height=height, width=width, sample_rate=sample_rate)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        video, waveform = load_av_clip(item["video"], **self.clip)
        return dict(video=video, waveform=waveform, prompt=format_av_prompt(item["prompt"]))
