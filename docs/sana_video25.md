# SANA-Video 2.5

SANA-Video 2.5 generates 1344×768 video with synchronized stereo audio from text.
This release includes the model architecture, inference code with an optional
prompt rewriter, a LoRA fine-tuning recipe, the 768p checkpoint, and a few-step
model that samples in 8 or 4 steps without guidance.

> **Release status:** Try the [online demo](https://huggingface.co/spaces/Efficient-Large-Model/SANA-Video-2.5), read the [paper](https://arxiv.org/abs/2611.37711),
> explore the [project page](https://nvlabs.github.io/Sana/Video25/), or download the [base model and few-step model](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5).
> It generates 5 to 15 seconds of 1344×768 video at 24 FPS with 32 kHz stereo audio.

## Architecture

| Component | Configuration | Parameters |
| --- | --- | ---: |
| Vision tower | SANA-Video 2.0 14B: 40 layers, hidden size 4,096, hybrid linear/softmax attention, Attention Residuals | 14.32B |
| Audio transformer | 40 layers, hidden size 1,408, 22 heads | 2.60B |
| Total | `SanaVideo25` | 16.92B |

- The vision and audio layers run in pairs. In each pair, after the self- and
  text attention of both streams, **AV Cross-Attention** lets each stream
  attend to the other. Its rotary embedding uses the time of each token in
  seconds, so video and audio tokens from the same moment line up.
- Text encoder: [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
  hidden states of layers 6, 12, 18, 24, 30 and 36 concatenated; up to 1,024 prompt tokens.
- Video VAE: [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (the convolutional decoder), 128 latent channels
  with `(8, 32, 32)` temporal/spatial strides. Its weights are identical to the LTX 2.3 VAE, so SANA-Video 2.0 and
  2.5 share one Diffusers-format copy.
- Audio VAE: the 32 kHz waveform VAE of [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
  (`audio_vae` subfolder). The left and right channels are packed into one
  64-channel token, 40 tokens per second.

## Model zoo

| Model | Output | Checkpoint |
| --- | --- | --- |
| SANA-Video 2.5 | 1344×768, 24 FPS, 5–15 seconds, 32 kHz stereo | [SANA-Video_2.5](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5) |

The repository holds the two model files in `checkpoints/` and the Qwen3-VL-4B-Instruct text encoder in `text_encoder/`:

| File | Content |
| --- | --- |
| [`SANA_Video_2.5.safetensors`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/blob/main/checkpoints/SANA_Video_2.5.safetensors) | Base model `state_dict` in BF16 (30-step sampler with CFG) |
| [`SANA_Video_2.5_fewstep.safetensors`](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/blob/main/checkpoints/SANA_Video_2.5_fewstep.safetensors) | Few-step model distilled from the base model, BF16 (8 or 4 steps, no CFG) |

Optimizer and scheduler states are not included.

The few-step model and the MiniMax-H3 audio VAE are subject to the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

## Code layout

- Model: `diffusion/model/nets/sana_video25.py`
- Sampler: `diffusion/scheduler/sana_video25_sampler.py`
- Audio VAE: `diffusion/model/audio_vae/`
- Text encoder: `diffusion/model/qwen/qwen3_vl_text.py`
- Prompt format and rewriter: `diffusion/utils/av_prompt.py`
- Data: `diffusion/data/datasets/video/sana_av_data.py`
- Training: `train_video_scripts/train_sana_video25.py`
- Inference: `inference_video_scripts/inference_sana_video25.py`
- Config: `configs/sana_video25/SanaVideo25_768p.yaml`

## Setup

```bash
bash environment_setup.sh sana
conda activate sana
```

The model weights, the Qwen3-VL-4B-Instruct text encoder, the LTX-2.5 video VAE (Diffusers format, the same
weights as the LTX 2.3 VAE) and the audio VAE are downloaded from Hugging Face on first use. To use local copies,
point `model.load_from`, `model.fewstep_load_from`, `model.text_encoder`, `vae.vae_pretrained` or `model.audio_vae`
in the config to them.

## Prompt format

SANA-Video 2.5 expects prompts with three sections, in this order:

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot ... The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d>

overall_soundscape: Waves break against the pier while gulls call in the distance.

non_diegetic_music: A slow solo cello melody that swells near the end.
```

- `integrated_multimodal_description`: shots, subjects, actions, camera motion,
  and sounds tied to what is on screen. Speakers get stable IDs such as `(S1)`;
  spoken words go inside `<d>[Language] ...</d>`. Later shots start with
  `[Shot N] At MM:SS.mmm, the camera cuts to ...`.
- `overall_soundscape`: ambient and physical sounds. `N/A` requests silence.
- `non_diegetic_music`: background score. `N/A` requests no score.

## Online demo

The [SANA-Video 2.5 Space](https://huggingface.co/spaces/Efficient-Large-Model/SANA-Video-2.5) runs the few-step model. Type an idea and the
prompt rewriter turns it into the three-section script, or write the script
yourself. Clips are 5 to 15 seconds, landscape or portrait. The same endpoint works
from Python:

```python
from gradio_client import Client

video, script, meta, audio, first_frame = Client("Efficient-Large-Model/SANA-Video-2.5").predict(
    "A kitten watches rain on a window and meows at a raindrop.",  # idea or script
    5,  # duration in seconds: 5, 10 or 15
    8,  # steps: 8 or 4
    0,  # seed (-1 for random)
    True,  # rewrite the idea into a script
    "landscape",  # or "portrait"
    api_name="/generate",
)
```

## Inference

By default (`--prompt_mode rewrite`), a Qwen LLM first expands each prompt into
this format. Prompts that are already structured are kept as written.
`--prompt_mode fast` skips the rewriter and places plain text in the description
section.

| `--rewriter` | Model | GPU memory |
| --- | --- | --- |
| `small` (default) | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | ~8 GB |
| `large` | [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) | ~61 GB |

Any other Qwen instruct model can be given by its Hugging Face ID.

```bash
# Rewrite with the small rewriter (default)
python inference_video_scripts/inference_sana_video25.py \
  --config configs/sana_video25/SanaVideo25_768p.yaml \
  --prompt "A street drummer plays a fast rhythm on plastic buckets at a busy crosswalk" \
  --duration 5 \
  --seed 42

# Rewrite with the large rewriter
python inference_video_scripts/inference_sana_video25.py \
  --config configs/sana_video25/SanaVideo25_768p.yaml \
  --txt_file asset/samples/sana_video25_demo.txt \
  --rewriter large

# Fast: use the prompts as given
python inference_video_scripts/inference_sana_video25.py \
  --config configs/sana_video25/SanaVideo25_768p.yaml \
  --txt_file asset/samples/sana_video25_demo.txt \
  --prompt_mode fast
```

Each line of a prompt file is one prompt, plain or structured. The sample files
were tested with the default seed:

| File | `--duration` | Prompts |
| --- | --- | --- |
| `asset/samples/sana_video25_demo.txt` | 5 | Fire-breathing T-rex, space battle, fire dancer |
| `asset/samples/sana_video25_demo_10s.txt` | 10 | Two-shot dialogue: restaurant kitchen, anime rooftop, 3D garden robot |
| `asset/samples/sana_video25_demo_15s.txt` | 15 | Three-shot lighthouse keeper with dialogue |

The shot cut times in a prompt (`At 00:05.000`) assume its duration, so run each
file with the `--duration` above.

Each run writes `<index>_seed<seed>.mp4` with H.264 video and AAC stereo audio,
and the final prompt to `<index>_seed<seed>.txt`. Height and width must be
multiples of 32.

### GPU memory

The rewriter, text encoder, transformer and VAEs are loaded one at a time, so
the peak GPU memory is that of the transformer. Measured at 1344×768 on one GPU:

| Component | 5 s | 10 s | 15 s |
| --- | ---: | ---: | ---: |
| Prompt rewriter, `small` | 8 GB | 8 GB | 8 GB |
| Text encoder | 8 GB | 8 GB | 8 GB |
| Transformer (BF16) | 45 GB | 57 GB | 68 GB |
| Video VAE decoding | 19 GB | 40 GB | 59 GB |
| Audio VAE decoding | 2 GB | 2 GB | 2 GB |

A 5-second clip needs about 46 GB; 10- and 15-second clips need an 80 GB GPU. The `large` rewriter alone needs about 61 GB.

Default sampler settings:

| Setting | Value |
| --- | --- |
| Steps | 30, stochastic (each step re-noises the predicted clean latent with η = 0.6) |
| Flow shift | video 12, audio 3, on a shared denoising clock |
| Video CFG | 3 while video σ > 0.85, then 6; applied for σ ∈ [0.5, 1]; CFG rescale 0.7 |
| Audio CFG | 7, applied for σ ∈ [0.3, 1] |
| Unconditional pass | one joint pass with the empty prompt for both streams (58 model evaluations) |

### Few-step sampling

`--fewstep` loads the few-step model (`model.fewstep_load_from`), which was
distilled from the base model, and samples in 8 steps, or 4 with `--steps 4`,
without classifier-free guidance:

```bash
python inference_video_scripts/inference_sana_video25.py \
  --config configs/sana_video25/SanaVideo25_768p.yaml \
  --txt_file asset/samples/sana_video25_demo.txt \
  --fewstep --steps 8
```

| Setting | Value |
| --- | --- |
| Steps | 8 or 4; each step predicts the clean latents and re-noises them to the next noise level |
| Video σ | 8 steps: 0.9998, 0.9766, 0.9472, 0.9089, 0.8569, 0.7823, 0.6664, 0.4613; 4 steps: every other value |
| Audio σ | follows the video σ on the shared clock (flow shift 2) |
| Guidance | none (one model evaluation per step) |

## Training

`train_sana_video25.py` fine-tunes rank-32 LoRA adapters on every attention
and MLP projection of both streams. The pretrained weights stay frozen and are
sharded with FSDP. Video, audio and text are encoded online.

### Data

The dataset is a JSON Lines manifest. Each line points to an MP4 with an audio
track (paths are relative to the manifest) and gives its prompt as a string or
as the three sections:

```json
{"video": "0000.mp4", "prompt": {"integrated_multimodal_description": "...", "overall_soundscape": "...", "non_diegetic_music": "N/A"}}
```

Clips are resized to cover `data.height` × `data.width`, center-cropped, and
sampled at `data.fps` for `data.duration` seconds. The audio is resampled to
32 kHz stereo and aligned to the first video frame.

To check the pipeline, download eight short toy clips (a bouncing ball whose tone follows its height, with a
click at every bounce; about 1 MB in total). Only this folder of the assets repository is downloaded:

```bash
hf download Efficient-Large-Model/Sana-assets --repo-type dataset \
  --include "Video25/av_toy_data/*" --local-dir data
```

This writes `data/Video25/av_toy_data/metadata.jsonl`, the default `data.manifest`.

### Run

```bash
torchrun --nproc_per_node=8 train_video_scripts/train_sana_video25.py \
  --config_path=configs/sana_video25/SanaVideo25_768p.yaml
```

With the default 1344×768, 5-second setting, training uses about 64 GB of
memory per GPU on 8 GPUs. LoRA weights are saved to
`<work_dir>/checkpoints/lora_step_<step>.safetensors`. Generate with them by
adding `--lora_path` to the inference command.

## License

The audio VAE code in `diffusion/model/audio_vae/autoencoder_kl_minimax_h3_audio.py`
is copied from Hugging Face Diffusers (Apache-2.0). The audio VAE weights are
distributed by MiniMax under their own model license.

## Citation

```bibtex
@misc{chen2026sanavideo25,
      title={SANA-Video 2.5: Scaling Hybrid Linear Attention for Efficient Audio-Video Generation},
      author={Junsong Chen and Shuchen Xue and Yitong Li and Jincheng Yu and Haopeng Li and Haozhe Liu and Jingyu Xin and Daquan Zhou and Ping Luo and Song Han and Enze Xie},
      year={2026},
      eprint={2611.37711},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.37711},
}
```
