# MiniMax-H3 with Sol-Attn2

Standalone [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) integration for the native 4-bit
Blackwell **Sol-Attn2** kernels in
[`techniques/sparse_backends/sol_attn2/`](../../../techniques/sparse_backends/sol_attn2/).

It provides:
- `attention_hook.py`: Drop-in Diffusers attention processor (`SolAttn2H3Operator` + `install_h3_hooks`)
  that separates text/audio prefix tokens from video tokens, runs 4-bit Sol-Attn2 with in-core exact
  prefix attention on SM100a/SM103a (or BF16 prefix backfill on SM120a / when `--prefix-bf16` is set),
  and supports zero-sync async feedback (`--calibration feedback`), exact bisection (`bisect`), or
  fixed-$\beta$ deployment.
- `run_h3.py`: Reproducible end-to-end T2VA runner (5 s / 10 s / 14.4 s at `1344x768`) with FP32 VAE
  decoding, LPIPS / PSNR / SSIM / temporal consistency, luminance stability, and MP4 export.

## Supported Arms

| Arm | Description | GPU Support |
|---|---|---|
| `dense` | BF16 PyTorch SDPA reference | SM100a, SM103a, SM120a |
| `dense_4bit` | 0%-sparsity 4-bit Sol-Attn2 (`prefix=T_k`, 0-spill `dense_core` on SM120a) | SM100a, SM103a, SM120a |
| `raster` | 4-bit Sol-Attn2 without token reordering | SM100a, SM103a, SM120a |
| `cube444` | Static 3D `4x4x4` spatio-temporal cube ordering + zero-copy `FusedPerm` | SM100a, SM103a |
| `k64bar_flat` | Online flat `tcgen05` FP8 `K64_bar` self-refinement + `FusedPerm` | SM100a, SM103a |
| `k64bar_hier` | Online hierarchical `K256 -> K64` (`K + 0.25 Q`) + `FusedPerm` (recommended) | SM100a, SM103a |

## Setup

Install the `sparse_backends` package and MiniMax-H3 Diffusers/Transformers dependencies from the
repository root:

```bash
python -m pip install -e techniques/sparse_backends
python -m pip install diffusers transformers accelerate huggingface_hub lpips imageio imageio-ffmpeg
```

## Quick Start

### End-to-End Comparison Runner

```bash
# B300 (SM103a): 5s (124 frames), 50 steps, 90% sparsity (density=0.10) with hierarchical K64_bar
python3 models/minimax_h3/Sol-Attn2/run_h3.py \
    --arms dense raster k64bar_hier \
    --num-frames 124 --steps 50 --density 0.10 --schedule u10 \
    --refresh-mode ev4 --alpha-q 0.25 --fine-topk 1 \
    --out-dir outputs/h3_5s_b300

# RTX PRO 6000 / RTX 5090 (SM120a): 10s (243 frames), 4-bit dense + 80% sparse (front schedule)
python3 models/minimax_h3/Sol-Attn2/run_h3.py \
    --arms dense dense_4bit raster \
    --num-frames 243 --steps 50 --density 0.20 --schedule front \
    --out-dir outputs/h3_10s_sm120
```

Supported frame counts satisfy `(num_frames - 5) % 17 == 0` (`124` ≈ 5 s, `243` ≈ 10 s, `345` ≈ 14.4 s).
By default on SM100a/SM103a, prefix query tiles run 100% exact inside the 4-bit core, QK-RMSNorm + partial/full RoPE
and prefix/video `order` + `perm` composition are fused directly into `prep`/`core` (pass `--no-fuse-qknorm-rope`
to disable), and density control uses zero-sync async feedback (`--calibration feedback`, flushed once per DiT
call; pass `--calibration bisect` for exact per-layer bisection, `--density -1 --fixed-beta 1.35` for fixed
$\beta$, or `--prefix-bf16` to force BF16 prefix SDPA backfill). Pass `--model-dir /path/to/MiniMax-H3` to use
a local checkpoint.

### Reproducing Reported B300 Speedups

Single-GPU NVIDIA B300 (`SM103a`, `1344x768`, 50 denoising steps, 10 dense warmup calls, 2 dense layers,
80% sparsity `front` schedule with hierarchical `K64_bar` every 4 calls):

```bash
# 10s clip (243 frames, ~73.6K–76.5K tokens depending on prompt length)
python3 models/minimax_h3/Sol-Attn2/run_h3.py \
    --arms dense k64bar_hier \
    --num-frames 243 --height 768 --width 1344 --steps 50 \
    --dense-calls 10 --dense-layers 2 --density 0.20 --schedule front \
    --calibration feedback --refresh-mode ev4 --alpha-q 0.25 --fine-topk 1 \
    --out-dir outputs/h3_10s_b300

# 14.4s clip (345 frames, ~104K tokens)
python3 models/minimax_h3/Sol-Attn2/run_h3.py \
    --arms dense k64bar_hier \
    --num-frames 345 --height 768 --width 1344 --steps 50 \
    --dense-calls 10 --dense-layers 2 --density 0.20 --schedule front \
    --calibration feedback --refresh-mode ev4 --alpha-q 0.25 --fine-topk 1 \
    --out-dir outputs/h3_14s_b300
```

Note: the root README News figures (`8.30× / 11.59×` attention speedup vs FlashAttention/cuDNN BF16 at 76.5K
tokens and `1.88× / 2.09×` end-to-end 50-step speedup on 10 s / 14.4 s clips) were measured with this
50-step MiniMax-H3 configuration on a single NVIDIA B300 (`SM103a`); standalone PyTorch SDPA microbenchmarks
are reproduced via `techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py`.

### Programmatic Hook Integration

```python
from attention_hook import SolAttn2H3Operator, install_h3_hooks

op = SolAttn2H3Operator(
    "k64bar_hier",         # or "raster" / "dense_4bit" on SM120a
    dense_calls=10,
    total_calls=49,
    target_density=None,   # None -> zero-overhead fixed_beta deployment
    fixed_beta=1.35,
    refresh_mode="ev4",
    grid_hw=(24, 42),      # (height // 32, width // 32)
)
state, restore = install_h3_hooks(pipe, op, dense_calls=10, dense_layers=2, label="sol_attn2")
try:
    out = pipe(...)
finally:
    restore()
```

## CPU Tests

```bash
python3 -m unittest discover -s models/minimax_h3/Sol-Attn2/tests -v
```
