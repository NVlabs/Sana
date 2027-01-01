# Sol-Attn2

Native 4-bit **Approx-as-Smoothing (AaS)** sparse and dense attention kernels for NVIDIA Blackwell GPUs,
with zero-copy token permutation (`FusedPerm`) and deterministic `tcgen05` FP8 hierarchical
`K256 -> K64` online token reordering.

## Backends

`sol_attn2` imports lazily (no CUDA initialization on import) and dispatches by compute capability:

| GPU architecture | Target GPUs | Package | 4-bit AaS Sparse | 4-bit Dense (0% sp.) | Zero-Copy `FusedPerm` + `K64_bar` | Frozen-Mask Backward |
|---|---|---|:-:|:-:|:-:|:-:|
| **SM100a** `(10, 0)` | NVIDIA B200 / GB200 | `sol_attn2.sm103` (`sm_100a`) | Yes | Yes (`prefix=T_k`) | Yes (`tcgen05` FP8) | Yes |
| **SM103a** `(10, 3)` | NVIDIA B300 / GB300 | `sol_attn2.sm103` (`sm_103a`) | Yes | Yes (`prefix=T_k`) | Yes (`tcgen05` FP8) | Yes |
| **SM120a** `(12, 0)` | RTX PRO 6000 / RTX 5090 | `sol_attn2.sm120` | Yes | Yes (0-spill `dense_core`) | — | Yes |

## Requirements & Installation

- Python ≥ 3.10, PyTorch ≥ 2.10, Ninja
- CUDA Toolkit ≥ 12.8 (`nvcc` targeting `sm_100a`, `sm_103a`, or `sm_120a`)

From the repository root:

```bash
python -m pip install -e techniques/sparse_backends
```

Native `.cu` kernels are SHA-256 verified and compiled lazily into `TORCH_EXTENSIONS_DIR`
(or `~/.cache/torch_extensions`) on first use.

## Quick Start

All kernels accept contiguous, 16-byte aligned CUDA BF16 tensors in `[1, T, H, 128]` BTHD layout
(post-RoPE). FP32 routing moments locally scope `allow_tf32=False` without mutating caller state.

### 1. 4-bit Sparse & Dense Attention (SM100a, SM103a & SM120a)

```python
import sol_attn2

sol_attn2.load()  # optional pre-compile before CUDA graph capture

# 4-bit Approx-as-Smoothing sparse attention (higher beta -> higher sparsity)
out = sol_attn2.attention(q, k, v, beta=1.35, prefix=479)

# 0%-sparsity 4-bit dense fast path (dispatches to 0-spill dense_core on SM120a)
out_dense = sol_attn2.attention(q, k, v, beta=0.0, prefix=k.size(1))
```

### 2. Zero-Copy `FusedPerm` & Online `K64_bar` Reordering (SM100a & SM103a)

```python
import sol_attn2

T, H, prefix = q.size(1), q.size(2), 479
p_pin = ((prefix + 127) // 128) * 128

state = sol_attn2.K64BarPermState(T, H, p_pin, device=q.device)
state.init_cube444(prefix, grid_hw=(24, 42))

# Single-pass tcgen05 FP8 hierarchical K256 -> K64 refinement (K + 0.25 Q)
perm = state.step(k, q_bthd=q, alpha_q=0.25, hierarchical=True, fine_topk=1)

# Zero-copy perm-fused Prep + Core (no materialized Q/K/V/O gather/scatter)
out = sol_attn2.attention(q, k, v, beta=1.35, prefix=prefix, perm=perm, p_pin=p_pin)
```

## Kernel Benchmark & Zero-Spill Audit

```bash
# 32K smoke benchmark + cuobjdump zero-spill (LDL/STL=0) audit
python3 techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py \
    --tokens 32768 --heads 56 --prefix 479 --target-density 0.20 --audit-sass

# 76.5K-token MiniMax-H3 10s geometry on B300 (80% and 90% sparsity vs dense BF16 SDPA)
python3 techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py \
    --tokens 76544 --heads 56 --prefix 1024 --target-density 0.20
python3 techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py \
    --tokens 76544 --heads 56 --prefix 1024 --target-density 0.10

# Fixed-beta benchmark (disable density calibration with --target-density -1)
python3 techniques/sparse_backends/sol_attn2/benchmarks/bench_kernel.py \
    --tokens 32768 --heads 56 --prefix 479 --target-density -1 --beta 1.35
```

## Model Integrations

- **MiniMax-H3** (5s / 10s / 14.4s T2VA attention hook & comparison runner):
  [`models/minimax_h3/Sol-Attn2/`](../../../models/minimax_h3/Sol-Attn2/)

## Layout

```text
sol_attn2/
├── __init__.py          # Lazy unified SM100a / SM103a / SM120a dispatch
├── sm103/               # NVIDIA B200 (SM100a) & B300 (SM103a) Full4, FusedPerm & tcgen05 FP8 K64_bar
├── sm120/               # RTX PRO 6000 / RTX 5090 (SM120a) Full4 & 0-spill dense_core
├── benchmarks/          # Unified kernel latency + cuobjdump SASS spill audit
└── NOTICE.md            # Third-party attribution notices
```
