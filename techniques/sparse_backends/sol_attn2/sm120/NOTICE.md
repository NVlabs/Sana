# Source provenance

This package contains a CUDA implementation of Sol-Attention-V2 Full4 for SM120a.
Its original SM120a native sources were validated at commit `90f615624`
in `sol2-aas/sm120`. The algorithm follows SM103a PeakAt14 at `504cf8561`.
The fixed-mask surrogate in `fixed.py` is from
`1b34cbca9:sol2-aas/dual/fixed.py` (unpack and mixed).
The CUDA graph check in benchmark.py is adapted from
`504cf8561:packages/sol-attn2-full4/benchmark.py`.
See the repository NOTICE.md and the notices in the corresponding source trees.

CUDA, PyTorch, and the host toolchain are separate dependencies with their own terms.
The historical FP8 comparison implementation, models and input data are held separately.
