# Copyright 2024 MIT Han Lab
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

import torch
import triton
import triton.language as tl

__all__ = ["TritonRMSNorm2dFunc"]


@triton.jit
def _rms_norm_2d_fwd_fused(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Rrms,  # pointer to the 1/rms
    C,
    N,
    num_blocks,  # number of blocks along N
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    m_n = tl.program_id(0)
    m, n = m_n // num_blocks, m_n % num_blocks
    m64 = m.to(tl.int64)

    base_offset = m64 * C * N
    Y += base_offset
    X += base_offset
    Rrms += m64 * N

    cols = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x_sum_square = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    x_ptr = X + cols
    for _ in range(0, C):
        x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
        x_sum_square += x * x
        x_ptr += N
    mean_square = x_sum_square / C
    rrms = 1.0 / tl.sqrt(mean_square + eps)
    # Write rrms
    tl.store(Rrms + cols, rrms, mask=mask)

    # Normalize and apply linear transformation
    x_ptr = X + cols
    y_ptr = Y + cols
    for off in range(0, C):
        x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
        x_hat = x * rrms
        if HAS_WEIGHT:
            w = tl.load(W + off).to(tl.float32)
            y = x_hat * w
        else:
            y = x_hat
        if HAS_BIAS:
            b = tl.load(B + off).to(tl.float32)
            y = y + b
        # Write output
        tl.store(y_ptr, y, mask=mask)
        x_ptr += N
        y_ptr += N


@triton.jit
def _rms_norm_2d_bwd_dx_fused(
    DX,  # pointer to the input gradient
    DY,  # pointer to the output gradient
    DW,  # pointer to the partial sum of weights gradient
    DB,  # pointer to the partial sum of biases gradient
    X,  # pointer to the input
    W,  # pointer to the weights
    Rrms,  # pointer to the 1/rms
    C,
    N,  # number of spatial elements per channel
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # Map the program id to the elements of X, DX, and DY it should compute.
    m_n = tl.program_id(0)
    m, n = m_n // num_blocks, m_n % num_blocks
    m64 = m.to(tl.int64)
    m_n64 = m_n.to(tl.int64)

    base_offset = m64 * C * N
    X += base_offset
    DY += base_offset
    DX += base_offset
    Rrms += m64 * N

    cols = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    # Offset weights/biases gradient pointers for parallel reduction
    if HAS_WEIGHT:
        DW += m_n64 * C
    if HAS_BIAS:
        DB += m_n64 * C
    rrms = tl.load(Rrms + cols, mask=mask, other=1.0)

    # Load data to SRAM
    c1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    x_ptr = X + cols
    dy_ptr = DY + cols
    for off in range(0, C):
        x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr, mask=mask, other=0.0).to(tl.float32)
        # Compute dx
        xhat = x * rrms
        if HAS_WEIGHT:
            w = tl.load(W + off).to(tl.float32)
            wdy = w * dy
        else:
            wdy = dy
        xhat = tl.where(mask, xhat, 0.0)
        wdy = tl.where(mask, wdy, 0.0)
        c1 += xhat * wdy
        # Accumulate partial sums for dw/db in fp32
        if HAS_WEIGHT:
            tl.store(DW + off, tl.sum(dy * xhat, axis=0))
        if HAS_BIAS:
            tl.store(DB + off, tl.sum(dy, axis=0))
        x_ptr += N
        dy_ptr += N

    c1 /= C
    x_ptr = X + cols
    dy_ptr = DY + cols
    dx_ptr = DX + cols
    for off in range(0, C):
        x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr, mask=mask, other=0.0).to(tl.float32)
        xhat = x * rrms
        if HAS_WEIGHT:
            w = tl.load(W + off).to(tl.float32)
            wdy = w * dy
        else:
            wdy = dy
        dx = (wdy - (xhat * c1)) * rrms
        # Write dx
        tl.store(dx_ptr, dx, mask=mask)
        x_ptr += N
        dy_ptr += N
        dx_ptr += N


class TritonRMSNorm2dFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        x_contig = x.contiguous()
        w_contig = weight.contiguous() if weight is not None else None
        b_contig = bias.contiguous() if bias is not None else None

        # allocate contiguous output
        y = torch.empty_like(x_contig, memory_format=torch.contiguous_format)
        M, C = x_contig.shape[0], x_contig.shape[1]
        N = x_contig.numel() // (M * C) if (M * C) > 0 else 0
        rrms = torch.empty((M, N), dtype=torch.float32, device=x_contig.device)

        # Less than 64KB per feature: enqueue fused kernel
        BLOCK_SIZE = 256
        num_blocks = triton.cdiv(N, BLOCK_SIZE)
        num_warps = 8

        if M > 0 and C > 0 and N > 0:
            w_ptr = w_contig if w_contig is not None else x_contig
            b_ptr = b_contig if b_contig is not None else x_contig
            with torch.cuda.device(x_contig.device):
                _rms_norm_2d_fwd_fused[(M * num_blocks,)](
                    x_contig,
                    y,
                    w_ptr,
                    b_ptr,
                    rrms,
                    C,
                    N,
                    num_blocks,
                    eps,
                    BLOCK_SIZE=BLOCK_SIZE,
                    HAS_WEIGHT=w_contig is not None,
                    HAS_BIAS=b_contig is not None,
                    num_warps=num_warps,
                    num_ctas=1,
                )

        ctx.save_for_backward(x_contig, w_contig, b_contig, rrms)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, b, rrms = ctx.saved_tensors
        x = x.contiguous()
        dy = dy.contiguous()

        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        M, C = x.shape[0], x.shape[1]
        N = x.numel() // (M * C) if (M * C) > 0 else 0

        if M == 0 or C == 0 or N == 0:
            dw = torch.zeros_like(w) if w is not None else None
            db = torch.zeros_like(b) if b is not None else None
            return dx, dw, db, None

        num_blocks = triton.cdiv(N, ctx.BLOCK_SIZE)
        _dw = torch.empty((M * num_blocks, C), dtype=torch.float32, device=x.device) if w is not None else None
        _db = torch.empty((M * num_blocks, C), dtype=torch.float32, device=x.device) if b is not None else None

        w_ptr = w if w is not None else x
        dw_ptr = _dw if _dw is not None else x
        db_ptr = _db if _db is not None else x

        # enqueue kernel using forward pass heuristics
        # also compute partial sums for DW and DB
        with torch.cuda.device(x.device):
            _rms_norm_2d_bwd_dx_fused[(M * num_blocks,)](
                dx,
                dy,
                dw_ptr,
                db_ptr,
                x,
                w_ptr,
                rrms,
                C,
                N,
                num_blocks,
                BLOCK_SIZE=ctx.BLOCK_SIZE,
                HAS_WEIGHT=w is not None,
                HAS_BIAS=b is not None,
                num_warps=ctx.num_warps,
            )

        dw = _dw.sum(dim=0).to(w.dtype) if _dw is not None else None
        db = _db.sum(dim=0).to(b.dtype) if _db is not None else None
        return dx, dw, db, None
