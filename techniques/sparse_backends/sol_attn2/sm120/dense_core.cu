// SM120a Full4 Dense Fast Path (0% sparsity, 100% online per-block K64_bar key smoothing).
// Warpgroup-specialized 1D TMA (12 compute warps @ 160 regs + 4 producer warps @ 24 regs),
// 3-stage N128 pair ring, zero __syncthreads() in hot loop, zero local-memory spills.
#include "fragments.cuh"

namespace sol120 {

struct DenseArgs {
    const uint8_t *q, *k, *v, *kc;
    BF *out;
    int tq, tk, h, nq, nb, padded;
    float tail_delta;
};

__device__ __forceinline__ void mbar_init(uint64_t *mbar, int count) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t *mbar, uint32_t bytes) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *mbar) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
__device__ __forceinline__ void tma_bulk_1d(void *dst_smem, const void *src_gmem, uint32_t bytes, uint64_t *mbar) {
    uint32_t dst_addr = uint32_t(__cvta_generic_to_shared(dst_smem));
    uint32_t mbar_addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(src_gmem), "r"(bytes), "r"(mbar_addr) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *mbar, int phase) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra.uni LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

template<bool CheckTail>
__device__ __forceinline__ void consume_k64_dense(
    const uint8_t *smem_k, const uint8_t *smem_v, const RowTile &q, Output &sum,
    uint32_t smooth_packed, int tail_valid, int lane) {
    float d[8][4] = {};
    scores64(d, q, smem_k, lane);
    if constexpr (CheckTail) {
        if (tail_valid < 64) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int token = permute(i * 8 + (lane & 3) * 2);
                if (token >= tail_valid) d[i][0] = d[i][2] = -INFINITY;
                if (token + 1 >= tail_valid) d[i][1] = d[i][3] = -INFINITY;
            }
        }
    }
    float2 smooth = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&smooth_packed));
    float m_raw[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int rr = 2 * r;
            float m01 = fmaxf(fmaxf(d[i*4+0][rr], d[i*4+0][rr+1]), fmaxf(d[i*4+1][rr], d[i*4+1][rr+1]));
            float m23 = fmaxf(fmaxf(d[i*4+2][rr], d[i*4+2][rr+1]), fmaxf(d[i*4+3][rr], d[i*4+3][rr+1]));
            m_raw[i][r] = max_pair(fmaxf(m01, m23));
        }
    }
    float m0 = fmaf(fmaxf(m_raw[0][0], m_raw[1][0]), SL2, smooth.x);
    float m1 = fmaf(fmaxf(m_raw[0][1], m_raw[1][1]), SL2, smooth.y);
    if (__builtin_expect(__any_sync(ACTIVE, m0 - sum.base[0] > 12.f || m1 - sum.base[1] > 12.f), 0)) {
        m0 = fmaxf(m0, __shfl_xor_sync(ACTIVE, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(ACTIVE, m1, 2));
        rebase(sum, m0, m1);
    }
    const float off0 = smooth.x - sum.base[0];
    const float off1 = smooth.y - sum.base[1];
    constexpr float SL2_32 = SL2 * 0.03125f;
    const float toff0 = fmaf(off0, 0.03125f, 52.320300f / 256.f);
    const float toff1 = fmaf(off1, 0.03125f, 52.320300f / 256.f);
    const float bb0 = fmaf(off0, 1.5f / 512.f, 16.76005625f / 512.f);
    const float bb1 = fmaf(off1, 1.5f / 512.f, 16.76005625f / 512.f);
    Probability p;
    float units[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float t = fmaf(m_raw[i][r], SL2_32, r ? toff1 : toff0);
            float grid = __fadd_rd(t, 49152.f);
            int c = max(0x47400010, __float_as_int(grid));
            units[2 * i + r] = __uint_as_float(((uint32_t(c) + 928u) << 20) | (__float_as_uint(t) & 0x80000000u));
            float shift = __saturatef(grid - 49152.f);
            float b = fmaf(-.09375f, shift, r ? bb1 : bb0);
            p.a[2 * i + r] = probability_word(d + 4 * i, r * 2, b);
        }
    }
    unsigned a = scales4(units[0], units[1], units[2], units[3]);
    unsigned b = __shfl_xor_sync(ACTIVE, a, 2);
    p.sf = __byte_perm(a, b, (lane & 1) ? 0x7351 : 0x6240);
    accumulate(sum, p, smem_v, lane);
}

struct alignas(128) PairBuf {
    uint8_t k[2 * BLOCK_BYTES];
    uint8_t v[2 * BLOCK_BYTES];
};

template<int CWARPS, int STAGES>
struct alignas(128) WsDenseScratch {
    PairBuf pair[STAGES];
    uint8_t kc[2][BLOCK_BYTES];
    uint32_t smooth[CWARPS][64][8];
    uint64_t mbar_full[STAGES];
    uint64_t mbar_empty[STAGES];
    uint64_t mbar_kc_full[2];
    uint64_t mbar_kc_empty[2];
};

template<int CWARPS, int STAGES, int CREGS>
__global__ void __launch_bounds__((CWARPS + 4) * 32, 1) full4_dense_core(DenseArgs args) {
    extern __shared__ __align__(128) uint8_t workspace[];
    auto &s = *reinterpret_cast<WsDenseScratch<CWARPS, STAGES>*>(workspace);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qm = blockIdx.x, h = blockIdx.y;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; i++) {
            mbar_init(&s.mbar_full[i], 1);
            mbar_init(&s.mbar_empty[i], CWARPS);
        }
        mbar_init(&s.mbar_kc_full[0], 1);
        mbar_init(&s.mbar_kc_full[1], 1);
        mbar_init(&s.mbar_kc_empty[0], CWARPS);
        mbar_init(&s.mbar_kc_empty[1], CWARPS);
    }
    __syncthreads();

    const int n_chunks = (args.nb + 63) / 64;
    const int c_diag = min((qm * CWARPS * 16) / 4096, n_chunks - 1);

    if (warp >= CWARPS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        if (warp == CWARPS && lane == 0) {
            const uint8_t *k_head = args.k + size_t(h) * args.nb * BLOCK_BYTES;
            const uint8_t *v_head = args.v + size_t(h) * args.nb * BLOCK_BYTES;
            const uint8_t *kc_head = args.kc + size_t(h) * args.padded * BLOCK_BYTES;

            int p_slot = 0, p_issued = 0, kc_slot = 0;
            uint32_t p_ephase = 0, kc_ephase = 0;

            for (int ci = 0; ci < n_chunks; ci++) {
                const int cblk = (ci == 0) ? c_diag : (ci - (ci <= c_diag));
                const int blk_start = cblk * 64;
                const int blk_count = min(64, args.nb - blk_start);

                if (ci >= 2) {
                    mbar_wait(&s.mbar_kc_empty[kc_slot], (kc_ephase >> kc_slot) & 1);
                    kc_ephase ^= (1u << kc_slot);
                }
                mbar_expect_tx(&s.mbar_kc_full[kc_slot], BLOCK_BYTES);
                tma_bulk_1d(s.kc[kc_slot], kc_head + size_t(cblk) * BLOCK_BYTES, BLOCK_BYTES, &s.mbar_kc_full[kc_slot]);
                kc_slot ^= 1;

                for (int local = 0; local < blk_count; local += 2) {
                    if (p_issued >= STAGES) {
                        mbar_wait(&s.mbar_empty[p_slot], (p_ephase >> p_slot) & 1);
                        p_ephase ^= (1u << p_slot);
                    }
                    int blk_abs = blk_start + local;
                    uint32_t nb_here = (local + 1 < blk_count) ? (2 * BLOCK_BYTES) : BLOCK_BYTES;
                    mbar_expect_tx(&s.mbar_full[p_slot], 2 * nb_here);
                    tma_bulk_1d(s.pair[p_slot].k, k_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    tma_bulk_1d(s.pair[p_slot].v, v_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    p_slot = (p_slot + 1 == STAGES) ? 0 : (p_slot + 1);
                    p_issued++;
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREGS));
    const int w_glob = qm * CWARPS + warp;
    const bool valid_w = (w_glob * 16) < args.tq;
    RowTile q = valid_w ? load_rows(args.q + (size_t(h) * (args.nq * 8) + w_glob) * Q16_BYTES, lane) : RowTile{};
    Output sum = {};

    int c_slot = 0, kc_slot = 0;
    uint32_t c_fphase = 0, kc_fphase = 0;
    const int tail_rem = args.tk & 63;

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ci++) {
        const int cblk = (ci == 0) ? c_diag : (ci - (ci <= c_diag));
        const int blk_start = cblk * 64;
        const int blk_count = min(64, args.nb - blk_start);

        mbar_wait(&s.mbar_kc_full[kc_slot], (kc_fphase >> kc_slot) & 1);
        kc_fphase ^= (1u << kc_slot);

        float dc[8][4] = {};
        scores64(dc, q, s.kc[kc_slot], lane);
        if (lane == 0) mbar_arrive(&s.mbar_kc_empty[kc_slot]);
        kc_slot ^= 1;

#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int b = 0; b < 2; b++) {
                int col = permute(8 * j + 2 * (lane & 3) + b);
                auto pr = __floats2bfloat162_rn(dc[j][b] * SL2, dc[j][2 + b] * SL2);
                s.smooth[warp][sidx(col)][lane >> 2] = *reinterpret_cast<uint32_t*>(&pr);
            }
        }
        if (ci == 0) {
            float peak0 = -INFINITY, peak1 = -INFINITY;
            int last_col = args.nb - 1 - blk_start;
#pragma unroll 1
            for (int col = (lane & 3); col < blk_count; col += 4) {
                uint32_t sm = s.smooth[warp][sidx(col)][lane >> 2];
                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm));
                if (col == last_col) {
                    f.x += args.tail_delta;
                    f.y += args.tail_delta;
                }
                peak0 = fmaxf(peak0, f.x);
                peak1 = fmaxf(peak1, f.y);
            }
            sum.base[0] = max_quad(peak0) + 6.f;
            sum.base[1] = max_quad(peak1) + 6.f;
        }

        const bool is_last_chunk = (blk_start + blk_count == args.nb);
        const int fast_end = (is_last_chunk && (tail_rem != 0 || (blk_count & 1)))
                                 ? ((blk_count - 1) & ~1)
                                 : blk_count;
#pragma unroll 1
        for (int local = 0; local < fast_end; local += 2) {
            mbar_wait(&s.mbar_full[c_slot], (c_fphase >> c_slot) & 1);
            c_fphase ^= (1u << c_slot);
            const PairBuf &pb = s.pair[c_slot];
            uint32_t sm0 = s.smooth[warp][sidx(local)][lane >> 2];
            uint32_t sm1 = s.smooth[warp][sidx(local + 1)][lane >> 2];
            consume_k64_dense<false>(pb.k, pb.v, q, sum, sm0, 64, lane);
            consume_k64_dense<false>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, sm1, 64, lane);
            if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
            c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
        }
        if (__builtin_expect(fast_end < blk_count, 0)) {
            int local = fast_end;
            mbar_wait(&s.mbar_full[c_slot], (c_fphase >> c_slot) & 1);
            c_fphase ^= (1u << c_slot);
            const PairBuf &pb = s.pair[c_slot];
            int blk0 = blk_start + local;
            int tv0 = (blk0 == args.nb - 1 && tail_rem) ? tail_rem : 64;
            consume_k64_dense<true>(pb.k, pb.v, q, sum, s.smooth[warp][sidx(local)][lane >> 2], tv0, lane);
            if (local + 1 < blk_count) {
                int blk1 = blk0 + 1;
                int tv1 = (blk1 == args.nb - 1 && tail_rem) ? tail_rem : 64;
                consume_k64_dense<true>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, s.smooth[warp][sidx(local + 1)][lane >> 2], tv1, lane);
            }
            if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
            c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
        }
    }

    if (valid_w) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int row = w_glob * 16 + r * 8 + (lane >> 2);
            if (row < args.tq) {
                float l = sum.l[2 * r];
                float inv = l > 1.e-20f ? __frcp_rn(l) : 0.f;
                BF *o = args.out + (size_t(row) * args.h + h) * 128;
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    reinterpret_cast<__nv_bfloat162*>(o)[j * 4 + (lane & 3)] =
                        __floats2bfloat162_rn(sum.o[j][2 * r] * inv, sum.o[j][2 * r + 1] * inv);
                }
            }
        }
    }
}

} // namespace sol120

extern "C" int configure_dense() {
    return int(cudaFuncSetAttribute(
        sol120::full4_dense_core<12, 3, 160>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(sol120::WsDenseScratch<12, 3>)));
}

extern "C" int run_dense_core(const uint8_t *q, const uint8_t *k, const uint8_t *v, const uint8_t *kc,
                              sol120::BF *out, int tq, int tk, int h, cudaStream_t stream) {
    int nq = (tq + 127) / 128, nb = (tk + 63) / 64, padded = ((nb + 127) / 128) * 2;
    int tail = tk - 64 * (nb - 1);
    float tail_delta = log2f(float(tail)) - 6.f;
    sol120::DenseArgs args = {q, k, v, kc, out, tq, tk, h, nq, nb, padded, tail_delta};
    int gx = (tq + 191) / 192;
    sol120::full4_dense_core<12, 3, 160><<<dim3(gx, h), 16 * 32, sizeof(sol120::WsDenseScratch<12, 3>), stream>>>(args);
    return int(cudaGetLastError());
}
