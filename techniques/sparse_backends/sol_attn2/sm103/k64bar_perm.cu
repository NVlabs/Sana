// Native Blackwell sm_103a tcgen05 FP8 K64_bar Online Self-Refinement
// Unified single-file extension providing BOTH:
//   1. Hierarchical K256 -> K64 single-kernel fused path (with optional fused K + q_scale*Q, 0 extra HBM tensor):
//      - build_hier_fp8_c_kernel  : fused K (+ q_scale*Q) -> C64_fp8[H, NB, 128] + CG_fp8[H, NG_PAD, 128] + BIAS64 + BIAS_G
//      - flash_hier_tcgen05_kernel: Stage 1 tcgen05 FP8 over NB/4 K256_bar (4x less MMA & argmax)
//                                 + Stage 2 fused fine4 / fine8 on live SMEM sA x L2 C64_fp8 (HFMA2, 0 extra HBM reads)
//   2. Flat full-NB path (M=256 dual-pipeline, 148 persistent CTAs):
//      - build_fp8_k64bar_kernel + flash_k64bar_tcgen05_fp8_kernel
//   3. Deterministic stable bijection scatter: fused prefix + scatter_perm_k64bar_kernel
// Verified 0 LDL/STL local-memory spills on SM103a.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <map>
#include <mutex>
#include <utility>

namespace sol2_k64perm {

constexpr int MAX_NB = 2048;
constexpr int MAX_NG = 512;
constexpr int STG_A  = 3;
constexpr int STG_B  = 4;
constexpr int STG_T  = 2;

__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile("{\n.reg .pred P;\nL_W:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1;\n@P bra.uni L_D;\nbra.uni L_W;\nL_D:\n}\n"
                 :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tcgen05_commit(uint32_t mb) {
    asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xFFFFFFFF;\n@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n}\n"
                 :: "r"(mb) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst_smem, const CUtensorMap* tmap, int x0, int x1, uint32_t mb) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst_smem), "l"(tmap), "r"(x0), "r"(x1), "r"(mb) : "memory");
}
__device__ __forceinline__ void tmem_ld32_raw(uint32_t addr, float d[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
                   "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
                   "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
                   "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ uint4 ldg_nc_v4(const void* ptr) {
    uint4 u;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ptr));
    return u;
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint2 bf16x8_to_e4m3x8(uint4 u) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
    return make_uint2(f32x4_to_e4m3x4(f0.x, f0.y, f1.x, f1.y), f32x4_to_e4m3x4(f2.x, f2.y, f3.x, f3.y));
}
__device__ __forceinline__ uint2 bf16x8_kq_to_e4m3x8(uint4 uk, uint4 uq, float qs) {
    const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&uk);
    const __nv_bfloat162* bq = reinterpret_cast<const __nv_bfloat162*>(&uq);
    float2 k0 = __bfloat1622float2(bk[0]), q0 = __bfloat1622float2(bq[0]);
    float2 k1 = __bfloat1622float2(bk[1]), q1 = __bfloat1622float2(bq[1]);
    float2 k2 = __bfloat1622float2(bk[2]), q2 = __bfloat1622float2(bq[2]);
    float2 k3 = __bfloat1622float2(bk[3]), q3 = __bfloat1622float2(bq[3]);
    return make_uint2(
        f32x4_to_e4m3x4(k0.x + qs*q0.x, k0.y + qs*q0.y, k1.x + qs*q1.x, k1.y + qs*q1.y),
        f32x4_to_e4m3x4(k2.x + qs*q2.x, k2.y + qs*q2.y, k3.x + qs*q3.x, k3.y + qs*q3.y));
}

__device__ __forceinline__ void dot4_precvt_hfma2(
    uint4 xv, uint4 cv0, uint4 cv1, uint4 cv2, uint4 cv3,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    asm("{\n"
        ".reg .b16 x0,x1,c0,c1;\n"
        ".reg .b32 hx0,hx1,hc0,hc1;\n"
        "mov.b32 {x0,x1}, %4; cvt.rn.f16x2.e4m3x2 hx0, x0; cvt.rn.f16x2.e4m3x2 hx1, x1;\n"
        "mov.b32 {c0,c1}, %8;  cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %0, hx0, hc0, %0; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %0, hx1, hc1, %0;\n"
        "mov.b32 {c0,c1}, %12; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %1, hx0, hc0, %1; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %1, hx1, hc1, %1;\n"
        "mov.b32 {c0,c1}, %16; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %2, hx0, hc0, %2; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %2, hx1, hc1, %2;\n"
        "mov.b32 {c0,c1}, %20; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %3, hx0, hc0, %3; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %3, hx1, hc1, %3;\n"
        "mov.b32 {x0,x1}, %5; cvt.rn.f16x2.e4m3x2 hx0, x0; cvt.rn.f16x2.e4m3x2 hx1, x1;\n"
        "mov.b32 {c0,c1}, %9;  cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %0, hx0, hc0, %0; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %0, hx1, hc1, %0;\n"
        "mov.b32 {c0,c1}, %13; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %1, hx0, hc0, %1; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %1, hx1, hc1, %1;\n"
        "mov.b32 {c0,c1}, %17; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %2, hx0, hc0, %2; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %2, hx1, hc1, %2;\n"
        "mov.b32 {c0,c1}, %21; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %3, hx0, hc0, %3; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %3, hx1, hc1, %3;\n"
        "mov.b32 {x0,x1}, %6; cvt.rn.f16x2.e4m3x2 hx0, x0; cvt.rn.f16x2.e4m3x2 hx1, x1;\n"
        "mov.b32 {c0,c1}, %10; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %0, hx0, hc0, %0; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %0, hx1, hc1, %0;\n"
        "mov.b32 {c0,c1}, %14; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %1, hx0, hc0, %1; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %1, hx1, hc1, %1;\n"
        "mov.b32 {c0,c1}, %18; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %2, hx0, hc0, %2; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %2, hx1, hc1, %2;\n"
        "mov.b32 {c0,c1}, %22; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %3, hx0, hc0, %3; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %3, hx1, hc1, %3;\n"
        "mov.b32 {x0,x1}, %7; cvt.rn.f16x2.e4m3x2 hx0, x0; cvt.rn.f16x2.e4m3x2 hx1, x1;\n"
        "mov.b32 {c0,c1}, %11; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %0, hx0, hc0, %0; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %0, hx1, hc1, %0;\n"
        "mov.b32 {c0,c1}, %15; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %1, hx0, hc0, %1; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %1, hx1, hc1, %1;\n"
        "mov.b32 {c0,c1}, %19; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %2, hx0, hc0, %2; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %2, hx1, hc1, %2;\n"
        "mov.b32 {c0,c1}, %23; cvt.rn.f16x2.e4m3x2 hc0, c0; fma.rn.f16x2 %3, hx0, hc0, %3; cvt.rn.f16x2.e4m3x2 hc1, c1; fma.rn.f16x2 %3, hx1, hc1, %3;\n"
        "}\n"
        : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "r"(xv.x),  "r"(xv.y),  "r"(xv.z),  "r"(xv.w),
          "r"(cv0.x), "r"(cv0.y), "r"(cv0.z), "r"(cv0.w),
          "r"(cv1.x), "r"(cv1.y), "r"(cv1.z), "r"(cv1.w),
          "r"(cv2.x), "r"(cv2.y), "r"(cv2.z), "r"(cv2.w),
          "r"(cv3.x), "r"(cv3.y), "r"(cv3.z), "r"(cv3.w));
}
__device__ __forceinline__ float h2_sum_to_f32(uint32_t h2) {
    __half2 v = *reinterpret_cast<const __half2*>(&h2);
    float2 f = __half22float2(v);
    return f.x + f.y;
}

__device__ __forceinline__ void update_pair_f32x2(
    float s0, float s1, float b0, float b1, uint32_t k_q, float& bp_a, float& bp_b)
{
    asm("{\n"
        ".reg .b64 ss, bb, rr;\n"
        ".reg .b32 u0, u1, p0, p1;\n"
        ".reg .f32 f0, f1;\n"
        "mov.b64 ss, {%2, %3};\n"
        "mov.b64 bb, {%4, %5};\n"
        "add.rn.f32x2 rr, ss, bb;\n"
        "mov.b64 {u0, u1}, rr;\n"
        "lop3.b32 p0, u0, 0xFFFFF800, %6, 0xEA;\n"
        "lop3.b32 p1, u1, 0xFFFFF800, %6, 0xEA;\n"
        "mov.b32 f0, p0; mov.b32 f1, p1;\n"
        "max.f32 %0, %0, f0;\n"
        "max.f32 %1, %1, f1;\n"
        "}\n"
        : "+f"(bp_a), "+f"(bp_b)
        : "f"(s0), "f"(s1), "f"(b0), "f"(b1), "r"(k_q));
}

__device__ __forceinline__ void mma_fp8_m128n128k128(uint32_t tmem_d, uint32_t sa_smem, uint32_t sb_smem) {
    constexpr uint32_t id = 0x08200010u;
    asm volatile("{\n"
        ".reg .pred e;\n"
        ".reg .b32 a0,a1,a2,a3,b0,b1,b2,b3,dh;\n"
        ".reg .b64 da,db;\n"
        "elect.sync _|e, 0xFFFFFFFF;\n"
        "mov.b32 dh, 0x40004040;\n"
        "shr.u32 a0, %1, 4; and.b32 a0, a0, 0x3FFF; or.b32 a0, a0, 0x10000;\n"
        "add.u32 a1, a0, 2; add.u32 a2, a0, 4; add.u32 a3, a0, 6;\n"
        "shr.u32 b0, %2, 4; and.b32 b0, b0, 0x3FFF; or.b32 b0, b0, 0x10000;\n"
        "add.u32 b1, b0, 2; add.u32 b2, b0, 4; add.u32 b3, b0, 6;\n"
        "mov.b64 da, {a0,dh}; mov.b64 db, {b0,dh}; @e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %3, 0;\n"
        "mov.b64 da, {a1,dh}; mov.b64 db, {b1,dh}; @e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %3, 1;\n"
        "mov.b64 da, {a2,dh}; mov.b64 db, {b2,dh}; @e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %3, 1;\n"
        "mov.b64 da, {a3,dh}; mov.b64 db, {b3,dh}; @e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %3, 1;\n"
        "}\n" :: "r"(tmem_d), "r"(sa_smem), "r"(sb_smem), "r"(id) : "memory");
}

struct alignas(1024) SmemFlashK {
    alignas(1024) uint8_t sA[2][STG_A][16384];
    alignas(1024) uint8_t sB[STG_B][16384];
    alignas(128)  float   sBias[2][MAX_NB];
    alignas(8) uint64_t mb_a_full[2][STG_A], mb_a_empty[2][STG_A];
    alignas(8) uint64_t mb_b_full[STG_B],    mb_b_empty[STG_B];
    alignas(8) uint64_t mb_t_full[2][STG_T], mb_t_empty[2][STG_T];
    uint32_t tbase;
};
static_assert(sizeof(SmemFlashK) <= 232448u, "SmemFlashK exceeds 227 KB");

struct alignas(1024) SmemHierK {
    alignas(1024) uint8_t sA[2][STG_A][16384];
    alignas(1024) uint8_t sB[STG_B][16384];
    alignas(128)  float   sBiasG[2][MAX_NG];
    alignas(128)  float   sBias64[2][MAX_NB];
    alignas(8) uint64_t mb_a_full[2][STG_A], mb_a_empty[2][STG_A];
    alignas(8) uint64_t mb_b_full[STG_B],    mb_b_empty[STG_B];
    alignas(8) uint64_t mb_t_full[2][STG_T], mb_t_empty[2][STG_T];
    uint32_t tbase;
};
static_assert(sizeof(SmemHierK) <= 232448u, "SmemHierK exceeds 227 KB");

// =========================================================================
// PART 1: FLAT FULL-NB PATH
// =========================================================================
__global__ void __launch_bounds__(128, 8) build_fp8_k64bar_kernel(
    const __nv_bfloat16* __restrict__ K_bthd, const int32_t* __restrict__ PERM, const float* __restrict__ LAM,
    uint8_t* __restrict__ C_fp8, float* __restrict__ CN2, float* __restrict__ BIAS,
    int N_v, int H, int p_pin, int NB, int NB_PAD)
{
    const int b = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    if (b >= NB) {
        if (b < NB_PAD && tid < 8)
            reinterpret_cast<uint4*>(C_fp8 + ((size_t)h * NB_PAD + b) * 128)[tid] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int g = tid >> 4, lane16 = tid & 15;
    const int32_t* ph = PERM + (size_t)h * N_v + b * 64;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
    for (int r = g; r < 64; r += 8) {
        int tok = ph[r];
        uint4 u = ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + tok) * H + h) * 128)) + lane16);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
        acc[0]+=f0.x; acc[1]+=f0.y; acc[2]+=f1.x; acc[3]+=f1.y;
        acc[4]+=f2.x; acc[5]+=f2.y; acc[6]+=f3.x; acc[7]+=f3.y;
    }
    __shared__ float sAcc[8][128];
#pragma unroll
    for (int i = 0; i < 8; ++i) sAcc[g][lane16 * 8 + i] = acc[i];
    __syncthreads();

    float mu = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) mu += sAcc[r][tid];
    mu *= (1.0f / 64.0f);

    uint16_t e2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(mu), "f"(mu));
    C_fp8[((size_t)h * NB_PAD + b) * 128 + tid] = (uint8_t)(e2 & 0xFFu);

    float n2 = mu * mu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
    __shared__ float sN2[4];
    if ((tid & 31) == 0) sN2[tid >> 5] = n2;
    __syncthreads();
    if (tid == 0) {
        float cn2 = 0.5f * (sN2[0] + sN2[1] + sN2[2] + sN2[3]);
        CN2[(size_t)h * NB + b] = cn2;
        BIAS[(size_t)h * NB + b] = cn2 + LAM[(size_t)h * NB + b];
    }
}

template <bool USE_INER>
__global__ void __launch_bounds__(576, 1) flash_k64bar_tcgen05_fp8_kernel(
    const __nv_bfloat16* __restrict__ K_bthd, const int32_t* __restrict__ PERM,
    const __grid_constant__ CUtensorMap tmap_C,
    const float* __restrict__ BIAS, const float* __restrict__ INER_BONUS,
    int16_t* __restrict__ ASSIGN, uint32_t* __restrict__ CNT,
    int N_v, int H, int p_pin, int NB, int NB_PAD, int n_m256_tiles, int nb_tiles)
{
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<SmemFlashK*>(smem_raw);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < STG_A; ++i) {
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[side][i]), 128);
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[side][i]), 1);
            }
            for (int i = 0; i < STG_T; ++i) {
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[side][i]), 1);
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[side][i]), 128);
            }
        }
        for (int i = 0; i < STG_B; ++i) {
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_b_full[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_b_empty[i]), 1);
        }
    }
    __syncthreads();
    if (warp == 17) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&sm.tbase)) : "memory");
    }
    __syncthreads();
    const uint32_t tbase = sm.tbase;

    const int tot_tiles = H * n_m256_tiles;
    const int tiles_per_cta = (tot_tiles + gridDim.x - 1) / gridDim.x;
    const int ti_begin = blockIdx.x * tiles_per_cta;
    const int ti_end   = min(tot_tiles, ti_begin + tiles_per_cta);
    if (ti_begin >= ti_end) {
        __syncthreads();
        if (warp == 17) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
        return;
    }

    if (warp >= 8 && warp < 16) {
        const int side = (warp >= 12) ? 1 : 0;
        const int ltid = tid - (side ? 384 : 256);
        const int g = ltid >> 4, lane16 = ltid & 15;
        const int c_sw = (lane16 >> 1) ^ (g & 7);
        const int col_off = c_sw * 16 + (lane16 & 1) * 8;
        int abuf = 0, loaded = 0;
        uint32_t ph_ae = 0u;

        for (int ti = ti_begin; ti < ti_end; ++ti) {
            if (loaded >= STG_A) {
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[side][abuf]), (ph_ae >> abuf) & 1u);
                ph_ae ^= (1u << abuf);
            }
            const int h = ti / n_m256_tiles, tm = ti - h * n_m256_tiles;
            const int m0 = tm * 256 + side * 128;
            const int32_t* ph = PERM + (size_t)h * N_v;
            uint8_t* sa = sm.sA[side][abuf];
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);

            auto fetch4 = [&](int r0, uint4& o0, uint4& o1, uint4& o2, uint4& o3) {
                const int gp0 = m0 + r0, gp1 = gp0 + 8, gp2 = gp0 + 16, gp3 = gp0 + 24;
                const int t0 = (gp0 < N_v) ? __ldg(ph + gp0) : -1;
                const int t1 = (gp1 < N_v) ? __ldg(ph + gp1) : -1;
                const int t2 = (gp2 < N_v) ? __ldg(ph + gp2) : -1;
                const int t3 = (gp3 < N_v) ? __ldg(ph + gp3) : -1;
                o0 = (t0 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t0) * H + h) * 128)) + lane16) : z;
                o1 = (t1 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t1) * H + h) * 128)) + lane16) : z;
                o2 = (t2 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t2) * H + h) * 128)) + lane16) : z;
                o3 = (t3 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t3) * H + h) * 128)) + lane16) : z;
            };
            auto store4 = [&](int r0, uint4 u0, uint4 u1, uint4 u2, uint4 u3) {
                *reinterpret_cast<uint2*>(sa + (r0 +  0) * 128 + col_off) = bf16x8_to_e4m3x8(u0);
                *reinterpret_cast<uint2*>(sa + (r0 +  8) * 128 + col_off) = bf16x8_to_e4m3x8(u1);
                *reinterpret_cast<uint2*>(sa + (r0 + 16) * 128 + col_off) = bf16x8_to_e4m3x8(u2);
                *reinterpret_cast<uint2*>(sa + (r0 + 24) * 128 + col_off) = bf16x8_to_e4m3x8(u3);
            };

            uint4 u0, u1, u2, u3, n0, n1, n2, n3;
            fetch4(g +  0, u0, u1, u2, u3);
            fetch4(g + 32, n0, n1, n2, n3);
            store4(g +  0, u0, u1, u2, u3);
            fetch4(g + 64, u0, u1, u2, u3);
            store4(g + 32, n0, n1, n2, n3);
            fetch4(g + 96, n0, n1, n2, n3);
            store4(g + 64, u0, u1, u2, u3);
            store4(g + 96, n0, n1, n2, n3);

            mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[side][abuf]));
            abuf = (abuf + 1 == STG_A) ? 0 : (abuf + 1);
            ++loaded;
        }
    } else if (warp == 16) {
        if (lane == 0) {
            int st = 0, issued = 0;
            uint32_t ph_be = 0u;
            for (int ti = ti_begin; ti < ti_end; ++ti) {
                const int h = ti / n_m256_tiles;
                for (int b = 0; b < nb_tiles; ++b) {
                    if (issued >= STG_B) {
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_empty[st]), (ph_be >> st) & 1u);
                        ph_be ^= (1u << st);
                    }
                    uint32_t mb_bf = (uint32_t)__cvta_generic_to_shared(&sm.mb_b_full[st]);
                    mbar_expect_tx(mb_bf, 16384u);
                    tma_load_2d((uint32_t)__cvta_generic_to_shared(sm.sB[st]), &tmap_C, 0, h * NB_PAD + b * 128, mb_bf);
                    st = (st + 1) & (STG_B - 1);
                    ++issued;
                }
            }
        }
    } else if (warp == 17) {
        int abuf = 0, st = 0, tbuf = 0, mma_cnt = 0;
        uint32_t ph_af0 = 0u, ph_af1 = 0u, ph_bf = 0u, ph_te0 = 0u, ph_te1 = 0u;
        for (int ti = ti_begin; ti < ti_end; ++ti) {
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[0][abuf]), (ph_af0 >> abuf) & 1u);
            ph_af0 ^= (1u << abuf);
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[1][abuf]), (ph_af1 >> abuf) & 1u);
            ph_af1 ^= (1u << abuf);
            const uint32_t sa0 = (uint32_t)__cvta_generic_to_shared(sm.sA[0][abuf]);
            const uint32_t sa1 = (uint32_t)__cvta_generic_to_shared(sm.sA[1][abuf]);

            for (int b = 0; b < nb_tiles; ++b) {
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_full[st]), (ph_bf >> st) & 1u);
                ph_bf ^= (1u << st);
                const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm.sB[st]);

                if (mma_cnt >= STG_T) {
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[0][tbuf]), (ph_te0 >> tbuf) & 1u);
                    ph_te0 ^= (1u << tbuf);
                }
                mma_fp8_m128n128k128(tbase + (uint32_t)(tbuf * 256 + 0), sa0, sb);
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[0][tbuf]));

                if (mma_cnt >= STG_T) {
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[1][tbuf]), (ph_te1 >> tbuf) & 1u);
                    ph_te1 ^= (1u << tbuf);
                }
                mma_fp8_m128n128k128(tbase + (uint32_t)(tbuf * 256 + 128), sa1, sb);
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[1][tbuf]));
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_b_empty[st]));

                st = (st + 1) & (STG_B - 1);
                tbuf ^= 1;
                ++mma_cnt;
            }
            tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[0][abuf]));
            tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[1][abuf]));
            abuf = (abuf + 1 == STG_A) ? 0 : (abuf + 1);
        }
    } else {
        const int side = (warp >= 4) ? 1 : 0;
        const int row = tid - side * 128;
        const uint32_t row_tmem = ((uint32_t)row << 16) + (uint32_t)(side * 128);
        int tbuf = 0, cached_h = -1;
        uint32_t ph_tf = 0u;
        float* my_bias = sm.sBias[side];

        for (int ti = ti_begin; ti < ti_end; ++ti) {
            const int h = ti / n_m256_tiles, tm = ti - h * n_m256_tiles;
            const int gp = tm * 256 + side * 128 + row;

            if (h != cached_h) {
                if (side == 0) asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
                else           asm volatile("barrier.cta.sync 3, 128;" ::: "memory");
                for (int k = row; k < NB_PAD; k += 128)
                    my_bias[k] = (k < NB) ? (1024.0f - BIAS[(size_t)h * NB + k]) : -1e20f;
                if (side == 0) asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
                else           asm volatile("barrier.cta.sync 3, 128;" ::: "memory");
                cached_h = h;
            }

            const float ib = (USE_INER && INER_BONUS) ? INER_BONUS[h] : 0.f;
            const int cur_b = min(NB - 1, gp >> 6);
            float bp0 = 0.0f, bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;

            for (int b = 0; b < nb_tiles; ++b) {
                const int col0 = b * 128;
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[side][tbuf]), (ph_tf >> tbuf) & 1u);
                ph_tf ^= (1u << tbuf);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

                const uint32_t col_base = tbase + (uint32_t)(tbuf * 256) + row_tmem;
#pragma unroll 1
                for (int c32 = 0; c32 < 4; ++c32) {
                    const uint32_t base_k = (uint32_t)(col0 + c32 * 32);
                    if ((int)base_k >= NB) break;
                    float s32[32];
                    tmem_ld32_raw(col_base + (uint32_t)(c32 * 32), s32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    const float4* bp4 = reinterpret_cast<const float4*>(my_bias + base_k);
                    if constexpr (!USE_INER) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            float4 bv = bp4[q];
                            uint32_t k_q = base_k + (uint32_t)(4 * q);
                            update_pair_f32x2(s32[4*q+0], s32[4*q+1], bv.x, bv.y, k_q, bp0, bp1);
                            update_pair_f32x2(s32[4*q+2], s32[4*q+3], bv.z, bv.w, k_q, bp2, bp3);
                        }
                    } else {
                        const bool has_cur = (cur_b >= (int)base_k) && (cur_b < (int)base_k + 32);
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            float4 bv = bp4[q];
                            uint32_t k_q = base_k + (uint32_t)(4 * q);
                            float b0 = bv.x + ((has_cur && (int)(k_q+0) == cur_b) ? ib : 0.f);
                            float b1 = bv.y + ((has_cur && (int)(k_q+1) == cur_b) ? ib : 0.f);
                            float b2 = bv.z + ((has_cur && (int)(k_q+2) == cur_b) ? ib : 0.f);
                            float b3 = bv.w + ((has_cur && (int)(k_q+3) == cur_b) ? ib : 0.f);
                            update_pair_f32x2(s32[4*q+0], s32[4*q+1], b0, b1, k_q, bp0, bp1);
                            update_pair_f32x2(s32[4*q+2], s32[4*q+3], b2, b3, k_q, bp2, bp3);
                        }
                    }
                }
                mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[side][tbuf]));
                tbuf ^= 1;
            }

            uint32_t u0 = __float_as_uint(bp0);
            uint32_t u1 = __float_as_uint(bp1) | 1u;
            uint32_t u2 = __float_as_uint(bp2) | 2u;
            uint32_t u3 = __float_as_uint(bp3) | 3u;
            uint32_t best_p = max(max(u0, u1), max(u2, u3));
            int best_i = min((int)(best_p & 0x7FFu), NB - 1);
            if (gp < N_v) {
                ASSIGN[(size_t)h * N_v + gp] = (int16_t)best_i;
                atomicAdd(&CNT[(size_t)h * NB + best_i], 1u);
            }
        }
    }

    __syncthreads();
    if (warp == 17) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
    }
}

// =========================================================================
// PART 2: SINGLE-KERNEL FUSED HIERARCHICAL K256 -> K64 (+ FUSED K + alpha*Q)
// =========================================================================
template <bool USE_Q>
__global__ void __launch_bounds__(128, 8) build_hier_fp8_c_kernel(
    const __nv_bfloat16* __restrict__ K_bthd, const __nv_bfloat16* __restrict__ Q_bthd,
    const float* __restrict__ Q_SCALE, const int32_t* __restrict__ PERM, const float* __restrict__ LAM,
    uint8_t* __restrict__ C64_fp8, float* __restrict__ CN2_64, float* __restrict__ BIAS64,
    uint8_t* __restrict__ CG_fp8,  float* __restrict__ BIAS_G,
    int N_v, int H, int p_pin, int NB, int NG, int NG_PAD)
{
    const int g = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    if (g >= NG) {
        if (g < NG_PAD && tid < 8)
            reinterpret_cast<uint4*>(CG_fp8 + ((size_t)h * NG_PAD + g) * 128)[tid] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const float qs = (USE_Q && Q_SCALE) ? Q_SCALE[h] : 0.0f;
    const int grp = tid >> 4, lane16 = tid & 15;
    __shared__ float sAcc[8][128];
    __shared__ float sN2[4];
    float cg_sum = 0.0f;
    float lam_min = 1.0e30f;
    int valid_cnt = 0;

    for (int sub = 0; sub < 4; ++sub) {
        const int b = g * 4 + sub;
        if (b >= NB) break;
        ++valid_cnt;
        const int32_t* ph = PERM + (size_t)h * N_v + b * 64;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
        for (int r = grp; r < 64; r += 8) {
            int tok = ph[r];
            size_t base_off = (((size_t)(p_pin + tok) * H + h) * 128);
            uint4 uk = ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + base_off) + lane16);
            const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&uk);
            float2 k0 = __bfloat1622float2(bk[0]), k1 = __bfloat1622float2(bk[1]);
            float2 k2 = __bfloat1622float2(bk[2]), k3 = __bfloat1622float2(bk[3]);
            if constexpr (USE_Q) {
                uint4 uq = ldg_nc_v4(reinterpret_cast<const uint4*>(Q_bthd + base_off) + lane16);
                const __nv_bfloat162* bq = reinterpret_cast<const __nv_bfloat162*>(&uq);
                float2 q0 = __bfloat1622float2(bq[0]), q1 = __bfloat1622float2(bq[1]);
                float2 q2 = __bfloat1622float2(bq[2]), q3 = __bfloat1622float2(bq[3]);
                k0.x += qs*q0.x; k0.y += qs*q0.y; k1.x += qs*q1.x; k1.y += qs*q1.y;
                k2.x += qs*q2.x; k2.y += qs*q2.y; k3.x += qs*q3.x; k3.y += qs*q3.y;
            }
            acc[0]+=k0.x; acc[1]+=k0.y; acc[2]+=k1.x; acc[3]+=k1.y;
            acc[4]+=k2.x; acc[5]+=k2.y; acc[6]+=k3.x; acc[7]+=k3.y;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sAcc[grp][lane16 * 8 + i] = acc[i];
        __syncthreads();

        float mu = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) mu += sAcc[r][tid];
        mu *= (1.0f / 64.0f);
        cg_sum += mu;

        uint16_t e2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e2) : "f"(mu), "f"(mu));
        C64_fp8[((size_t)h * NB + b) * 128 + tid] = (uint8_t)(e2 & 0xFFu);

        float n2 = mu * mu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
        if ((tid & 31) == 0) sN2[tid >> 5] = n2;
        __syncthreads();
        if (tid == 0) {
            float cn2 = 0.5f * (sN2[0] + sN2[1] + sN2[2] + sN2[3]);
            float lm = LAM[(size_t)h * NB + b];
            CN2_64[(size_t)h * NB + b] = cn2;
            BIAS64[(size_t)h * NB + b] = cn2 + lm;
            lam_min = fminf(lam_min, lm);
        }
        __syncthreads();
    }

    float mug = cg_sum * (1.0f / (float)valid_cnt);
    uint16_t eg2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(eg2) : "f"(mug), "f"(mug));
    CG_fp8[((size_t)h * NG_PAD + g) * 128 + tid] = (uint8_t)(eg2 & 0xFFu);

    float ng2 = mug * mug;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ng2 += __shfl_xor_sync(0xffffffffu, ng2, off);
    if ((tid & 31) == 0) sN2[tid >> 5] = ng2;
    __syncthreads();
    if (tid == 0) {
        float cn2_g = 0.5f * (sN2[0] + sN2[1] + sN2[2] + sN2[3]);
        BIAS_G[(size_t)h * NG + g] = cn2_g + lam_min;
    }
}

template <bool USE_Q, int FINE_TOPK>
__global__ void __launch_bounds__(576, 1) flash_hier_tcgen05_kernel(
    const __nv_bfloat16* __restrict__ K_bthd, const __nv_bfloat16* __restrict__ Q_bthd,
    const float* __restrict__ Q_SCALE, const int32_t* __restrict__ PERM,
    const __grid_constant__ CUtensorMap tmap_CG,
    const uint8_t* __restrict__ C64_fp8, const float* __restrict__ BIAS_G, const float* __restrict__ BIAS64,
    int16_t* __restrict__ ASSIGN, uint32_t* __restrict__ CNT,
    int N_v, int H, int p_pin, int NB, int NG, int NG_PAD, int n_m256_tiles, int ng_tiles)
{
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<SmemHierK*>(smem_raw);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < STG_A; ++i) {
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[side][i]), 128);
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[side][i]), 128);
            }
            for (int i = 0; i < STG_T; ++i) {
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[side][i]), 1);
                mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[side][i]), 128);
            }
        }
        for (int i = 0; i < STG_B; ++i) {
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_b_full[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_b_empty[i]), 1);
        }
    }
    __syncthreads();
    if (warp == 17) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&sm.tbase)) : "memory");
    }
    __syncthreads();
    const uint32_t tbase = sm.tbase;

    const int tot_tiles = H * n_m256_tiles;
    const int tiles_per_cta = (tot_tiles + gridDim.x - 1) / gridDim.x;
    const int ti_begin = blockIdx.x * tiles_per_cta;
    const int ti_end   = min(tot_tiles, ti_begin + tiles_per_cta);
    if (ti_begin >= ti_end) {
        __syncthreads();
        if (warp == 17) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
        return;
    }

    if (warp >= 8 && warp < 16) {
        const int side = (warp >= 12) ? 1 : 0;
        const int ltid = tid - (side ? 384 : 256);
        const int g = ltid >> 4, lane16 = ltid & 15;
        const int c_sw = (lane16 >> 1) ^ (g & 7);
        const int col_off = c_sw * 16 + (lane16 & 1) * 8;
        int abuf = 0, loaded = 0;
        uint32_t ph_ae = 0u;

        for (int ti = ti_begin; ti < ti_end; ++ti) {
            if (loaded >= STG_A) {
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[side][abuf]), (ph_ae >> abuf) & 1u);
                ph_ae ^= (1u << abuf);
            }
            const int h = ti / n_m256_tiles, tm = ti - h * n_m256_tiles;
            const int m0 = tm * 256 + side * 128;
            const int32_t* ph = PERM + (size_t)h * N_v;
            const float qs = (USE_Q && Q_SCALE) ? Q_SCALE[h] : 0.0f;
            uint8_t* sa = sm.sA[side][abuf];
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
            for (int r0 = g; r0 < 128; r0 += 32) {
                const int gp0 = m0 + r0, gp1 = gp0 + 8, gp2 = gp0 + 16, gp3 = gp0 + 24;
                const int t0 = (gp0 < N_v) ? __ldg(ph + gp0) : -1;
                const int t1 = (gp1 < N_v) ? __ldg(ph + gp1) : -1;
                const int t2 = (gp2 < N_v) ? __ldg(ph + gp2) : -1;
                const int t3 = (gp3 < N_v) ? __ldg(ph + gp3) : -1;
                uint4 uk0 = (t0 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t0) * H + h) * 128)) + lane16) : z;
                uint4 uk1 = (t1 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t1) * H + h) * 128)) + lane16) : z;
                uint4 uk2 = (t2 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t2) * H + h) * 128)) + lane16) : z;
                uint4 uk3 = (t3 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(K_bthd + (((size_t)(p_pin + t3) * H + h) * 128)) + lane16) : z;
                if constexpr (!USE_Q) {
                    *reinterpret_cast<uint2*>(sa + (r0 +  0) * 128 + col_off) = bf16x8_to_e4m3x8(uk0);
                    *reinterpret_cast<uint2*>(sa + (r0 +  8) * 128 + col_off) = bf16x8_to_e4m3x8(uk1);
                    *reinterpret_cast<uint2*>(sa + (r0 + 16) * 128 + col_off) = bf16x8_to_e4m3x8(uk2);
                    *reinterpret_cast<uint2*>(sa + (r0 + 24) * 128 + col_off) = bf16x8_to_e4m3x8(uk3);
                } else {
                    uint4 uq0 = (t0 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(Q_bthd + (((size_t)(p_pin + t0) * H + h) * 128)) + lane16) : z;
                    *reinterpret_cast<uint2*>(sa + (r0 +  0) * 128 + col_off) = bf16x8_kq_to_e4m3x8(uk0, uq0, qs);
                    uint4 uq1 = (t1 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(Q_bthd + (((size_t)(p_pin + t1) * H + h) * 128)) + lane16) : z;
                    *reinterpret_cast<uint2*>(sa + (r0 +  8) * 128 + col_off) = bf16x8_kq_to_e4m3x8(uk1, uq1, qs);
                    uint4 uq2 = (t2 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(Q_bthd + (((size_t)(p_pin + t2) * H + h) * 128)) + lane16) : z;
                    *reinterpret_cast<uint2*>(sa + (r0 + 16) * 128 + col_off) = bf16x8_kq_to_e4m3x8(uk2, uq2, qs);
                    uint4 uq3 = (t3 >= 0) ? ldg_nc_v4(reinterpret_cast<const uint4*>(Q_bthd + (((size_t)(p_pin + t3) * H + h) * 128)) + lane16) : z;
                    *reinterpret_cast<uint2*>(sa + (r0 + 24) * 128 + col_off) = bf16x8_kq_to_e4m3x8(uk3, uq3, qs);
                }
            }
            mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[side][abuf]));
            abuf = (abuf + 1 == STG_A) ? 0 : (abuf + 1);
            ++loaded;
        }
    } else if (warp == 16) {
        if (lane == 0) {
            int st = 0, issued = 0;
            uint32_t ph_be = 0u;
            for (int ti = ti_begin; ti < ti_end; ++ti) {
                const int h = ti / n_m256_tiles;
                for (int b = 0; b < ng_tiles; ++b) {
                    if (issued >= STG_B) {
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_empty[st]), (ph_be >> st) & 1u);
                        ph_be ^= (1u << st);
                    }
                    uint32_t mb_bf = (uint32_t)__cvta_generic_to_shared(&sm.mb_b_full[st]);
                    mbar_expect_tx(mb_bf, 16384u);
                    tma_load_2d((uint32_t)__cvta_generic_to_shared(sm.sB[st]), &tmap_CG, 0, h * NG_PAD + b * 128, mb_bf);
                    st = (st + 1) & (STG_B - 1);
                    ++issued;
                }
            }
        }
    } else if (warp == 17) {
        int abuf = 0, st = 0, tbuf = 0, mma_cnt = 0;
        uint32_t ph_af0 = 0u, ph_af1 = 0u, ph_bf = 0u, ph_te0 = 0u, ph_te1 = 0u;
        for (int ti = ti_begin; ti < ti_end; ++ti) {
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[0][abuf]), (ph_af0 >> abuf) & 1u);
            ph_af0 ^= (1u << abuf);
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_a_full[1][abuf]), (ph_af1 >> abuf) & 1u);
            ph_af1 ^= (1u << abuf);
            const uint32_t sa0 = (uint32_t)__cvta_generic_to_shared(sm.sA[0][abuf]);
            const uint32_t sa1 = (uint32_t)__cvta_generic_to_shared(sm.sA[1][abuf]);

            for (int b = 0; b < ng_tiles; ++b) {
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_full[st]), (ph_bf >> st) & 1u);
                ph_bf ^= (1u << st);
                const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm.sB[st]);

                if (mma_cnt >= STG_T) {
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[0][tbuf]), (ph_te0 >> tbuf) & 1u);
                    ph_te0 ^= (1u << tbuf);
                }
                mma_fp8_m128n128k128(tbase + (uint32_t)(tbuf * 256 + 0), sa0, sb);
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[0][tbuf]));

                if (mma_cnt >= STG_T) {
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[1][tbuf]), (ph_te1 >> tbuf) & 1u);
                    ph_te1 ^= (1u << tbuf);
                }
                mma_fp8_m128n128k128(tbase + (uint32_t)(tbuf * 256 + 128), sa1, sb);
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[1][tbuf]));
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_b_empty[st]));

                st = (st + 1) & (STG_B - 1);
                tbuf ^= 1;
                ++mma_cnt;
            }
            abuf = (abuf + 1 == STG_A) ? 0 : (abuf + 1);
        }
    } else {
        const int side = (warp >= 4) ? 1 : 0;
        const int row = tid - side * 128;
        const uint32_t row_tmem = ((uint32_t)row << 16) + (uint32_t)(side * 128);
        int tbuf = 0, abuf = 0, cached_h = -1;
        uint32_t ph_tf = 0u;
        float* my_bg  = sm.sBiasG[side];
        float* my_b64 = sm.sBias64[side];

        for (int ti = ti_begin; ti < ti_end; ++ti) {
            const int h = ti / n_m256_tiles, tm = ti - h * n_m256_tiles;
            const int gp = tm * 256 + side * 128 + row;

            if (h != cached_h) {
                if (side == 0) asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
                else           asm volatile("barrier.cta.sync 3, 128;" ::: "memory");
                for (int k = row; k < NG_PAD; k += 128)
                    my_bg[k] = (k < NG) ? (1024.0f - BIAS_G[(size_t)h * NG + k]) : -1e20f;
                for (int k = row; k < NB; k += 128)
                    my_b64[k] = BIAS64[(size_t)h * NB + k];
                if (side == 0) asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
                else           asm volatile("barrier.cta.sync 3, 128;" ::: "memory");
                cached_h = h;
            }

            float bp0 = 0.0f, bp1 = 0.0f, bp2 = 0.0f, bp3 = 0.0f;
            for (int b = 0; b < ng_tiles; ++b) {
                const int col0 = b * 128;
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_t_full[side][tbuf]), (ph_tf >> tbuf) & 1u);
                ph_tf ^= (1u << tbuf);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

                const uint32_t col_base = tbase + (uint32_t)(tbuf * 256) + row_tmem;
#pragma unroll 1
                for (int c32 = 0; c32 < 4; ++c32) {
                    const uint32_t base_k = (uint32_t)(col0 + c32 * 32);
                    if ((int)base_k >= NG) break;
                    float s32[32];
                    tmem_ld32_raw(col_base + (uint32_t)(c32 * 32), s32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    const float4* bp4 = reinterpret_cast<const float4*>(my_bg + base_k);
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        float4 bv = bp4[q];
                        uint32_t k_q = base_k + (uint32_t)(4 * q);
                        update_pair_f32x2(s32[4*q+0], s32[4*q+1], bv.x, bv.y, k_q, bp0, bp1);
                        update_pair_f32x2(s32[4*q+2], s32[4*q+3], bv.z, bv.w, k_q, bp2, bp3);
                    }
                }
                mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_t_empty[side][tbuf]));
                tbuf ^= 1;
            }

            uint32_t u0 = __float_as_uint(bp0);
            uint32_t u1 = __float_as_uint(bp1) | 1u;
            uint32_t u2 = __float_as_uint(bp2) | 2u;
            uint32_t u3 = __float_as_uint(bp3) | 3u;
            uint32_t hi01 = max(u0, u1), lo01 = min(u0, u1);
            uint32_t hi23 = max(u2, u3), lo23 = min(u2, u3);
            uint32_t top1 = max(hi01, hi23);
            uint32_t top2 = max(min(hi01, hi23), max(lo01, lo23));
            const int g0 = min(NG - 1, (int)(top1 & 0x7FFu));
            const int g1 = min(NG - 1, (int)(top2 & 0x7FFu));

            int best_i = min(NB - 1, g0 * 4);
            if (gp < N_v) {
                const uint8_t* sa_row = sm.sA[side][abuf] + row * 128;
                const uint8_t* c64_h  = C64_fp8 + (size_t)h * NB * 128;
                const int r7 = row & 7;
                float best_v = -1.0e30f;
#pragma unroll 1
                for (int p = 0; p < FINE_TOPK; ++p) {
                    const int gg = (p == 0) ? g0 : g1;
                    const int c0 = min(NB - 1, gg * 4 + 0);
                    const int c1 = min(NB - 1, gg * 4 + 1);
                    const int c2 = min(NB - 1, gg * 4 + 2);
                    const int c3 = min(NB - 1, gg * 4 + 3);
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                    for (int ch = 0; ch < 8; ++ch) {
                        const uint4 xv  = *reinterpret_cast<const uint4*>(sa_row + (ch ^ r7) * 16);
                        const uint4 cv0 = ldg_nc_v4(c64_h + (size_t)c0 * 128 + ch * 16);
                        const uint4 cv1 = ldg_nc_v4(c64_h + (size_t)c1 * 128 + ch * 16);
                        const uint4 cv2 = ldg_nc_v4(c64_h + (size_t)c2 * 128 + ch * 16);
                        const uint4 cv3 = ldg_nc_v4(c64_h + (size_t)c3 * 128 + ch * 16);
                        dot4_precvt_hfma2(xv, cv0, cv1, cv2, cv3, a0, a1, a2, a3);
                    }
                    float v;
                    v = h2_sum_to_f32(a0) - my_b64[c0]; if (v > best_v) { best_v = v; best_i = c0; }
                    v = h2_sum_to_f32(a1) - my_b64[c1]; if (v > best_v) { best_v = v; best_i = c1; }
                    v = h2_sum_to_f32(a2) - my_b64[c2]; if (v > best_v) { best_v = v; best_i = c2; }
                    v = h2_sum_to_f32(a3) - my_b64[c3]; if (v > best_v) { best_v = v; best_i = c3; }
                }
                ASSIGN[(size_t)h * N_v + gp] = (int16_t)best_i;
                atomicAdd(&CNT[(size_t)h * NB + best_i], 1u);
            }
            mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_a_empty[side][abuf]));
            abuf = (abuf + 1 == STG_A) ? 0 : (abuf + 1);
        }
    }

    __syncthreads();
    if (warp == 17) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
    }
}

// =========================================================================
// PART 3: DETERMINISTIC STABLE BIJECTION PREFIX + SCATTER
// =========================================================================
template <int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32) scatter_perm_k64bar_kernel(
    const uint16_t* __restrict__ ASSIGN, const int32_t* __restrict__ PERM_IN,
    uint32_t* __restrict__ OFF, int32_t* __restrict__ PERM_OUT,
    int N_v, int nb)
{
    constexpr int BLOCK_THREADS = N_WARPS * 32;
    extern __shared__ uint32_t scatter_smem[];
    uint32_t* sOff    = scatter_smem;
    uint32_t* sBucket = sOff + N_WARPS * nb;
    __shared__ uint32_t sWarpScan[32];

    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t lanemask_lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));

    const int total_u4 = (N_WARPS * nb) >> 2;
    uint4* sOff4 = reinterpret_cast<uint4*>(sOff);
    for (int i = tid; i < total_u4; i += BLOCK_THREADS) sOff4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const uint16_t* asg    = ASSIGN + (size_t)h * N_v;
    const int32_t*  pin    = PERM_IN + (size_t)h * N_v;
    int32_t*        pout   = PERM_OUT + (size_t)h * N_v;
    uint32_t*       my_off = sOff + warp * nb;

    const int n_vecs        = (N_v + 31) >> 5;
    const int vecs_per_warp = (n_vecs + N_WARPS - 1) / N_WARPS;
    const int start_p       = min(N_v, warp * vecs_per_warp * 32);
    const int end_p         = min(N_v, (warp + 1) * vecs_per_warp * 32);

    if (start_p < end_p) {
        int p = start_p + lane;
        const int p_end4 = end_p - 96;
        for (; p < p_end4; p += 128) {
            uint32_t b0 = (uint32_t)asg[p];
            uint32_t b1 = (uint32_t)asg[p + 32];
            uint32_t b2 = (uint32_t)asg[p + 64];
            uint32_t b3 = (uint32_t)asg[p + 96];
            atomicAdd(&my_off[b0], 1u);
            atomicAdd(&my_off[b1], 1u);
            atomicAdd(&my_off[b2], 1u);
            atomicAdd(&my_off[b3], 1u);
        }
        for (; p < end_p; p += 32) {
            atomicAdd(&my_off[(uint32_t)asg[p]], 1u);
        }
    }
    __syncthreads();

    for (int b = tid; b < nb; b += BLOCK_THREADS) {
        uint32_t acc = 0u;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            uint32_t c = sOff[w * nb + b];
            sOff[w * nb + b] = acc;
            acc += c;
        }
        sBucket[b] = acc;
    }
    __syncthreads();

    const int chunk = (nb + BLOCK_THREADS - 1) / BLOCK_THREADS;
    const int b0 = tid * chunk;
    const int b1 = min(nb, b0 + chunk);
    uint32_t thread_sum = 0u;
    for (int b = b0; b < b1; ++b) thread_sum += sBucket[b];

    uint32_t x = thread_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) sWarpScan[warp] = x;
    __syncthreads();

    if (warp == 0) {
        uint32_t wv = (lane < N_WARPS) ? sWarpScan[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t y = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += y;
        }
        if (lane < N_WARPS) sWarpScan[lane] = wv;
    }
    __syncthreads();

    const uint32_t warp_base = (warp > 0) ? sWarpScan[warp - 1] : 0u;
    uint32_t base = warp_base + (x - thread_sum);
    for (int b = b0; b < b1; ++b) {
        uint32_t tot = sBucket[b];
        sBucket[b] = base;
        base += tot;
    }
    __syncthreads();

    uint32_t* ob = OFF + (size_t)h * nb;
    for (int b = tid; b < nb; b += BLOCK_THREADS) {
        uint32_t g = sBucket[b];
        ob[b] = g;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) sOff[w * nb + b] += g;
    }
    __syncthreads();

    if (start_p < end_p) {
        const int full_end = end_p & ~31;
        int base_p = start_p;
        auto scatter_full = [&](uint32_t b, int32_t v) __attribute__((always_inline)) {
            const uint32_t m    = __match_any_sync(0xFFFFFFFFu, b);
            const int leader    = __ffs(m) - 1;
            const uint32_t rank = (uint32_t)__popc(m & lanemask_lt);
            uint32_t pos = 0u;
            if (lane == leader) pos = atomicAdd(&my_off[b], (uint32_t)__popc(m));
            pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
            pout[pos + rank] = v;
        };
        for (; base_p + 96 < full_end; base_p += 128) {
            uint32_t kb0 = (uint32_t)asg[base_p + 0  + lane];
            uint32_t kb1 = (uint32_t)asg[base_p + 32 + lane];
            uint32_t kb2 = (uint32_t)asg[base_p + 64 + lane];
            uint32_t kb3 = (uint32_t)asg[base_p + 96 + lane];
            int32_t  kv0 = pin[base_p + 0  + lane];
            int32_t  kv1 = pin[base_p + 32 + lane];
            int32_t  kv2 = pin[base_p + 64 + lane];
            int32_t  kv3 = pin[base_p + 96 + lane];
            scatter_full(kb0, kv0);
            scatter_full(kb1, kv1);
            scatter_full(kb2, kv2);
            scatter_full(kb3, kv3);
        }
        for (; base_p < full_end; base_p += 32) {
            scatter_full((uint32_t)asg[base_p + lane], pin[base_p + lane]);
        }
        if (full_end < end_p) {
            const int p = full_end + lane;
            const bool valid = (p < end_p);
            const uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
            if (valid) {
                const uint32_t b    = (uint32_t)asg[p];
                const int32_t  v    = pin[p];
                const uint32_t m    = __match_any_sync(active, b);
                const int leader    = __ffs(m) - 1;
                const uint32_t rank = (uint32_t)__popc(m & lanemask_lt);
                uint32_t pos = 0u;
                if (lane == leader) pos = atomicAdd(&my_off[b], (uint32_t)__popc(m));
                pos = __shfl_sync(active, pos, leader);
                pout[pos + rank] = v;
            }
        }
    }
}

// =========================================================================
// HOST BINDINGS
// =========================================================================
inline void ensure_max_dyn_smem(const void* fn, int dev, int bytes, const char* name) {
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, int> configured;
    std::lock_guard<std::mutex> lk(mu);
    auto& cur = configured[{fn, dev}];
    if (cur >= bytes) return;
    cudaError_t err = cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute(", name, ") failed on device ", dev, ": ",
                cudaGetErrorString(err));
    cur = bytes;
}

inline void check_tensor(const torch::Tensor& t, torch::ScalarType dtype, torch::Device dev,
                         const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() && t.scalar_type() == dtype,
                name, " must be contiguous CUDA tensor of expected dtype on the active device");
}

inline void check_k_bthd(const torch::Tensor& K_bthd, int64_t p_pin, int& T, int& H, int& N_v) {
    TORCH_CHECK(K_bthd.is_cuda() && K_bthd.is_contiguous() && K_bthd.scalar_type() == torch::kBFloat16,
                "K_bthd must be contiguous CUDA bfloat16");
    TORCH_CHECK(K_bthd.dim() == 4 && K_bthd.size(0) == 1 && K_bthd.size(3) == 128 && K_bthd.size(2) > 0,
                "K_bthd must have shape [1, T, H, 128]");
    T = (int)K_bthd.size(1);
    H = (int)K_bthd.size(2);
    TORCH_CHECK(p_pin >= 0 && p_pin < T && (p_pin % 128) == 0,
                "p_pin must be a multiple of 128 in [0, T)");
    N_v = T - (int)p_pin;
    TORCH_CHECK(N_v >= 64, "T - p_pin must be at least 64");
}

void build_fp8_c(torch::Tensor K_bthd, torch::Tensor PERM, torch::Tensor LAM,
                 torch::Tensor C_fp8, torch::Tensor CN2, torch::Tensor BIAS, int64_t p_pin) {
    int T = 0, H = 0, N_v = 0;
    check_k_bthd(K_bthd, p_pin, T, H, N_v);
    const auto dev = K_bthd.device();
    c10::cuda::CUDAGuard guard(dev);
    check_tensor(PERM, torch::kInt32, dev, "PERM");
    check_tensor(LAM, torch::kFloat32, dev, "LAM");
    check_tensor(C_fp8, torch::kFloat8_e4m3fn, dev, "C_fp8");
    check_tensor(CN2, torch::kFloat32, dev, "CN2");
    check_tensor(BIAS, torch::kFloat32, dev, "BIAS");
    const int NB = N_v / 64;
    TORCH_CHECK(NB > 0 && NB <= MAX_NB, "NB must be in [1, 2048]");
    TORCH_CHECK(PERM.dim() == 2 && PERM.size(0) == H && PERM.size(1) == N_v, "PERM shape mismatch");
    TORCH_CHECK(LAM.dim() == 2 && LAM.size(0) == H && LAM.size(1) == NB, "LAM shape mismatch");
    TORCH_CHECK(CN2.dim() == 2 && CN2.size(0) == H && CN2.size(1) == NB, "CN2 shape mismatch");
    TORCH_CHECK(BIAS.dim() == 2 && BIAS.size(0) == H && BIAS.size(1) == NB, "BIAS shape mismatch");
    TORCH_CHECK(C_fp8.dim() == 3 && C_fp8.size(0) == H && C_fp8.size(2) == 128, "C_fp8 shape mismatch");
    const int NB_PAD = (int)C_fp8.size(1);
    TORCH_CHECK(NB_PAD >= NB && (NB_PAD % 128) == 0, "NB_PAD must be a multiple of 128 >= NB");
    build_fp8_k64bar_kernel<<<dim3(NB_PAD, H), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_bthd.data_ptr<at::BFloat16>()),
        PERM.data_ptr<int32_t>(), LAM.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(C_fp8.data_ptr()),
        CN2.data_ptr<float>(), BIAS.data_ptr<float>(), N_v, H, (int)p_pin, NB, NB_PAD);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool USE_INER>
void launch_flash_argmax(torch::Tensor K_bthd, torch::Tensor PERM, torch::Tensor C_fp8,
                         torch::Tensor BIAS, torch::Tensor INER_BONUS,
                         torch::Tensor ASSIGN, torch::Tensor CNT, int64_t p_pin) {
    int T = 0, H = 0, N_v = 0;
    check_k_bthd(K_bthd, p_pin, T, H, N_v);
    const auto dev = K_bthd.device();
    c10::cuda::CUDAGuard guard(dev);
    check_tensor(PERM, torch::kInt32, dev, "PERM");
    check_tensor(C_fp8, torch::kFloat8_e4m3fn, dev, "C_fp8");
    check_tensor(BIAS, torch::kFloat32, dev, "BIAS");
    check_tensor(ASSIGN, torch::kInt16, dev, "ASSIGN");
    check_tensor(CNT, torch::kInt32, dev, "CNT");
    const int NB = N_v / 64;
    TORCH_CHECK(NB > 0 && NB <= MAX_NB, "NB must be in [1, 2048]");
    TORCH_CHECK(PERM.dim() == 2 && PERM.size(0) == H && PERM.size(1) == N_v, "PERM shape mismatch");
    TORCH_CHECK(BIAS.dim() == 2 && BIAS.size(0) == H && BIAS.size(1) == NB, "BIAS shape mismatch");
    TORCH_CHECK(ASSIGN.dim() == 2 && ASSIGN.size(0) == H && ASSIGN.size(1) == N_v, "ASSIGN shape mismatch");
    TORCH_CHECK(CNT.dim() == 2 && CNT.size(0) == H && CNT.size(1) == NB, "CNT shape mismatch");
    TORCH_CHECK(C_fp8.dim() == 3 && C_fp8.size(0) == H && C_fp8.size(2) == 128, "C_fp8 shape mismatch");
    const int NB_PAD = (int)C_fp8.size(1);
    TORCH_CHECK(NB_PAD >= NB && (NB_PAD % 128) == 0, "NB_PAD must be multiple of 128 >= NB");
    if constexpr (USE_INER) {
        check_tensor(INER_BONUS, torch::kFloat32, dev, "INER_BONUS");
        TORCH_CHECK(INER_BONUS.dim() == 1 && INER_BONUS.size(0) == H, "INER_BONUS must have shape [H]");
    }

    CUtensorMap tmap_C;
    cuuint64_t gdim[2] = { 128ull, (cuuint64_t)H * (cuuint64_t)NB_PAD };
    cuuint64_t gstr[1] = { 128ull };
    cuuint32_t bdim[2] = { 128u, 128u };
    cuuint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tmap_C, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
        C_fp8.data_ptr(), gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");

    auto st = at::cuda::getCurrentCUDAStream();
    ensure_max_dyn_smem(
        reinterpret_cast<const void*>(flash_k64bar_tcgen05_fp8_kernel<USE_INER>),
        dev.index(), (int)sizeof(SmemFlashK), "flash_k64bar_tcgen05_fp8_kernel");
    const int n_m256_tiles = (N_v + 255) / 256;
    const int nb_tiles     = NB_PAD / 128;
    const float* ib_p = (USE_INER && INER_BONUS.numel() > 0) ? INER_BONUS.data_ptr<float>() : nullptr;
    flash_k64bar_tcgen05_fp8_kernel<USE_INER><<<148, 576, sizeof(SmemFlashK), st>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_bthd.data_ptr<at::BFloat16>()),
        PERM.data_ptr<int32_t>(), tmap_C, BIAS.data_ptr<float>(), ib_p,
        ASSIGN.data_ptr<int16_t>(), reinterpret_cast<uint32_t*>(CNT.data_ptr<int32_t>()),
        N_v, H, (int)p_pin, NB, NB_PAD, n_m256_tiles, nb_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flash_argmax(torch::Tensor K_bthd, torch::Tensor PERM, torch::Tensor C_fp8,
                  torch::Tensor BIAS, torch::Tensor INER_BONUS,
                  torch::Tensor ASSIGN, torch::Tensor CNT, int64_t p_pin, bool use_iner) {
    if (use_iner) launch_flash_argmax<true>(K_bthd, PERM, C_fp8, BIAS, INER_BONUS, ASSIGN, CNT, p_pin);
    else          launch_flash_argmax<false>(K_bthd, PERM, C_fp8, BIAS, INER_BONUS, ASSIGN, CNT, p_pin);
}

void build_hier_c(torch::Tensor K_bthd, torch::Tensor Q_bthd, torch::Tensor Q_SCALE,
                  torch::Tensor PERM, torch::Tensor LAM,
                  torch::Tensor C64_fp8, torch::Tensor CN2_64, torch::Tensor BIAS64,
                  torch::Tensor CG_fp8, torch::Tensor BIAS_G, int64_t p_pin, bool use_q) {
    int T = 0, H = 0, N_v = 0;
    check_k_bthd(K_bthd, p_pin, T, H, N_v);
    const auto dev = K_bthd.device();
    c10::cuda::CUDAGuard guard(dev);
    check_tensor(PERM, torch::kInt32, dev, "PERM");
    check_tensor(LAM, torch::kFloat32, dev, "LAM");
    check_tensor(C64_fp8, torch::kFloat8_e4m3fn, dev, "C64_fp8");
    check_tensor(CN2_64, torch::kFloat32, dev, "CN2_64");
    check_tensor(BIAS64, torch::kFloat32, dev, "BIAS64");
    check_tensor(CG_fp8, torch::kFloat8_e4m3fn, dev, "CG_fp8");
    check_tensor(BIAS_G, torch::kFloat32, dev, "BIAS_G");
    const int NB = N_v / 64, NG = (NB + 3) / 4;
    TORCH_CHECK(NB > 0 && NB <= MAX_NB && NG <= MAX_NG, "NB/NG out of supported range");
    TORCH_CHECK(PERM.dim() == 2 && PERM.size(0) == H && PERM.size(1) == N_v, "PERM shape mismatch");
    TORCH_CHECK(LAM.dim() == 2 && LAM.size(0) == H && LAM.size(1) == NB, "LAM shape mismatch");
    TORCH_CHECK(C64_fp8.dim() == 3 && C64_fp8.size(0) == H && C64_fp8.size(1) == NB && C64_fp8.size(2) == 128, "C64_fp8 shape mismatch");
    TORCH_CHECK(CN2_64.dim() == 2 && CN2_64.size(0) == H && CN2_64.size(1) == NB, "CN2_64 shape mismatch");
    TORCH_CHECK(BIAS64.dim() == 2 && BIAS64.size(0) == H && BIAS64.size(1) == NB, "BIAS64 shape mismatch");
    TORCH_CHECK(BIAS_G.dim() == 2 && BIAS_G.size(0) == H && BIAS_G.size(1) == NG, "BIAS_G shape mismatch");
    TORCH_CHECK(CG_fp8.dim() == 3 && CG_fp8.size(0) == H && CG_fp8.size(2) == 128, "CG_fp8 shape mismatch");
    const int NG_PAD = (int)CG_fp8.size(1);
    TORCH_CHECK(NG_PAD >= NG && (NG_PAD % 128) == 0, "NG_PAD must be multiple of 128 >= NG");
    if (use_q) {
        check_tensor(Q_bthd, torch::kBFloat16, dev, "Q_bthd");
        TORCH_CHECK(Q_bthd.sizes() == K_bthd.sizes(), "Q_bthd must match K_bthd shape");
        check_tensor(Q_SCALE, torch::kFloat32, dev, "Q_SCALE");
        TORCH_CHECK(Q_SCALE.dim() == 1 && Q_SCALE.size(0) == H, "Q_SCALE must have shape [H]");
    }
    auto st = at::cuda::getCurrentCUDAStream();
    if (use_q) {
        build_hier_fp8_c_kernel<true><<<dim3(NG_PAD, H), 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(K_bthd.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(Q_bthd.data_ptr<at::BFloat16>()),
            Q_SCALE.data_ptr<float>(), PERM.data_ptr<int32_t>(), LAM.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(C64_fp8.data_ptr()), CN2_64.data_ptr<float>(), BIAS64.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(CG_fp8.data_ptr()), BIAS_G.data_ptr<float>(),
            N_v, H, (int)p_pin, NB, NG, NG_PAD);
    } else {
        build_hier_fp8_c_kernel<false><<<dim3(NG_PAD, H), 128, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(K_bthd.data_ptr<at::BFloat16>()), nullptr, nullptr,
            PERM.data_ptr<int32_t>(), LAM.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(C64_fp8.data_ptr()), CN2_64.data_ptr<float>(), BIAS64.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(CG_fp8.data_ptr()), BIAS_G.data_ptr<float>(),
            N_v, H, (int)p_pin, NB, NG, NG_PAD);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool USE_Q, int FINE_TOPK>
void launch_hier(torch::Tensor K_bthd, torch::Tensor Q_bthd, torch::Tensor Q_SCALE,
                 torch::Tensor PERM, torch::Tensor C64_fp8, torch::Tensor CG_fp8,
                 torch::Tensor BIAS_G, torch::Tensor BIAS64,
                 torch::Tensor ASSIGN, torch::Tensor CNT, int64_t p_pin) {
    int T = 0, H = 0, N_v = 0;
    check_k_bthd(K_bthd, p_pin, T, H, N_v);
    const auto dev = K_bthd.device();
    c10::cuda::CUDAGuard guard(dev);
    check_tensor(PERM, torch::kInt32, dev, "PERM");
    check_tensor(C64_fp8, torch::kFloat8_e4m3fn, dev, "C64_fp8");
    check_tensor(CG_fp8, torch::kFloat8_e4m3fn, dev, "CG_fp8");
    check_tensor(BIAS_G, torch::kFloat32, dev, "BIAS_G");
    check_tensor(BIAS64, torch::kFloat32, dev, "BIAS64");
    check_tensor(ASSIGN, torch::kInt16, dev, "ASSIGN");
    check_tensor(CNT, torch::kInt32, dev, "CNT");
    const int NB = N_v / 64, NG = (NB + 3) / 4;
    TORCH_CHECK(NB > 0 && NB <= MAX_NB && NG <= MAX_NG, "NB/NG out of supported range");
    TORCH_CHECK(PERM.dim() == 2 && PERM.size(0) == H && PERM.size(1) == N_v, "PERM shape mismatch");
    TORCH_CHECK(C64_fp8.dim() == 3 && C64_fp8.size(0) == H && C64_fp8.size(1) == NB && C64_fp8.size(2) == 128, "C64_fp8 shape mismatch");
    TORCH_CHECK(BIAS_G.dim() == 2 && BIAS_G.size(0) == H && BIAS_G.size(1) == NG, "BIAS_G shape mismatch");
    TORCH_CHECK(BIAS64.dim() == 2 && BIAS64.size(0) == H && BIAS64.size(1) == NB, "BIAS64 shape mismatch");
    TORCH_CHECK(ASSIGN.dim() == 2 && ASSIGN.size(0) == H && ASSIGN.size(1) == N_v, "ASSIGN shape mismatch");
    TORCH_CHECK(CNT.dim() == 2 && CNT.size(0) == H && CNT.size(1) == NB, "CNT shape mismatch");
    TORCH_CHECK(CG_fp8.dim() == 3 && CG_fp8.size(0) == H && CG_fp8.size(2) == 128, "CG_fp8 shape mismatch");
    const int NG_PAD = (int)CG_fp8.size(1);
    TORCH_CHECK(NG_PAD >= NG && (NG_PAD % 128) == 0, "Invalid NB/NG_PAD");
    if constexpr (USE_Q) {
        check_tensor(Q_bthd, torch::kBFloat16, dev, "Q_bthd");
        TORCH_CHECK(Q_bthd.sizes() == K_bthd.sizes(), "Q_bthd must match K_bthd shape");
        check_tensor(Q_SCALE, torch::kFloat32, dev, "Q_SCALE");
        TORCH_CHECK(Q_SCALE.dim() == 1 && Q_SCALE.size(0) == H, "Q_SCALE must have shape [H]");
    }

    CUtensorMap tmap_CG;
    cuuint64_t gdim[2] = { 128ull, (cuuint64_t)H * (cuuint64_t)NG_PAD };
    cuuint64_t gstr[1] = { 128ull };
    cuuint32_t bdim[2] = { 128u, 128u };
    cuuint32_t estr[2] = { 1u, 1u };
    CUresult r = cuTensorMapEncodeTiled(
        &tmap_CG, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
        CG_fp8.data_ptr(), gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");

    auto st = at::cuda::getCurrentCUDAStream();
    ensure_max_dyn_smem(
        reinterpret_cast<const void*>(flash_hier_tcgen05_kernel<USE_Q, FINE_TOPK>),
        dev.index(), (int)sizeof(SmemHierK), "flash_hier_tcgen05_kernel");
    const int n_m256_tiles = (N_v + 255) / 256;
    const int ng_tiles     = NG_PAD / 128;
    flash_hier_tcgen05_kernel<USE_Q, FINE_TOPK><<<148, 576, sizeof(SmemHierK), st>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_bthd.data_ptr<at::BFloat16>()),
        USE_Q ? reinterpret_cast<const __nv_bfloat16*>(Q_bthd.data_ptr<at::BFloat16>()) : nullptr,
        USE_Q ? Q_SCALE.data_ptr<float>() : nullptr,
        PERM.data_ptr<int32_t>(), tmap_CG,
        reinterpret_cast<const uint8_t*>(C64_fp8.data_ptr()),
        BIAS_G.data_ptr<float>(), BIAS64.data_ptr<float>(),
        ASSIGN.data_ptr<int16_t>(), reinterpret_cast<uint32_t*>(CNT.data_ptr<int32_t>()),
        N_v, H, (int)p_pin, NB, NG, NG_PAD, n_m256_tiles, ng_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flash_hier_argmax(torch::Tensor K_bthd, torch::Tensor Q_bthd, torch::Tensor Q_SCALE,
                       torch::Tensor PERM, torch::Tensor C64_fp8, torch::Tensor CG_fp8,
                       torch::Tensor BIAS_G, torch::Tensor BIAS64,
                       torch::Tensor ASSIGN, torch::Tensor CNT, int64_t p_pin, bool use_q, int64_t fine_topk) {
    TORCH_CHECK(fine_topk == 1 || fine_topk == 2, "fine_topk must be 1 or 2");
    if (use_q && fine_topk == 2)      launch_hier<true, 2>(K_bthd, Q_bthd, Q_SCALE, PERM, C64_fp8, CG_fp8, BIAS_G, BIAS64, ASSIGN, CNT, p_pin);
    else if (use_q && fine_topk == 1) launch_hier<true, 1>(K_bthd, Q_bthd, Q_SCALE, PERM, C64_fp8, CG_fp8, BIAS_G, BIAS64, ASSIGN, CNT, p_pin);
    else if (fine_topk == 2)          launch_hier<false, 2>(K_bthd, Q_bthd, Q_SCALE, PERM, C64_fp8, CG_fp8, BIAS_G, BIAS64, ASSIGN, CNT, p_pin);
    else                              launch_hier<false, 1>(K_bthd, Q_bthd, Q_SCALE, PERM, C64_fp8, CG_fp8, BIAS_G, BIAS64, ASSIGN, CNT, p_pin);
}

template <int N_WARPS>
void launch_scatter_perm(const uint16_t* asg, const int32_t* pin, uint32_t* off, int32_t* pout,
                         int dev, int H, int N_v, int nb, cudaStream_t st) {
    const size_t dyn_smem = (size_t)(N_WARPS + 1) * (size_t)nb * sizeof(uint32_t);
    ensure_max_dyn_smem(
        reinterpret_cast<const void*>(scatter_perm_k64bar_kernel<N_WARPS>),
        dev, (int)dyn_smem, "scatter_perm_k64bar_kernel");
    scatter_perm_k64bar_kernel<N_WARPS><<<H, N_WARPS * 32, dyn_smem, st>>>(asg, pin, off, pout, N_v, nb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void scatter_perm(torch::Tensor ASSIGN, torch::Tensor PERM_IN, torch::Tensor CNT,
                  torch::Tensor OFF, torch::Tensor PERM_OUT) {
    TORCH_CHECK(ASSIGN.is_cuda() && ASSIGN.is_contiguous() && ASSIGN.scalar_type() == torch::kInt16 && ASSIGN.dim() == 2,
                "ASSIGN must be contiguous CUDA int16 [H, N_v]");
    const auto dev = ASSIGN.device();
    c10::cuda::CUDAGuard guard(dev);
    check_tensor(PERM_IN, torch::kInt32, dev, "PERM_IN");
    check_tensor(CNT, torch::kInt32, dev, "CNT");
    check_tensor(OFF, torch::kInt32, dev, "OFF");
    check_tensor(PERM_OUT, torch::kInt32, dev, "PERM_OUT");
    const int H = (int)ASSIGN.size(0), N_v = (int)ASSIGN.size(1);
    TORCH_CHECK(CNT.dim() == 2 && CNT.size(0) == H, "CNT shape mismatch");
    const int nb = (int)CNT.size(1);
    TORCH_CHECK(nb > 0 && nb <= MAX_NB, "nb must be in [1, MAX_NB]");
    TORCH_CHECK(PERM_IN.dim() == 2 && PERM_IN.size(0) == H && PERM_IN.size(1) == N_v, "PERM_IN shape mismatch");
    TORCH_CHECK(PERM_OUT.dim() == 2 && PERM_OUT.size(0) == H && PERM_OUT.size(1) == N_v, "PERM_OUT shape mismatch");
    TORCH_CHECK(OFF.dim() == 2 && OFF.size(0) == H && OFF.size(1) == nb, "OFF shape mismatch");
    if (H == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    const uint16_t* asg  = reinterpret_cast<const uint16_t*>(ASSIGN.data_ptr<int16_t>());
    const int32_t*  pin  = PERM_IN.data_ptr<int32_t>();
    uint32_t*       off  = reinterpret_cast<uint32_t*>(OFF.data_ptr<int32_t>());
    int32_t*        pout = PERM_OUT.data_ptr<int32_t>();
    if (nb <= 1700) launch_scatter_perm<32>(asg, pin, off, pout, dev.index(), H, N_v, nb, st);
    else            launch_scatter_perm<24>(asg, pin, off, pout, dev.index(), H, N_v, nb, st);
}

} // namespace sol2_k64perm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("build_fp8_c", &sol2_k64perm::build_fp8_c);
    m.def("flash_argmax", &sol2_k64perm::flash_argmax);
    m.def("build_hier_c", &sol2_k64perm::build_hier_c);
    m.def("flash_hier_argmax", &sol2_k64perm::flash_hier_argmax);
    m.def("scatter_perm", &sol2_k64perm::scatter_perm);
}
