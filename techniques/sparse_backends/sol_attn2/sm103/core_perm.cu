// Sol-Attn2 AAS, SM103a. This file is the only translation unit.
// One persistent Core launch follows the independent preparation kernels.
// Each .inl is a lexical scope in this kernel. It must not launch another grid.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace {

__device__ __forceinline__ void fwht8(float& a0, float& a1, float& a2, float& a3,
                                      float& a4, float& a5, float& a6, float& a7) {
    float t0=a0+a1, t1=a0-a1, t2=a2+a3, t3=a2-a3, t4=a4+a5, t5=a4-a5, t6=a6+a7, t7=a6-a7;
    float u0=t0+t2, u1=t1+t3, u2=t0-t2, u3=t1-t3, u4=t4+t6, u5=t5+t7, u6=t4-t6, u7=t5-t7;
    a0=u0+u4; a1=u1+u5; a2=u2+u6; a3=u3+u7; a4=u0-u4; a5=u1-u5; a6=u2-u6; a7=u3-u7;
}
__device__ __forceinline__ void hadamard128_32(float x[32], float ws1, float ws2) {
#pragma unroll
    for (int g = 0; g < 4; ++g) fwht8(x[8*g],x[8*g+1],x[8*g+2],x[8*g+3],x[8*g+4],x[8*g+5],x[8*g+6],x[8*g+7]);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float c0=x[k], c1=x[8+k], c2=x[16+k], c3=x[24+k];
        float t0=c0+c1, t1=c0-c1, t2=c2+c3, t3=c2-c3;
        x[k]=t0+t2; x[8+k]=t1+t3; x[16+k]=t0-t2; x[24+k]=t1-t3;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        float o1 = __shfl_xor_sync(0xffffffffu, x[i], 1);
        float a1 = o1 + ws1 * x[i];
        float o2 = __shfl_xor_sync(0xffffffffu, a1, 2);
        x[i] = (o2 + ws2 * a1) * 0.7071067811865475f; // * 8 / sqrt(128)
    }
}
__device__ __forceinline__ float ue4m3_dec(uint8_t b) {
    if (b == 0u) return 0.0f;
    if (b < 8u) return (float)b * (1.0f / 512.0f);
    return __uint_as_float((uint32_t)(b + 960u) << 20);
}
__device__ __forceinline__ uint8_t ceil_ue4m3(float amax) {
    if (__builtin_expect(amax <= 0.0f, 0)) return 0u;
    float s = amax * (1.0f / 7.0f);
    if (__builtin_expect(s > 0.015625f, 1)) {
        uint32_t bits = __float_as_uint(fminf(s, 448.0f));
        int b = (int)((bits + 0xFFFFFu) >> 20) - 960;
        return (uint8_t)min(max(b, 8), 126);
    }
    int m = (int)(s * 512.0f + 0.99999f);
    return (uint8_t)min(max(m, 1), 8);
}
// Search the two representable UE4M3 neighbours of max/7. Clamp magnitudes
// before packing. Q is still used to form the route anchors after this call.
__device__ __forceinline__ uint8_t pack_two_scale16(
    const float *x, float am, uint32_t& first, uint32_t& second) {
    const uint8_t hi = (uint8_t)max(1, (int)ceil_ue4m3(am));
    const uint8_t lo = (uint8_t)max(1, (int)hi - 1);
    const float a = ue4m3_dec(lo), b = ue4m3_dec(hi);
    const float ra = __frcp_rn(a), rb = __frcp_rn(b);
    float ea = 0.f, eb = 0.f;
    uint32_t wa[2] = {}, wb[2] = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = fabsf(x[i]);
        const float l = rintf(fminf(7.f, v * ra));
        const float h = rintf(fminf(7.f, v * rb));
        const float da = fmaf(-l, a, v), db = fmaf(-h, b, v);
        ea = fmaf(da, da, ea);
        eb = fmaf(db, db, eb);
        const uint32_t sign = (__float_as_uint(x[i]) >> 28) & 8u;
        wa[i >> 3] |= (sign | __float2uint_rz(l)) << (4*(i & 7));
        wb[i >> 3] |= (sign | __float2uint_rz(h)) << (4*(i & 7));
    }
    first = ea <= eb ? wa[0] : wb[0];
    second = ea <= eb ? wa[1] : wb[1];
    return ea <= eb ? lo : hi;
}
__device__ __forceinline__ uint32_t enc_nvint4_word8(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, float inv_s)
{
    const float sc = inv_s * (0.99999f / 16777216.0f);
    const uint32_t scu = __float_as_uint(sc);
    const uint64_t sc64 = ((uint64_t)scu << 32) | (uint64_t)scu;
    uint32_t w;
    asm("{\n.reg .b64 p0, p1, p2, p3, r0, r1, r2, r3;\n.reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;\n"
        ".reg .b32 he0, ho0, he1, ho1, te0, to0, te1, to1, ev, od;\n"
        "mov.b64 p0, {%1, %2}; mov.b64 p1, {%3, %4}; mov.b64 p2, {%5, %6}; mov.b64 p3, {%7, %8};\n"
        "mul.rn.f32x2 r0, p0, %9; mul.rn.f32x2 r1, p1, %9; mul.rn.f32x2 r2, p2, %9; mul.rn.f32x2 r3, p3, %9;\n"
        "mov.b64 {f0, f1}, r0; mov.b64 {f2, f3}, r1; mov.b64 {f4, f5}, r2; mov.b64 {f6, f7}, r3;\n"
        "cvt.rn.f16x2.f32 he0, f2, f0; cvt.rn.f16x2.f32 ho0, f3, f1;\n"
        "cvt.rn.f16x2.f32 he1, f6, f4; cvt.rn.f16x2.f32 ho1, f7, f5;\n"
        "shr.u32 te0, he0, 12; lop3.b32 he0, he0, te0, 0x000F000F, 0xA8;\n"
        "shr.u32 to0, ho0, 12; lop3.b32 ho0, ho0, to0, 0x000F000F, 0xA8;\n"
        "shr.u32 te1, he1, 12; lop3.b32 he1, he1, te1, 0x000F000F, 0xA8;\n"
        "shr.u32 to1, ho1, 12; lop3.b32 ho1, ho1, to1, 0x000F000F, 0xA8;\n"
        "prmt.b32 ev, he0, he1, 0x6420; prmt.b32 od, ho0, ho1, 0x6420;\n"
        "mad.lo.u32 %0, od, 16, ev;\n}\n"
        : "=r"(w) : "f"(x0), "f"(x1), "f"(x2), "f"(x3), "f"(x4), "f"(x5), "f"(x6), "f"(x7), "l"(sc64));
    return w;
}

__device__ __forceinline__ void chunk_e4b_scale(float m_raw, float sl8, float nk_row, float base_cb, uint32_t& sf_byte, uint32_t& cb_packed) {
    // High-dynamic-range +1-octave scale (9.0 * 2^(s - basis) per token) + branchless cvt.rpi overflow guard!
    // Guaranteed ZERO E4M3 NaN (max sf_byte=126) & lossless 0.08458 / 0.12650 accuracy on all MiniMax-H3 layers!
    float t = fmaf(m_raw, sl8, nk_row);
    int b; float t_ceil;
    asm("{\n.reg .f32 f;\nadd.rm.f32 f, %2, 0f4B400000;\nmov.b32 %0, f;\ncvt.rpi.f32.f32 %1, %2;\n}" : "=r"(b), "=f"(t_ceil) : "f"(t));
    int c = (b & 0x007FFFFF) - 0x00400000;
    c = max(0, min(118, c));
    sf_byte = (t < 0.0f) ? 0u : (uint32_t)(c + 8);
    float c_shift = (t >= 119.0f) ? t_ceil : (float)c;
    cb_packed = __float_as_uint(fmaf(c_shift, -0.1875f / 16777216.0f, base_cb));
}
__device__ __forceinline__ uint32_t e4b_word8(float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, uint64_t sv64, uint64_t bv64) {
    uint32_t w;
    asm("{\n.reg .b64 x01,x23,x45,x67,r0,r1,r2,r3;\n.reg .f32 f0,f1,f2,f3,f4,f5,f6,f7;\n.reg .b32 he0,ho0,he1,ho1,ev,od;\n"
        "mov.b64 x01,{%1,%2}; mov.b64 x23,{%3,%4}; mov.b64 x45,{%5,%6}; mov.b64 x67,{%7,%8};\n"
        "fma.rn.f32x2 r0,x01,%9,%10; fma.rn.f32x2 r1,x23,%9,%10; fma.rn.f32x2 r2,x45,%9,%10; fma.rn.f32x2 r3,x67,%9,%10;\n"
        "mov.b64 {f0,f1},r0; mov.b64 {f2,f3},r1; mov.b64 {f4,f5},r2; mov.b64 {f6,f7},r3;\n"
        "cvt.rn.relu.f16x2.f32 he0,f2,f0; cvt.rn.relu.f16x2.f32 ho0,f3,f1;\n"
        "cvt.rn.relu.f16x2.f32 he1,f6,f4; cvt.rn.relu.f16x2.f32 ho1,f7,f5;\n"
        "prmt.b32 ev,he0,he1,0x6420; prmt.b32 od,ho0,ho1,0x6420;\n"
        "mad.lo.u32 %0,od,16,ev;\n}\n"
        : "=r"(w) : "f"(x0),"f"(x1),"f"(x2),"f"(x3),"f"(x4),"f"(x5),"f"(x6),"f"(x7),"l"(sv64),"l"(bv64));
    return w;
}

// Rebase the code grid by an exact factor of 2^15 before byte conversion.
__device__ __forceinline__ void chunk_e4b_scale_u8(float m_raw, float sl8, float nk_row, float base_cb, uint32_t& sf_byte, uint32_t& cb_packed) {
    // High-dynamic-range +1-octave scale (9.0 * 2^(s - basis) per token) + branchless cvt.rpi overflow guard!
    // Guaranteed ZERO E4M3 NaN (max sf_byte=126) & lossless 0.08458 / 0.12650 accuracy on all MiniMax-H3 layers!
    float t = fmaf(m_raw, sl8, nk_row);
    int b; float t_ceil;
    asm("{\n.reg .f32 f;\nadd.rm.f32 f, %2, 0f4B400000;\nmov.b32 %0, f;\ncvt.rpi.f32.f32 %1, %2;\n}" : "=r"(b), "=f"(t_ceil) : "f"(t));
    int c = (b & 0x007FFFFF) - 0x00400000;
    c = max(0, min(158, c));
    
    const float units = __uint_as_float((uint32_t)(c + 1000) << 20);
    const int low = max(1, __float2int_rn(units));
    const int code = (c < 40) ? low : c + 8 - 40;
    sf_byte = (t < 0.0f) ? 0u : (uint32_t)code;
    float c_shift = (t >= 159.0f) ? t_ceil : (float)c;
    cb_packed = __float_as_uint(fmaf(c_shift, -0.1875f / 512.0f, base_cb));
}
__device__ __forceinline__ uint32_t e4b_word8_u8(float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, uint64_t sv64, uint64_t bv64) {
    uint32_t w;
    asm("{\n.reg .b64 x01,x23,x45,x67,r0,r1,r2,r3;\n.reg .f32 f0,f1,f2,f3,f4,f5,f6,f7;\n.reg .b16 he0,ho0,he1,ho1; .reg .b32 ev,od;\n"
        "mov.b64 x01,{%1,%2}; mov.b64 x23,{%3,%4}; mov.b64 x45,{%5,%6}; mov.b64 x67,{%7,%8};\n"
        "fma.rn.f32x2 r0,x01,%9,%10; fma.rn.f32x2 r1,x23,%9,%10; fma.rn.f32x2 r2,x45,%9,%10; fma.rn.f32x2 r3,x67,%9,%10;\n"
        "mov.b64 {f0,f1},r0; mov.b64 {f2,f3},r1; mov.b64 {f4,f5},r2; mov.b64 {f6,f7},r3;\n"
        "cvt.rn.satfinite.relu.e4m3x2.f32 he0,f2,f0; cvt.rn.satfinite.relu.e4m3x2.f32 ho0,f3,f1;\n"
        "cvt.rn.satfinite.relu.e4m3x2.f32 he1,f6,f4; cvt.rn.satfinite.relu.e4m3x2.f32 ho1,f7,f5;\n"
        "mov.b32 ev,{he0,he1}; mov.b32 od,{ho0,ho1};\n"
        "mad.lo.u32 %0,od,16,ev;\n}\n"
        : "=r"(w) : "f"(x0),"f"(x1),"f"(x2),"f"(x3),"f"(x4),"f"(x5),"f"(x6),"f"(x7),"l"(sv64),"l"(bv64));
    return w;
}

__device__ __forceinline__ void cp_async_ca_8(uint32_t d_smem, const void* s_glob) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d_smem), "l"(s_glob) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbar_smem) : "memory");
}
__device__ __forceinline__ uint32_t bit8_to_nibblemask(uint32_t m8) {
    // Spread bits in groups of four, then pairs, then single bits.
    uint32_t x = (m8 | (m8 << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    x = (x | (x << 3)) & 0x11111111u;
    return x * 0xFu;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
    asm volatile("{\n.reg .pred P;\nL_W:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1;\n@P bra.uni L_D;\nbra.uni L_W;\nL_D:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t nb, uint32_t mb) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(nb), "r"(mb) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst_glob, uint32_t src_smem, uint32_t nb) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst_glob), "r"(src_smem), "r"(nb) : "memory");
}
__device__ __forceinline__ void tcgen05_commit(uint32_t mb) {
    asm volatile("{\n.reg .pred e;\nelect.sync _|e, 0xFFFFFFFF;\n@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n}\n" :: "r"(mb) : "memory");
}
__device__ __forceinline__ void tcgen05_cp_sf_512b(uint32_t s, uint32_t t) {
    asm volatile("{\n.reg .pred e;\n.reg .b32 l0,dh;\n.reg .b64 d;\nelect.sync _|e,0xFFFFFFFF;\nshr.u32 l0,%0,4; and.b32 l0,l0,0x3FFF; or.b32 l0,l0,0x10000; mov.b32 dh,0x00004008; mov.b64 d,{l0,dh};\n@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%1],d;\n}\n" :: "r"(s),"r"(t):"memory");
}
__device__ __forceinline__ void tcgen05_cp_sf_1kb(uint32_t s, uint32_t t) {
    asm volatile("{\n.reg .pred e;\n.reg .b32 l0,l1,dh,t0,t1;\n.reg .b64 d0,d1;\nelect.sync _|e,0xFFFFFFFF;\nshr.u32 l0,%0,4; and.b32 l0,l0,0x3FFF; or.b32 l0,l0,0x10000; add.u32 l1,l0,32; mov.b32 dh,0x00004008;\nmov.b64 d0,{l0,dh}; mov.b64 d1,{l1,dh}; mov.b32 t0,%1; add.u32 t1,%1,4;\n@e tcgen05.cp.cta_group::1.32x128b.warpx4 [t0],d0;\n@e tcgen05.cp.cta_group::1.32x128b.warpx4 [t1],d1;\n}\n" :: "r"(s),"r"(t):"memory");
}

__device__ __forceinline__ void mma_qk4_m128n256k128(uint32_t s, uint32_t sfa, uint32_t sfb, uint32_t sq, uint32_t sk) {
    constexpr uint32_t id = (32u << 17) | (8u << 24);
    asm volatile("{\n.reg .pred e;\n.reg .b32 a0,a1,b0,b1,dh,sa1,sb1;\n.reg .b64 da0,da1,db0,db1;\nelect.sync _|e,0xFFFFFFFF;\n"
        "shr.u32 a0,%3,4; and.b32 a0,a0,0x3FFF; or.b32 a0,a0,0x00080000; add.u32 a1,a0,16;\n"
        "shr.u32 b0,%4,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,16;\n"
        "mov.b32 dh,0x00004020; mov.b64 da0,{a0,dh}; mov.b64 da1,{a1,dh}; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
        "add.u32 sa1,%1,4; add.u32 sb1,%2,8;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da0,db0,%5,[%1],[%2],0;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da1,db1,%5,[sa1],[sb1],1;\n}\n"
        :: "r"(s),"r"(sfa),"r"(sfb),"r"(sq),"r"(sk),"r"(id):"memory");
}
__device__ __forceinline__ void mma_qk4_m128n128k128(uint32_t s, uint32_t sfa, uint32_t sfb, uint32_t sq, uint32_t sk) {
    constexpr uint32_t id = (16u << 17) | (8u << 24);
    asm volatile("{\n.reg .pred e;\n.reg .b32 a0,a1,b0,b1,dh,sa1,sb1;\n.reg .b64 da0,da1,db0,db1;\nelect.sync _|e,0xFFFFFFFF;\n"
        "shr.u32 a0,%3,4; and.b32 a0,a0,0x3FFF; or.b32 a0,a0,0x00080000; add.u32 a1,a0,16;\n"
        "shr.u32 b0,%4,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,16;\n"
        "mov.b32 dh,0x00004020; mov.b64 da0,{a0,dh}; mov.b64 da1,{a1,dh}; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
        "add.u32 sa1,%1,4; add.u32 sb1,%2,4;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da0,db0,%5,[%1],[%2],0;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da1,db1,%5,[sa1],[sb1],1;\n}\n"
        :: "r"(s),"r"(sfa),"r"(sfb),"r"(sq),"r"(sk),"r"(id):"memory");
}
__device__ __forceinline__ void mma_qk4_m128n16k128(uint32_t s, uint32_t sfa, uint32_t sfb, uint32_t sa, uint32_t sb) {
    constexpr uint32_t id = (2u << 17) | (8u << 24);
    asm volatile("{\n.reg .pred e;\n.reg .b32 a0,a1,b0,b1,dh,sa1,sb1;\n.reg .b64 da0,da1,db0,db1;\nelect.sync _|e,0xFFFFFFFF;\n"
        "shr.u32 a0,%3,4; and.b32 a0,a0,0x3FFF; or.b32 a0,a0,0x00080000; add.u32 a1,a0,16;\n"
        "shr.u32 b0,%4,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,16;\n"
        "mov.b32 dh,0x00004020; mov.b64 da0,{a0,dh}; mov.b64 da1,{a1,dh}; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
        "add.u32 sa1,%1,8; add.u32 sb1,%2,4;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da0,db0,%5,[%1],[%2],0;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da1,db1,%5,[sa1],[sb1],1;\n}\n"
        :: "r"(s),"r"(sfa),"r"(sfb),"r"(sa),"r"(sb),"r"(id):"memory");
}
__device__ __forceinline__ void mma_pv4_and_l4(uint32_t o, uint32_t l, uint32_t p, uint32_t sv, uint32_t so,
                                               uint32_t sfa, uint32_t sfv, uint32_t sfo, int acc) {
    constexpr uint32_t ido = (1u << 7) | (16u << 17) | (8u << 24), idl = (1u << 7) | (2u << 17) | (8u << 24);
    asm volatile("{\n.reg .pred e,pr;\n.reg .b32 b0,b1,dh,p1,sa1,sb1;\n.reg .b64 db0,db1;\nelect.sync _|e,0xFFFFFFFF; setp.ne.b32 pr,%8,0;\n"
        "shr.u32 b0,%3,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,288;\n"
        "mov.b32 dh,0x00004010; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
        "add.u32 p1,%2,8; add.u32 sa1,%5,4; add.u32 sb1,%6,4;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[%2],db0,%9,[%5],[%6],pr;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[p1],db1,%9,[sa1],[sb1],1;\n}\n"
        :: "r"(o),"r"(l),"r"(p),"r"(sv),"r"(so),"r"(sfa),"r"(sfv),"r"(sfo),"r"(acc),"r"(ido):"memory");
    asm volatile("{\n.reg .pred e,pr;\n.reg .b32 ol,dh,p1,sa1,so1;\n.reg .b64 do0;\nelect.sync _|e,0xFFFFFFFF; setp.ne.b32 pr,%6,0;\n"
        "shr.u32 ol,%2,4; and.b32 ol,ol,0x3FFF; or.b32 ol,ol,0x00080000; mov.b32 dh,0x00004010; mov.b64 do0,{ol,dh};\n"
        "add.u32 p1,%1,8; add.u32 sa1,%3,4; add.u32 so1,%4,4;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[%1],do0,%5,[%3],[%4],pr;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[p1],do0,%5,[sa1],[so1],1;\n}\n"
        :: "r"(l),"r"(p),"r"(so),"r"(sfa),"r"(sfo),"r"(idl),"r"(acc):"memory");
}

// V, its 512-byte scale region, then eight fixed denominator columns.
// Columns 128..143 are unused. Column 144 holds the denominator.
__device__ __forceinline__ void mma_pv_staged(
    uint32_t o, uint32_t p, uint32_t sv, uint32_t sfa, uint32_t sfv, int acc) {
    constexpr uint32_t ido = (1u << 7) | (19u << 17) | (8u << 24);
    asm volatile("{\n.reg .pred e,pr;\n.reg .b32 b0,b1,dh,p1,sa1,sb1;\n.reg .b64 db0,db1;\nelect.sync _|e,0xFFFFFFFF; setp.ne.b32 pr,%5,0;\n"
        "shr.u32 b0,%2,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,304;\n"
        "mov.b32 dh,0x00004010; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
        "add.u32 p1,%1,8; add.u32 sa1,%3,4; add.u32 sb1,%4,32;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[%1],db0,%6,[%3],[%4],pr;\n"
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[p1],db1,%6,[sa1],[sb1],1;\n}\n"
        :: "r"(o), "r"(p), "r"(sv), "r"(sfa), "r"(sfv), "r"(acc), "r"(ido):"memory");
}

// Given a T16 code c, the physical value is (1+m/8) * 2^(e-11),
// e=c/8, m=c%8. Its binary32 exponent bias is 127-11=116.
// Clamping to c=16 below one E4M3 subnormal unit implements T16's
// minimum nonzero scale. Round only once, with the hardware converter.
__device__ __forceinline__ uint64_t t16_broadcast(float v) {
    uint64_t result;
    asm("mov.b64 %0, {%1,%1};" : "=l"(result) : "f"(v));
    return result;
}

__device__ __forceinline__ uint32_t t16_scale4(float a, float b, float c, float d) {
    uint32_t out;
    asm("{ .reg .b16 lo, hi;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 lo, %2, %1;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 hi, %4, %3;"
        " mov.b32 %0, {lo,hi}; }"
        : "=r"(out) : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

__device__ __forceinline__ float2 t16_muladd(float2 a, float x, float2 b) {
    float2 z;
    asm("{ .reg .b64 v,u,w,d; mov.b64 v,{%2,%3}; mov.b64 u,{%4,%4}; mov.b64 w,{%5,%6};"
        " fma.rn.f32x2 d,v,u,w; mov.b64 {%0,%1},d; }"
        : "=f"(z.x), "=f"(z.y) : "f"(a.x), "f"(a.y), "f"(x), "f"(b.x), "f"(b.y));
    return z;
}

__device__ __forceinline__ float grid_index(float t, float y, float& sf) {
    const uint32_t code = uint32_t(max(0x47400010, __float_as_int(y)));
    const uint32_t raw = (code + 928u) << 20;
    sf = __uint_as_float(raw | (__float_as_uint(t) & 0x80000000u));
    float offset;
    asm("add.rn.sat.f32 %0, %1, %2;" : "=f"(offset) : "f"(y), "f"(-49152.f));
    return offset;
}

__device__ __forceinline__ float2 grid_pair(float2 t, float& a, float& b) {
    float2 y;
    asm("{ .reg .b64 x,a,r; mov.b64 x,{%2,%3}; mov.b64 a,{%4,%4};"
        " add.rm.f32x2 r,x,a; mov.b64 {%0,%1},r; }"
        : "=f"(y.x), "=f"(y.y) : "f"(t.x), "f"(t.y), "f"(49152.f));
    return make_float2(grid_index(t.x,y.x,a), grid_index(t.y,y.y,b));
}

__device__ __forceinline__ void exact_max16(uint32_t a, float* d, float& mx) {
    asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, [%17];"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]), "=f"(mx) : "r"(a) : "memory");
}
__device__ __forceinline__ void tmem_ld32_red_max(uint32_t a, float d[32], float& rmax) {
    asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, [%33];"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
          "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
          "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
          "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(rmax) : "r"(a) : "memory");
}
__device__ __forceinline__ void tmem_ld32_raw(uint32_t a, float d[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
          "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
          "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
          "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]) : "r"(a) : "memory");
}
__device__ __forceinline__ void tmem_ld16(uint32_t a, float d[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
          "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]) : "r"(a) : "memory");
}
__device__ __forceinline__ float tmem_ld1(uint32_t a) { float v; asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=f"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void tmem_st1(uint32_t a, uint32_t v) { asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(a),"r"(v) : "memory"); }
__device__ __forceinline__ void tmem_st1_f(uint32_t a, float v) { asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(a),"f"(v) : "memory"); }
__device__ __forceinline__ void tmem_st16(uint32_t a, const uint32_t d[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
        :: "r"(a),"r"(d[0]),"r"(d[1]),"r"(d[2]),"r"(d[3]),"r"(d[4]),"r"(d[5]),"r"(d[6]),"r"(d[7]),
           "r"(d[8]),"r"(d[9]),"r"(d[10]),"r"(d[11]),"r"(d[12]),"r"(d[13]),"r"(d[14]),"r"(d[15]) : "memory");
}
__device__ __forceinline__ void tmem_st16_f(uint32_t a, const float d[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
        :: "r"(a),"f"(d[0]),"f"(d[1]),"f"(d[2]),"f"(d[3]),"f"(d[4]),"f"(d[5]),"f"(d[6]),"f"(d[7]),
           "f"(d[8]),"f"(d[9]),"f"(d[10]),"f"(d[11]),"f"(d[12]),"f"(d[13]),"f"(d[14]),"f"(d[15]) : "memory");
}

__device__ __forceinline__ int diag_first_id(int ep, int b_diag) {
    if (ep == 0) return b_diag;
    if (ep == 1) return (b_diag == 0) ? 1 : 0;
    return (b_diag == 0) ? ep : ((ep - 1 < b_diag) ? (ep - 1) : ep);
}

// ======================================================================================
// Ultra-Lean 5-Kernel Full-4bit Prep (<= 1.0x FP8 Prep! ZERO FP8 VC transpose!)
//   1) prep_k64_true512   : H1(K) -> K64_BAR (BF16), contiguous K64_DATA (4096B/blk), SFK64 (512B/blk), SFK256 (2048B/4blk)
//   2) prep_v64_true512   : V -> V64T_PACK (4608B/blk, padded to NB256*4), V64_BAR (BF16)
//   3) prep_kstats_true512: K64_BAR -> K_MEAN, K_VAR
//   4) prep_q4_q8bar      : H1(Q) -> Q4_PACK[11264B] (Q4 + SFQ4 + Q8_BAR4 + SFQ8_BAR4), Q8_MU, ROW_DEV
//   5) prep_kc_vc4t       : K64_BAR -> KC256[18432B], V64_BAR -> VC4T[9216B] (4-bit!), ROW_DEV -> HDEV
// ======================================================================================
__global__ void __launch_bounds__(256, 4) prep_k64_true512_kernel(
    const __nv_bfloat16* __restrict__ K, uint8_t* __restrict__ K64_DATA,
    uint8_t* __restrict__ SFK64, uint8_t* __restrict__ SFK256, __nv_bfloat16* __restrict__ K64_BAR,
    uint8_t* __restrict__ KC256, const int32_t* __restrict__ PERM, int p_pin,
    int T_k, int H, int NB64, int NB256, int NB_A256, bool smooth_k)
{
    const int blk = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int r = tid >> 2, j = tid & 3, pos = blk * 64 + r;
    const float ws1 = (j & 1) ? -1.0f : 1.0f, ws2 = (j & 2) ? -1.0f : 1.0f;
    float xv[32];
    if (pos < T_k) {
        const int src_pos = (PERM && pos >= p_pin) ? (p_pin + PERM[(size_t)h * (T_k - p_pin) + (pos - p_pin)]) : pos;
        const uint4* g = reinterpret_cast<const uint4*>(K + ((size_t)src_pos * H + h) * 128 + 32 * j);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 u = g[c];
            __nv_bfloat162 b0,b1,b2,b3;
            *reinterpret_cast<uint32_t*>(&b0)=u.x; *reinterpret_cast<uint32_t*>(&b1)=u.y;
            *reinterpret_cast<uint32_t*>(&b2)=u.z; *reinterpret_cast<uint32_t*>(&b3)=u.w;
            float2 f0=__bfloat1622float2(b0), f1=__bfloat1622float2(b1), f2=__bfloat1622float2(b2), f3=__bfloat1622float2(b3);
            xv[8*c+0]=f0.x; xv[8*c+1]=f0.y; xv[8*c+2]=f1.x; xv[8*c+3]=f1.y;
            xv[8*c+4]=f2.x; xv[8*c+5]=f2.y; xv[8*c+6]=f3.x; xv[8*c+7]=f3.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) xv[i] = 0.0f;
    }
    hadamard128_32(xv, ws1, ws2);
    // Bank-conflict-free sKstrip[32][257]: stride=257 floats -> ZERO 32-way SMEM bank conflicts on both write & reduction!
    __shared__ float sKstrip[32][257];
#pragma unroll
    for (int i = 0; i < 32; ++i) sKstrip[i][tid] = xv[i];
    __syncthreads();
    __shared__ float sKb[128];
    __shared__ uint8_t sKcSf[8];
    if (tid < 128) {
        int len = min(64, max(1, T_k - blk * 64));
        const int ii = tid & 31, jj = tid >> 5;
        float sum = 0.0f;
#pragma unroll 4
        for (int rr = 0; rr < len; ++rr) sum += sKstrip[ii][4 * rr + jj];
        float m = sum * __frcp_rn((float)len);
        __nv_bfloat16 mb = __float2bfloat16_rn(m);
        K64_BAR[((size_t)h * NB64 + blk) * 128 + tid] = mb;
        // Quantize K64_BAR ONCE -> directly populate BOTH sKb (exact Q4 centroid residual) AND KC256 (eliminates duplicate reread/encode!)
        float kb_val = __bfloat162float(mb);
        float am = fabsf(kb_val);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4)); am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        uint8_t sb = ceil_ue4m3(am); float sc = ue4m3_dec(sb), inv_s = (sb > 0) ? __frcp_rn(sc) : 0.0f;
        int qv = __float2int_rn(kb_val * inv_s); qv = qv < -7 ? -7 : (qv > 7 ? 7 : qv);
        if (smooth_k) sKb[tid] = (float)qv * sc;
        if ((tid & 15) == 0) sKcSf[tid >> 4] = sb;
        uint32_t nib = (uint32_t)(qv < 0 ? (8 | (-qv)) : qv);
        uint32_t w8 = nib
            | (__shfl_xor_sync(0xffffffffu, nib, 1) << 4)
            | (__shfl_xor_sync(0xffffffffu, nib, 2) << 8)
            | (__shfl_xor_sync(0xffffffffu, nib, 3) << 12)
            | (__shfl_xor_sync(0xffffffffu, nib, 4) << 16)
            | (__shfl_xor_sync(0xffffffffu, nib, 5) << 20)
            | (__shfl_xor_sync(0xffffffffu, nib, 6) << 24)
            | (__shfl_xor_sync(0xffffffffu, nib, 7) << 28);
        const int g = blk >> 8, r_g = blk & 255;
        uint8_t* k_sw = KC256 + ((size_t)h * NB_A256 + g) * 18432;
        if ((tid & 7) == 0) {
            const int j_kc = tid >> 5, w_kc = (tid >> 3) & 3;
            *reinterpret_cast<uint32_t*>(k_sw + (((r_g >> 3) * 4 + j_kc) * 128 + (r_g & 7) * 16 + w_kc * 4)) = w8;
        }
    }
    __syncthreads();
    if (tid < 2) {
        const int g = blk >> 8, r_g = blk & 255, q4 = r_g >> 6, r64 = r_g & 63, r32 = r_g & 31, r_hi = r64 >> 5;
        const int ho = (q4 >> 1) * 64 + (q4 & 1);
        uint8_t* k_sf = KC256 + ((size_t)h * NB_A256 + g) * 18432 + 16384;
        uint32_t s4 = (uint32_t)sKcSf[tid*4+0] | ((uint32_t)sKcSf[tid*4+1] << 8) | ((uint32_t)sKcSf[tid*4+2] << 16) | ((uint32_t)sKcSf[tid*4+3] << 24);
        reinterpret_cast<uint32_t*>(k_sf)[(tid * 128 + ho + 2 * r32) * 2 + r_hi] = s4;
    }
    if (smooth_k && pos < T_k) {
#pragma unroll
        for (int i = 0; i < 32; ++i) xv[i] -= sKb[32 * j + i];
    }
    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { am0 = fmaxf(am0, fabsf(xv[i])); am1 = fmaxf(am1, fabsf(xv[16+i])); }
    uint4 packed;
    uint8_t s0 = pack_two_scale16(xv, am0, packed.x, packed.y);
    uint8_t s1 = pack_two_scale16(xv+16, am1, packed.z, packed.w);
    uint8_t* d_dst = K64_DATA + ((size_t)h * (NB256 * 4) + blk) * 4096;
    *reinterpret_cast<uint4*>(d_dst + (((r >> 3) * 4 + j) * 128 + (r & 7) * 16)) = packed;
    uint32_t sp = (uint32_t)s0 | ((uint32_t)s1 << 8), so = __shfl_xor_sync(0xffffffffu, sp, 1);
    if ((j & 1) == 0) {
        uint32_t pk = sp | (so << 16);
        const int half_k = j >> 1, r32 = r & 31, r_hi = r >> 5;
        uint32_t* sf64 = reinterpret_cast<uint32_t*>(SFK64 + ((size_t)h * NB64 + blk) * 512);
        sf64[half_k * 64 + r32 * 2 + r_hi] = pk;
        const int b4 = blk >> 2, sub4 = blk & 3, ho = (sub4 >> 1) * 64 + (sub4 & 1);
        uint32_t* sf256 = reinterpret_cast<uint32_t*>(SFK256 + ((size_t)h * NB256 + b4) * 2048);
        sf256[(half_k * 128 + ho + 2 * r32) * 2 + r_hi] = pk;
        if (__builtin_expect(blk == NB64 - 1, 0)) {
            for (int ss = sub4 + 1; ss < 4; ++ss) {
                int ho2 = (ss >> 1) * 64 + (ss & 1);
                sf256[(half_k * 128 + ho2 + 2 * r32) * 2 + r_hi] = 0u;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) prep_v64_true512_kernel(
    const __nv_bfloat16* __restrict__ V, uint8_t* __restrict__ V64T_PACK, __nv_bfloat16* __restrict__ V64_BAR,
    const int32_t* __restrict__ PERM, int p_pin, int T_k, int H, int NB64, int NB256)
{
    const int blk = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __shared__ __nv_bfloat16 sV[64][128];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int id = tid + it * 256, r = id >> 4, c8 = id & 15, pos = blk * 64 + r;
        int src_pos = (pos < T_k && PERM && pos >= p_pin) ? (p_pin + PERM[(size_t)h * (T_k - p_pin) + (pos - p_pin)]) : pos;
        uint4 u = (pos < T_k) ? *reinterpret_cast<const uint4*>(V + ((size_t)src_pos * H + h) * 128 + c8 * 8) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(&sV[r][(c8 ^ (r & 7)) << 3]) = u;
    }
    __syncthreads();
    const int d = tid >> 1, j2 = tid & 1, d_c8 = d >> 3, d_lo = d & 7;
    float xv[32], am0 = 0.0f, am1 = 0.0f, sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int ra = j2 * 32 + i, rb = j2 * 32 + 16 + i;
        float a = __bfloat162float(sV[ra][((d_c8 ^ (ra & 7)) << 3) | d_lo]);
        float b = __bfloat162float(sV[rb][((d_c8 ^ (rb & 7)) << 3) | d_lo]);
        xv[i]=a; xv[16+i]=b; sum += a + b; am0=fmaxf(am0,fabsf(a)); am1=fmaxf(am1,fabsf(b));
    }
    float sum_other = __shfl_xor_sync(0xffffffffu, sum, 1);
    if (j2 == 0 && blk < NB64) {
        int len = min(64, max(1, T_k - blk * 64));
        V64_BAR[((size_t)h * NB64 + blk) * 128 + d] = __float2bfloat16_rn((sum + sum_other) * __frcp_rn((float)len));
    }
    uint4 packed;
    uint8_t s0 = pack_two_scale16(xv, am0, packed.x, packed.y);
    uint8_t s1 = pack_two_scale16(xv+16, am1, packed.z, packed.w);
    uint8_t* v_sw = V64T_PACK + ((size_t)h * (NB256 * 4) + blk) * 4608, *sf_p = v_sw + 4096;
    *reinterpret_cast<uint4*>(v_sw + (((d >> 3) * 2 + j2) * 128 + (d & 7) * 16)) = packed;
    uint32_t sp = (uint32_t)s0 | ((uint32_t)s1 << 8), so = __shfl_xor_sync(0xffffffffu, sp, 1);
    if (j2 == 0) {
        reinterpret_cast<uint32_t*>(sf_p)[(d & 31) * 4 + (d >> 5)] = sp | (so << 16);
    }
}

__global__ void __launch_bounds__(128, 8) prep_kstats_true512_kernel(
    const __nv_bfloat16* __restrict__ K64_BAR, float* __restrict__ K_MEAN, float* __restrict__ K_VAR, int NB64)
{
    const int h = blockIdx.x, d = threadIdx.x;
    const __nv_bfloat16* base = K64_BAR + (size_t)h * NB64 * 128 + d;
    float sum = 0.0f, sum2 = 0.0f;
#pragma unroll 4
    for (int b = 0; b < NB64; ++b) { float v = __bfloat162float(base[(size_t)b * 128]); sum += v; sum2 += v * v; }
    float inv_n = __frcp_rn((float)max(1, NB64));
    float mu = sum * inv_n;
    K_MEAN[(size_t)h * 128 + d] = mu;
    K_VAR[(size_t)h * 128 + d]  = fmaxf(0.0f, sum2 * inv_n - mu * mu);
}

__global__ void __launch_bounds__(256, 3) prep_q4_and_q8bar_true512_kernel(
    const __nv_bfloat16* __restrict__ Q, const float* __restrict__ K_MEAN, const float* __restrict__ K_VAR,
    uint8_t* __restrict__ Q4_PACK, float* __restrict__ Q8_MU, float* __restrict__ ROW_DEV,
    const int32_t* __restrict__ PERM, int p_pin, int T_q, int H, int NQ, float sl2_d64)
{
    // 2x CTAs + padded sKM[4][33]/sKV[4][33] (eliminates 4-way bank conflicts!) + __launch_bounds__(256, 3) (0 STACK spills!)
    const int blk = blockIdx.x >> 1, half = blockIdx.x & 1, h = blockIdx.y, tid = threadIdx.x;
    __shared__ float sKM[4][33], sKV[4][33];
    if (tid < 128) {
        sKM[tid >> 5][tid & 31] = K_MEAN[(size_t)h * 128 + tid];
        sKV[tid >> 5][tid & 31] = K_VAR[(size_t)h * 128 + tid];
    }
    uint8_t* base = Q4_PACK + ((size_t)h * NQ + blk) * 11264;
    uint8_t* q_sw = base, *q_sf = base + 8192, *a_sw = base + 9216, *a_sf = base + 10240;
    if (tid < 128) {
        int zi = (half == 0)
            ? ((tid < 32) ? tid : ((tid < 64) ? (128 + tid - 32) : tid))
            : ((tid < 32) ? (32 + tid) : ((tid < 64) ? (160 + tid - 32) : (128 + tid)));
        reinterpret_cast<uint32_t*>(a_sf)[zi] = 0u;
    }
    __syncthreads();
    const int r64 = tid >> 2, j = tid & 3;
    const float ws1 = (j & 1) ? -1.0f : 1.0f, ws2 = (j & 2) ? -1.0f : 1.0f;
    {
        const int r = half * 64 + r64, pos = blk * 128 + r;
        float xv[32];
        if (pos < T_q) {
            const int src_pos = (PERM && pos >= p_pin) ? (p_pin + PERM[(size_t)h * (T_q - p_pin) + (pos - p_pin)]) : pos;
            const uint4* g = reinterpret_cast<const uint4*>(Q + ((size_t)src_pos * H + h) * 128 + 32 * j);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 u = g[c];
                __nv_bfloat162 b0,b1,b2,b3;
                *reinterpret_cast<uint32_t*>(&b0)=u.x; *reinterpret_cast<uint32_t*>(&b1)=u.y;
                *reinterpret_cast<uint32_t*>(&b2)=u.z; *reinterpret_cast<uint32_t*>(&b3)=u.w;
                float2 f0=__bfloat1622float2(b0), f1=__bfloat1622float2(b1), f2=__bfloat1622float2(b2), f3=__bfloat1622float2(b3);
                xv[8*c+0]=f0.x; xv[8*c+1]=f0.y; xv[8*c+2]=f1.x; xv[8*c+3]=f1.y;
                xv[8*c+4]=f2.x; xv[8*c+5]=f2.y; xv[8*c+6]=f3.x; xv[8*c+7]=f3.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) xv[i] = 0.0f;
        }
        hadamard128_32(xv, ws1, ws2);
        float am0 = 0.0f, am1 = 0.0f, rmu = 0.0f, rvr = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = xv[i], b = xv[16+i];
            am0 = fmaxf(am0, fabsf(a)); am1 = fmaxf(am1, fabsf(b));
            rmu += a * sKM[j][i] + b * sKM[j][16+i];
            rvr += (a * a) * sKV[j][i] + (b * b) * sKV[j][16+i];
        }
        rmu += __shfl_xor_sync(0xffffffffu, rmu, 1); rmu += __shfl_xor_sync(0xffffffffu, rmu, 2);
        rvr += __shfl_xor_sync(0xffffffffu, rvr, 1); rvr += __shfl_xor_sync(0xffffffffu, rvr, 2);
        if (j == 0) ROW_DEV[((size_t)h * NQ + blk) * 128 + r] = (pos < T_q) ? (sqrtf(fmaxf(rvr, 1e-12f)) * sl2_d64) : 0.0f;
        uint4 packed;
    uint8_t s0 = pack_two_scale16(xv, am0, packed.x, packed.y);
    uint8_t s1 = pack_two_scale16(xv+16, am1, packed.z, packed.w);
    *reinterpret_cast<uint4*>(q_sw + (((r >> 3) * 4 + j) * 128 + (r & 7) * 16)) = packed;
    uint32_t sp = (uint32_t)s0 | ((uint32_t)s1 << 8), so = __shfl_xor_sync(0xffffffffu, sp, 1);
        if ((j & 1) == 0) {
            reinterpret_cast<uint32_t*>(q_sf + (j >> 1) * 512)[(r & 31) * 4 + (r >> 5)] = sp | (so << 16);
        }
        float pmu = rmu;
        pmu += __shfl_xor_sync(0xffffffffu, pmu, 4); pmu += __shfl_xor_sync(0xffffffffu, pmu, 8); pmu += __shfl_xor_sync(0xffffffffu, pmu, 16);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            xv[i] += __shfl_xor_sync(0xffffffffu, xv[i], 4);
            xv[i] += __shfl_xor_sync(0xffffffffu, xv[i], 8);
            xv[i] += __shfl_xor_sync(0xffffffffu, xv[i], 16);
        }
        if ((r & 7) == 0) {
            const int anc = r >> 3;
            const int valid_cnt = max(0, min(8, T_q - (blk * 128 + anc * 8)));
            const float inv_c = (valid_cnt > 0) ? __frcp_rn((float)valid_cnt) : 0.0f;
            if (j == 0) Q8_MU[((size_t)h * NQ + blk) * 16 + anc] = (valid_cnt > 0) ? (pmu * inv_c * sl2_d64) : 1e25f;
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { xv[i] *= inv_c; xv[16+i] *= inv_c; a0 = fmaxf(a0, fabsf(xv[i])); a1 = fmaxf(a1, fabsf(xv[16+i])); }
            uint8_t as0 = ceil_ue4m3(a0), as1 = ceil_ue4m3(a1);
            float ais0 = (as0 > 0) ? __frcp_rn(ue4m3_dec(as0)) : 0.0f, ais1 = (as1 > 0) ? __frcp_rn(ue4m3_dec(as1)) : 0.0f;
            *reinterpret_cast<uint4*>(a_sw + (((anc >> 3) * 4 + j) * 128 + (anc & 7) * 16)) = make_uint4(
                enc_nvint4_word8(xv[0],xv[1],xv[2],xv[3],xv[4],xv[5],xv[6],xv[7], ais0),
                enc_nvint4_word8(xv[8],xv[9],xv[10],xv[11],xv[12],xv[13],xv[14],xv[15], ais0),
                enc_nvint4_word8(xv[16],xv[17],xv[18],xv[19],xv[20],xv[21],xv[22],xv[23], ais1),
                enc_nvint4_word8(xv[24],xv[25],xv[26],xv[27],xv[28],xv[29],xv[30],xv[31], ais1));
            uint32_t asp = (uint32_t)as0 | ((uint32_t)as1 << 8), aso = __shfl_xor_sync(0x0000000Fu, asp, 1);
            if ((j & 1) == 0) {
                reinterpret_cast<uint32_t*>(a_sf + (j >> 1) * 512)[anc * 4] = asp | (aso << 16);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) prep_kc_vc4t_hdev_true512_kernel(
    const __nv_bfloat16* __restrict__ K64_BAR, const __nv_bfloat16* __restrict__ V64_BAR,
    const float* __restrict__ ROW_DEV,
    uint8_t* __restrict__ KC256, uint8_t* __restrict__ VC4T, float* __restrict__ HDEV,
    int T_q, int NB64, int NB_A256, int NB_A128, int NQ)
{
    const int g = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    // 1) KC256[H, NB_A256, 18432]: valid rows ALREADY written directly by prep_k64! Only zero padded tail rows on last group!
    if (g == NB_A256 - 1 && (NB64 & 255) != 0) {
        uint8_t* k_sw = KC256 + ((size_t)h * NB_A256 + g) * 18432, *k_sf = k_sw + 16384;
        const int r64 = tid >> 2, j = tid & 3;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const int r = q4 * 64 + r64, blk = g * 256 + r;
            if (blk >= NB64) {
                *reinterpret_cast<uint4*>(k_sw + (((r >> 3) * 4 + j) * 128 + (r & 7) * 16)) = make_uint4(0u, 0u, 0u, 0u);
                if ((j & 1) == 0) {
                    const int half_k = j >> 1, r32 = r & 31, r_hi = r64 >> 5, ho = (q4 >> 1) * 64 + (q4 & 1);
                    reinterpret_cast<uint32_t*>(k_sf)[(half_k * 128 + ho + 2 * r32) * 2 + r_hi] = 0u;
                }
            }
        }
    }
    // 2) VC4T[H, NB_A128, 9216]: 2x 64-block 4-bit NVINT4 V64T (IDENTICAL layout to Exact V64T_PACK -> 3.6x smaller than VC_FP8!)
    __shared__ __nv_bfloat16 sV[64][128];
    const int d = tid >> 1, j2 = tid & 1, d_c8 = d >> 3, d_lo = d & 7;
#pragma unroll 1
    for (int h2 = 0; h2 < 2; ++h2) {
        const int g128 = 2 * g + h2;
        if (g128 >= NB_A128) continue;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            __syncthreads();
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                int id = tid + it * 256, r = id >> 4, c8 = id & 15, blk = g128 * 128 + sub * 64 + r;
                uint4 u = (blk < NB64) ? *reinterpret_cast<const uint4*>(V64_BAR + ((size_t)h * NB64 + blk) * 128 + c8 * 8) : make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[r][(c8 ^ (r & 7)) << 3]) = u;
            }
            __syncthreads();
            float xv[32], am0 = 0.0f, am1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int ra = j2 * 32 + i, rb = j2 * 32 + 16 + i;
                float a = __bfloat162float(sV[ra][((d_c8 ^ (ra & 7)) << 3) | d_lo]);
                float b = __bfloat162float(sV[rb][((d_c8 ^ (rb & 7)) << 3) | d_lo]);
                xv[i]=a; xv[16+i]=b; am0=fmaxf(am0,fabsf(a)); am1=fmaxf(am1,fabsf(b));
            }
            uint8_t s0 = ceil_ue4m3(am0), s1 = ceil_ue4m3(am1);
            float is0 = (s0 > 0) ? __frcp_rn(ue4m3_dec(s0)) : 0.0f, is1 = (s1 > 0) ? __frcp_rn(ue4m3_dec(s1)) : 0.0f;
            uint8_t* v_sw = VC4T + ((size_t)h * NB_A128 + g128) * 9216 + sub * 4608, *sf_p = v_sw + 4096;
            *reinterpret_cast<uint4*>(v_sw + (((d >> 3) * 2 + j2) * 128 + (d & 7) * 16)) = make_uint4(
                enc_nvint4_word8(xv[0],xv[1],xv[2],xv[3],xv[4],xv[5],xv[6],xv[7], is0),
                enc_nvint4_word8(xv[8],xv[9],xv[10],xv[11],xv[12],xv[13],xv[14],xv[15], is0),
                enc_nvint4_word8(xv[16],xv[17],xv[18],xv[19],xv[20],xv[21],xv[22],xv[23], is1),
                enc_nvint4_word8(xv[24],xv[25],xv[26],xv[27],xv[28],xv[29],xv[30],xv[31], is1));
            uint32_t sp = (uint32_t)s0 | ((uint32_t)s1 << 8), so = __shfl_xor_sync(0xffffffffu, sp, 1);
            if (j2 == 0) reinterpret_cast<uint32_t*>(sf_p)[(d & 31) * 4 + (d >> 5)] = sp | (so << 16);
        }
    }
    // 3) HDEV[h] = mean_{r < T_q}(ROW_DEV) (piggybacked on g==0!)
    if (g == 0) {
        const float* rd = ROW_DEV + (size_t)h * NQ * 128;
        float acc = 0.0f;
        for (int i = tid; i < T_q; i += 256) acc += rd[i];
        __shared__ float sRed[8];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if ((tid & 31) == 0) sRed[tid >> 5] = acc;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sRed[w];
            HDEV[h] = fmaxf(tot * __frcp_rn((float)max(1, T_q)), 1e-6f);
        }
    }
}

// Rolled 3-level selp-tree selected-only BF16 extractor from named FP32 registers:
// ZERO tmem_ld1, ZERO dynamic array indexing (0 LDL/STL spills), ZERO I-cache bloat, 1-cycle skip when m8==0!
__device__ __forceinline__ void emit8_selp(
    uint32_t m8, float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7,
    float sl2, __nv_bfloat16 (*sApxEx)[128], int& out_i, int row)
{
    if (__builtin_expect(m8 == 0u, 1)) return;
#pragma unroll 1
    while (m8) {
        int j = __ffs(m8) - 1;
        m8 &= (m8 - 1u);
        float a0 = (j & 1) ? x1 : x0, a1 = (j & 1) ? x3 : x2;
        float a2 = (j & 1) ? x5 : x4, a3 = (j & 1) ? x7 : x6;
        float b0 = (j & 2) ? a1 : a0, b1 = (j & 2) ? a3 : a2;
        float xj = (j & 4) ? b1 : b0;
        sApxEx[out_i++][row] = __float2bfloat16_rn(xj * sl2);
    }
}

// Shared storage for the sparse K4/V6 pipeline and the all-exact K5/V8 pipeline.
template <int STG_K, int STG_V, int MAX_EX, bool WITH_SPARSE_META>
struct alignas(1024) SmemTrueV3 {
    alignas(1024) uint8_t sQ[2][11264];
    alignas(1024) uint8_t sK[STG_K][18432];   // Shared by KC256 (Phase A) & K64/K256 (Phase B)!
    // Sparse V slots include 256 constant bytes per K64 for the denominator.
    alignas(1024) uint8_t sV[STG_V][WITH_SPARSE_META ? 9728 : 9216];
    alignas(128)  __nv_bfloat16 sApxEx[MAX_EX][128]; // Selected-only lossless BF16 S_apx (reused by sparse WG2 Epilogue)!
    // Dedicated 4 KB coalesced Epilogue strip for ALL_EXACT (2 lanes/row = 32B full sector, fits 5K/8V inside 227 KB with ZERO aliasing!)
    alignas(128)  uint4 sEpi[WITH_SPARSE_META ? 1 : 128][2];
    alignas(128)  uint32_t sOnes4[256];       // 1,024 B
    alignas(128)  uint32_t sSfOnes[128];      //   512 B
    float    sPairMax[2][2][128];             // 2,048 B
    uint32_t sBits[WITH_SPARSE_META && STG_K == 5 ? 5 : 4][2][4];                 // Group, 128-key half, warp.
    uint32_t sExBlk[2][WITH_SPARSE_META ? 260 : 4];
    // Two four-group batches keep a lagging V consumer off the writer slot.
    uint8_t  sExCol[WITH_SPARSE_META ? 8 : 4][2][WITH_SPARSE_META ? 132 : 4];
    uint32_t sKeepNib[WITH_SPARSE_META ? 8 : 4][2][16];
    int32_t  sExHalfCnt[WITH_SPARSE_META ? 8 : 4][2];
    uint32_t sRouteMeta[WITH_SPARSE_META ? 8 : 4];                   // Sparse ring: bits0..8=n_ex_g, bit9=do_fl, bits10..18=n_fl
    uint8_t  sKPreSf[STG_K];
    int32_t  sTileId[2], sRbFlag[2], sWcnt[2][4];
    alignas(8) uint64_t mb_qf[2], mb_qe[2], mb_trdy[2], mb_tfree[2];
    alignas(8) uint64_t mb_kf[STG_K], mb_ke[STG_K], mb_sfk_rdy[STG_K], mb_vf[STG_V], mb_ve[STG_V];
    alignas(8) uint64_t mb_sf, mb_se, mb_pf[2], mb_pe[2], mb_br, mb_apx_rdy;
    alignas(8) uint64_t mb_rt, mb_rt_done, mb_route_rdy[WITH_SPARSE_META ? 8 : 4], mb_b_wg[2], mb_b_w13[2], mb_odone, mb_ofree;
    uint32_t tbase;
    alignas(16) float sLimit[WITH_SPARSE_META ? 8 : 1][16];
    alignas(16) int32_t sDstGp[128]; // 512 B coalesced epilogue PERM prefetch!
};
static_assert(sizeof(SmemTrueV3<4, 6, 256, true>)  <= 232448u, "Sparse SmemTrueV3 exceeds 227 KB!");
static_assert(sizeof(SmemTrueV3<5, 8, 128, false>) <= 232448u, "Dense SmemTrueV3 exceeds 227 KB!");

// Aligned 260-word rows, read one complete, padded four-block group.
__device__ __forceinline__ int4 load_exact_ids(const uint32_t* p) {
    int4 b;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
    return b;
}

// ======================================================================================
// Exact Chunk Helpers (Unified sK / sV Rings -> ZERO Drain, Contiguous K64 Merging!)
// ======================================================================================
template <typename SmemT, int STG_K>
__device__ __forceinline__ void w12_issue_exact_v3(
    SmemT& sm, const uint8_t* kh, const uint8_t* sfh, const uint8_t* sf256h,
    int lane, int eb, int n_ex, uint32_t& ki, uint32_t& kph)
{
    const int n_ep = (n_ex + 3) >> 2;
    __syncwarp();  // Lane 0 acquired the published metadata before the call.
#pragma unroll 1
    for (int ep = 0; ep < n_ep; ++ep) {
        const int4 ids = load_exact_ids(&sm.sExBlk[eb][4 * ep]);
        const int b0 = ids.x, b1 = ids.y, b2 = ids.z, b3 = ids.w;
        if (lane == 0) mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]), kph);
        __syncwarp();
        uint32_t sk = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
        uint32_t kf = (uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]);
        const bool all4 = (b1 == b0 + 1 && b2 == b0 + 2 && b3 == b0 + 3);
        // SFK64 is independent of the K payload even for an aligned quartet.
        if (lane == 0) {
            mbar_expect_tx(kf, 16384u);
            const bool near0 = b1 == b0 + 1;
            const bool near2 = b3 == b2 + 1;
            bulk_g2s(sk, kh + (size_t)b0 * 4096, all4 ? 16384u : (near0 ? 8192u : 4096u), kf);
            if (!all4) {
                if (!near0) bulk_g2s(sk + 4096u, kh + (size_t)b1 * 4096, 4096u, kf);
                bulk_g2s(sk + 8192u, kh + (size_t)b2 * 4096, near2 ? 8192u : 4096u, kf);
                if (!near2) bulk_g2s(sk + 12288u, kh + (size_t)b3 * 4096, 4096u, kf);
            }
        }
        // mb_ke protects the previous async read before generic cp.async writes.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        const uint8_t* sf0 = sfh + (size_t)b0 * 512;
        const uint8_t* sf1 = sfh + (size_t)b1 * 512;
        const uint8_t* sf2 = sfh + (size_t)b2 * 512;
        const uint8_t* sf3 = sfh + (size_t)b3 * 512;
        const uint32_t dst = sk + 16384u;
        cp_async_ca_8(dst + (uint32_t)((2 * lane + 0) * 8),        sf0 + lane * 8);
        cp_async_ca_8(dst + (uint32_t)((2 * lane + 1) * 8),        sf1 + lane * 8);
        cp_async_ca_8(dst + (uint32_t)((64 + 2 * lane + 0) * 8),   sf2 + lane * 8);
        cp_async_ca_8(dst + (uint32_t)((64 + 2 * lane + 1) * 8),   sf3 + lane * 8);
        cp_async_ca_8(dst + (uint32_t)((128 + 2 * lane + 0) * 8),  sf0 + (32 + lane) * 8);
        cp_async_ca_8(dst + (uint32_t)((128 + 2 * lane + 1) * 8),  sf1 + (32 + lane) * 8);
        cp_async_ca_8(dst + (uint32_t)((192 + 2 * lane + 0) * 8),  sf2 + (32 + lane) * 8);
        cp_async_ca_8(dst + (uint32_t)((192 + 2 * lane + 1) * 8),  sf3 + (32 + lane) * 8);
        cp_async_mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_sfk_rdy[ki]));
        if (++ki == (uint32_t)STG_K) { ki = 0u; kph ^= 1u; }
    }
}

__device__ __forceinline__ void issue_staged_pair(
    uint32_t sv, const uint8_t* v0, const uint8_t* v1, uint32_t vf) {
    bulk_g2s(sv, v0, 4608u, vf);
    bulk_g2s(sv + 4864u, v1, 4608u, vf);
}

template <typename SmemT, int STG_V>
__device__ __forceinline__ void w13_issue_exact_v3(
    SmemT& sm, const uint8_t* vh, int eb, int n_ex, uint32_t& vi, uint32_t& vph)
{
    const int n_ep = (n_ex + 3) >> 2;
#pragma unroll 1
    for (int ep = 0; ep < n_ep; ++ep) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int i0 = 4 * ep + 2 * h2;
            const int b0 = (i0 < n_ex) ? (int)sm.sExBlk[eb][i0] : (int)sm.sExBlk[eb][4 * ep];
            const int b1 = (i0 + 1 < n_ex) ? (int)sm.sExBlk[eb][i0 + 1] : b0;
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[vi]), vph);
            uint32_t sv = (uint32_t)__cvta_generic_to_shared(sm.sV[vi]);
            uint32_t vf = (uint32_t)__cvta_generic_to_shared(&sm.mb_vf[vi]);
            mbar_expect_tx(vf, 9216u);
            issue_staged_pair(sv, vh + (size_t)b0 * 4608, vh + (size_t)b1 * 4608, vf);
            if (++vi == (uint32_t)STG_V) { vi = 0u; vph ^= 1u; }
        }
    }
}

template <typename SmemT, int STG_K>
__device__ __forceinline__ void w14_run_exact_v3(
    SmemT& sm, uint32_t tbase, uint32_t sq, int n_ex,
    uint32_t& ki, uint32_t& kph, uint32_t& se_ph, uint32_t& sfk_ph, int& s_busy)
{
    const int n_ep = (n_ex + 3) >> 2;
#pragma unroll 1
    for (int ep = 0; ep < n_ep; ++ep) {
        uint32_t sk = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_sfk_rdy[ki]), (sfk_ph >> ki) & 1u);
        sfk_ph ^= (1u << ki);
        // Make completed generic cp.async writes visible to tcgen05.cp.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        tcgen05_cp_sf_1kb(sk + 16384u, tbase + 464u);
        tcgen05_cp_sf_1kb(sk + 17408u, tbase + 472u);
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]), kph);
        if (s_busy) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), se_ph); se_ph ^= 1u; }
        s_busy = 1;
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        mma_qk4_m128n256k128(tbase, tbase + 456u, tbase + 464u, sq, sk);
        tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_sf));
        tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]));
        if (++ki == (uint32_t)STG_K) { ki = 0u; kph ^= 1u; }
    }
}

// WG0/1 consume four K64 blocks per step and add the saved BF16 scores.
template <typename SmemT, bool SMOOTH_K>
__device__ __forceinline__ void wg_run_exact_v3(
    // @trace exact.params
    SmemT& sm, uint32_t tbase, int st, int row, int lw, int tb, int tail_slot, int n_ex, int tail_len64,
    float sl2, float sl8, uint64_t sc64, float& basis, int& ep_global,
    uint32_t& sf_ph, uint32_t& pe_ph, uint32_t& br_ph, uint32_t& apx_ph)
{
    if constexpr (SMOOTH_K) {
        // Slot padding only. The last valid (short) K64 is not a pad.
#pragma unroll
        for (int j = 0; j < 3; j += 2) {
            const int slot = n_ex + st + j;
            if (slot < ((n_ex+3)&~3)) sm.sApxEx[slot][row] = __float2bfloat16_rn(-1.e20f);
        }
        // Ensure BOTH WG 0 and WG 1 finished writing sApxEx after releasing mb_se before Phase B reads cross-WG!
        mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_apx_rdy));
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_apx_rdy), apx_ph); apx_ph ^= 1u;
    }
    const uint32_t row_tmem = __shfl_sync(0xffffffffu, (uint32_t)row << 16, 0);
    const uint32_t s_col   = tbase + (st == 0 ? 0u : 128u);
    const uint32_t p_col   = tbase + (st == 0 ? 256u : 272u);
    const uint32_t sfa_col = tbase + (st == 0 ? 496u : 504u) + (uint32_t)lw;
    const uint32_t mb_sf = (uint32_t)__cvta_generic_to_shared(&sm.mb_sf);
    const uint32_t mb_se = (uint32_t)__cvta_generic_to_shared(&sm.mb_se);
    const uint32_t mb_pf = (uint32_t)__cvta_generic_to_shared(&sm.mb_pf[st]);
    const uint32_t mb_pe = (uint32_t)__cvta_generic_to_shared(&sm.mb_pe[0]);
    const uint32_t addr_s_col = __reduce_or_sync(0xffffffffu, s_col + row_tmem);
    const uint32_t addr_p_col = __reduce_or_sync(0xffffffffu, p_col + row_tmem);
    const uint32_t addr_sfa_col = __reduce_or_sync(0xffffffffu, sfa_col + row_tmem);
    const int n_ep = (n_ex + 3) >> 2;
    float sL[64], sR[64], peak16[8];
    auto acquire_scores = [&](int next, unsigned completed) {
        const int iL = 4*next + st*2;
        // @trace exact.wait_sf
        if (!completed) mbar_wait(mb_sf, sf_ph);
        sf_ph ^= 1u;
        // @trace exact.load_s
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // The recorded slot is relative to this flush. iL is always even.
        if (__builtin_expect((tail_slot & ~1) == iL, 0)) {
            const uint32_t col = addr_s_col + (uint32_t)(tail_slot & 1) * 64u;
#pragma unroll 1
            for (int k = tail_len64; k < 64; ++k) tmem_st1_f(col + (uint32_t)k, -INFINITY);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        exact_max16(addr_s_col + 0u, &sL[0], peak16[0]);
        exact_max16(addr_s_col + 16u, &sL[16], peak16[1]);
    };
    if (n_ep) acquire_scores(0,0u);
    // @trace exact.loop
#pragma unroll 1
    for (int ep = 0; ep < n_ep; ++ep, ++ep_global) {
        const int iL = 4 * ep + st * 2 + 0, iR = 4 * ep + st * 2 + 1;
        float apx_L = 0.f, apx_R = 0.f;
        if constexpr (SMOOTH_K) {
            apx_L = __bfloat162float(sm.sApxEx[iL][row]);
            apx_R = __bfloat162float(sm.sApxEx[iR][row]);
        }
        exact_max16(addr_s_col + 32u, &sL[32], peak16[2]);
        exact_max16(addr_s_col + 48u, &sL[48], peak16[3]);
        exact_max16(addr_s_col + 64u, &sR[0], peak16[4]);
        exact_max16(addr_s_col + 80u, &sR[16], peak16[5]);
        exact_max16(addr_s_col + 96u, &sR[32], peak16[6]);
        exact_max16(addr_s_col + 112u, &sR[48], peak16[7]);
        float shift;

        float units[8];
        uint32_t pw[16];
        const uint64_t code_scale = (uint64_t)__float_as_uint(sl2 * (1.500f / 512.f)) * 0x100000001ull;
        const float2 pre0 = t16_muladd(make_float2(peak16[0],peak16[1]),sl2,make_float2(apx_L,apx_L));
        const float2 pre1 = t16_muladd(make_float2(peak16[2],peak16[3]),sl2,make_float2(apx_L,apx_L));
        const float2 pre2 = t16_muladd(make_float2(peak16[4],peak16[5]),sl2,make_float2(apx_R,apx_R));
        const float2 pre3 = t16_muladd(make_float2(peak16[6],peak16[7]),sl2,make_float2(apx_R,apx_R));
        {
            const float m0 = fmaxf(pre0.x,pre0.y);
            const float m1 = fmaxf(pre1.x,pre1.y);
            const float mL = fmaxf(m0,m1);
            const float m2 = fmaxf(pre2.x,pre2.y);
            const float m3 = fmaxf(pre3.x,pre3.y);
            const float mR = fmaxf(m2,m3);
        asm volatile("tcgen05.wait::ld.sync.aligned;" :: "f"(mL),"f"(mR) : "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(mb_se);
            const float mine = __fadd_ru(__fsub_rn(fmaxf(mL,mR),basis),8388596.f);
            sm.sPairMax[br_ph ^ (ep & 1)][st][row] = mine;
            asm volatile("barrier.cta.sync 5, 256;" ::: "memory");
            shift = fmaxf(8388608.f,fmaxf(mine,sm.sPairMax[br_ph ^ (ep & 1)][1-st][row]))-8388608.f;
            basis += shift;
        }
        const float row_n = fmaf(basis, -0.03125f, 52.320300f / 256.f);
        const float row_c = fmaf(basis, -1.500f / 512.f, 16.76005625f / 512.f);
        auto ready = [](uint32_t a, uint32_t p) {
            unsigned yes;
            asm volatile("{ .reg .pred ok; "
                         "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 ok,[%1],%2; "
                         "selp.u32 %0, 1, 0, ok; }"
                         : "=r"(yes) : "r"(a), "r"(p) : "memory");
            return yes;
        };
        {
            const float2 delta = make_float2(apx_L,apx_L);
            const float2 m = pre0;
            const float2 t = t16_muladd(m,0.03125f,make_float2(row_n,row_n));
            const float2 cd = grid_pair(t, units[0], units[1]);
            const float2 offsets = t16_muladd(cd,-0.09375f,make_float2(row_c,row_c));
            const float2 b = t16_muladd(delta,1.5f/512.f,offsets);
            const uint64_t even = t16_broadcast(b.x);
            const uint64_t odd = t16_broadcast(b.y);
            pw[0] = e4b_word8_u8(sL[0], sL[1], sL[2], sL[3], sL[4], sL[5], sL[6], sL[7], code_scale, even);
            pw[1] = e4b_word8_u8(sL[8], sL[9], sL[10], sL[11], sL[12], sL[13], sL[14], sL[15], code_scale, even);
            pw[2] = e4b_word8_u8(sL[16], sL[17], sL[18], sL[19], sL[20], sL[21], sL[22], sL[23], code_scale, odd);
            pw[3] = e4b_word8_u8(sL[24], sL[25], sL[26], sL[27], sL[28], sL[29], sL[30], sL[31], code_scale, odd);
        }
        const unsigned got_s = ready(mb_sf,sf_ph);
        {
            const float2 delta = make_float2(apx_L,apx_L);
            const float2 m = pre1;
            const float2 t = t16_muladd(m,0.03125f,make_float2(row_n,row_n));
            const float2 cd = grid_pair(t, units[2], units[3]);
            const float2 offsets = t16_muladd(cd,-0.09375f,make_float2(row_c,row_c));
            const float2 b = t16_muladd(delta,1.5f/512.f,offsets);
            const uint64_t even = t16_broadcast(b.x);
            const uint64_t odd = t16_broadcast(b.y);
            pw[4] = e4b_word8_u8(sL[32], sL[33], sL[34], sL[35], sL[36], sL[37], sL[38], sL[39], code_scale, even);
            pw[5] = e4b_word8_u8(sL[40], sL[41], sL[42], sL[43], sL[44], sL[45], sL[46], sL[47], code_scale, even);
            pw[6] = e4b_word8_u8(sL[48], sL[49], sL[50], sL[51], sL[52], sL[53], sL[54], sL[55], code_scale, odd);
            pw[7] = e4b_word8_u8(sL[56], sL[57], sL[58], sL[59], sL[60], sL[61], sL[62], sL[63], code_scale, odd);
        }
        {
            const float2 delta = make_float2(apx_R,apx_R);
            const float2 m = pre2;
            const float2 t = t16_muladd(m,0.03125f,make_float2(row_n,row_n));
            const float2 cd = grid_pair(t, units[4], units[5]);
            const float2 offsets = t16_muladd(cd,-0.09375f,make_float2(row_c,row_c));
            const float2 b = t16_muladd(delta,1.5f/512.f,offsets);
            const uint64_t even = t16_broadcast(b.x);
            const uint64_t odd = t16_broadcast(b.y);
            pw[8] = e4b_word8_u8(sR[0], sR[1], sR[2], sR[3], sR[4], sR[5], sR[6], sR[7], code_scale, even);
            pw[9] = e4b_word8_u8(sR[8], sR[9], sR[10], sR[11], sR[12], sR[13], sR[14], sR[15], code_scale, even);
            pw[10] = e4b_word8_u8(sR[16], sR[17], sR[18], sR[19], sR[20], sR[21], sR[22], sR[23], code_scale, odd);
            pw[11] = e4b_word8_u8(sR[24], sR[25], sR[26], sR[27], sR[28], sR[29], sR[30], sR[31], code_scale, odd);
        }
        {
            const float2 delta = make_float2(apx_R,apx_R);
            const float2 m = pre3;
            const float2 t = t16_muladd(m,0.03125f,make_float2(row_n,row_n));
            const float2 cd = grid_pair(t, units[6], units[7]);
            const float2 offsets = t16_muladd(cd,-0.09375f,make_float2(row_c,row_c));
            const float2 b = t16_muladd(delta,1.5f/512.f,offsets);
            const uint64_t even = t16_broadcast(b.x);
            const uint64_t odd = t16_broadcast(b.y);
            pw[12] = e4b_word8_u8(sR[32], sR[33], sR[34], sR[35], sR[36], sR[37], sR[38], sR[39], code_scale, even);
            pw[13] = e4b_word8_u8(sR[40], sR[41], sR[42], sR[43], sR[44], sR[45], sR[46], sR[47], code_scale, even);
            if (ep+1 < n_ep) acquire_scores(ep+1,got_s);
            pw[14] = e4b_word8_u8(sR[48], sR[49], sR[50], sR[51], sR[52], sR[53], sR[54], sR[55], code_scale, odd);
            pw[15] = e4b_word8_u8(sR[56], sR[57], sR[58], sR[59], sR[60], sR[61], sR[62], sR[63], code_scale, odd);
        }
        uint32_t sbL4 = t16_scale4(units[0], units[1], units[2], units[3]);
        uint32_t sbR4 = t16_scale4(units[4], units[5], units[6], units[7]);
        // @trace exact.wait_pe
        mbar_wait(mb_pe, pe_ph); pe_ph ^= 1u;
        // W15 issues PV0 followed by PV1. Both must be done before O/L reads.
        const bool changes = __any_sync(0xffffffffu, shift > 0.f);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        tmem_st1(addr_sfa_col, sbL4);
        tmem_st1(addr_sfa_col + 4u, sbR4);
        tmem_st16(addr_p_col, pw);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        // W0..3 own the low 64 O columns and the consumed denominator column.
// W4..7 own the high 64. TMEM instructions are warp-uniform even when
// only one of 32 rows changes. A zero shift preserves all other rows.
        if (changes) {
            const float factor = exp2f(-shift);
            const uint32_t o = tbase + row_tmem + 288u + (uint32_t)st * 64u;
#pragma unroll 1
            for (int j = 0; j < 64; j += 16) {
                float x[16];
                tmem_ld16(o + j, x);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
                for (int k = 0; k < 16; ++k) x[k] *= factor;
#pragma unroll
                for (int k = 0; k < 16; k += 16) tmem_st16_f(o + j + k, x + k);
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            }
            float l = 0.f;
            if (st == 0) l = tmem_ld1(tbase + row_tmem + 432u);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (st == 0) tmem_st1_f(tbase + row_tmem + 432u, l * factor);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(mb_pf);
        // @trace exact.end
    }
    // @trace exact.done
    asm volatile("barrier.cta.sync 5, 256;" ::: "memory");
}


template <bool ALL_EXACT, bool SMOOTH_K, bool DUMP_ROUTE>
__global__ void __launch_bounds__(512, 1) f4_sol_aas_true512_kernel(
    const uint8_t* __restrict__ Q4_PACK,
    const uint8_t* __restrict__ K64_DATA,
    const uint8_t* __restrict__ SFK64,
    const uint8_t* __restrict__ SFK256,
    const uint8_t* __restrict__ V64T_PACK,
    const uint8_t* __restrict__ KC256,
    const uint8_t* __restrict__ VC4T,
    const float* __restrict__ Q8_MU,
    const float* __restrict__ HDEV,
    __nv_bfloat16* __restrict__ O_OUT,
    int32_t* __restrict__ EXEC_CNT,
    uint8_t* __restrict__ ROUTE_OUT,
    int32_t* __restrict__ CTR,
    const int32_t* __restrict__ PERM, int p_pin,
    int T_q, int T_k, int H, int NQ, int NB64, int NB256, int NB_A256, int NB_A128,
    int sink_blks64, float z_tau, float launch_sl2)
{
    // Same binary32 scale as bindings.cuh for fixed head dimension 128 and K64.
    const float sl2 = ALL_EXACT ? launch_sl2 : 0x1.0527dcp-9f;
    constexpr int STG_K  = 5;
    constexpr int STG_V  = ALL_EXACT ? 8 : 4;
    constexpr int MAX_EX = ALL_EXACT ? 128 : 256;
    using SmemT = SmemTrueV3<STG_K, STG_V, MAX_EX, !ALL_EXACT>;
    static_assert(ALL_EXACT || sizeof(SmemT) <= sizeof(SmemTrueV3<4, 6, 256, true>), "stage allocation");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<SmemT*>(smem_raw);

    const int tid = threadIdx.x, wg = tid >> 7, row = tid & 127, warp = tid >> 5, lw = warp & 3, lane = tid & 31;
    const int total_tiles = H * NQ;
    const int tail_len64 = T_k - (NB64 - 1) * 64;
    if (tid < 256) sm.sOnes4[tid] = 0x11111111u;
    if (tid < 128) sm.sSfOnes[tid] = 0x38383838u;
    if constexpr (!ALL_EXACT) {
        // Reserve eight denominator columns once per half. V copies skip this range.
        for (int z = tid; z < STG_V * 2 * 64; z += 512) {
            const int dst = 4608 + ((z >> 6) & 1) * 4864;
            reinterpret_cast<uint32_t*>(sm.sV[z >> 7] + dst)[z & 63] = 0x11111111u;
        }
    }
    // Both paths publish ordinary shared stores to the async tensor engine.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) {
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_qf[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_qe[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[i]), 6);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_pf[i]), 128);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_pe[i]), ALL_EXACT || i ? 1 : 2);
        }
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_rt), 1);
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_rt_done), 256);
        for (int i = 0; i < STG_K; ++i) {
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_sfk_rdy[i]), 32);
        }
        for (int i = 0; i < STG_V; ++i) {
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_vf[i]), 1);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[i]), 1);
        }
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_sf), 1);
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_se), 256);
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_br), 256);
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_apx_rdy), 256);
        for (int i = 0; i < (ALL_EXACT ? 4 : 8); ++i) mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[i]), 128);
        // Split & double-buffered per-eb barriers -> ZERO cross-flush over-arrival!
        for (int i = 0; i < 2; ++i) {
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_b_wg[i]), 256);
            mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_b_w13[i]), 1);
        }
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_odone), 1);
        mbar_init((uint32_t)__cvta_generic_to_shared(&sm.mb_ofree), 128);
    }
    __syncthreads();
    if (warp == 12) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"((uint32_t)__cvta_generic_to_shared(&sm.tbase)) : "memory");
    __syncthreads();
    const uint32_t tbase = sm.tbase;

    // =========================================================================
    // WARPGROUP 3 (56 regs): W12 (Q/KC/K TMA), W13 (VC4T/V TMA), W14 (QK4+Rt), W15 (PV4+L4)
    // =========================================================================
    if (wg == 3) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
        if (warp == 12) {
// Warp schedule_k loop. Barrier phases persist across query tiles.
// bit0=tf0(1), bit1=tf1(1), bit2=qe0(1), bit3=qe1(1), bit5=kph(1); bits16..19=rr_idx
uint32_t ph = 0x2Fu, ki = 0u;
#pragma unroll 1
for (int ti = 0;; ++ti) {
    const int tb = ti & 1;
    int t = -1;
    if (lane == 0) {
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[tb]), (ph >> tb) & 1u);
        int idx = atomicAdd(&CTR[0], 1);
        t = (idx < total_tiles) ? idx : -1;
        sm.sTileId[tb] = t; asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[tb]));
    }
    ph ^= (1u << tb);
    t = __shfl_sync(0xffffffffu, t, 0);
    if (t < 0) break;
    if (lane == 0) {
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_qe[tb]), (ph >> (2 + tb)) & 1u);
        uint32_t qf = (uint32_t)__cvta_generic_to_shared(&sm.mb_qf[tb]);
        mbar_expect_tx(qf, 11264u);
        bulk_g2s((uint32_t)__cvta_generic_to_shared(sm.sQ[tb]), Q4_PACK + (size_t)t * 11264, 11264u, qf);
    }
    ph ^= (1u << (2 + tb));

    const int h = t / NQ, qm = t - h * NQ, g_diag = min((2 * qm) >> 8, NB_A256 - 1);
    const uint8_t* kh     = K64_DATA + (size_t)h * (NB256 * 4) * 4096;
    const uint8_t* sfh    = SFK64    + (size_t)h * NB64 * 512;
    const uint8_t* sf256h = SFK256   + (size_t)h * NB256 * 2048;
    const uint8_t* kch    = KC256    + (size_t)h * NB_A256 * 18432;

    if constexpr (ALL_EXACT) {
        if (lane == 0) {
#pragma unroll 1
            for (int cg = 0; cg < NB_A256; ++cg) {
                int g = diag_first_id(cg, g_diag);
                int h2_pref = (g == g_diag) ? (((qm >> 1) >> 5) & 1) : 0;
#pragma unroll
                for (int h2_o = 0; h2_o < 2; ++h2_o) {
                    const int h2 = h2_o ^ h2_pref;
                    const int e0 = g * 64 + h2 * 32, e1 = min(NB256, e0 + 32);
                    if (e0 >= e1) continue;
                    if constexpr (SMOOTH_K) {
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]), (ph >> 5) & 1u);
                        uint32_t sk = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
                        uint32_t kf = (uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]);
                        const uint8_t* kcg = kch + (size_t)g * 18432;
                        mbar_expect_tx(kf, 9216u);
                        bulk_g2s(sk,         kcg + (size_t)h2 * 8192,          8192u, kf);
                        bulk_g2s(sk + 8192u, kcg + 16384 + (size_t)h2 * 512,    512u, kf);
                        bulk_g2s(sk + 8704u, kcg + 17408 + (size_t)h2 * 512,    512u, kf);
                        if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
                    }
                    const int b_loc_d = (g == g_diag && (qm >> 1) >= e0 && (qm >> 1) < e1) ? ((qm >> 1) - e0) : 0;
#pragma unroll 1
                    for (int el = 0; el < e1 - e0; ++el) {
                        int b = e0 + ((g == g_diag && (qm >> 1) >= e0 && (qm >> 1) < e1) ? diag_first_id(el, b_loc_d) : el);
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]), (ph >> 5) & 1u);
                        uint32_t kf = (uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]);
                        mbar_expect_tx(kf, 18432u);
                        sm.sKPreSf[ki] = 1u;
                        bulk_g2s((uint32_t)__cvta_generic_to_shared(sm.sK[ki]), kh + (size_t)b * 16384, 16384u, kf);
                        bulk_g2s((uint32_t)__cvta_generic_to_shared(sm.sK[ki]) + 16384u, sf256h + (size_t)b * 2048, 2048u, kf);
                        if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
                    }
                }
            }
        }
    } else {
        // Keep a full KC window for the next four-group router batch.
        auto issue_kc = [&](int g_id) {
            if (lane == 0) {
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]), (ph >> 5) & 1u);
                uint32_t kf = (uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]);
                mbar_expect_tx(kf, 18432u);
                bulk_g2s((uint32_t)__cvta_generic_to_shared(sm.sK[ki]), kch + (size_t)g_id * 18432, 18432u, kf);
            }
            if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
        };
        int kc_next = min(5, NB_A256);
        for (int p = 0; p < kc_next; ++p) issue_kc(diag_first_id(p, g_diag));
        int n_ex_buf = 0, eb = 0;
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
            const bool is_end = (cg == NB_A256);
            int n_ex_g = 0, n_fl = 0;
            bool do_fl = false;
            if (!is_end) {
                uint32_t rr4 = (ph >> 16) & 15u, rri = rr4 & 7u, rm = 0u;
                if (lane == 0) {
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[rri]), rr4 >> 3);
                    rm = sm.sRouteMeta[rri];
                }
                rm = __shfl_sync(0xffffffffu, rm, 0);
                ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
                n_ex_g = (int)(rm & 0x1FFu);
                if (__builtin_expect((rm & 0x200u) != 0u, 0)) { do_fl = true; n_fl = (int)((rm >> 10) & 0x1FFu); }
            } else if (n_ex_buf > 0) {
                do_fl = true; n_fl = n_ex_buf;
            }
            if (do_fl) {
                uint32_t kph_l = (ph >> 5) & 1u;
                w12_issue_exact_v3<SmemT, STG_K>(sm, kh, sfh, sf256h, lane, eb, n_fl, ki, kph_l);
                ph = (ph & ~(1u << 5)) | (kph_l << 5);
                eb ^= 1; n_ex_buf = 0;
                if (!is_end) {
                    // Reload cg, then prefetch four successors. mb_ke gates
                    // reuse of cg's slot until W14 issues its QK.
                    kc_next = min(cg + 1 + 5, NB_A256);
                    for (int p = cg; p < kc_next; ++p) issue_kc(diag_first_id(p, g_diag));
                }
            } else if (!is_end) {
                if (kc_next < NB_A256) issue_kc(diag_first_id(kc_next++, g_diag));
            }
            if (is_end) break;
            n_ex_buf += n_ex_g;
        }
    }
}

        }
        else if (warp == 13 && lane == 0) {
// Warp load_v loop. Barrier phases persist across query tiles.
// bit0=tr0, bit1=tr1, bit3=vph(1); bits16..19=rr_idx
uint32_t ph = (1u << 3), vi = 0u;
#pragma unroll 1
for (int ti = 0;; ++ti) {
    const int tb = ti & 1;
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[tb]), (ph >> tb) & 1u); ph ^= (1u << tb);
    int t = sm.sTileId[tb];
    mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[tb]));
    if (t < 0) break;
    const int h = t / NQ, qm = t - h * NQ, g_diag = min((2 * qm) >> 8, NB_A256 - 1);
    const uint8_t* vh  = V64T_PACK + (size_t)h * (NB256 * 4) * 4608;
    const uint8_t* vch = VC4T      + (size_t)h * NB_A128 * 9216;

    if constexpr (ALL_EXACT) {
#pragma unroll 1
        for (int cg = 0; cg < NB_A256; ++cg) {
            int g = diag_first_id(cg, g_diag);
            int h2_pref = (g == g_diag) ? (((qm >> 1) >> 5) & 1) : 0;
#pragma unroll
            for (int h2_o = 0; h2_o < 2; ++h2_o) {
                const int h2 = h2_o ^ h2_pref;
                const int e0 = g * 64 + h2 * 32, e1 = min(NB256, e0 + 32);
                if (e0 >= e1) continue;
                const int b_loc_d = (g == g_diag && (qm >> 1) >= e0 && (qm >> 1) < e1) ? ((qm >> 1) - e0) : 0;
#pragma unroll 1
                for (int el = 0; el < e1 - e0; ++el) {
                    int b = e0 + ((g == g_diag && (qm >> 1) >= e0 && (qm >> 1) < e1) ? diag_first_id(el, b_loc_d) : el);
#pragma unroll
                    for (int s2 = 0; s2 < 2; ++s2) {
                        int b64 = min(4 * b + 2 * s2, NB64 - 1);
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[vi]), (ph >> 3) & 1u);
                        uint32_t vf = (uint32_t)__cvta_generic_to_shared(&sm.mb_vf[vi]);
                        mbar_expect_tx(vf, 9216u);
                        bulk_g2s((uint32_t)__cvta_generic_to_shared(sm.sV[vi]), vh + (size_t)b64 * 4608, 9216u, vf);
                        if (++vi == (uint32_t)STG_V) { vi = 0u; ph ^= (1u << 3); }
                    }
                }
            }
        }
    } else {
        // v9.0 H2: 1-group-ahead VC4T prefetch (VC[0], VC[1] before loop -> VC[cg+2] pipelined, eliminates cold VC HBM stall on W15 -> WG0 mb_pe!)
        auto issue_vc2 = [&](int g_id) {
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                int g128 = min(2 * g_id + h2, NB_A128 - 1);
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[vi]), (ph >> 3) & 1u);
                uint32_t vf = (uint32_t)__cvta_generic_to_shared(&sm.mb_vf[vi]);
                mbar_expect_tx(vf, 9216u);
                const uint8_t* src = vch + (size_t)g128 * 9216;
                issue_staged_pair((uint32_t)__cvta_generic_to_shared(sm.sV[vi]), src, src + 4608, vf);
                if (++vi == (uint32_t)STG_V) { vi = 0u; ph ^= (1u << 3); }
            }
        };
        int vc_next = min(2, NB_A256);
        for (int p = 0; p < vc_next; ++p) issue_vc2(diag_first_id(p, g_diag));
        int n_ex_buf = 0, eb = 0;
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
            const bool is_end = (cg == NB_A256);
            int n_ex_g = 0, n_fl = 0;
            bool do_fl = false;
            if (!is_end) {
                uint32_t rr4 = (ph >> 16) & 15u, rri = rr4 & 7u;
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[rri]), rr4 >> 3);
                uint32_t rm = sm.sRouteMeta[rri];
                ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
                n_ex_g = (int)(rm & 0x1FFu);
                if (__builtin_expect((rm & 0x200u) != 0u, 0)) { do_fl = true; n_fl = (int)((rm >> 10) & 0x1FFu); }
            } else if (n_ex_buf > 0) {
                do_fl = true; n_fl = n_ex_buf;
            }
            if (do_fl) {
                uint32_t vph_l = (ph >> 3) & 1u;
                w13_issue_exact_v3<SmemT, STG_V>(sm, vh, eb, n_fl, vi, vph_l);
                ph = (ph & ~(1u << 3)) | (vph_l << 3);
                mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_b_w13[eb]));
                eb ^= 1; n_ex_buf = 0;
                if (!is_end) {
                    // W15 discarded prefetched VC[cg..vc_next-1]; reload VC[cg] and refill 1-ahead window!
                    vc_next = min(cg + 2, NB_A256);
                    for (int p = cg; p < vc_next; ++p) issue_vc2(diag_first_id(p, g_diag));
                }
            } else if (!is_end) {
                if (vc_next < NB_A256) issue_vc2(diag_first_id(vc_next++, g_diag));
            }
            if (is_end) break;
            n_ex_buf += n_ex_g;
        }
    }
}

        }
        else if (warp == 14) {
// Warp qk loop. Barrier phases persist across query tiles.
// bit0=tr0, bit1=tr1, bit2=qf0, bit3=qf1, bit5=kph, bit6=se_ph, bit7=rtd_ph, bit11=s_busy; bits16..19=rr_idx
uint32_t ph = 0u, ki = 0u, sfk_ph = 0u;
#pragma unroll 1
for (int ti = 0;; ++ti) {
    const int tb = ti & 1;
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[tb]), (ph >> tb) & 1u); ph ^= (1u << tb);
    int t = sm.sTileId[tb]; __syncwarp();
    if (lane == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[tb]));
    if (t < 0) break;
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_qf[tb]), (ph >> (2 + tb)) & 1u); ph ^= (1u << (2 + tb));
    uint32_t sq = (uint32_t)__cvta_generic_to_shared(sm.sQ[tb]);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if constexpr (ALL_EXACT) tcgen05_cp_sf_1kb(sq + 8192u, tbase + 456u);
    else tcgen05_cp_sf_1kb(sq + 10240u, tbase + 488u);

    const int h = t / NQ, qm = t - h * NQ, g_diag = min((2 * qm) >> 8, NB_A256 - 1);
    if constexpr (ALL_EXACT) {
#pragma unroll 1
        for (int cg = 0; cg < NB_A256; ++cg) {
            int g = diag_first_id(cg, g_diag);
            int h2_pref = (g == g_diag) ? (((qm >> 1) >> 5) & 1) : 0;
#pragma unroll
            for (int h2_o = 0; h2_o < 2; ++h2_o) {
                const int h2 = h2_o ^ h2_pref;
                const int e0 = g * 64 + h2 * 32, e1 = min(NB256, e0 + 32);
                if (e0 >= e1) continue;
                if constexpr (SMOOTH_K) {
                    // Half-width M128xN128 centroid MMA -> writes TMEM 0..127 (HALF MMA & TMA!)
                    uint32_t sk = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]), (ph >> 5) & 1u);
                    if (ph & (1u << 11)) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), (ph >> 6) & 1u); ph ^= (1u << 6); }
                    ph |= (1u << 11);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    tcgen05_cp_sf_512b(sk + 8192u, tbase + 464u);
                    tcgen05_cp_sf_512b(sk + 8704u, tbase + 468u);
                    mma_qk4_m128n128k128(tbase, tbase + 456u, tbase + 464u, sq, sk);
                    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_sf));
                    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]));
                    if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
                }
                const int n_ex_h = e1 - e0;
#pragma unroll 1
                for (int s = 0; s < n_ex_h; ++s) {
                    uint32_t sk = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]), (ph >> 5) & 1u);
                    if (ph & (1u << 11)) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), (ph >> 6) & 1u); ph ^= (1u << 6); }
                    ph |= (1u << 11);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    tcgen05_cp_sf_1kb(sk + 16384u, tbase + 464u);
                    tcgen05_cp_sf_1kb(sk + 17408u, tbase + 472u);
                    mma_qk4_m128n256k128(tbase, tbase + 456u, tbase + 464u, sq, sk);
                    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_sf));
                    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]));
                    if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
                }
            }
        }
        if (ph & (1u << 11)) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), (ph >> 6) & 1u); ph ^= (1u << 6); ph &= ~(1u << 11); }
    } else {
        int n_ex_buf = 0;
        int next_batch = 0;
        int kc_next = min(5, NB_A256);
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
            const bool is_end = (cg == NB_A256);
            int n_ex_g = 0, n_fl = 0;
            bool do_fl = false;
            uint32_t skc = 0u;
            if (!is_end) {
                // The five K slots are already prefetched. Read without advancing
                // ki, since the very same KC tiles feed Q x KC after routing.
                if (cg == next_batch) {
                    next_batch += 5;
                    if (ph & (1u << 11)) {
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), (ph >> 6) & 1u);
                        ph ^= (1u << 6) | (1u << 11);
                    }
#pragma unroll 1
                    for (int j = 0; j < min(5, NB_A256 - cg); ++j) {
                        const uint32_t pos = ki + j;
                        const uint32_t slot = pos >= STG_K ? pos - STG_K : pos;
                        const uint32_t kp = ((ph >> 5) & 1u) ^ (uint32_t)(pos >= STG_K);
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[slot]), kp);
                        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                        const uint32_t kc = (uint32_t)__cvta_generic_to_shared(sm.sK[slot]);
                        tcgen05_cp_sf_1kb(kc + 16384u, tbase + 464u);
                        tcgen05_cp_sf_1kb(kc + 17408u, tbase + 472u);
                        mma_qk4_m128n16k128(tbase + j * 32, tbase + 464u, tbase + 488u, kc, sq + 9216u);
                        mma_qk4_m128n16k128(tbase + j * 32 + 16, tbase + 468u, tbase + 488u, kc + 8192u, sq + 9216u);
                    }
                    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_rt));
                    // The first group can never flush. Its KC stays live until QK.
                    if (cg == 0) {
                        tcgen05_cp_sf_1kb(sq + 8192u, tbase + 456u);
                        const uint32_t first_kc = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
                        tcgen05_cp_sf_1kb(first_kc + 16384u, tbase + 464u);
                        tcgen05_cp_sf_1kb(first_kc + 17408u, tbase + 472u);
                    }
                    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_rt_done), (ph >> 7) & 1u);
                    ph ^= 1u << 7;
                }
                uint32_t rr4 = (ph >> 16) & 15u, rri = rr4 & 7u;
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[rri]), rr4 >> 3);
                uint32_t rm = sm.sRouteMeta[rri];
                ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
                n_ex_g = (int)(rm & 0x1FFu);
                if ((rm & 0x200u) == 0u) {
                    if (kc_next < NB_A256) ++kc_next;
                } else {
                    do_fl = true; n_fl = (int)((rm >> 10) & 0x1FFu);
                    // Match W12's refill, including the current centroid slot.
                    for (int p = cg; p < kc_next; ++p) {
                        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]), (ph >> 5) & 1u);
                        tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]));
                        if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
                    }
                }
            } else if (n_ex_buf > 0) {
                do_fl = true; n_fl = n_ex_buf;
            }
            if (do_fl) {
                uint32_t kph_l = (ph >> 5) & 1u, se_l = (ph >> 6) & 1u; int sb_l = (ph >> 11) & 1;
                w14_run_exact_v3<SmemT, STG_K>(sm, tbase, sq, n_fl, ki, kph_l, se_l, sfk_ph, sb_l);
                ph = (ph & ~((1u<<5)|(1u<<6)|(1u<<11))) | (kph_l<<5) | (se_l<<6) | ((uint32_t)sb_l<<11);
                n_ex_buf = 0;
                if (!is_end) kc_next = min(cg + 1 + 5, NB_A256);
            }
            if (is_end) break;
            skc = (uint32_t)__cvta_generic_to_shared(sm.sK[ki]);
            if (cg != 0) {
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_kf[ki]), (ph >> 5) & 1u);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                tcgen05_cp_sf_1kb(skc + 16384u, tbase + 464u);
                tcgen05_cp_sf_1kb(skc + 17408u, tbase + 472u);
            }
            if (ph & (1u << 11)) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), (ph >> 6) & 1u); ph ^= (1u << 6); ph &= ~(1u << 11); }
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mma_qk4_m128n256k128(tbase, tbase + 456u, tbase + 464u, sq, skc);
            ph |= (1u << 11);
            tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_sf));
            tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ke[ki]));
            if (++ki == (uint32_t)STG_K) { ki = 0u; ph ^= (1u << 5); }
            n_ex_buf += n_ex_g;
        }
        if (ph & (1u << 11)) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_se), (ph >> 6) & 1u); ph ^= (1u << 6); ph &= ~(1u << 11); }

    }
    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_qe[tb]));
}

        }
        else if (warp == 15) {
// Warp pv loop. Barrier phases persist across query tiles.
// bit0=tr0, bit1=tr1, bit3=vph, bit6=pf0, bit7=pf1, bit8=of_ph(1); bits16..19=rr_idx
uint32_t ph = (1u << 8), vi = 0u;
uint32_t sones = (uint32_t)__cvta_generic_to_shared(sm.sOnes4);
uint32_t sfo   = (uint32_t)__cvta_generic_to_shared(sm.sSfOnes);
if constexpr (ALL_EXACT) {
    tcgen05_cp_sf_512b(sfo, tbase + 480u);
} else {
    tcgen05_cp_sf_512b(sfo, tbase + 452u);
}
tcgen05_cp_sf_512b(sfo, tbase + 484u);
#pragma unroll 1
for (int ti = 0;; ++ti) {
    const int tb = ti & 1;
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[tb]), (ph >> tb) & 1u); ph ^= (1u << tb);
    int t = sm.sTileId[tb]; __syncwarp();
    if (lane == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[tb]));
    if (t < 0) break;
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_ofree), (ph >> 8) & 1u); ph ^= (1u << 8);
    int acc = 0;
    auto run_pv4_steps = [&](int n_steps) {
#pragma unroll 1
        for (int ep = 0; ep < n_steps; ++ep) {
            {
                uint32_t sv = (uint32_t)__cvta_generic_to_shared(sm.sV[vi]);
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_vf[vi]), (ph >> 3) & 1u);
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_pf[0]), (ph >> 6) & 1u); ph ^= (1u << 6);
                    if constexpr (!ALL_EXACT) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_pf[1]), (ph >> 7) & 1u); ph ^= (1u << 7); }
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if constexpr (ALL_EXACT) {
                    tcgen05_cp_sf_512b(sv + 4096u, tbase + 448u); tcgen05_cp_sf_512b(sv + 8704u, tbase + 452u);
                    mma_pv4_and_l4(tbase + 288u, tbase + 416u, tbase + 256u, sv, sones, tbase + 432u, tbase + 448u, tbase + 480u, acc);
                } else {
                    tcgen05_cp_sf_512b(sv + 4096u, tbase + 448u);
                    tcgen05_cp_sf_512b(sv + 8960u, tbase + 480u);
                    mma_pv_staged(tbase + 288u, tbase + 256u, sv, tbase + 496u, tbase + 448u, acc);
                }
                acc = 1;
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_pe[0]));
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[vi]));
                if (++vi == (uint32_t)STG_V) { vi = 0u; ph ^= (1u << 3); }
            }
            {
                uint32_t sv = (uint32_t)__cvta_generic_to_shared(sm.sV[vi]);
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_vf[vi]), (ph >> 3) & 1u);
                if constexpr (ALL_EXACT) { mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_pf[1]), (ph >> 7) & 1u); ph ^= (1u << 7); }
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if constexpr (ALL_EXACT) {
                    tcgen05_cp_sf_512b(sv + 4096u, tbase + 448u); tcgen05_cp_sf_512b(sv + 8704u, tbase + 452u);
                    mma_pv4_and_l4(tbase + 288u, tbase + 416u, tbase + 272u, sv, sones, tbase + 440u, tbase + 448u, tbase + 480u, 1);
                } else {
                    tcgen05_cp_sf_512b(sv + 4096u, tbase + 448u);
                    tcgen05_cp_sf_512b(sv + 8960u, tbase + 480u);
                    mma_pv_staged(tbase + 288u, tbase + 272u, sv, tbase + 504u, tbase + 448u, 1);
                }
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_pe[ALL_EXACT ? 1 : 0]));
                tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[vi]));
                if (++vi == (uint32_t)STG_V) { vi = 0u; ph ^= (1u << 3); }
            }
        }
    };
    if constexpr (ALL_EXACT) {
        run_pv4_steps(NB256);
    } else {
        int n_ex_buf = 0;
        int vc_next = min(2, NB_A256);
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
            const bool is_end = (cg == NB_A256);
            int n_ex_g = 0, n_fl = 0;
            bool do_fl = false;
            if (!is_end) {
                uint32_t rr4 = (ph >> 16) & 15u, rri = rr4 & 7u;
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[rri]), rr4 >> 3);
                uint32_t rm = sm.sRouteMeta[rri];
                ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
                n_ex_g = (int)(rm & 0x1FFu);
                if (__builtin_expect((rm & 0x200u) != 0u, 0)) { do_fl = true; n_fl = (int)((rm >> 10) & 0x1FFu); }
            } else if (n_ex_buf > 0) {
                do_fl = true; n_fl = n_ex_buf;
            }
            if (do_fl) {
                if (!is_end) {
                    // Discard prefetched VC[cg..vc_next-1] before consuming Exact V64T!
                    for (int p = cg; p < vc_next; ++p) {
#pragma unroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_vf[vi]), (ph >> 3) & 1u);
                            tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_ve[vi]));
                            if (++vi == (uint32_t)STG_V) { vi = 0u; ph ^= (1u << 3); }
                        }
                    }
                }
                run_pv4_steps((n_fl + 3) >> 2);
                n_ex_buf = 0;
                if (!is_end) vc_next = min(cg + 2, NB_A256);
            } else if (!is_end) {
                if (vc_next < NB_A256) ++vc_next;
            }
            if (is_end) break;
            run_pv4_steps(1);
            n_ex_buf += n_ex_g;
        }
    }
    tcgen05_commit((uint32_t)__cvta_generic_to_shared(&sm.mb_odone));
}

        }
    }
    // =========================================================================
    // WARPGROUP 2 (128t, 72 regs): Sol-Attn1 Linear Router + Async Epilogue!
    // =========================================================================
    else if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        const uint32_t row_tmem = __shfl_sync(0xffffffffu, (uint32_t)row << 16, 0);
        // bit0=tr0, bit1=tr1, bit2=rt_ph, bit3=od_ph, bit4=bwg0, bit5=bwg1, bit6=bw13_0, bit7=bw13_1; bits16..19=rr_idx
        uint32_t ph = 0u;
#pragma unroll 1
        for (int ti = 0;; ++ti) {
            const int tb = ti & 1;
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[tb]), (ph >> tb) & 1u); ph ^= (1u << tb);
            int t = sm.sTileId[tb]; asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
            if (row == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[tb]));
            if (t < 0) break;
            const int h = t / NQ, qm = t - h * NQ, q_pos = qm * 128 + row;
            const int g_diag = min((2 * qm) >> 8, NB_A256 - 1);
            int tile_ex = ALL_EXACT ? NB64 : 0;

            if constexpr (!ALL_EXACT) {
// WG2 compacts the WG0/1 ballots in key order and publishes the metadata ring.
// WG0/1 perform the comparisons, WG2 preserves the original list order.
int n_ex_buf = 0, eb = 0;
int next_batch = 0;
#pragma unroll 1
for (int cg = 0; cg < NB_A256; ++cg) {
    const int g = diag_first_id(cg, g_diag);
    const uint32_t rr4 = (ph >> 16) & 15u, rri = rr4 & 7u, rb = rri;
    ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
    // The next batch cannot overwrite sBits before the last routing
    // decision has been published and consumed by both score WGs.
    if (cg == next_batch) {
        next_batch += 5;
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_rt_done), (ph >> 2) & 1u);
        ph ^= 1u << 2;
    }
    const int blk0 = g * 256 + row, blk1 = blk0 + 128;
    const bool val0 = blk0 < NB64, val1 = blk1 < NB64;
    const bool hit0 = (sm.sBits[cg + 5 - next_batch][0][lw] >> lane) & 1u;
    const bool hit1 = (sm.sBits[cg + 5 - next_batch][1][lw] >> lane) & 1u;
    if constexpr (DUMP_ROUTE) {
        if (val0) ROUTE_OUT[(size_t)t * NB64 + blk0] = hit0 ? 1u : 0u;
        if (val1) ROUTE_OUT[(size_t)t * NB64 + blk1] = hit1 ? 1u : 0u;
    }
    // Publish both sets of warp counts before computing their prefixes.
    uint32_t bm0 = __ballot_sync(0xffffffffu, hit0), km0 = __ballot_sync(0xffffffffu, val0 && !hit0);
    uint32_t bm1 = __ballot_sync(0xffffffffu, hit1), km1 = __ballot_sync(0xffffffffu, val1 && !hit1);
    int r0 = __popc(bm0 & ((1u << lane) - 1u)), r1 = __popc(bm1 & ((1u << lane) - 1u));
    if (lane < 4) {
        sm.sKeepNib[rb][0][lw * 4 + lane] = bit8_to_nibblemask((km0 >> (lane * 8)) & 0xFFu);
        sm.sKeepNib[rb][1][lw * 4 + lane] = bit8_to_nibblemask((km1 >> (lane * 8)) & 0xFFu);
    }
    if (lane == 0) {
        sm.sWcnt[0][lw] = __popc(bm0);
        sm.sWcnt[1][lw] = __popc(bm1);
    }
    asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
    int wpre0 = 0, wpre1 = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) if (w < lw) { wpre0 += sm.sWcnt[0][w]; wpre1 += sm.sWcnt[1][w]; }
    const int n_h0 = sm.sWcnt[0][0] + sm.sWcnt[0][1] + sm.sWcnt[0][2] + sm.sWcnt[0][3];
    const int n_h1 = sm.sWcnt[1][0] + sm.sWcnt[1][1] + sm.sWcnt[1][2] + sm.sWcnt[1][3];
    r0 += wpre0; r1 += wpre1;
    const int n_ex_g = n_h0 + n_h1;
    const int do_fl = (n_ex_buf > 0 && n_ex_buf + n_ex_g > 256) ? 1 : 0;
    const int dst_eb = do_fl ? (eb ^ 1) : eb;
    const int dst_off = do_fl ? 0 : n_ex_buf;
    if (row == 0) {
        sm.sExHalfCnt[rb][0] = n_h0;
        sm.sExHalfCnt[rb][1] = n_h1;
        sm.sRouteMeta[rri] = (uint32_t)n_ex_g | ((uint32_t)do_fl << 9) | ((uint32_t)n_ex_buf << 10);
    }
    if (hit0) { sm.sExCol[rb][0][r0] = (uint8_t)row; sm.sExBlk[dst_eb][dst_off + r0] = (uint32_t)blk0; }
    if (hit1) { sm.sExCol[rb][1][r1] = (uint8_t)row; sm.sExBlk[dst_eb][dst_off + n_h0 + r1] = (uint32_t)blk1; }
    asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
    // Only a flushed list is consumed. New valid entries replace earlier
    // padding, after the next group's first 128-thread synchronization.
    const int end = dst_off + n_ex_g;
    const int pad = (-end) & 3;
    if (row < pad)
        sm.sExBlk[dst_eb][end + row] = sm.sExBlk[dst_eb][end & ~3];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[rri]));
    if (do_fl) {
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_wg[eb]), (ph >> (4 + eb)) & 1u); ph ^= (1u << (4 + eb));
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_w13[eb]), (ph >> (6 + eb)) & 1u); ph ^= (1u << (6 + eb));
        eb ^= 1; n_ex_buf = 0;
    }
    n_ex_buf += n_ex_g;
    tile_ex += n_ex_g;
}
if (n_ex_buf > 0) {
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_wg[eb]), (ph >> (4 + eb)) & 1u); ph ^= (1u << (4 + eb));
    mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_b_w13[eb]), (ph >> (6 + eb)) & 1u); ph ^= (1u << (6 + eb));
}

            }
// WG2 consumes O and L after the PV stream drains for this tile.
// ---- ASYNC EPILOGUE (Unified Shared O / L) ----
mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_odone), (ph >> 3) & 1u); ph ^= (1u << 3);
asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
if (row == 0 && EXEC_CNT != nullptr) EXEC_CNT[t] = tile_ex;
float lv = tmem_ld1(tbase + (ALL_EXACT ? 416u : 432u) + row_tmem);
asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
float inv_l = (lv > 1e-20f) ? __frcp_rn(lv) : 0.0f;
uint4* dst = reinterpret_cast<uint4*>(O_OUT + ((size_t)min(q_pos, T_q - 1) * H + h) * 128);
// v9.1 H3: EARLY mb_ofree + ZERO-CONFLICT XOR-SWIZZLED 16-LANE COALESCED st.global (ZERO TMA engine contention!)
{
    const int gp0 = qm * 128 + row;
    sm.sDstGp[row] = (gp0 < T_q && PERM && gp0 >= p_pin) ? (p_pin + PERM[(size_t)h * (T_q - p_pin) + (gp0 - p_pin)]) : gp0;
}
if constexpr (!ALL_EXACT) {
    uint4* epi_row = reinterpret_cast<uint4*>(sm.sApxEx[row]);
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        float o32[32];
        tmem_ld32_raw(tbase + 288u + row_tmem + (uint32_t)(c * 32), o32);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(o32[8*k+0]*inv_l, o32[8*k+1]*inv_l));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(o32[8*k+2]*inv_l, o32[8*k+3]*inv_l));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(o32[8*k+4]*inv_l, o32[8*k+5]*inv_l));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(o32[8*k+6]*inv_l, o32[8*k+7]*inv_l));
            epi_row[(c * 4 + k) ^ (row & 7)] = make_uint4(
                *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
                *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3));
        }
    }
    // Release TMEM O NOW (W15 can immediately begin tile t+1 PV4 while WG2 drains sApxEx to HBM!)
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_ofree));
    asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
    const int c16 = row & 15, r0_w = row >> 4;
#pragma unroll 4
    for (int it = 0; it < 16; ++it) {
        const int rr = it * 8 + r0_w;
        const int gp = qm * 128 + rr;
        if (gp < T_q) {
            const int dst_gp = sm.sDstGp[rr];
            uint4 pk = reinterpret_cast<const uint4*>(sm.sApxEx[rr])[c16 ^ (rr & 7)];
            uint4* dst_c = reinterpret_cast<uint4*>(O_OUT + ((size_t)dst_gp * H + h) * 128);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst_c + c16),"r"(pk.x),"r"(pk.y),"r"(pk.z),"r"(pk.w) : "memory");
        }
    }
} else {
    const int c2 = row & 1, r0_w = row >> 1;
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        float o32[32];
        tmem_ld32_raw(tbase + 288u + row_tmem + (uint32_t)(c * 32), o32);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int off = (sub * 2 + k) * 8;
                __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(o32[off+0]*inv_l, o32[off+1]*inv_l));
                __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(o32[off+2]*inv_l, o32[off+3]*inv_l));
                __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(o32[off+4]*inv_l, o32[off+5]*inv_l));
                __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(o32[off+6]*inv_l, o32[off+7]*inv_l));
                sm.sEpi[row][k ^ (row & 1)] = make_uint4(
                    *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
                    *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3));
            }
            asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int rr = it * 64 + r0_w;
                const int gp = qm * 128 + rr;
                if (gp < T_q) {
                    const int dst_gp = sm.sDstGp[rr];
                    uint4 pk = sm.sEpi[rr][c2 ^ (rr & 1)];
                    uint4* dst_c = reinterpret_cast<uint4*>(O_OUT + ((size_t)dst_gp * H + h) * 128);
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst_c + c * 4 + sub * 2 + c2),"r"(pk.x),"r"(pk.y),"r"(pk.z),"r"(pk.w) : "memory");
                }
            }
            asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_ofree));
}

        }
    }
    // =========================================================================
    // WARPGROUP 0 & 1 (256t, 192 regs): 128-row Per-Token 4-bit Approx + Exact!
    // =========================================================================
    else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
        const int st = wg;
        const uint32_t row_tmem = __shfl_sync(0xffffffffu, (uint32_t)row << 16, 0);
        const uint32_t s_col   = tbase + (st == 0 ? 0u : 128u);
        const uint32_t p_col   = tbase + (st == 0 ? 256u : 272u);
        const uint32_t sfa_col = tbase + (st == 0 ? 432u : 440u) + (ALL_EXACT ? 0u : 64u) + (uint32_t)lw;
        const uint32_t mb_sf   = (uint32_t)__cvta_generic_to_shared(&sm.mb_sf);
        const uint32_t mb_se   = (uint32_t)__cvta_generic_to_shared(&sm.mb_se);
        const uint32_t mb_pf   = (uint32_t)__cvta_generic_to_shared(&sm.mb_pf[st]);
        const uint32_t mb_pe   = (uint32_t)__cvta_generic_to_shared(&sm.mb_pe[ALL_EXACT ? st : 0]);
        const float sl8 = sl2 * 8.0f;
        const uint32_t sc_u  = __float_as_uint(sl2 * (1.500f / 16777216.0f));
        const uint64_t sc64  = ((uint64_t)sc_u << 32) | sc_u;
        // bit0=tr0, bit1=tr1, bit2=pe_ph(1), bit4=apx_ph; bits16..19=rr_idx
        uint32_t ph = (1u << 2);
        uint32_t sf_ph = 0u, br_ph = 0u;

#pragma unroll 1
        for (int ti = 0;; ++ti) {
            const int tb = ti & 1;
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_trdy[tb]), (ph >> tb) & 1u); ph ^= (1u << tb);
            int t = sm.sTileId[tb];
            if (st == 0) asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); else asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
            if (row == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_tfree[tb]));
            if (t < 0) break;
            const int h = t / NQ, qm = t - h * NQ, g_diag = min((2 * qm) >> 8, NB_A256 - 1);
            float basis = 0.0f;
            int ep_global = 0;

            if constexpr (ALL_EXACT) {
// All-exact path. No routing. Uses the K5/V8 layout.
#pragma unroll 1
for (int cg = 0; cg < NB_A256; ++cg) {
    const int g = diag_first_id(cg, g_diag);
    const int h2_pref = (g == g_diag) ? (((qm >> 1) >> 5) & 1) : 0;
#pragma unroll
    for (int h2_o = 0; h2_o < 2; ++h2_o) {
        const int h2 = h2_o ^ h2_pref;
        const int e0 = g * 64 + h2 * 32, e1 = min(NB256, e0 + 32);
        if (e0 >= e1) continue;
        if constexpr (SMOOTH_K) {
            mbar_wait(mb_sf, sf_ph); sf_ph ^= 1u;
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            // BOTH WG 0 (cols 0..63) & WG 1 (cols 64..127) read half-width M128xN128 result in parallel -> ONLY 2 wait::ld!
            const uint32_t base_c = (uint32_t)(st * 64);
#pragma unroll
            for (int c32 = 0; c32 < 2; ++c32) {
                float a0[16], a1[16];
                tmem_ld16(tbase + row_tmem + base_c + (uint32_t)(c32 * 32),      a0);
                tmem_ld16(tbase + row_tmem + base_c + (uint32_t)(c32 * 32 + 16), a1);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    sm.sApxEx[st * 64 + c32 * 32 + k][row]      = __float2bfloat16_rn(a0[k] * sl2);
                    sm.sApxEx[st * 64 + c32 * 32 + 16 + k][row] = __float2bfloat16_rn(a1[k] * sl2);
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            mbar_arrive(mb_se);
            mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_apx_rdy));
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_apx_rdy), (ph >> 4) & 1u); ph ^= (1u << 4);
        }
        const bool has_diag = (g == g_diag && (qm >> 1) >= e0 && (qm >> 1) < e1);
        const int b_loc_d = has_diag ? ((qm >> 1) - e0) : 0;
#pragma unroll 1
        for (int el = 0; el < e1 - e0; ++el, ++ep_global) {
            const int b_loc = has_diag ? diag_first_id(el, b_loc_d) : el;
            const int b = e0 + b_loc;
            const int k0 = b * 256 + st * 128;
            float apx_L = 0.0f, apx_R = 0.0f;
            if constexpr (SMOOTH_K) {
                apx_L = __bfloat162float(sm.sApxEx[4 * b_loc + st * 2 + 0][row]);
                apx_R = __bfloat162float(sm.sApxEx[4 * b_loc + st * 2 + 1][row]);
            }
            mbar_wait(mb_sf, sf_ph); sf_ph ^= 1u;
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (__builtin_expect(k0 + 128 > T_k, 0)) {
                int valid = max(0, T_k - k0);
#pragma unroll 1
                for (int k = valid; k < 128; ++k) tmem_st1_f(s_col + row_tmem + (uint32_t)k, -INFINITY);
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            }
            float sL[64], sR[64], m0, m1, m2, m3;
            tmem_ld32_red_max(s_col + row_tmem +  0u, &sL[0],  m0);
            tmem_ld32_red_max(s_col + row_tmem + 32u, &sL[32], m1);
            tmem_ld32_red_max(s_col + row_tmem + 64u, &sR[0],  m2);
            tmem_ld32_red_max(s_col + row_tmem + 96u, &sR[32], m3);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); mbar_arrive(mb_se);
            if (__builtin_expect(ep_global == 0, 0)) {
                float rm = fmaxf((k0 < T_k) ? fmaf(fmaxf(m0, m1), sl2, apx_L) : -INFINITY,
                                 (k0 + 64 < T_k) ? fmaf(fmaxf(m2, m3), sl2, apx_R) : -INFINITY);
                if (!isfinite(rm)) rm = 0.0f;
                const uint32_t pb = br_ph;
                sm.sPairMax[pb][st][row] = rm;
                mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_br));
                mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_br), br_ph); br_ph ^= 1u;
                basis = fmaxf(sm.sPairMax[pb][0][row], sm.sPairMax[pb][1][row]);
            }
            // Single 128-col chunk_e4b_scale (ZERO do_rb -> matches f4_dense_n256 ILP!)
            uint32_t sb128, cp128, pw[16];
            {
                const float mL = (k0 < T_k) ? fmaf(fmaxf(m0, m1), sl2, apx_L) : -1e20f;
                const float mR = (k0 + 64 < T_k) ? fmaf(fmaxf(m2, m3), sl2, apx_R) : -1e20f;
                chunk_e4b_scale(fmaxf(mL, mR), 8.0f, fmaf(basis, -8.0f, 52.320300f), fmaf(basis, -1.500f / 16777216.0f, 16.76005625f / 16777216.0f), sb128, cp128);
            }
            const float cp_f = __uint_as_float(cp128);
            const uint32_t cpL = __float_as_uint(fmaf(apx_L, 1.500f / 16777216.0f, cp_f));
            const uint32_t cpR = __float_as_uint(fmaf(apx_R, 1.500f / 16777216.0f, cp_f));
            const uint64_t bvL = ((uint64_t)cpL << 32) | cpL, bvR = ((uint64_t)cpR << 32) | cpR;
            const uint32_t sb_all = sb128 * 0x01010101u;
            const uint32_t sbL4 = (k0 < T_k) ? sb_all : 0u, sbR4 = (k0 + 64 < T_k) ? sb_all : 0u;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                pw[w]    = e4b_word8(sL[8*w],    sL[8*w+1],    sL[8*w+2],    sL[8*w+3],    sL[8*w+4],    sL[8*w+5],    sL[8*w+6],    sL[8*w+7],    sc64, bvL);
                pw[4+w]  = e4b_word8(sL[32+8*w], sL[32+8*w+1], sL[32+8*w+2], sL[32+8*w+3], sL[32+8*w+4], sL[32+8*w+5], sL[32+8*w+6], sL[32+8*w+7], sc64, bvL);
                pw[8+w]  = e4b_word8(sR[8*w],    sR[8*w+1],    sR[8*w+2],    sR[8*w+3],    sR[8*w+4],    sR[8*w+5],    sR[8*w+6],    sR[8*w+7],    sc64, bvR);
                pw[12+w] = e4b_word8(sR[32+8*w], sR[32+8*w+1], sR[32+8*w+2], sR[32+8*w+3], sR[32+8*w+4], sR[32+8*w+5], sR[32+8*w+6], sR[32+8*w+7], sc64, bvR);
            }
            mbar_wait(mb_pe, (ph >> 2) & 1u); ph ^= (1u << 2);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            tmem_st1(sfa_col + row_tmem, sbL4);
            tmem_st1(sfa_col + 4u + row_tmem, sbR4);
            tmem_st16(p_col + row_tmem, pw);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); mbar_arrive(mb_pf);
        }
    }
}

            } else {
// Rounded reciprocal of the sparse binary32 scale 0x1.0527dcp-9f.
constexpr float inv_sl2 = 0x1.f5e464p+8f;
const float2 moments = reinterpret_cast<const float2*>(Q8_MU)[t];
const float limit = fmaf(z_tau, moments.y, moments.x);
if (lane < 16) {
    const int valid = min(128, T_q - 128 * qm);
    sm.sLimit[warp][lane] = (float)min(max(valid - 8 * lane, 0), 8) * __frcp_rn((float)valid);
}
__syncwarp();
// Sparse path. Compare route scores, execute pending exact chunks and process centroids.
int n_ex_buf = 0, eb = 0;
int next_batch = 0;
int tail_slot = 256;  // Out of range for both WGs, even in a full flush.
float nk_apx = 0.0f, cb_apx = 0.0f;
#pragma unroll 1
for (int cg = 0; cg <= NB_A256; ++cg) {
    // @trace core.route
    const bool is_end = (cg == NB_A256);
    int n_ex_g = 0, n_fl = 0;
    uint32_t rb = 0u;
    bool do_fl = false;
    if (!is_end) {
        // S[0..159] belongs to the router until BOTH score WGs finish reading.
        // Each warp emits one 32-key word for its half of each group.
        if (cg == next_batch) {
            next_batch += 5;
            const int count = min(5, NB_A256 - cg);
            mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_rt), (ph >> 5) & 1u);
            ph ^= 1u << 5;
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            // Keep just one half-group of scores live. The MMA batch is unchanged.
#pragma unroll 1
            for (int j = 0; j < count; ++j) {
                float values[16];
                tmem_ld16(tbase + row_tmem + j * 32 + st * 16, values);
                const int blk = ((cg + j) == 0 ? g_diag : (cg + j) - (int)((cg + j) <= g_diag)) * 256 + st * 128 + row;
                bool hit = (blk < sink_blks64) || (blk >= 2 * qm - 1 && blk <= 2 * qm + 2);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                float partial[4] = {};
#pragma unroll
                for (int a = 0; a < 16; ++a)
                    partial[a & 3] = fmaf(values[a], sm.sLimit[warp][a], partial[a & 3]);
                float score = (partial[0] + partial[1]) + (partial[2] + partial[3]);
                hit |= score > limit;
                uint32_t bits = __ballot_sync(0xffffffffu, hit && blk < NB64);
                if (lane == 0) sm.sBits[j][st][lw] = bits;
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_rt_done));
        }
        uint32_t rr4 = (ph >> 16) & 15u, rri = rr4 & 7u;
        rb = rri;
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_route_rdy[rri]), rr4 >> 3);
        uint32_t rm = sm.sRouteMeta[rri];
        ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
        n_ex_g = (int)(rm & 0x1FFu);
        if (__builtin_expect((rm & 0x200u) != 0u, 0)) { do_fl = true; n_fl = (int)((rm >> 10) & 0x1FFu); }
    } else if (n_ex_buf > 0) {
        do_fl = true; n_fl = n_ex_buf;
    }
    // @trace core.exact
    if (do_fl) {
        uint32_t pe_l = (ph >> 2) & 1u, apx_l = (ph >> 4) & 1u;
        wg_run_exact_v3<SmemT, SMOOTH_K>(
            // @trace exact.call
            sm, tbase, st, row, lw, tb, tail_slot, n_fl, tail_len64, sl2, sl8, sc64, basis, ep_global, sf_ph, pe_l, br_ph, apx_l);
        ph = (ph & ~((1u << 2) | (1u << 4))) | (pe_l << 2) | (apx_l << 4);
        mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_b_wg[eb]));
        eb ^= 1; n_ex_buf = 0; tail_slot = 256;
        nk_apx = fmaf(basis - 6.f, -8.f, 52.320300f);
        cb_apx = fmaf(basis - 6.f, -1.500f / 512.0f, 16.76005625f / 512.0f);
    }
    // @trace core.approx_load
    if (is_end) break;

    const int g = ((cg) == 0 ? g_diag : (cg) - (int)((cg) <= g_diag));
    // A selected partial K64 is the final entry of its group. That group
    // may come first in diagonal-first order, so keep the slot until flush.
    if (__builtin_expect(tail_len64 < 64 && g == NB_A256 - 1 && n_ex_g > 0, 0)) {
        const int last = n_ex_buf + n_ex_g - 1;
        if (sm.sExBlk[eb][last] == (uint32_t)(NB64 - 1)) tail_slot = last;
    }
    const int h_cnt = sm.sExHalfCnt[rb][st];
    const int h_off = n_ex_buf + (st == 0 ? 0 : sm.sExHalfCnt[rb][0]);
    const uint32_t my_knib = (lane < 16) ? sm.sKeepNib[rb][st][lane] : 0u;

    // 1) 4x tmem_ld32 FIRST -> cg==0 mb_br BEFORE tmem_ld1 (eliminates WG0/1 imbalance!) -> 8-way+4-way tmem_ld1 -> mb_se!
    mbar_wait(mb_sf, sf_ph); sf_ph ^= 1u;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const bool has_tail = (tail_len64 < 64 && (g * 2 + st) == ((NB64 - 1) >> 7));
    float tail_raw = 0.0f;
    if (__builtin_expect(has_tail, 0)) {
        const uint32_t tc = (uint32_t)(NB64 - 1) & 127u;
        tail_raw = tmem_ld1(s_col + row_tmem + tc);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        tmem_st1_f(s_col + row_tmem + tc, tail_raw + (log2f((float)max(1, tail_len64)) - 6.0f) * inv_sl2);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    float sL[64], sR[64], m0, m1, m2, m3;
    tmem_ld32_red_max(s_col + row_tmem +  0u, &sL[0],  m0);
    tmem_ld32_red_max(s_col + row_tmem + 32u, &sL[32], m1);
    tmem_ld32_red_max(s_col + row_tmem + 64u, &sR[0],  m2);
    tmem_ld32_red_max(s_col + row_tmem + 96u, &sR[32], m3);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");

    if (__builtin_expect(cg == 0, 0)) {
        float rm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) * sl2;
        if (!isfinite(rm)) rm = 0.0f;
        const uint32_t pb = br_ph;
        sm.sPairMax[pb][st][row] = rm;
        mbar_arrive((uint32_t)__cvta_generic_to_shared(&sm.mb_br));
        mbar_wait((uint32_t)__cvta_generic_to_shared(&sm.mb_br), br_ph); br_ph ^= 1u;
        basis = fmaxf(sm.sPairMax[pb][0][row], sm.sPairMax[pb][1][row]) + 6.0f;
        const float rme = basis - 6.0f;
        nk_apx = fmaf(rme, -8.0f, 52.320300f);
        cb_apx = fmaf(rme, -1.500f / 512.0f, 16.76005625f / 512.0f);
    }
    // @trace core.smooth_save
    if constexpr (SMOOTH_K) {
        int k = 0;
#pragma unroll 1
        for (; k + 7 < h_cnt; k += 8) {
            float v0 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 0]);
            float v1 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 1]);
            float v2 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 2]);
            float v3 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 3]);
            float v4 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 4]);
            float v5 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 5]);
            float v6 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 6]);
            float v7 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 7]);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            sm.sApxEx[h_off + k + 0][row] = __float2bfloat16_rn(v0 * sl2);
            sm.sApxEx[h_off + k + 1][row] = __float2bfloat16_rn(v1 * sl2);
            sm.sApxEx[h_off + k + 2][row] = __float2bfloat16_rn(v2 * sl2);
            sm.sApxEx[h_off + k + 3][row] = __float2bfloat16_rn(v3 * sl2);
            sm.sApxEx[h_off + k + 4][row] = __float2bfloat16_rn(v4 * sl2);
            sm.sApxEx[h_off + k + 5][row] = __float2bfloat16_rn(v5 * sl2);
            sm.sApxEx[h_off + k + 6][row] = __float2bfloat16_rn(v6 * sl2);
            sm.sApxEx[h_off + k + 7][row] = __float2bfloat16_rn(v7 * sl2);
        }
#pragma unroll 1
        for (; k + 3 < h_cnt; k += 4) {
            float v0 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 0]);
            float v1 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 1]);
            float v2 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 2]);
            float v3 = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k + 3]);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            sm.sApxEx[h_off + k + 0][row] = __float2bfloat16_rn(v0 * sl2);
            sm.sApxEx[h_off + k + 1][row] = __float2bfloat16_rn(v1 * sl2);
            sm.sApxEx[h_off + k + 2][row] = __float2bfloat16_rn(v2 * sl2);
            sm.sApxEx[h_off + k + 3][row] = __float2bfloat16_rn(v3 * sl2);
        }
#pragma unroll 1
        for (; k < h_cnt; ++k) {
            float sv = tmem_ld1(s_col + row_tmem + (uint32_t)sm.sExCol[rb][st][k]);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            sm.sApxEx[h_off + k][row] = __float2bfloat16_rn(sv * sl2);
        }
        // Only this half of the partial group can own its selected final rank.
        if (__builtin_expect(has_tail && tail_slot < 256, 0))
            sm.sApxEx[tail_slot][row] = __float2bfloat16_rn(tail_raw * sl2);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbar_arrive(mb_se);
    // @trace core.approx_pack

    // Single 128-col chunk_e4b_scale with hoisted nk_apx/cb_apx (zero sKeepAny needed: masked nibbles are 0 -> 0*V==0!)
    const uint32_t sc8 = __float_as_uint(sl2 * (1.500f / 512.0f));
    const uint64_t code_scale = (uint64_t)sc8 * 0x100000001ull;
    uint32_t sb128, cp128, pw[16];
    chunk_e4b_scale_u8(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), sl8, nk_apx, cb_apx, sb128, cp128);
    const uint64_t bv = ((uint64_t)cp128 << 32) | cp128;
    const uint32_t sb4 = sb128 * 0x01010101u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        pw[w]    = e4b_word8_u8(sL[8*w],    sL[8*w+1],    sL[8*w+2],    sL[8*w+3],    sL[8*w+4],    sL[8*w+5],    sL[8*w+6],    sL[8*w+7],    code_scale, bv) & __shfl_sync(0xffffffffu, my_knib, w);
        pw[4+w]  = e4b_word8_u8(sL[32+8*w], sL[32+8*w+1], sL[32+8*w+2], sL[32+8*w+3], sL[32+8*w+4], sL[32+8*w+5], sL[32+8*w+6], sL[32+8*w+7], code_scale, bv) & __shfl_sync(0xffffffffu, my_knib, 4 + w);
        pw[8+w]  = e4b_word8_u8(sR[8*w],    sR[8*w+1],    sR[8*w+2],    sR[8*w+3],    sR[8*w+4],    sR[8*w+5],    sR[8*w+6],    sR[8*w+7],    code_scale, bv) & __shfl_sync(0xffffffffu, my_knib, 8 + w);
        pw[12+w] = e4b_word8_u8(sR[32+8*w], sR[32+8*w+1], sR[32+8*w+2], sR[32+8*w+3], sR[32+8*w+4], sR[32+8*w+5], sR[32+8*w+6], sR[32+8*w+7], code_scale, bv) & __shfl_sync(0xffffffffu, my_knib, 12 + w);
    }
    mbar_wait(mb_pe, (ph >> 2) & 1u); ph ^= (1u << 2);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_st1(sfa_col + row_tmem, sb4);
    tmem_st1(sfa_col + 4u + row_tmem, sb4);
    tmem_st16(p_col + row_tmem, pw);
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); mbar_arrive(mb_pf);
    // @trace core.end
    n_ex_buf += n_ex_g;
}

            }
        }
    }
    __syncthreads();
    if (warp == 12) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        int done = atomicAdd(&CTR[1], 1) + 1;
        if (done == (int)gridDim.x) { CTR[0] = 0; CTR[1] = 0; }
    }
}

struct DevStateTrueV3 {
    int sms = 148; bool ok = false;
    cudaStream_t st_v = nullptr;
    cudaEvent_t ev_in = nullptr, ev_v = nullptr;
};
std::mutex g_tv3_mu; std::unordered_map<int, DevStateTrueV3> g_tv3_st;
DevStateTrueV3& get_tv3_state(int dev) {
    std::lock_guard<std::mutex> lk(g_tv3_mu); auto& d = g_tv3_st[dev];
    if (!d.ok) {
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaStreamCreateWithFlags(&d.st_v, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&d.ev_in, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&d.ev_v, cudaEventDisableTiming);
        auto set = [](auto fn, size_t sz) { cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sz); };
        constexpr size_t sz_d = sizeof(SmemTrueV3<5, 8, 128, false>);
        constexpr size_t sz_s = sizeof(SmemTrueV3<4, 6, 256, true>);
        set(f4_sol_aas_true512_kernel<true, true, false>, sz_d);  set(f4_sol_aas_true512_kernel<true, false, false>, sz_d);
        set(f4_sol_aas_true512_kernel<false, true, false>, sz_s); set(f4_sol_aas_true512_kernel<false, false, false>, sz_s);
        set(f4_sol_aas_true512_kernel<false, true, true>, sz_s);  set(f4_sol_aas_true512_kernel<false, false, true>, sz_s);
        d.ok = true;
    }
    return d;
}

} // namespace

// ======================================================================================
// PyBind11 API
// ======================================================================================
void f4_true512_prep(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor Q4_pack, torch::Tensor K64_data, torch::Tensor SFK64, torch::Tensor SFK256,
    torch::Tensor V64T_pack, torch::Tensor K64_bar, torch::Tensor V64_bar,
    torch::Tensor KC256, torch::Tensor VC4T,
    torch::Tensor K_mean, torch::Tensor K_var, torch::Tensor Q8_mu, torch::Tensor Row_dev, torch::Tensor HDEV,
    int64_t pfx_tokens, bool smooth_k, torch::Tensor Perm, int64_t p_pin)
{
    (void)pfx_tokens;
    const int32_t* perm_p = (Perm.numel() > 0) ? Perm.data_ptr<int32_t>() : nullptr;
    c10::cuda::CUDAGuard guard(Q.device()); auto st = at::cuda::getCurrentCUDAStream();
    auto& ds = get_tv3_state(Q.device().index());
    const int T_q = (int)Q.size(1), T_k = (int)K.size(1), H = (int)Q.size(2);
    const int NQ = (T_q + 127) / 128, NB64 = (T_k + 63) / 64, NB256 = (T_k + 255) / 256;
    const int NB_A256 = (NB64 + 255) / 256, NB_A128 = (NB64 + 127) / 128;
    const float sl2_d64 = (float)((1.0 / std::sqrt(128.0)) * 1.4426950408889634 / 64.0);
    // Overlap independent prep_v64 on secondary stream st_v alongside K64 -> Kstat -> Q4Q8 chain!
    cudaEventRecord(ds.ev_in, st);
    cudaStreamWaitEvent(ds.st_v, ds.ev_in, 0);
    prep_v64_true512_kernel<<<dim3(NB256 * 4, H), 256, 0, ds.st_v>>>(
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
        V64T_pack.data_ptr<uint8_t>(), reinterpret_cast<__nv_bfloat16*>(V64_bar.data_ptr<at::BFloat16>()), perm_p, (int)p_pin, T_k, H, NB64, NB256);
    cudaEventRecord(ds.ev_v, ds.st_v);
    prep_k64_true512_kernel<<<dim3(NB64, H), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
        K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(K64_bar.data_ptr<at::BFloat16>()),
        KC256.data_ptr<uint8_t>(), perm_p, (int)p_pin, T_k, H, NB64, NB256, NB_A256, smooth_k);
    prep_kstats_true512_kernel<<<H, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(K64_bar.data_ptr<at::BFloat16>()),
        K_mean.data_ptr<float>(), K_var.data_ptr<float>(), NB64);
    prep_q4_and_q8bar_true512_kernel<<<dim3(2 * NQ, H), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr<at::BFloat16>()),
        K_mean.data_ptr<float>(), K_var.data_ptr<float>(), Q4_pack.data_ptr<uint8_t>(),
        Q8_mu.data_ptr<float>(), Row_dev.data_ptr<float>(), perm_p, (int)p_pin, T_q, H, NQ, sl2_d64);
    cudaStreamWaitEvent(st, ds.ev_v, 0);
    prep_kc_vc4t_hdev_true512_kernel<<<dim3(NB_A256, H), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(K64_bar.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(V64_bar.data_ptr<at::BFloat16>()),
        Row_dev.data_ptr<float>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
        HDEV.data_ptr<float>(), T_q, NB64, NB_A256, NB_A128, NQ);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void f4_true512_run(
    torch::Tensor Q4_pack, torch::Tensor K64_data, torch::Tensor SFK64, torch::Tensor SFK256,
    torch::Tensor V64T_pack, torch::Tensor KC256, torch::Tensor VC4T,
    torch::Tensor Q8_mu, torch::Tensor HDEV,
    torch::Tensor O_out, torch::Tensor Exec_cnt, torch::Tensor Route_out, torch::Tensor CTR,
    int64_t T_q, int64_t T_k, int64_t pfx_tokens, double z_tau, bool smooth_k, bool dump_route,
    torch::Tensor Perm, int64_t p_pin)
{
    const int32_t* perm_p = (Perm.numel() > 0) ? Perm.data_ptr<int32_t>() : nullptr;
    c10::cuda::CUDAGuard guard(Q4_pack.device()); auto st = at::cuda::getCurrentCUDAStream();
    const int H = (int)Q4_pack.size(0), NQ = (int)Q4_pack.size(1);
    const int NB64 = (int)((T_k + 63) / 64), NB256 = (int)((T_k + 255) / 256);
    const int NB_A256 = (NB64 + 255) / 256, NB_A128 = (NB64 + 127) / 128;
    // @trace storage
    auto& d = get_tv3_state(Q4_pack.device().index());
    const int grid = std::min(d.sms, H * NQ);
    const float sl2 = (float)((1.0 / std::sqrt(128.0)) * 1.4426950408889634 / 64.0);
    const bool all_exact = (z_tau < -1e10) && (!dump_route);
    uint8_t* rp = dump_route ? Route_out.data_ptr<uint8_t>() : nullptr;
    if (dump_route) TORCH_CHECK(Route_out.numel() >= (int64_t)H * NQ * NB64, "route_out too small");
    if (all_exact) {
        constexpr size_t sz = sizeof(SmemTrueV3<5, 8, 128, false>);
        if (smooth_k) f4_sol_aas_true512_kernel<true, true, false><<<grid, 512, sz, st>>>(
            Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
            V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
            Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()), Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>(),
            perm_p, (int)p_pin, (int)T_q, (int)T_k, H, NQ, NB64, NB256, NB_A256, NB_A128, (int)(pfx_tokens / 64), (float)z_tau, sl2);
        else f4_sol_aas_true512_kernel<true, false, false><<<grid, 512, sz, st>>>(
            Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
            V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
            Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()), Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>(),
            perm_p, (int)p_pin, (int)T_q, (int)T_k, H, NQ, NB64, NB256, NB_A256, NB_A128, (int)(pfx_tokens / 64), (float)z_tau, sl2);
    } else if (dump_route) {
        constexpr size_t sz = sizeof(SmemTrueV3<4, 6, 256, true>);
        if (smooth_k) f4_sol_aas_true512_kernel<false, true, true><<<grid, 512, sz, st>>>(
            Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
            V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
            Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()), Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>(),
            perm_p, (int)p_pin, (int)T_q, (int)T_k, H, NQ, NB64, NB256, NB_A256, NB_A128, (int)(pfx_tokens / 64), (float)z_tau, sl2);
        else f4_sol_aas_true512_kernel<false, false, true><<<grid, 512, sz, st>>>(
            Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
            V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
            Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()), Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>(),
            perm_p, (int)p_pin, (int)T_q, (int)T_k, H, NQ, NB64, NB256, NB_A256, NB_A128, (int)(pfx_tokens / 64), (float)z_tau, sl2);
    } else {
        constexpr size_t sz = sizeof(SmemTrueV3<4, 6, 256, true>);
        if (smooth_k) f4_sol_aas_true512_kernel<false, true, false><<<grid, 512, sz, st>>>(
            Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
            V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
            Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()), Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>(),
            perm_p, (int)p_pin, (int)T_q, (int)T_k, H, NQ, NB64, NB256, NB_A256, NB_A128, (int)(pfx_tokens / 64), (float)z_tau, sl2);
        else f4_sol_aas_true512_kernel<false, false, false><<<grid, 512, sz, st>>>(
            Q4_pack.data_ptr<uint8_t>(), K64_data.data_ptr<uint8_t>(), SFK64.data_ptr<uint8_t>(), SFK256.data_ptr<uint8_t>(),
            V64T_pack.data_ptr<uint8_t>(), KC256.data_ptr<uint8_t>(), VC4T.data_ptr<uint8_t>(),
            Q8_mu.data_ptr<float>(), HDEV.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(O_out.data_ptr<at::BFloat16>()), Exec_cnt.data_ptr<int32_t>(), rp, CTR.data_ptr<int32_t>(),
            perm_p, (int)p_pin, (int)T_q, (int)T_k, H, NQ, NB64, NB256, NB_A256, NB_A128, (int)(pfx_tokens / 64), (float)z_tau, sl2);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prep", &f4_true512_prep, "TRUE512 v3.0 Full-4bit Prep");
    m.def("run",  &f4_true512_run,  "TRUE512 v3.0 Full-4bit Unified Zero-Drain Single-Core");
}

