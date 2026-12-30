#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sol120 {

using BF = __nv_bfloat16;
constexpr int Q16_BYTES = 1152, BLOCK_BYTES = 4608;

// Exchange the two pairs of bits within each 32 tokens. One lane's
// four (2-column) C fragments now correspond to eight consecutive V rows.
__host__ __device__ constexpr int permute(int i) {
    return (i & ~30) | ((i & 6) << 2) | ((i & 24) >> 2);
}
__host__ __device__ constexpr int scale_offset(int r) {
    return (r & ~31) | ((r & 7) << 2) | ((r & 24) >> 3);
}

__device__ __forceinline__ float decode_sf(unsigned c) {
    return c < 8 ? c * (1.f / 512.f) : __uint_as_float((c + 960u) << 20);
}

__device__ __forceinline__ int high_scale(float peak) {
    float x = fminf(448.f, peak * (1.f/6.f));
    const int sub = __float2int_ru(x * 512.f);
    const int norm = int((__float_as_uint(x) + 0xfffffu) >> 20) - 960;
    return max(1, x < .015625f ? sub : norm);
}

__device__ __forceinline__ uint32_t encode8(const float *x, float scale) {
    uint32_t v;
    asm("{ .reg .b8 a,b,c,d;"
        " cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;"
        " cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;"
        " cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;"
        " cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;"
        " mov.b32 %0,{a,b,c,d}; }"
        : "=r"(v) : "f"(x[0]*scale),"f"(x[1]*scale),"f"(x[2]*scale),"f"(x[3]*scale),
          "f"(x[4]*scale),"f"(x[5]*scale),"f"(x[6]*scale),"f"(x[7]*scale));
    return v;
}

__device__ __forceinline__ void decode8(uint32_t v, float *out) {
    uint32_t h[4];
    asm("{ .reg .b8 a,b,c,d;"
        " mov.b32 {a,b,c,d},%4;"
        " cvt.rn.f16x2.e2m1x2 %0,a;"
        " cvt.rn.f16x2.e2m1x2 %1,b;"
        " cvt.rn.f16x2.e2m1x2 %2,c;"
        " cvt.rn.f16x2.e2m1x2 %3,d; }"
        : "=r"(h[0]),"=r"(h[1]),"=r"(h[2]),"=r"(h[3]) : "r"(v));
#pragma unroll
    for (int i=0;i<4;++i) {
        float2 f=__half22float2(*reinterpret_cast<__half2*>(&h[i]));
        out[2*i]=f.x; out[2*i+1]=f.y;
    }
}

__device__ __forceinline__ float loss8(uint32_t v, const float *x, float unit) {
    float values[8], s = 0.f;
    decode8(v, values);
#pragma unroll
    for (int i=0; i<8; ++i) {
        float d = fmaf(-values[i], unit, x[i]);
        s = fmaf(d, d, s);
    }
    return s;
}

// The codebook maximum is 6 for E2M1. The two candidates straddle
// max(|x|)/6 on the UE4M3 grid. Equal loss selects the smaller scale.
template<bool Two>
__device__ __forceinline__ int encode16(const float *x, uint32_t &a, uint32_t &b) {
    float peak = 0.f;
#pragma unroll
    for (int i=0; i<16; ++i) peak = fmaxf(peak, fabsf(x[i]));
    int hi = high_scale(peak);
    float h = decode_sf(hi), rh = __frcp_rn(h);
    a = encode8(x, rh);
    b = encode8(x+8, rh);
    if constexpr (Two) {
        int lo = max(1, hi-1);
        float l = decode_sf(lo), rl = __frcp_rn(l);
        uint32_t u=encode8(x,rl), v=encode8(x+8,rl);
        float el = loss8(u,x,l)+loss8(v,x+8,l);
        float eh = loss8(a,x,h)+loss8(b,x+8,h);
        if (el <= eh) { a=u; b=v; hi=lo; }
    }
    return hi;
}

template<bool Two>
__device__ __forceinline__ int encode32(const float *x, uint4 &q) {
    int a = encode16<Two>(x, q.x, q.y);
    int b = encode16<Two>(x+16, q.z, q.w);
    return a | (b << 8);
}

__device__ __forceinline__ void decode32(float *x, uint4 q, int packed) {
    decode8(q.x,x); decode8(q.y,x+8); decode8(q.z,x+16); decode8(q.w,x+24);
#pragma unroll
    for (int i=0;i<32;++i) x[i]*=decode_sf((packed >> (8*(i/16))) & 255);
}

// Eight consecutive physical rows of 32 channels are one ldmatrix atom.
// A-scales are arranged as two row pairs per quad, B-scales as four columns.
template<bool A>
__device__ __forceinline__ void store_row(uint8_t *p, int r, int c,
                                            uint4 q, unsigned sf, unsigned mask) {
    reinterpret_cast<uint4*>(p)[(r>>3)*32 + c*8 + (r&7)] = q;
    uint32_t s=sf | (__shfl_xor_sync(mask,sf,1)<<16);
    if (!(c&1)) {
        if constexpr (A)
            reinterpret_cast<uint32_t*>(p+1024)[(r&7)*4 + c + (r>>3)]=s;
        else
            reinterpret_cast<uint32_t*>(p+4096)[(c>>1)*64+scale_offset(r)]=s;
    }
}

} // namespace sol120
