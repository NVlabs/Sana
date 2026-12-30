#pragma once
#include "mma.cuh"
#include "packing.cuh"

namespace sol120 {

constexpr unsigned ACTIVE = 0xffffffffu;
constexpr float SL2 = 0x1.0527dcp-9f;  // log2(e) / (sqrt(128) * 64)
constexpr int WARPS = 8;
constexpr int THREADS = 32 * WARPS;

struct alignas(128) Stage {
    uint8_t k[BLOCK_BYTES], v[BLOCK_BYTES];
};

struct alignas(128) Scratch {
    Stage tile[2];
    uint32_t smooth[WARPS][128][8];
    int ids[128], flag[128];
    unsigned bits[4], keep[4];
};

struct RowTile {
    uint32_t q[8];
    uint32_t sf;
};

struct Output {
    float o[16][4];
    float l[4];
    float base[2];
};

struct Probability {
    uint32_t a[4], sf;
};

__device__ __forceinline__ int sidx(int col) {
    // A warp saves eight row pairs at columns separated by eight.
    return (col & ~31) | ((col & 7) << 2) | ((col & 24) >> 3);
}

__device__ __forceinline__ void prefetch(Stage &s, const uint8_t *k, const uint8_t *v) {
#pragma unroll
    for (int off=threadIdx.x*16;off<BLOCK_BYTES;off+=THREADS*16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(uint32_t(__cvta_generic_to_shared(s.k+off))),"l"(k+off):"memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(uint32_t(__cvta_generic_to_shared(s.v+off))),"l"(v+off):"memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint4 load_matrix(const uint8_t *p) {
    uint4 x;
    const unsigned a=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w): "r"(a));
    return x;
}

// Layout matches m16n8k64 A: r, r+8, then the same rows at K+32.
// SF selector 0/1 obtains the low/high half of the 128 channels.
__device__ __forceinline__ RowTile load_rows(const uint8_t *a, int lane) {
    const auto *p=reinterpret_cast<const uint32_t*>(a)+lane;
    RowTile q;
#pragma unroll
    for (int i=0;i<8;i++)
        q.q[i]=p[(i&1)*128+(i>>1)*32];
    q.sf=p[256];
    return q;
}

template<int J>
__device__ __forceinline__ void dot8(float *d, const RowTile &a, uint4 b, uint32_t lo, uint32_t hi) {
    mma4<0,J>(d,a.q[0],a.q[1],a.q[2],a.q[3],b.x,b.y,a.sf,lo);
    mma4<1,J>(d,a.q[4],a.q[5],a.q[6],a.q[7],b.z,b.w,a.sf,hi);
}

__device__ __forceinline__ void scores64(float d[8][4], const RowTile &q, const uint8_t *k, int lane) {
    const auto *sf=reinterpret_cast<const uint32_t*>(k+4096)+lane;
#pragma unroll
    for (int i=0;i<2;i++) {
        uint32_t lo=sf[i*32],hi=sf[64+i*32];
#pragma unroll
        for (int j=0;j<4;j++) {
            int m=i*4+j;
            uint4 b=load_matrix(k+512*m+16*lane);
            if (j==0) dot8<0>(d[m],q,b,lo,hi);
            if (j==1) dot8<1>(d[m],q,b,lo,hi);
            if (j==2) dot8<2>(d[m],q,b,lo,hi);
            if (j==3) dot8<3>(d[m],q,b,lo,hi);
        }
    }
}

template<int I>
__device__ __forceinline__ void pv_group(Output &sum, const Probability &p, const uint8_t *v, int lane) {
    uint32_t sv=reinterpret_cast<const uint32_t*>(v+4096)[I*32+lane];
    uint4 a=load_matrix(v+I*1024+16*lane);
    uint4 b=load_matrix(v+I*1024+512+16*lane);
    mma4<0,0>(sum.o[4*I],p.a[0],p.a[1],p.a[2],p.a[3],a.x,a.y,p.sf,sv);
    mma4<0,1>(sum.o[4*I+1],p.a[0],p.a[1],p.a[2],p.a[3],a.z,a.w,p.sf,sv);
    mma4<0,2>(sum.o[4*I+2],p.a[0],p.a[1],p.a[2],p.a[3],b.x,b.y,p.sf,sv);
    mma4<0,3>(sum.o[4*I+3],p.a[0],p.a[1],p.a[2],p.a[3],b.z,b.w,p.sf,sv);
}

__device__ __forceinline__ void accumulate(Output &sum, const Probability &p, const uint8_t *v, int lane) {
    pv_group<0>(sum,p,v,lane);
    pv_group<1>(sum,p,v,lane);
    pv_group<2>(sum,p,v,lane);
    pv_group<3>(sum,p,v,lane);
    // Same P codes and scales in numerator and denominator. Every B nibble is 1.
    mma4(sum.l,p.a[0],p.a[1],p.a[2],p.a[3],0x22222222u,0x22222222u,p.sf,0x38383838u);
}

__device__ __forceinline__ float max_pair(float x) {
    return fmaxf(x,__shfl_xor_sync(ACTIVE,x,1));
}

__device__ __forceinline__ float max_quad(float x) {
    x=max_pair(x);
    return fmaxf(x,__shfl_xor_sync(ACTIVE,x,2));
}

// A row's 8 probabilities per lane stay in the C-fragment order. RNE conversion
// to the E4M3 subnormal grid produces integer nibbles of the T16 affine code.
__device__ __forceinline__ uint32_t probability_word(const float d[4][4], int r, float bias) {
    uint32_t code;
    constexpr float alpha=SL2*(1.5f/512.f);
    float a[8];
#pragma unroll
    for (int i=0;i<4;i++) {
        a[i*2]=fmaf(d[i][r],alpha,bias);
        a[i*2+1]=fmaf(d[i][r+1],alpha,bias);
    }
    asm("{ .reg .b16 le,lo,he,ho; .reg .b32 even,odd;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 le,%3,%1;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 lo,%4,%2;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 he,%7,%5;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 ho,%8,%6;"
        " mov.b32 even,{le,he}; mov.b32 odd,{lo,ho};"
        " mad.lo.u32 %0,odd,16,even; }"
        : "=r"(code): "f"(a[0]),"f"(a[1]),"f"(a[2]),"f"(a[3]),
        "f"(a[4]),"f"(a[5]),"f"(a[6]),"f"(a[7]));
    return code;
}

__device__ __forceinline__ uint32_t scales4(float a, float b, float c, float d) {
    uint32_t u;
    asm("{ .reg .b16 x,y;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 x,%2,%1;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 y,%4,%3;"
        " mov.b32 %0,{x,y}; }"
        : "=r"(u):"f"(a),"f"(b),"f"(c),"f"(d));
    return u;
}

// t=8*(peak-base)+52.3203. Add downwards at a grid spacing of 1/256.
// In the Exact branch peak-base <= 12 so t stays below the overflow guard.
// Below zero the shared scale must convert to zero, including empty groups.
template<bool Approx>
__device__ __forceinline__ float probability_bias(float peak, float offset, float &unit) {
    float t=fmaf(peak,.03125f,52.320300f/256.f);
    float grid=__fadd_rd(t,49152.f);
    int c=max(0x47400010,__float_as_int(grid));
    unit=__uint_as_float(((uint32_t(c)+928u)<<20) | (__float_as_uint(t)&0x80000000u));
    float shift=__saturatef(grid-49152.f);
    if constexpr (Approx) {
        if (t>=159.f/256.f) {
            unit=448.f;
            shift=ceilf(t*256.f)/256.f;
        }
    }
    return fmaf(-.09375f,shift,fmaf(offset,1.5f/512.f,16.76005625f/512.f));
}

__device__ __forceinline__ void rebase(Output &sum, float p0, float p1) {
    float a=fmaxf(8388608.f,__fadd_ru(p0-sum.base[0],8388596.f))-8388608.f;
    float b=fmaxf(8388608.f,__fadd_ru(p1-sum.base[1],8388596.f))-8388608.f;
    if (__any_sync(ACTIVE,a>0.f || b>0.f)) {
        sum.base[0]+=a;
        sum.base[1]+=b;
        float ra=exp2f(-a),rb=exp2f(-b);
#pragma unroll
        for (int i=0;i<16;i++) {
            sum.o[i][0]*=ra; sum.o[i][1]*=ra;
            sum.o[i][2]*=rb; sum.o[i][3]*=rb;
        }
        sum.l[0]*=ra; sum.l[1]*=ra; sum.l[2]*=rb; sum.l[3]*=rb;
    }
}

} // namespace sol120
