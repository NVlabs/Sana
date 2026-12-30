#include "packing.cuh"
using namespace sol120;

namespace {

constexpr unsigned FULL=0xffffffffu;

__device__ __forceinline__ void transform(float *x, int lane) {
    // Sylvester butterfly, scaled by 8/sqrt(128), as in the SM103a producer.
#pragma unroll
    for (int d=1;d<=16;d*=2) {
#pragma unroll
        for (int start=0;start<32;start+=d*2) {
#pragma unroll
            for (int k=0;k<d;k++) {
                float a=x[start+k], b=x[start+k+d];
                x[start+k]=a+b;
                x[start+k+d]=a-b;
            }
        }
    }
#pragma unroll
    for (int k=0;k<32;++k) {
        float t=x[k];
        float b=__shfl_xor_sync(FULL,t,1) + ((lane&1) ? -t : t);
        x[k]=(__shfl_xor_sync(FULL,b,2) + ((lane&2) ? -b : b))*0.7071067811865475f;
    }
}

// Four threads per input token. Each warp computes eight rows of the Hadamard
// transform. They share one 8-row mean for Q and one partial sum for K.
template<bool Query>
__global__ void __launch_bounds__(256,1) pack_qk(
    const BF *__restrict__ in, uint8_t *__restrict__ main,
    uint8_t *__restrict__ centers, float *__restrict__ means,
    int T, int H, int blocks, int padded) {
    const int h=blockIdx.y, blk=blockIdx.x;
    const size_t b=size_t(h)*blocks+blk;
    const int t=threadIdx.x, w=t>>5, c=t&3, r=t>>2, pos=blk*64+r;
    float x[32] = {};
    if (pos<T) {
        const auto *src=reinterpret_cast<const uint4*>(in + (size_t(pos)*H+h)*128 + c*32);
#pragma unroll
        for (int k=0;k<4;k++) {
            uint4 bits=src[k];
#pragma unroll
            for (int j=0;j<4;j++) {
                float2 z=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&bits)[j]);
                x[8*k+2*j]=z.x;
                x[8*k+2*j+1]=z.y;
            }
        }
    }
    transform(x,c);
    __shared__ float partial[8][128];
    __shared__ float kc[128];
    float mean[32];
#pragma unroll
    for (int k=0;k<32;++k) {
        float a=x[k];
        a+=__shfl_xor_sync(FULL,a,4);
        a+=__shfl_xor_sync(FULL,a,8);
        a+=__shfl_xor_sync(FULL,a,16);
        mean[k]=a;
    }
    if ((r&7)==0) {
        if constexpr (Query) {
            int n=max(0,min(8,T-pos));
            float inv=n ? __frcp_rn(float(n)) : 0.f;
#pragma unroll
            for (int k=0;k<32;++k) mean[k]*=inv;
            uint4 q;
            int sf=encode32<false>(mean,q);
            store_row<true>(centers+(b>>1)*Q16_BYTES, (blk&1)*8+w,c,q,sf,0xfu);
            decode32(mean,q,sf);
#pragma unroll
            for (int k=0;k<32;++k) mean[k]*=float(n);
        }
#pragma unroll
        for (int k=0;k<32;++k) partial[w][c*32+k]=mean[k];
    }
    __syncthreads();
    if constexpr (Query) {
        if (t<128) {
            float sum=0.f;
#pragma unroll
            for (int k=0;k<8;++k) sum+=partial[k][t];
            int valid=min(128,T-(blk>>1)*128);
            means[b*128+t]=sum*__frcp_rn(float(valid));
        }
    } else {
        if (t<4) {
            float z[32];
            float inv=__frcp_rn(float(min(64,T-blk*64)));
#pragma unroll
            for (int k=0;k<32;++k) {
                float s=0.f;
#pragma unroll
                for (int i=0;i<8;++i) s+=partial[i][t*32+k];
                z[k]=__bfloat162float(__float2bfloat16_rn(s*inv));
            }
            uint4 q;
            int sf=encode32<false>(z,q);
            store_row<false>(centers+(size_t(h)*padded+(blk>>6))*BLOCK_BYTES,permute(blk&63),t,q,sf,0xfu);
            decode32(z,q,sf);
#pragma unroll
            for (int k=0;k<32;++k) {
                kc[t*32+k]=z[k];
                means[b*128+t*32+k]=z[k];
            }
        }
        __syncthreads();
#pragma unroll
        for (int k=0;k<32;++k) if (pos<T) x[k]-=kc[c*32+k];
    }
    uint4 q;
    int sf=encode32<true>(x,q);
    if constexpr (Query)
        store_row<true>(main+(4*b+r/16)*Q16_BYTES,r&15,c,q,sf,FULL);
    else
        store_row<false>(main+b*BLOCK_BYTES,permute(r),c,q,sf,FULL);
}

// Each channel is quantized along the token axis. Tail lanes contribute
// zeros to the pack and the actual population to the unquantized mean.
template<bool Center>
__global__ void __launch_bounds__(256,1) pack_v(
    const BF *__restrict__ x, uint8_t *__restrict__ packed, BF *__restrict__ means,
    int T, int H, int blocks) {
    int blk=blockIdx.x,h=blockIdx.y,t=threadIdx.x;
    __shared__ BF tile[64][128];
#pragma unroll
    for (int j=0;j<4;j++) {
        int index=t+j*256, r=index>>4, g=index&15;
        int pos=blk*64+r;
        size_t row=Center ? size_t(h)*T+pos : size_t(pos)*H+h;
        uint4 val = pos<T ? reinterpret_cast<const uint4*>(x+row*128)[g] : make_uint4(0,0,0,0);
        reinterpret_cast<uint4*>(tile[r])[g^(r&7)]=val;
    }
    __syncthreads();
    int d=t>>1,c=t&1;
    float values[32], sum=0.f;
#pragma unroll
    for (int i=0;i<32;i++) {
        int r=c*32+i;
        values[i]=__bfloat162float(tile[r][d^((i&7)<<3)]);
        sum+=values[i];
    }
    size_t b=size_t(h)*blocks+blk;
    if constexpr (!Center) {
        sum+=__shfl_xor_sync(FULL,sum,1);
        if (!c) means[b*128+d]=__float2bfloat16_rn(sum*__frcp_rn(float(min(64,T-64*blk))));
    }
    uint4 q;
    unsigned s=encode32<!Center>(values,q);
    uint8_t *dst=packed+b*BLOCK_BYTES;
    reinterpret_cast<uint4*>(dst)[(d>>3)*16+c*8+(d&7)]=q;
    s|=__shfl_xor_sync(FULL,s,1)<<16;
    if (!c) reinterpret_cast<uint32_t*>(dst+4096)[scale_offset(d)]=s;
}

} // namespace

extern "C" int prepare(const BF *q, const BF *k, const BF *v,
                       uint8_t *q4, uint8_t *k4, uint8_t *v4, uint8_t *a4, uint8_t *kc4, uint8_t *vc4,
                       float *qm, float *km, BF *vm, int tq, int tk, int h, cudaStream_t stream) {
    int nq=(tq+127)/128, nb=(tk+63)/64, padded=(nb+127)/128*2;
    auto rc=cudaMemsetAsync(kc4,0,size_t(h)*padded*BLOCK_BYTES,stream);
    if (rc!=cudaSuccess) return int(rc);
    pack_qk<false><<<dim3(nb,h),256,0,stream>>>(k,k4,kc4,km,tk,h,nb,padded);
    pack_v<false><<<dim3(nb,h),256,0,stream>>>(v,v4,vm,tk,h,nb);
    pack_qk<true><<<dim3(nq*2,h),256,0,stream>>>(q,q4,a4,qm,tq,h,nq*2,0);
    pack_v<true><<<dim3(padded,h),256,0,stream>>>(vm,vc4,nullptr,nb,h,padded);
    return int(cudaGetLastError());
}
