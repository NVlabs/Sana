// SM120a Full4. Selection, approximation, smoothed exact attention and the
// denominator run within one CTA per (Q128, head). No global route input.
#include "fragments.cuh"

namespace sol120 {

struct Args {
    const uint8_t *q, *k, *v, *a, *kc, *vc;
    const float2 *stats;
    BF *out;
    uint32_t *words;
    float *basis, *denom;
    int tq, tk, h, nq, nb, groups, sink;
    float beta, tail_delta;
};

// One warp scores its 16 pooled queries against 16 K centroids. The
// weighting handles both a partial Q128 and a partial final anchor.
__device__ __forceinline__ int route(Scratch &s, const Args &args, int group, int warp,
                                    int lane, size_t index, float threshold) {
    int start=group*128;
    const RowTile anchor=load_rows(args.a+index*Q16_BYTES,lane);
    const uint8_t *kc=s.tile[warp>>2].k;
    const auto *sc=reinterpret_cast<const uint32_t*>(kc+4096)+lane+((warp>>1)&1)*32;
    const int valid=min(128,args.tq-int(blockIdx.x)*128);
    float scale=__frcp_rn(float(valid));
    float w0=float(min(8,max(0,valid-(lane>>2)*8)))*scale;
    float w1=float(min(8,max(0,valid-(lane>>2)*8-64)))*scale;
    float partial[2][4]={};
#pragma unroll
    for (int j=0;j<2;j++) {
        uint4 b=load_matrix(kc+((warp&3)*2+j)*512+lane*16);
        if (warp&1) {
            if (j==0) dot8<2>(partial[j],anchor,b,sc[0],sc[64]);
            else dot8<3>(partial[j],anchor,b,sc[0],sc[64]);
        } else {
            if (j==0) dot8<0>(partial[j],anchor,b,sc[0],sc[64]);
            else dot8<1>(partial[j],anchor,b,sc[0],sc[64]);
        }
    }
#pragma unroll
    for (int j=0;j<2;j++) {
#pragma unroll
        for (int b=0;b<2;b++) {
            float score=fmaf(partial[j][b],w0,partial[j][2+b]*w1);
#pragma unroll
            for (int offset=4;offset<=16;offset*=2)
                score+=__shfl_xor_sync(ACTIVE,score,offset);
            const int local=permute(16*warp+j*8+(lane&3)*2+b);
            int block=start+local;
            int diag=int(blockIdx.x)*2;
            bool hit=score>threshold || block<args.sink || (block>=diag-1 && block<=diag+2);
            if (lane<4) s.flag[local]=hit;
        }
    }
    __syncthreads();
    const int id=threadIdx.x;
    if (warp<4) {
        bool valid_k=start+id<args.nb;
        bool hit=s.flag[id];
        unsigned selected=__ballot_sync(ACTIVE,valid_k && hit);
        unsigned keep=__ballot_sync(ACTIVE,valid_k && !hit);
        if (!lane) {
            s.bits[warp]=selected;
            s.keep[warp]=keep;
            if (args.words) {
                int stride=(args.nb+31)/32;
                int word=group*4+warp;
                if (word<stride) args.words[index*stride+word]=selected;
            }
        }
    }
    __syncthreads();
    int count=0;
#pragma unroll
    for (int i=0;i<4;i++) {
        unsigned bits=s.bits[i];
        if (i==warp && ((bits>>lane)&1))
            s.ids[count+__popc(bits & ((1u<<lane)-1))]=id;
        count+=__popc(bits);
    }
    __syncthreads();
    return count;
}

__device__ __forceinline__ unsigned nibble_mask(unsigned x) {
    x=(x|(x<<12))&0x000f000fu;
    x=(x|(x<<6))&0x03030303u;
    x=(x|(x<<3))&0x11111111u;
    return x*15u;
}

__device__ __forceinline__ void approximate(Scratch &s, const Args &args, const RowTile &q,
                                            Output &sum, int warp, int lane, int group, bool first) {
    float d[16][4]={};
    scores64(d,q,s.tile[0].k,lane);
    scores64(d+8,q,s.tile[1].k,lane);
    float peak[2]={-INFINITY,-INFINITY};
#pragma unroll
    for (int j=0;j<16;j++) {
#pragma unroll
        for (int b=0;b<2;b++) {
            int col=permute(8*j+2*(lane&3)+b);
            float a=d[j][b], c=d[j][2+b];
            auto pair=__floats2bfloat162_rn(a*SL2,c*SL2);
            s.smooth[warp][sidx(col)][lane>>2]=*reinterpret_cast<uint32_t*>(&pair);
            // The length applies only to the proxy logit, never to smooth[].
            int block=group*128+col;
            float adjust=block==args.nb-1 ? args.tail_delta : 0.f;
            a=block<args.nb ? a+adjust : -INFINITY;
            c=block<args.nb ? c+adjust : -INFINITY;
            d[j][b]=a; d[j][2+b]=c;
            peak[0]=fmaxf(peak[0],a);
            peak[1]=fmaxf(peak[1],c);
        }
    }
    float bias[2],unit[2];
#pragma unroll
    for (int r=0;r<2;r++) {
        float m=max_quad(peak[r])*SL2+6.f;
        if (first) sum.base[r]=m;
        bias[r]=probability_bias<true>(m-sum.base[r],6.f-sum.base[r],unit[r]);
    }
    uint32_t sf=scales4(unit[0],unit[1],unit[0],unit[1]);
    sf=__byte_perm(sf,0,(lane&1) ? 0x1111 : 0x0000);
#pragma unroll
    for (int i=0;i<2;i++) {
        Probability p;
        p.sf=sf;
#pragma unroll
        for (int j=0;j<2;j++) {
            unsigned keep=nibble_mask((s.keep[i*2+j]>>(8*(lane&3)))&255);
            p.a[2*j]=probability_word(d+8*i+4*j,0,bias[0])&keep;
            p.a[2*j+1]=probability_word(d+8*i+4*j,2,bias[1])&keep;
        }
        accumulate(sum,p,s.tile[i].v,lane);
    }
}

__device__ __forceinline__ Probability exact_probabilities(float d[8][4], float2 smooth,
                                                            Output &sum, int lane) {
    float peaks[2][2];
#pragma unroll
    for (int i=0;i<2;i++) {
#pragma unroll
        for (int r=0;r<2;r++) {
            float m=-INFINITY;
#pragma unroll
            for (int j=0;j<4;j++)
                m=fmaxf(m,fmaxf(d[i*4+j][2*r],d[i*4+j][2*r+1]));
            peaks[i][r]=fmaf(max_pair(m),SL2,r?smooth.y:smooth.x);
        }
    }
    float m0=fmaxf(peaks[0][0],peaks[1][0]);
    float m1=fmaxf(peaks[0][1],peaks[1][1]);
    m0=fmaxf(m0,__shfl_xor_sync(ACTIVE,m0,2));
    m1=fmaxf(m1,__shfl_xor_sync(ACTIVE,m1,2));
    rebase(sum,m0,m1);
    Probability p;
    float units[4];
#pragma unroll
    for (int i=0;i<2;i++) {
#pragma unroll
        for (int r=0;r<2;r++) {
            float b=probability_bias<false>(peaks[i][r]-sum.base[r],
                    (r?smooth.y:smooth.x)-sum.base[r],units[2*i+r]);
            p.a[2*i+r]=probability_word(d+4*i,r*2,b);
        }
    }
    unsigned a=scales4(units[0],units[1],units[2],units[3]);
    unsigned b=__shfl_xor_sync(ACTIVE,a,2);
    p.sf=__byte_perm(a,b,(lane&1)?0x7351:0x6240);
    return p;
}

__device__ __forceinline__ void exact(Scratch &s, const Args &args, const RowTile &q, Output &sum,
                                      int warp, int lane, int group, int count) {
    if (!count) return;
    size_t start=(size_t(blockIdx.y)*args.nb+group*128)*BLOCK_BYTES;
    size_t off=start+s.ids[0]*BLOCK_BYTES;
    prefetch(s.tile[0],args.k+off,args.v+off);
#pragma unroll 1
    for (int j=0;j<count;j++) {
        int local=s.ids[j];
        if (j+1<count) {
            off=start+s.ids[j+1]*BLOCK_BYTES;
            prefetch(s.tile[(j+1)&1],args.k+off,args.v+off);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        uint32_t stored=s.smooth[warp][sidx(local)][lane>>2];
        float2 smooth=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&stored));
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        Stage &tile=s.tile[j&1];
        float d[8][4]={};
        scores64(d,q,tile.k,lane);
        int valid=args.tk-64*(group*128+local);
        if (__builtin_expect(valid<64,0)) {
#pragma unroll
            for (int i=0;i<8;i++) {
                int token=permute(i*8+(lane&3)*2);
                if (token>=valid) d[i][0]=d[i][2]=-INFINITY;
                if (token+1>=valid) d[i][1]=d[i][3]=-INFINITY;
            }
        }
        Probability p=exact_probabilities(d,smooth,sum,lane);
        accumulate(sum,p,tile.v,lane);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(THREADS,1) full4_core(Args args) {
    extern __shared__ __align__(128) uint8_t workspace[];
    Scratch &s=*reinterpret_cast<Scratch*>(workspace);
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int qm=blockIdx.x,h=blockIdx.y;
    size_t index=size_t(h)*args.nq+qm;
    float2 moments=args.stats[index];
    float limit=fmaf(args.beta,moments.y,moments.x);
    RowTile q=load_rows(args.q+(8*index+warp)*Q16_BYTES,lane);
    Output sum={};
    int diagonal=min(qm/64,args.groups-1);
#pragma unroll 1
    for (int n=0;n<args.groups;n++) {
        int g=(n==0 ? diagonal : n-(n<=diagonal));
        size_t offset=(size_t(h)*args.groups+g)*2*BLOCK_BYTES;
        prefetch(s.tile[0],args.kc+offset,args.vc+offset);
        prefetch(s.tile[1],args.kc+offset+BLOCK_BYTES,args.vc+offset+BLOCK_BYTES);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        int count=route(s,args,g,warp,lane,index,limit);
        approximate(s,args,q,sum,warp,lane,g,n==0);
        __syncthreads();
        exact(s,args,q,sum,warp,lane,g,count);
    }
#pragma unroll
    for (int r=0;r<2;r++) {
        int row=qm*128+warp*16+r*8+(lane>>2);
        if (row<args.tq) {
            float l=sum.l[2*r];
            if (args.denom && (lane&3)==0) {
                args.basis[size_t(h)*args.tq+row]=sum.base[r];
                args.denom[size_t(h)*args.tq+row]=l;
            }
            float inv=l>1.e-20f ? __frcp_rn(l) : 0.f;
            BF *o=args.out+(size_t(row)*args.h+h)*128;
#pragma unroll
            for (int j=0;j<16;j++) {
                reinterpret_cast<__nv_bfloat162*>(o)[j*4+(lane&3)] =
                    __floats2bfloat162_rn(sum.o[j][2*r]*inv,sum.o[j][2*r+1]*inv);
            }
        }
    }
}

} // namespace sol120

extern "C" int configure() {
    return int(cudaFuncSetAttribute(sol120::full4_core,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(sol120::Scratch)));
}

extern "C" int run_core(const uint8_t *q,const uint8_t *k,const uint8_t *v,const uint8_t *anchor,
                        const uint8_t *kc,const uint8_t *vc,const float2 *stats,sol120::BF *out,
                        uint32_t *words,float *basis,float *denom,int tq,int tk,int h,int prefix,
                        float beta,cudaStream_t stream) {
    int nq=(tq+127)/128,nb=(tk+63)/64,groups=(nb+127)/128;
    int tail=tk-64*(nb-1);
    float delta=(log2f(float(tail))-6.f)/sol120::SL2;
    sol120::Args args={q,k,v,anchor,kc,vc,stats,out,words,basis,denom,tq,tk,h,nq,nb,groups,
                       (prefix+63)/64,beta,delta};
    sol120::full4_core<<<dim3(nq,h),sol120::THREADS,sizeof(sol120::Scratch),stream>>>(args);
    return int(cudaGetLastError());
}
