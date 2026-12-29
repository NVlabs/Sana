// Decode the *existing* four-bit routing operands for FP32 threshold statistics.
// A CTA covers 16 rows. The separate CUDA Core never consumes these temporaries.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp8.h>

namespace {

__device__ __forceinline__ float unpack(unsigned int nib, float scale) {
    const float mag = float(nib & 7u);
    return (nib & 8u ? -mag : mag) * scale;
}

__global__ void decode_groups(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ k,
    float* __restrict__ anchors, float* __restrict__ centres, float* __restrict__ counts,
    int nq, int ng, int tq) {
    const int tile = blockIdx.x;
    const int head = blockIdx.y;
    const int row = threadIdx.x >> 4;
    const int word = threadIdx.x & 15;
    const int group = word >> 1;
    const bool is_q = tile < nq;
    const uint8_t* raw;
    int r, scale_byte;
    float* dst;
    float weight = 1.0f;
    if (is_q) {
        const size_t i = size_t(head) * nq + tile;
        raw = q + i * 11264 + 9216;
        r = row;
        scale_byte = 1024 + (group >> 2) * 512 + 16 * r + (group & 3);
        dst = anchors + (i * 16 + r) * 128;
        const int valid = min(128, tq - 128 * tile);
        weight = float(min(8, max(0, valid - 8 * r)));
        if (head == 0 && threadIdx.x == 0) counts[tile] = float(valid);
    } else {
        const int slab = tile - nq;
        const size_t i = size_t(head) * ng + (slab >> 4);
        raw = k + i * 18432;
        r = 16 * (slab & 15) + row;
        const int physical = (r & 128) + ((r & 64) >> 5) + 4 * (r & 31) + ((r & 32) >> 5);
        scale_byte = 16384 + (group >> 2) * 1024 + 4 * physical + (group & 3);
        dst = centres + (i * 256 + r) * 128;
    }
    const int offset = (r >> 3) * 512 + (word >> 2) * 128 + (r & 7) * 16 + (word & 3) * 4;
    const unsigned int bits = *reinterpret_cast<const unsigned int*>(raw + offset);
    __nv_fp8_e4m3 sf;
    sf.__x = raw[scale_byte];
    const float step = static_cast<float>(sf);
    // Products of an FP8 scale, an integer in [-7,7] and a count in [0,8]
    // are exact in FP32. Leave the reduction tree and division to the caller.
    float4* out = reinterpret_cast<float4*>(dst + 8 * word);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const unsigned int a = bits >> (j * 16);
        out[j] = make_float4(unpack(a,step)*weight,unpack(a>>4,step)*weight,
                             unpack(a>>8,step)*weight,unpack(a>>12,step)*weight);
    }
}

void decode(torch::Tensor q, torch::Tensor k, torch::Tensor anchors,
            torch::Tensor centres, torch::Tensor counts, int64_t tq) {
    TORCH_CHECK(q.is_cuda() && q.dim()==3 && k.dim()==3 && q.size(2)==11264 && k.size(2)==18432);
    const auto h = q.size(0), nq = q.size(1), ng = k.size(1);
    TORCH_CHECK(h>0 && h<=65535 && k.size(0)==h && ng>0 && tq>0 && tq<=2147483391LL);
    TORCH_CHECK(nq==(tq+127)/128 && ng<=134217728 && nq+ng*16<=2147483647LL);
    TORCH_CHECK(anchors.numel()==h*nq*2048 && centres.numel()==h*ng*32768 && counts.numel()==nq);
    for (const auto& t : {q,k,anchors,centres,counts})
        TORCH_CHECK(t.device()==q.device() && t.is_contiguous() && !(uintptr_t(t.data_ptr()) & 15));
    c10::cuda::CUDAGuard guard(q.device());
    decode_groups<<<dim3(nq+ng*16,h),256,0,at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<uint8_t>(), k.data_ptr<uint8_t>(), anchors.data_ptr<float>(),
        centres.data_ptr<float>(), counts.data_ptr<float>(), int(nq), int(ng), int(tq));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &decode, "FP32 threshold inputs from packed INT4 anchors and centres");
}
