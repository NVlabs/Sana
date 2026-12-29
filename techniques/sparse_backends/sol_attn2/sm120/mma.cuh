#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace sol120 {

// One warp owns M=16,N=8. The quad's lane 0/1 supply row r/r+8
// scale vectors. Lane 0 supplies the column vector. Each byte scales 16 K.
template<int A = 0, int B = 0>
__device__ __forceinline__ void mma4(float *acc, uint32_t a0, uint32_t a1,
                                     uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                     uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,%12}, %11, {0,%13};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(A), "n"(B));
}

} // namespace sol120
