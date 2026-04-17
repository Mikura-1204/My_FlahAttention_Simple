#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

struct CommonConfig {
    const bool async_copy = true;
};

template<int QO_fragments, int KV_accum_fragments>
__forceinline__ __device__ void scale_S_accum(
    float (&S_accum)[QO_fragments][KV_accum_fragments],
    float scale
) {
    #pragma unroll
    for (int q = 0; q < QO_fragments; ++q) {
        #pragma unroll
        for (int k = 0; k < KV_accum_fragments; ++k) {
            S_accum[q][k] *= scale;
        }
    }
}

namespace N {
    static constexpr int QO_fragments_per_warp = 8;
}
