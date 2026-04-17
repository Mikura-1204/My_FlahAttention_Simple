// 把上一个代码当中定义的那个抽象 Q K V 根据具体硬件进行配置
// 配置具体的划分行数.以及其他的一些参数
// 以及乘加操作的一些封装


#pragma once

#include "tensor_new.cuh"
#include "gemm.cuh"
#include "softmax.cuh"

template<int d_head_val, int B_r_val, int B_c_val>
struct KernelConfig {
    static constexpr int d_head = d_head_val;
    static constexpr int B_r = B_r_val;
    static constexpr int B_c = B_c_val;
};

template<typename value_t_param, int d_head, int B_r, int B_c>
struct FlashAttentionKernel {
    using value_t = value_t_param;
    
    using Q_t = MatrixLDST<value_t, B_r/8, d_head/8, 2, 16, false, B_r, d_head, B_r/4, true, true>;
    using K_t = MatrixLDST<value_t, B_c/8, d_head/8, 8, 16, true, B_c, d_head, B_c/4, true, true>;
    using V_t = MatrixLDST<value_t, B_c/8, d_head/8, 16, 8, true, B_c, d_head, B_c/4, true, true>;
    using O_value_t = MatrixLDST<value_t, B_r/8, d_head/8, 2, 16, false, B_r, d_head, B_r/4, true, true>;
    
    using S_accum_t = MatrixLDST<float, B_r/8, B_c/8, 2, 8, false, B_r, B_c, B_r/4, false, true>;
    using P_value_t = MatrixLDST<value_t, B_r/8, B_c/8, 2, 8, false, B_r, B_c, B_r/4, false, true>;
    using O_accum_t = MatrixLDST<float, B_r/8, d_head/8, 2, 16, false, B_r, d_head, B_r/4, false, true>;
    
    struct S_QK_GEMM {};
    struct O_PV_GEMM {};
};

namespace N {
    static constexpr int QO_fragments_per_warp = 2;
}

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

template<typename GEMM_Config, typename value_t, typename A_t, typename B_t, typename C_t>
__forceinline__ __device__ void matmul(A_t& A, B_t& B, C_t& C) {
    constexpr int M_fragments = A_t::matrix_storage_t::rows;
    constexpr int K_fragments = A_t::matrix_storage_t::cols;
    constexpr int N_fragments = B_t::matrix_storage_t::rows;
    
    static_assert(K_fragments == B_t::matrix_storage_t::cols, 
                  "K dimension mismatch between A and B matrices");
    
    warp_fragment_mma_f32_accum<value_t, M_fragments, N_fragments, K_fragments>(
        reinterpret_cast<uint32_t(&)[M_fragments][K_fragments]>(A.storage.regs),
        reinterpret_cast<uint32_t(&)[N_fragments][K_fragments]>(B.storage.regs),
        reinterpret_cast<float(&)[M_fragments][N_fragments * 2]>(C.storage.regs)
    );
}
