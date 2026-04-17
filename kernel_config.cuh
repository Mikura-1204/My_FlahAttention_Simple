// 静态配置与接口定义文件
// 将硬件底层的寄存器布局（Register Layout）和分块策略直接映射到了编译期的类型系统中

#pragma once

#include "flash_attention.cuh"
#include "tensor.cuh"
#include "load_store.cuh"

template<int d_head, int B_r, int B_c>
struct FlashAttentionKernel {
    using value_t = nv_bfloat16;
    
    static constexpr int QO_fragments_per_warp = 8;
    static constexpr int KV_accum_fragments = 8;
    static constexpr int d_head_accum_fragments = 64;
    
    // 编译期就定死的一个配置数据结构
    // 它定义了数据从全局显存到共享内存、再到寄存器的布局（Layout）和切片（Tiling）策略
    // 直接规范了整个数据流的参数
    static constexpr TensorLDSTConfig Q_LDST = {
        .GSM = {.row_fragments = B_r / 8, .col_fragments = d_head / 8},
        .RF = {.row_fragments = 8, .col_fragments = 16},
        .transposed = false,
        .block_size = B_r,
        .smem_cols = d_head,
        .warp_ldst_rows = B_r / 4,
        .compute_over_entire_block = false
    };
    
    static constexpr TensorLDSTConfig K_LDST = {
        .GSM = {.row_fragments = B_c / 8, .col_fragments = d_head / 8},
        .RF = {.row_fragments = 8, .col_fragments = 16},
        .transposed = true,
        .block_size = B_c,
        .smem_cols = d_head,
        .warp_ldst_rows = B_c / 4,
        .compute_over_entire_block = true
    };
    
    static constexpr TensorLDSTConfig V_LDST = {
        .GSM = {.row_fragments = B_c / 8, .col_fragments = d_head / 8},
        .RF = {.row_fragments = 8, .col_fragments = 16},
        .transposed = false,
        .block_size = B_c,
        .smem_cols = d_head,
        .warp_ldst_rows = B_c / 4,
        .compute_over_entire_block = true
    };
    
    static constexpr TensorLDSTConfig O_LDST = {
        .GSM = {.row_fragments = B_r / 8, .col_fragments = d_head / 8},
        .RF = {.row_fragments = 8, .col_fragments = 16},
        .transposed = false,
        .block_size = B_r,
        .smem_cols = d_head,
        .warp_ldst_rows = B_r / 4,
        .compute_over_entire_block = false
    };
    
    using Q_t = MatrixLDST<Q_LDST, value_t>;
    using K_t = MatrixLDST<K_LDST, value_t>;
    using V_t = MatrixLDST<V_LDST, value_t>;
    using O_value_t = MatrixLDST<O_LDST, value_t>;
    
    using S_accum_t = MatrixLDST<Q_LDST, float>;
    using P_value_t = MatrixLDST<Q_LDST, value_t>;
    using O_accum_t = MatrixLDST<Q_LDST, float>;
    
    struct S_QK_GEMM {};
    struct O_PV_GEMM {};
};


// 根据具体的模型参数 定义不同配置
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


// 封装 Tensor Core 级别的 MMA 操作
template<typename GEMM_Config, typename A_t, typename B_t, typename C_t>
__forceinline__ __device__ void matmul(A_t& A, B_t& B, C_t& C) {
    warp_fragment_mma_f32_accum<typename A_t::value_t, 
                                 A_t::RF::row_fragments, 
                                 B_t::RF::row_fragments,
                                 A_t::RF::col_fragments>(
        A.data(), B.data(), C.data()
    );
}

struct N {
    static constexpr int QO_fragments_per_warp = 8;
};
