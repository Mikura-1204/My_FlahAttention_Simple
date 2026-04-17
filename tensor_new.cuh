// CUDA 矩阵后端抽象层。
// 它通过模板类封装了矩阵在 Global Memory (GMEM)、Shared Memory (SMEM) 
// 和 Register File (RF) 之间的全路径数据移动和类型转换。

#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "ptx_fuction.cuh"

#define WARP_SIZE 32
#define ROWS_PER_FRAGMENT 8
#define COLS_PER_FRAGMENT 8
#define ELEMS_PER_VEC4_ACCESS 8

template <typename value_t, int N>
struct RFVector {
    static constexpr int size = N;
    value_t regs[N];
    __forceinline__ __device__ constexpr value_t &operator[](int idx) { return regs[idx]; }
};

template <typename value_t, int mma_load_stages, int row_fragments, int col_fragments>
struct RFMatrix {
    using storage_t = std::conditional_t<sizeof(value_t) == 4, float, uint32_t>;
    static constexpr int regs_per_fragment = sizeof(value_t) / 2;
    static constexpr int rows = row_fragments;
    static constexpr int cols = col_fragments * regs_per_fragment;
 
    storage_t regs[rows][cols];
 
    __forceinline__ __device__ constexpr storage_t (&data(const int stage = 0))[rows][cols] {
        return regs;
    }
 
    __forceinline__ __device__ constexpr void zero() {
		#pragma unroll
		for (int j = 0; j < rows; ++j) {
			#pragma unroll
			for (int k = 0; k < cols; ++k) {
				regs[j][k] = 0;
			}
		}
    }
};

template <typename value_t, int M_fragments, int N_fragments>
__forceinline__ __device__ constexpr void
convert_to_16_bit_dtype(
	float (&src_float)[M_fragments][N_fragments * 2],       
    uint32_t (&dest_uint)[M_fragments][N_fragments]
) {
    using value2_t = std::conditional_t<std::is_same_v<value_t, half>, half2, nv_bfloat162>;
 
    float2(&src)[M_fragments][N_fragments] =
        reinterpret_cast<float2(&)[M_fragments][N_fragments]>(src_float);
    value2_t(&dest)[M_fragments][N_fragments] =
        reinterpret_cast<value2_t(&)[M_fragments][N_fragments]>(dest_uint);
    #pragma unroll
    for (int m = 0; m < M_fragments; ++m) {
        #pragma unroll
        for (int n = 0; n < N_fragments; ++n) {
            if constexpr (std::is_same_v<value_t, half>) {
                dest[m][n] = __float22half2_rn(src[m][n]);
            } else {
                dest[m][n] = __float22bfloat162_rn(src[m][n]);
            }
        }
    }
}

template <typename value_t, int GSM_row_frags, int GSM_col_frags, int RF_row_frags, int RF_col_frags,
          bool transposed_val, int block_size_val, int smem_cols_val, int warp_ldst_rows_val, 
          bool compute_over_entire_block_val, bool async_copy_val, typename index_t = int64_t>
struct MatrixLDST {
    using matrix_storage_t = RFMatrix<value_t, 1, RF_row_frags, RF_col_frags>;
    
    static constexpr bool transposed = transposed_val;
    static constexpr int block_size = block_size_val;
    static constexpr int smem_cols = smem_cols_val;
    static constexpr int warp_ldst_rows = warp_ldst_rows_val;
    static constexpr bool compute_over_entire_block = compute_over_entire_block_val;
    
    value_t *gmem_ptr;
    index_t gmem_seq_stride;
    value_t *smem_srm_ptr;
    value_t *smem_gsm_ptr;
    const int lane_id;
    matrix_storage_t storage;
    
    __forceinline__ __device__ MatrixLDST(
        value_t *gmem_block_ptr,
        index_t _gmem_seq_stride,
        value_t *_smem_ptr
    ) : lane_id(threadIdx.x % WARP_SIZE) {
        gmem_seq_stride = _gmem_seq_stride;
        gmem_ptr = gmem_block_ptr;
        smem_gsm_ptr = _smem_ptr;
        smem_srm_ptr = _smem_ptr;
        
        if (gmem_block_ptr != nullptr && _smem_ptr != nullptr) {
            if constexpr (!compute_over_entire_block) {
                const int warp_rank = threadIdx.x / WARP_SIZE;
                const index_t warp_seq = warp_ldst_rows * warp_rank;
                
                gmem_ptr = gmem_block_ptr + warp_seq * gmem_seq_stride;
                smem_gsm_ptr = _smem_ptr + warp_seq * smem_cols;
                smem_srm_ptr = smem_gsm_ptr;
            }
        }
    }
    
    __forceinline__ __device__ constexpr void zero() { storage.zero(); }
    
    __forceinline__ __device__ constexpr typename matrix_storage_t::storage_t (&data(
        const int stage = 0))[matrix_storage_t::rows][matrix_storage_t::cols] {
        return storage.data(stage);
    }
    
    __forceinline__ __device__ constexpr void advance_gmem_block() {
        gmem_ptr += block_size * gmem_seq_stride;
    }
    
    __forceinline__ __device__ constexpr void copy_GM2SM() {
        if (gmem_ptr == nullptr || smem_gsm_ptr == nullptr) return;
        
        if constexpr (async_copy_val) {
            constexpr int actual_rows = warp_ldst_rows;
            constexpr int n_row_iters = actual_rows / 4;
            constexpr int col_fragments_per_iter = WARP_SIZE / 4;
            constexpr int col_fragments_per_row = smem_cols / COLS_PER_FRAGMENT;
            
            const int thread_row = lane_id / col_fragments_per_iter;
            const int thread_col_fragment = lane_id % col_fragments_per_iter;
            
            const int warp_rank = threadIdx.x / WARP_SIZE;
            const int warp_row_offset = compute_over_entire_block ? (warp_rank * warp_ldst_rows) : 0;
            
            #pragma unroll
            for (int r = 0; r < n_row_iters; ++r) {
                const int cur_row = r * 4 + thread_row + warp_row_offset;
                #pragma unroll
                for (int c = 0; c < col_fragments_per_row; c += col_fragments_per_iter) {
                    const int col_fragment = c + thread_col_fragment;
                    if (col_fragment < col_fragments_per_row) {
                        cp_async<16>(&smem_gsm_ptr[cur_row * smem_cols + col_fragment * COLS_PER_FRAGMENT],
                                     &gmem_ptr[cur_row * gmem_seq_stride + col_fragment * COLS_PER_FRAGMENT]);
                    }
                }
            }
        }
    }
    
    __forceinline__ __device__ constexpr void copy_SM2GM() {
        if (gmem_ptr == nullptr || smem_gsm_ptr == nullptr) return;
        
        constexpr int actual_rows = warp_ldst_rows;
        constexpr int n_row_iters = actual_rows / 4;
        constexpr int col_fragments_per_iter = WARP_SIZE / 4;
        constexpr int col_fragments_per_row = smem_cols / COLS_PER_FRAGMENT;
        
        const int thread_row = lane_id / col_fragments_per_iter;
        const int thread_col_fragment = lane_id % col_fragments_per_iter;
        
        const int warp_rank = threadIdx.x / WARP_SIZE;
        const int warp_row_offset = compute_over_entire_block ? (warp_rank * warp_ldst_rows) : 0;
        
        #pragma unroll
        for (int r = 0; r < n_row_iters; ++r) {
            const int cur_row = r * 4 + thread_row + warp_row_offset;
            #pragma unroll
            for (int c = 0; c < col_fragments_per_row; c += col_fragments_per_iter) {
                const int col_fragment = c + thread_col_fragment;
                if (col_fragment < col_fragments_per_row) {
                    reinterpret_cast<uint4 *>(&gmem_ptr[cur_row * gmem_seq_stride + col_fragment * COLS_PER_FRAGMENT])[0] = 
                        reinterpret_cast<uint4 *>(&smem_gsm_ptr[cur_row * smem_cols + col_fragment * COLS_PER_FRAGMENT])[0];
                }
            }
        }
    }
    
    __forceinline__ __device__ constexpr void copy_SM2RF(int stage = 0, int tile_offset = 0) {
        if (smem_srm_ptr == nullptr) return;
        
        if constexpr (!transposed) {
            constexpr int row_fragments_per_iter = 2;
            constexpr int rows_per_iter = ROWS_PER_FRAGMENT * row_fragments_per_iter;
            constexpr int col_fragments_per_iter = WARP_SIZE / rows_per_iter;
            
            const int thread_row = lane_id % rows_per_iter;
            const int thread_col_fragment = lane_id / rows_per_iter;
            
            const int warp_rank = threadIdx.x / WARP_SIZE;
            const int smem_row_offset = compute_over_entire_block ? (warp_rank * warp_ldst_rows) : 0;
            
            #pragma unroll
            for (int r = 0; r < RF_row_frags; r += row_fragments_per_iter) {
                const int cur_row = thread_row + r * ROWS_PER_FRAGMENT + smem_row_offset;
                #pragma unroll
                for (int c = 0; c < RF_col_frags; c += col_fragments_per_iter) {
                    const int smem_col_fragment = thread_col_fragment + c + tile_offset;
                    ldmatrix_x4(&smem_srm_ptr[cur_row * smem_cols + smem_col_fragment * ELEMS_PER_VEC4_ACCESS],
                                storage.regs[r][c], storage.regs[r + 1][c], 
                                storage.regs[r][c + 1], storage.regs[r + 1][c + 1]);
                }
            }
        } else {
            constexpr int row_fragments_per_iter = 2;
            constexpr int rows_per_iter = ROWS_PER_FRAGMENT * row_fragments_per_iter;
            constexpr int col_fragments_per_iter = WARP_SIZE / rows_per_iter;
            
            const int thread_row = lane_id % rows_per_iter;
            const int thread_col_fragment = lane_id / rows_per_iter;
            
            constexpr int smem_row_frags = block_size / ROWS_PER_FRAGMENT;
            constexpr int col_tiles = RF_col_frags / smem_row_frags;
            
            #pragma unroll
            for (int t = 0; t < col_tiles; ++t) {
                #pragma unroll
                for (int r = 0; r < smem_row_frags; r += row_fragments_per_iter) {
                    const int cur_row = thread_row + (r + tile_offset) * ROWS_PER_FRAGMENT;
                    const int rf_col = r + t * smem_row_frags;
                    #pragma unroll
                    for (int c = 0; c < RF_row_frags; c += col_fragments_per_iter) {
                        const int smem_col_fragment = thread_col_fragment + c + t * RF_row_frags;
                        ldmatrix_x4_transpose(&smem_srm_ptr[cur_row * smem_cols + smem_col_fragment * ELEMS_PER_VEC4_ACCESS],
                                              storage.regs[c][rf_col], storage.regs[c][rf_col + 1], 
                                              storage.regs[c + 1][rf_col], storage.regs[c + 1][rf_col + 1]);
                    }
                }
            }
        }
    }
    
    __forceinline__ __device__ constexpr void copy_RF2SM() {
        if (smem_srm_ptr == nullptr) return;
        
        constexpr int rows_per_iter = ROWS_PER_FRAGMENT;
        constexpr int elems_per_store = 2;
        const int thread_row = lane_id / 4;
        const int thread_inner_col = (lane_id % 4) * elems_per_store;
        
        const int warp_rank = threadIdx.x / WARP_SIZE;
        const int smem_row_offset = compute_over_entire_block ? (warp_rank * warp_ldst_rows) : 0;
        
        #pragma unroll
        for (int r = 0; r < RF_row_frags; ++r) {
            const int cur_row = thread_row + r * rows_per_iter + smem_row_offset;
            #pragma unroll
            for (int c = 0; c < RF_col_frags; ++c) {
                reinterpret_cast<uint32_t *>(
                    &smem_srm_ptr[cur_row * smem_cols + c * ELEMS_PER_VEC4_ACCESS + thread_inner_col])[0] = storage.regs[r][c];
            }
        }
    }
};
