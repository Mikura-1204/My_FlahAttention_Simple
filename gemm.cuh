// 这段代码是 Flash Attention 或 CUTLASS 风格算子中最核心的计算引擎。它实现了 Warp 级别的矩阵乘法累加（MMA） 操作。
// 简单来说，它的作用是利用 GPU 的 Tensor Core 计算矩阵乘加 MMA

#define N_REGS_PER_F32_ACCUM_FRAGMENT 2
#define MMA_K_FRAGMENTS_PER_ITER 2
#define MMA_M_FRAGMENTS_PER_ITER 2
#define MMA_N_FRAGMENTS_PER_ITER 1

template <typename value_t, const int M_fragments, const int N_fragments,
          const int K_fragments, typename accum_t = float>
__forceinline__ __device__ constexpr void warp_fragment_mma_f32_accum(
    uint32_t (&regs_A)[M_fragments][K_fragments],
    uint32_t (&regs_B)[N_fragments][K_fragments],
    accum_t (&regs_C)[M_fragments][N_fragments * N_REGS_PER_F32_ACCUM_FRAGMENT]
) {
    #pragma unroll      // 强制编译器展开循环.消除了循环分支开销
    for (int k = 0; k < K_fragments; k += MMA_K_FRAGMENTS_PER_ITER) {
        #pragma unroll
        for (int m = 0; m < M_fragments; m += MMA_M_FRAGMENTS_PER_ITER) {
            #pragma unroll
            for (int n = 0; n < N_fragments; n += MMA_N_FRAGMENTS_PER_ITER) {
                mma_m16n8k16_f32_accum<value_t>(
                    regs_C[m][n * 2],
                    regs_C[m][n * 2 + 1],
                    regs_C[m + 1][n * 2],
                    regs_C[m + 1][n * 2 + 1],
                    regs_A[m][k],
                    regs_A[m + 1][k],
                    regs_A[m][k + 1],
                    regs_A[m + 1][k + 1],
                    regs_B[n][k],
                    regs_B[n][k + 1],
                    regs_C[m][n * 2],
                    regs_C[m][n * 2 + 1],
                    regs_C[m + 1][n * 2],
                    regs_C[m + 1][n * 2 + 1]);
            }
        }
    }
}