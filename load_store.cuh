// ----------------------------------------------------------------------------
// 组织高效地移动数据.同时处理不同的布局、访问模式和同步需求
// ----------------------------------------------------------------------------


//---------------------------------------------------
//------ 以下为矩阵块布局定义与搬运配置结构体 --------
//---------------------------------------------------
struct TileLayout {
    const int row_fragments;
    const int col_fragments;
};

struct CommonConfig {
    const bool async_copy;
};

struct TensorLDSTConfig {
    const TileLayout GSM;
    const TileLayout RF;
    const bool transposed;
    const int block_size;
    const int smem_cols;
    const int warp_ldst_rows;
    const bool compute_over_entire_block;
    const int mma_load_stages;
    const bool load_entire_block_into_rf;
    const CommonConfig Common;
};


//--------------------------------------------------------
//------ 以下为全局内存、共享内存双向数据传递部分 --------
//--------------------------------------------------------
#include <cuda_runtime.h>

#define ROWS_PER_FRAGMENT 8     // 每个“fragment”（数据片段）是 8 行 × 8 列 的小矩阵
#define COLS_PER_FRAGMENT 8     // 逻辑上的最小分块单位

#define GSM_LDST_ROWS_PER_ITER 4        // 每次迭代处理 4 行 数据.与 cp.async 指令对齐（如一次加载 128 字节 = 4 行 × 32 字节/行）
#define BYTES_PER_VEC4_ACCESS 16        // vec4.即 uint4 或 float4.占用 16 字节.4 × 4 字节.用于 cp.async 指令的模板参数.指定每次异步拷贝的字节数

#define WARP_SIZE 32    // 线程束常量

// 仿函数.用于将 全局内存 到 共享内存 的单次拷贝操作封装
// 在 copy_block_GSM 中作为 op 模板参数传入，实现 GM→SM 拷贝
template <typename T>
struct GM2SM_async {
    __device__ constexpr void operator()(T *gmem, T *smem) {
        cp_async<BYTES_PER_VEC4_ACCESS>(smem, gmem);
    }
};

// 用于 共享内存 到 全局内存 的写回操作
// 只拷贝 一个 uint4（16 字节），适用于小 fragment
template <typename T>
struct SM2GM {
    __device__ constexpr void operator()(T *gmem, T *smem) {
        reinterpret_cast<uint4 *>(gmem)[0] = reinterpret_cast<uint4 *>(smem)[0];
    }
};

// 主函数. 此函数由 warp 内所有线程协作完成 一个 block 的拷贝。
// op - 操作类型 如 GM2SM_async 或 SM2GM
// CFG - 配置结构体.包含 GSM.row_fragments 和 smem_cols 等
// value_t - 数据类型.如 float, half
// index_t - 索引类型，默认 int64_t 避免溢出
// -------------------------------------------------------
// gmem	全局内存起始地址.指向要拷贝的 block
// smem	共享内存起始地址.通常是 extern __shared__ 分配的
// gmem_seq_stride	全局内存中一行的跨度 stride. 单位是 value_t 元素个数. 不是字节
// lane_id	当前线程在 warp 中的 ID 0～31
template <typename op, TensorLDSTConfig CFG, typename value_t, typename index_t = int64_t>
__forceinline__ __device__ constexpr void copy_block_GSM(
    value_t *gmem, value_t *smem, index_t gmem_seq_stride, const int lane_id
) {
    // 计算常量-编译期确定
    constexpr int n_row_iters =
        CFG.GSM.row_fragments * ROWS_PER_FRAGMENT / GSM_LDST_ROWS_PER_ITER;         // 行迭代次数
    constexpr int col_fragments_per_iter = WARP_SIZE / GSM_LDST_ROWS_PER_ITER;      // 每行给 8 个 thraed 负责
    constexpr int col_fragments_per_row = CFG.smem_cols / COLS_PER_FRAGMENT;        // 每行有多少个列块

    // 在每次迭代中，每个线程固定负责某一行中的一个 column fragment 
    const int thread_row = lane_id / col_fragments_per_iter;
    const int thread_col_fragment = lane_id % col_fragments_per_iter;

    // 外层循环-按行迭代
    #pragma unroll
    for (int r = 0; r < n_row_iters; ++r) {
        const int cur_row = r * GSM_LDST_ROWS_PER_ITER + thread_row;        // 实际迭代到的行号

        // 内层循环-按列分片
        #pragma unroll
        for (int c = 0; c < col_fragments_per_row; c += col_fragments_per_iter) {
            const int col_fragment = c + thread_col_fragment;
            op()(&gmem[cur_row * gmem_seq_stride + col_fragment * COLS_PER_FRAGMENT],       // 全局内存地址计算
                 &smem[cur_row * CFG.smem_cols + col_fragment * COLS_PER_FRAGMENT]);        // 行主序索引的共享内存地址计算
        }
    }
}


//--------------------------------------------------------
//------ 以下为共享内存、寄存器双向数据传递部分 ----------
//--------------------------------------------------------

#define ELEMS_PER_VEC4_ACCESS 8     // 一次 ldmatrix 加载 8 个 half

// 不带转置的数据传递函数
template <TensorLDSTConfig CFG, typename value_t>
__forceinline__ __device__ constexpr void copy_warp_fragment_SM2RF(
    uint32_t (&regs)[CFG.RF.row_fragments][CFG.RF.col_fragments],       // 寄存器数组的引用.每个元素是 uint32_t
    value_t *smem,                  // 共享内存指针，存储已加载的 tile
    const int lane_id,              // 当前线程在 warp 中的 ID
    const int col_fragment_offset = 0       // 列偏移.用于处理大矩阵时的分块
) {
    constexpr int row_fragments_per_iter = 2;       // 每次迭代处理 2 个 row fragments
    constexpr int rows_per_iter = ROWS_PER_FRAGMENT * row_fragments_per_iter;       // 每次迭代处理 16 行
 
    constexpr int col_fragments = CFG.smem_cols / ELEMS_PER_VEC4_ACCESS;
    constexpr int col_fragments_per_iter = WARP_SIZE / rows_per_iter;
    
    // 线程分工
    const int thread_row = lane_id % rows_per_iter;
    const int thread_col_fragment = lane_id / rows_per_iter;
    
    // 外层循环：按行分片迭代
    #pragma unroll
    for (int r = 0; r < CFG.RF.row_fragments; r += row_fragments_per_iter) {
        const int cur_row = thread_row + r * ROWS_PER_FRAGMENT;

        // 内层循环：按列分片迭代
        #pragma unroll
        for (int c = 0; c < CFG.RF.col_fragments; c += col_fragments_per_iter) {
            const int smem_col_fragment = thread_col_fragment + c + col_fragment_offset;
 
            ldmatrix_x4(&smem[cur_row * CFG.smem_cols +
                              smem_col_fragment * ELEMS_PER_VEC4_ACCESS],
                        regs[r][c], regs[r + 1][c], regs[r][c + 1],
                        regs[r + 1][c + 1]);
        }
    }
}

// 带转置的数据传递函数
template <TensorLDSTConfig CFG, typename value_t>
__forceinline__ __device__ constexpr void copy_warp_fragment_transposed_SM2RF(
    uint32_t (&regs)[CFG.RF.row_fragments][CFG.RF.col_fragments],
    value_t *smem,
    const int lane_id,
    const int row_fragment_offset = 0
) {
    constexpr int row_fragments_per_iter = 2;
    constexpr int rows_per_iter = ROWS_PER_FRAGMENT * row_fragments_per_iter;
 
    constexpr int col_fragments = CFG.smem_cols / ELEMS_PER_VEC4_ACCESS;
    constexpr int col_fragments_per_iter = WARP_SIZE / rows_per_iter;
 
    const int thread_row = lane_id % rows_per_iter;
    const int thread_col_fragment = lane_id / rows_per_iter;
 
    #pragma unroll
    for (int r = 0; r < CFG.RF.col_fragments; r += row_fragments_per_iter) {
        const int cur_row =
            thread_row + (r + row_fragment_offset) * ROWS_PER_FRAGMENT;
        #pragma unroll
        for (int c = 0; c < CFG.RF.row_fragments; c += col_fragments_per_iter) {
            const int smem_col_fragment = thread_col_fragment + c;
 
            ldmatrix_x4_transpose(
                &smem[cur_row * CFG.smem_cols +
                      smem_col_fragment * ELEMS_PER_VEC4_ACCESS],
                regs[c][r], regs[c][r + 1], regs[c + 1][r], regs[c + 1][r + 1]);
        }
    }
}

// RF 写回 SMEM 的主函数
template <TensorLDSTConfig CFG, typename value_t>
__forceinline__ __device__ constexpr void copy_warp_fragment_RF2SM(
    uint32_t (&regs)[CFG.RF.row_fragments][CFG.RF.col_fragments],
    value_t *smem,
    const int lane_id
) {
    constexpr int rows_per_iter = ROWS_PER_FRAGMENT;        // 每次外层循环处理 8 行
    constexpr int col_fragments_per_iter = 1;               // 每次内层循环只处理 1 个列分片
    constexpr int col_fragments = CFG.smem_cols / ELEMS_PER_VEC4_ACCESS;
 
    // 线程分工
    constexpr int elems_per_store = 2;
    const int thread_row = lane_id / 4;
    const int thread_inner_col = (lane_id % 4) * elems_per_store;
 
    // 外层循环：遍历所有行 fragments
    #pragma unroll
    for (int r = 0; r < CFG.RF.row_fragments; ++r) {
        const int cur_row = thread_row + r * rows_per_iter;

        // 内层循环：遍历所有列 fragments
        #pragma unroll
        for (int c = 0; c < CFG.RF.col_fragments; c += col_fragments_per_iter) {
            const int smem_col_fragment = c;
 
            // 执行写回操作
            reinterpret_cast<uint32_t *>(
                &smem[cur_row * CFG.smem_cols +
                      (smem_col_fragment * ELEMS_PER_VEC4_ACCESS +
                       thread_inner_col)])[0] = regs[r][c];
        }
    }
}