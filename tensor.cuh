// ----------------------------------------------------------------------------
// 完成地址计算和搬运的函数封装
// ----------------------------------------------------------------------------


//---------------------------------------------------------------------
//------ 核心搬运结构体.提供三类储存方式的多种数据传递函数封装 --------
//---------------------------------------------------------------------
template <typename LDST_Config, typename value_t, typename index_t = int64_t>
struct MatrixLDST {
    static constexpr TensorLDSTConfig ldst = LDST_Config::config;
    // Static configuration
    // 定义“寄存器里的矩阵存储格式”和“搬运算子”
    using matrix_storage_t =
        RFMatrix<value_t, ldst.mma_load_stages, 
		        ldst.RF.row_fragments,ldst.RF.col_fragments>;
    
    // 从全局内存写到共享内存的算子类型.同一套高层接口，按配置切换到异步 copy 或同步 copy
    using GM2SM_op = std::conditional_t<ldst.Common.async_copy,
                                        GM2SM_async<value_t>,
                                        GM2SM<value_t>>;
    
    // 从共享内存写回到全局内存的算子类型
    using SM2GM_op = SM2GM<value_t>;

    // 编译期常量：把配置里的字段搬到 struct 内，方便写 if constexpr
    static constexpr int mma_load_stages = ldst.mma_load_stages;
    static constexpr bool load_entire_block_into_rf =
        ldst.load_entire_block_into_rf;
    static constexpr bool transposed = ldst.transposed;
 
    // Runtime properties
    // 运行期成员：真正会变的指针/步长/线程信息
    value_t *gmem_ptr;          // 当前 warp 负责的那块矩阵在 GMEM 的起始指针
    index_t gmem_seq_stride;    // GMEM 中“相邻两行（或相邻序列步）”的跨度（单位是元素个数或 value_t 步长，取决于实现）

    // The location in memory used to load fragments from SMEM → RF.
    value_t *smem_srm_ptr;      // SMEM→RF 时读取碎片的 SMEM 起点

    // The location in memory that the warp writes to for Q, K, V from GMEM to
    // smem and O for SMEM to GMEM.
    value_t *smem_gsm_ptr;      // warp 进行 GMEM↔SMEM block copy 时使用的 SMEM 起点
 
    const int lane_id;      // warp 内线程编号
 
    matrix_storage_t storage;       // 真正的寄存器碎片存储对象
 
    __forceinline__ __device__ MatrixLDST(
	    value_t *gmem_block_ptr,
	    index_t _gmem_seq_stride,
        value_t *_smem_ptr
)
        : lane_id(threadIdx.x % WARP_SIZE) {
        gmem_seq_stride = _gmem_seq_stride;
        gmem_ptr = gmem_block_ptr;
        smem_gsm_ptr = _smem_ptr;
        smem_srm_ptr = _smem_ptr;
        
        if (gmem_block_ptr != nullptr && _smem_ptr != nullptr) {
            const int warp_rank = threadIdx.x / WARP_SIZE;
            const index_t warp_seq = ldst.warp_ldst_rows * warp_rank;
            
            gmem_ptr = gmem_block_ptr + warp_seq * gmem_seq_stride;
            smem_gsm_ptr = _smem_ptr + warp_seq * ldst.smem_cols;
            smem_srm_ptr = ldst.compute_over_entire_block ? _smem_ptr : smem_gsm_ptr;
        }
    }
 
    __forceinline__ __device__ constexpr void zero() { storage.zero(); }    // 把寄存器碎片清零
    
    // 返回一个引用，指向 storage 中某个 stage 的二维数组
    __forceinline__ __device__ constexpr typename matrix_storage_t::storage_t (&data(
        const int stage = 0))[matrix_storage_t::rows][matrix_storage_t::cols] {
        return storage.data(stage);
    }
    
    // 每次处理完一个 block 后，gmem_ptr 前进到下一个 block
    __forceinline__ __device__ constexpr void advance_gmem_block() {
        gmem_ptr += ldst.block_size * gmem_seq_stride;
    }
 
    // 把一个 block 从 GMEM 搬到 SMEM
    __forceinline__ __device__ constexpr void copy_GM2SM() {
        copy_block_GSM<GM2SM_op, ldst>(gmem_ptr, smem_gsm_ptr, gmem_seq_stride,
                                       lane_id);
    }
 
    // 把一个 block 从 SMEM 写回 GMEM
    __forceinline__ __device__ constexpr void copy_SM2GM() {
        copy_block_GSM<SM2GM_op, ldst>(gmem_ptr, smem_gsm_ptr, gmem_seq_stride,
                                       lane_id);
    }
 
    // 从 SMEM 读 warp fragment 到寄存器（关键，用于 MMA）
    __forceinline__ __device__ constexpr void copy_SM2RF(int stage = 0, int tile_offset = 0) {
        if constexpr (!transposed) {
            copy_warp_fragment_SM2RF<ldst, value_t>(
                storage.data(stage), smem_srm_ptr, lane_id, tile_offset);
        } else {
            copy_warp_fragment_transposed_SM2RF<ldst, value_t>(
                storage.data(stage), smem_srm_ptr, lane_id, tile_offset);
        }
    }
    
    // 把寄存器碎片写回 SMEM
    __forceinline__ __device__ constexpr void copy_RF2SM() {
        copy_warp_fragment_RF2SM<ldst, value_t>(data(), smem_srm_ptr, lane_id);
    }
};

//------------------------------------------------------------
//------ 以下为 RF 中向量和矩阵的小型数据结构定义代码 --------
//------------------------------------------------------------
template <typename value_t, int N>
struct RFVector {
    static constexpr int size = N;      // N 为向量长度（编译期常量）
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

//---------------------------------------
//------ 以下为数据格式转换代码 --------
//---------------------------------------

template <typename value_t, int M_fragments, int N_fragments>       // M_fragments 为行数. N_fragments 为列数
__forceinline__ __device__ constexpr void

// 把寄存器里的 float 矩阵，按 fragment 为单位，成对地转换成 16-bit（half / bfloat16），并打包成 32-bit 的形式。 
convert_to_16_bit_dtype(
	float (&src_float)[M_fragments][N_fragments * 2],       
    uint32_t (&dest_uint)[M_fragments][N_fragments]
) {
    using value2_t =
        std::conditional_t<std::is_same_v<value_t, half>, half2, nv_bfloat162>;
 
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


