// ----------------------------------------------------
// cpp 封装所需的 GEMM PTX 指令
// ----------------------------------------------------

#include <cstdint>

//------------------------------------
//------ 以下为 GEMM 计算部分 --------
//------------------------------------
template <typename value_t>
__device__ void mma_m16n8k16_f32_accum(
	float &d1, float &d2, float &d3, float &d4,     // 输出所使用的四个寄存器
 
    uint32_t const &a1, uint32_t const &a2,         // 输入 A 所使用的四个寄存器
    uint32_t const &a3, uint32_t const &a4,
 
    uint32_t const &b1, uint32_t const &b2,         // 输入 B 所使用的两个寄存器
 
	float const &c1, float const &c2,               // 输入 C 所加的四个 float 数据
	float const &c3, float const &c4
) {
    // 判断输入类型必须是 BF16 或者 FP16
    static_assert(std::is_same_v<value_t, half> ||   
                      std::is_same_v<value_t, nv_bfloat16>,
                  "value_t must be either half or nv_bfloat16");
    
    // 编译期分支
    if constexpr (std::is_same_v<value_t, nv_bfloat16>) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "     // 形式上是一种 D = A * B + C 的顺序形式
                     " { %0, %1, %2, %3 }, "
                     " { %4, %5, %6, %7 }, "
                     " { %8, %9 }, "
                     " { %10, %11, %12, %13 }; "
                     : "=f"(d1), "=f"(d2), "=f"(d3), "=f"(d4)                   // =f 表示这是一个 float 寄存器输出
                     : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(b1), "r"(b2),    // r 表示放在 通用寄存器里传入
                       "f"(c1), "f"(c2), "f"(c3), "f"(c4));
    } else {
        // FP16 variant
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     " { %0, %1, %2, %3 }, "
                     " { %4, %5, %6, %7 }, "
                     " { %8, %9 }, "
                     " { %10, %11, %12, %13 }; "
                     : "=f"(d1), "=f"(d2), "=f"(d3), "=f"(d4)
                     : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(b1), "r"(b2),
                       "f"(c1), "f"(c2), "f"(c3), "f"(c4));
    }
}

//----------------------------------
//------ 以下为数据移动部分 --------
//----------------------------------
__device__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }       // 数据打包函数
 
template <int ngroups>
__device__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(ngroups));     // 等待处理到还剩 n 组时发送下一批数据
}

// GMEM 传递到 SMEM 所使用的函数 
template <int size, typename T>
__device__ void cp_async(T *smem_to, T *gmem_from) {
    static_assert(size == 16);                                  // 强制 16B copy 通常能更好地对齐内存事务.这里 Size 以字节为单位
    
    uint32_t smem_ptr = __cvta_generic_to_shared(smem_to);      // 从普通指针转成字节偏移的地址编码
    // The .cg (cache-global) option bypasses the L1 cache, reducing cache 
    // pollution and providing a more direct path from L2 to shared memory.

    // "r"：shared 指针（32-bit）放在通用寄存器里传给 asm
    // "l"：global 指针是 64-bit 地址，需要用 l（long）约束
    // "n"：立即数（编译期常量），所以 size 必须是模板常量 16
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2;"
                 :
                 : "r"(smem_ptr), "l"(gmem_from), "n"(size));
}

// SMEM 传递到 RF 所使用的函数
template <typename T>
__device__ void ldmatrix_x4(
	T *load_from,
	uint32_t &a1,
	uint32_t &a2,
    uint32_t &a3,
    uint32_t &a4
) {
    uint32_t smem_ptr = __cvta_generic_to_shared(load_from);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16"
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(a1), "=r"(a2), "=r"(a3), "=r"(a4)
                 : "r"(smem_ptr));
}

// 转置函数
template <typename T>
__device__ void ldmatrix_x4_transpose(
	T *load_from,
	uint32_t &a1,
	uint32_t &a2,
    uint32_t &a3,
    uint32_t &a4
) {
    uint32_t smem_ptr = __cvta_generic_to_shared(load_from);
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16"
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(a1), "=r"(a2), "=r"(a3), "=r"(a4)
                 : "r"(smem_ptr));
}