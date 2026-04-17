// ----------------------------------------------------
// 配置内核所需超参数
// 封装和管理 FlashAttention 内核运行所需的分块策略参数
// 内核启动函数中虽然也写了.但这个能动态调整
// ----------------------------------------------------

#include <torch/types.h>

struct FlashForwardKernelConfig {
    const torch::ScalarType dtype;
    const int d_head;   // 例如 128
    const int B_r;      // 查询块的行数，例如 64
    const int B_c;      // 键值块的列数，例如 64
    const int n_warps;  // 线程束数量，例如 4
};