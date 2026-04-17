// ----------------------------------------------------------------------------
// 接收 PyTorch 的 Tensor 对象，进行必要的参数校验和计算资源分配，
// 然后启动底层的 CUDA 核函数（Kernel）进行高性能计算
// ----------------------------------------------------------------------------


#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "forward_kernel.cuh"

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

torch::Tensor flash_attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V
) {
    // 检查输入形式
    CHECK_INPUT(Q);
    CHECK_INPUT(K);
    CHECK_INPUT(V);
    
    // 获取输入形状
    const int batch_size = Q.size(0);
    const int n_heads = Q.size(1);
    const int seq_len = Q.size(2);
    const int d_head = Q.size(3);
    

    TORCH_CHECK(K.size(0) == batch_size && K.size(1) == n_heads && 
                K.size(2) == seq_len && K.size(3) == d_head,
                "K must have same shape as Q");
    TORCH_CHECK(V.size(0) == batch_size && V.size(1) == n_heads && 
                V.size(2) == seq_len && V.size(3) == d_head,
                "V must have same shape as Q");
    
    TORCH_CHECK(d_head == 128, "Only d_head=128 is supported");
    
    auto O = torch::empty_like(Q);
    
    // tiling 分块参数设置.矩阵每次加载到显存的块大小
    const int B_r = 64;
    const int B_c = 64;
    const int n_warps = 4;      // 一个线程块内部包含的 Warp 数量
    
    const int n_Q_blocks = (seq_len + B_r - 1) / B_r;       // Query 矩阵在序列长度方向上被切分成了多少块。
    const int n_KV_blocks = (seq_len + B_c - 1) / B_c;
    
    ForwardKernelArgs args{
        Q.data_ptr(),
        K.data_ptr(),
        V.data_ptr(),
        O.data_ptr(),
        static_cast<int64_t>(n_heads * seq_len * d_head),
        static_cast<int64_t>(d_head),
        static_cast<int64_t>(seq_len * d_head),
        static_cast<int64_t>(seq_len),
        static_cast<int64_t>(n_heads),
        n_Q_blocks,
        n_KV_blocks
    };
    
    dim3 grid(n_Q_blocks, n_heads, batch_size);     // 每个 CUDA Block 负责处理一个特定 Batch、一个特定 Head 中的一小块
    dim3 block(n_warps * 32);                       // 使用了 4 个 Warp（即 128 个线程）协作处理这个分块
    
    const int smem_Q_size = B_r * d_head * sizeof(nv_bfloat16);
    const int smem_KV_size = B_c * d_head * sizeof(nv_bfloat16);
    const int smem_size = smem_Q_size + smem_KV_size;
    
    using CFG = KernelConfig<128, 64, 64>;
    
    // 根据数据类型调用内核
    if (Q.scalar_type() == torch::kBFloat16) {
        using Kernel = FlashAttentionKernel<nv_bfloat16, 128, 64, 64>;
        flash_forward_kernel<Kernel, CFG><<<grid, block, smem_size>>>(args);
    } else if (Q.scalar_type() == torch::kFloat16) {
        using Kernel = FlashAttentionKernel<half, 128, 64, 64>;
        flash_forward_kernel<Kernel, CFG><<<grid, block, smem_size>>>(args);
    } else {
        TORCH_CHECK(false, "Unsupported dtype. Only bfloat16 and float16 are supported.");
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        TORCH_CHECK(false, "CUDA kernel launch failed: ", cudaGetErrorString(err));
    }
    
    return O;
}

// C++ 函数导出供 python 调用
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_attention_forward, "FlashAttention forward pass");
}
