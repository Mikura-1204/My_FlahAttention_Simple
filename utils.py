import torch
import time
import numpy as np
from typing import Tuple, Dict


def measure_memory_usage(func, *args, **kwargs) -> Tuple[any, float]:
    """
    测量函数执行时的峰值显存占用
    
    Returns:
        result: 函数返回值
        peak_memory_mb: 峰值显存占用(MB)
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    result = func(*args, **kwargs)
    torch.cuda.synchronize()
    
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    
    return result, peak_memory


def measure_bandwidth(func, *args, num_warmup=10, num_iterations=100, **kwargs) -> Tuple[float, float]:
    """
    测量有效内存带宽
    
    Args:
        func: 要测试的函数
        num_warmup: 预热次数
        num_iterations: 测试迭代次数
        
    Returns:
        bandwidth_gb_s: 有效内存带宽(GB/s)
        avg_time_ms: 平均执行时间(ms)
    """
    for _ in range(num_warmup):
        func(*args, **kwargs)
    torch.cuda.synchronize()
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    for _ in range(num_iterations):
        func(*args, **kwargs)
    end_event.record()
    
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / num_iterations
    
    return avg_time_ms


def calculate_attention_memory_traffic(batch_size: int, seq_len: int, n_heads: int, d_head: int, dtype_bytes: int = 2) -> float:
    """
    计算FlashAttention的理论内存访问量
    
    FlashAttention的内存访问模式：
    - 读取Q一次: B * N * T * d
    - 读取K,V各一次: 2 * B * N * T * d
    - 写入O一次: B * N * T * d
    总计: 4 * B * N * T * d
    
    Args:
        batch_size: batch大小
        seq_len: 序列长度
        n_heads: 注意力头数
        d_head: 每个头的维度
        dtype_bytes: 数据类型字节数(half/bfloat16=2, float=4)
        
    Returns:
        memory_traffic_gb: 内存访问量(GB)
    """
    total_elements = 4 * batch_size * n_heads * seq_len * d_head
    memory_traffic_bytes = total_elements * dtype_bytes
    memory_traffic_gb = memory_traffic_bytes / (1024 ** 3)
    
    return memory_traffic_gb


def calculate_attention_flops(batch_size: int, seq_len: int, n_heads: int, d_head: int) -> float:
    """
    计算标准Attention的FLOPs
    
    Attention计算包括：
    1. Q @ K^T: B * N * T * T * d (矩阵乘法)
    2. Softmax: 约 5 * B * N * T * T (exp, sum, div等操作)
    3. P @ V: B * N * T * T * d (矩阵乘法)
    
    总FLOPs ≈ 2 * B * N * T^2 * d + 5 * B * N * T^2
    简化为: B * N * T^2 * (2*d + 5)
    
    Args:
        batch_size: batch大小
        seq_len: 序列长度
        n_heads: 注意力头数
        d_head: 每个头的维度
        
    Returns:
        total_flops: 总浮点运算次数
    """
    # Q @ K^T 的FLOPs: 2 * B * N * T * T * d
    qk_flops = 2 * batch_size * n_heads * seq_len * seq_len * d_head
    
    # Softmax的FLOPs (近似): 5 * B * N * T * T
    softmax_flops = 5 * batch_size * n_heads * seq_len * seq_len
    
    # P @ V 的FLOPs: 2 * B * N * T * T * d
    pv_flops = 2 * batch_size * n_heads * seq_len * seq_len * d_head
    
    total_flops = qk_flops + softmax_flops + pv_flops
    
    return total_flops


def calculate_tflops(flops: float, time_ms: float) -> float:
    """
    计算TFLOPs
    
    Args:
        flops: 总浮点运算次数
        time_ms: 执行时间(毫秒)
        
    Returns:
        tflops: TFLOPs (每秒万亿次浮点运算)
    """
    time_s = time_ms / 1000.0
    tflops = (flops / time_s) / 1e12
    return tflops


def benchmark_flash_attention(
    flash_attn_func,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    num_warmup: int = 10,
    num_iterations: int = 100
) -> Dict[str, float]:
    """
    对FlashAttention进行完整的性能基准测试
    
    Args:
        flash_attn_func: FlashAttention函数
        Q, K, V: 输入张量
        num_warmup: 预热次数
        num_iterations: 测试迭代次数
        
    Returns:
        metrics: 包含TFLOPs、带宽、显存等指标的字典
    """
    batch_size, n_heads, seq_len, d_head = Q.shape
    dtype_bytes = Q.element_size()
    
    # 1. 测量峰值显存
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    output = flash_attn_func(Q, K, V)
    torch.cuda.synchronize()
    
    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    
    # 2. 测量执行时间
    avg_time_ms = measure_bandwidth(flash_attn_func, Q, K, V, 
                                     num_warmup=num_warmup, 
                                     num_iterations=num_iterations)
    
    # 3. 计算性能指标
    total_flops = calculate_attention_flops(batch_size, seq_len, n_heads, d_head)
    tflops = calculate_tflops(total_flops, avg_time_ms)
    
    memory_traffic_gb = calculate_attention_memory_traffic(batch_size, seq_len, n_heads, d_head, dtype_bytes)
    bandwidth_gb_s = memory_traffic_gb / (avg_time_ms / 1000.0)
    
    metrics = {
        'tflops': tflops,
        'bandwidth_gb_s': bandwidth_gb_s,
        'peak_memory_mb': peak_memory_mb,
        'avg_time_ms': avg_time_ms,
        'total_flops': total_flops,
        'memory_traffic_gb': memory_traffic_gb
    }
    
    return metrics


def print_benchmark_results(metrics: Dict[str, float], config: Dict[str, any]):
    """
    格式化打印基准测试结果
    
    Args:
        metrics: 性能指标字典
        config: 配置信息字典
    """
    print("=" * 70)
    print("FlashAttention 性能基准测试结果")
    print("=" * 70)
    
    print("\n配置信息:")
    print(f"  Batch Size:      {config['batch_size']}")
    print(f"  Num Heads:       {config['n_heads']}")
    print(f"  Sequence Length: {config['seq_len']}")
    print(f"  Head Dimension:  {config['d_head']}")
    print(f"  Data Type:       {config['dtype']}")
    
    print("\n性能指标:")
    print(f"  TFLOPs:                {metrics['tflops']:.2f} TFLOP/s")
    print(f"  有效内存带宽:          {metrics['bandwidth_gb_s']:.2f} GB/s")
    print(f"  峰值显存占用:          {metrics['peak_memory_mb']:.2f} MB")
    print(f"  平均执行时间:          {metrics['avg_time_ms']:.4f} ms")
    
    print("\n详细信息:")
    print(f"  总浮点运算次数:        {metrics['total_flops']:.2e}")
    print(f"  总内存访问量:          {metrics['memory_traffic_gb']:.4f} GB")
    
    print("=" * 70)
