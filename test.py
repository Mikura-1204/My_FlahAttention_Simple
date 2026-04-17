import torch
import torch.nn.functional as F
import csv
import os
from utils import (
    benchmark_flash_attention,
    print_benchmark_results,
    calculate_attention_flops,
    calculate_tflops,
    calculate_attention_memory_traffic,
    measure_bandwidth
)


def standard_attention(Q, K, V):
    """
    标准的PyTorch Attention实现（用于对比测试）
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output


def test_flash_attention_performance():
    """
    测试FlashAttention内核的性能指标
    配置: head_dim=128, seq_len=4096
    """
    csv_data = []
    
    print("初始化测试参数...")
    
    batch_size = 1
    n_heads = 8
    seq_len = 4096
    d_head = 128
    dtype = torch.bfloat16
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not torch.cuda.is_available():
        print("错误: 需要CUDA设备来运行此测试")
        return
    
    device_name = torch.cuda.get_device_name()
    
    print(f"\n测试配置:")
    print(f"  Batch Size: {batch_size}")
    print(f"  Num Heads: {n_heads}")
    print(f"  Sequence Length: {seq_len}")
    print(f"  Head Dimension: {d_head}")
    print(f"  Data Type: {dtype}")
    print(f"  Device: {device_name}")
    
    csv_data.append(['测试配置', ''])
    csv_data.append(['Batch Size', batch_size])
    csv_data.append(['Num Heads', n_heads])
    csv_data.append(['Sequence Length', seq_len])
    csv_data.append(['Head Dimension', d_head])
    csv_data.append(['Data Type', str(dtype)])
    csv_data.append(['Device', device_name])
    csv_data.append(['', ''])
    
    torch.manual_seed(42)
    Q = torch.randn(batch_size, n_heads, seq_len, d_head, dtype=dtype, device=device)
    K = torch.randn(batch_size, n_heads, seq_len, d_head, dtype=dtype, device=device)
    V = torch.randn(batch_size, n_heads, seq_len, d_head, dtype=dtype, device=device)
    
    print("\n" + "="*70)
    print("测试标准PyTorch Attention (参考实现)")
    print("="*70)
    
    config = {
        'batch_size': batch_size,
        'n_heads': n_heads,
        'seq_len': seq_len,
        'd_head': d_head,
        'dtype': str(dtype)
    }
    
    try:
        metrics_standard = benchmark_flash_attention(
            standard_attention,
            Q, K, V,
            num_warmup=5,
            num_iterations=50
        )
        
        print_benchmark_results(metrics_standard, config)
        
        csv_data.append(['标准PyTorch Attention结果', ''])
        csv_data.append(['TFLOPs', f"{metrics_standard['tflops']:.2f}"])
        csv_data.append(['有效内存带宽 (GB/s)', f"{metrics_standard['bandwidth_gb_s']:.2f}"])
        csv_data.append(['峰值显存占用 (MB)', f"{metrics_standard['peak_memory_mb']:.2f}"])
        csv_data.append(['平均执行时间 (ms)', f"{metrics_standard['avg_time_ms']:.4f}"])
        csv_data.append(['总浮点运算次数', f"{metrics_standard['total_flops']:.2e}"])
        csv_data.append(['总内存访问量 (GB)', f"{metrics_standard['memory_traffic_gb']:.4f}"])
        csv_data.append(['', ''])
        
    except Exception as e:
        print(f"标准Attention测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("尝试加载自定义FlashAttention内核")
    print("="*70)
    
    try:
        from torch.utils.cpp_extension import load
        
        print("正在编译CUDA扩展...")
        flash_attn_module = load(
            name='flash_attention',
            sources=['flash_attention_kernel.cu'],
            extra_cuda_cflags=['-O3', '--use_fast_math', '-std=c++17'],
            verbose=True
        )
        
        print("\n编译成功！开始测试自定义FlashAttention内核...")
        
        def custom_flash_attention(Q, K, V):
            return flash_attn_module.forward(Q, K, V)
        
        metrics_custom = benchmark_flash_attention(
            custom_flash_attention,
            Q, K, V,
            num_warmup=5,
            num_iterations=50
        )
        
        print("\n" + "="*70)
        print("自定义FlashAttention内核性能测试结果")
        print("="*70)
        print_benchmark_results(metrics_custom, config)
        
        csv_data.append(['自定义FlashAttention内核结果', ''])
        csv_data.append(['TFLOPs', f"{metrics_custom['tflops']:.2f}"])
        csv_data.append(['有效内存带宽 (GB/s)', f"{metrics_custom['bandwidth_gb_s']:.2f}"])
        csv_data.append(['峰值显存占用 (MB)', f"{metrics_custom['peak_memory_mb']:.2f}"])
        csv_data.append(['平均执行时间 (ms)', f"{metrics_custom['avg_time_ms']:.4f}"])
        csv_data.append(['总浮点运算次数', f"{metrics_custom['total_flops']:.2e}"])
        csv_data.append(['总内存访问量 (GB)', f"{metrics_custom['memory_traffic_gb']:.4f}"])
        csv_data.append(['', ''])
        
        print("\n" + "="*70)
        print("性能对比 (自定义 vs 标准PyTorch)")
        print("="*70)
        speedup = metrics_standard['avg_time_ms'] / metrics_custom['avg_time_ms']
        tflops_improvement = metrics_custom['tflops'] / metrics_standard['tflops']
        bandwidth_improvement = metrics_custom['bandwidth_gb_s'] / metrics_standard['bandwidth_gb_s']
        memory_reduction = (1 - metrics_custom['peak_memory_mb'] / metrics_standard['peak_memory_mb']) * 100
        
        print(f"\n  加速比:              {speedup:.2f}x")
        print(f"  TFLOPs提升:          {tflops_improvement:.2f}x")
        print(f"  带宽提升:            {bandwidth_improvement:.2f}x")
        print(f"  显存节省:            {memory_reduction:.2f}%")
        print("="*70)
        
        csv_data.append(['性能对比 (自定义 vs 标准)', ''])
        csv_data.append(['加速比', f"{speedup:.2f}x"])
        csv_data.append(['TFLOPs提升', f"{tflops_improvement:.2f}x"])
        csv_data.append(['带宽提升', f"{bandwidth_improvement:.2f}x"])
        csv_data.append(['显存节省', f"{memory_reduction:.2f}%"])
        csv_data.append(['', ''])
        
        output_custom = custom_flash_attention(Q, K, V)
        output_standard = standard_attention(Q, K, V)
        
        max_diff = torch.max(torch.abs(output_custom - output_standard)).item()
        mean_diff = torch.mean(torch.abs(output_custom - output_standard)).item()
        
        print(f"\n数值精度验证:")
        print(f"  最大绝对误差:        {max_diff:.6f}")
        print(f"  平均绝对误差:        {mean_diff:.6f}")
        
        precision_status = "通过" if max_diff < 0.1 else "失败"
        if max_diff < 0.1:
            print("  ✓ 数值精度验证通过")
        else:
            print("  ✗ 数值精度验证失败 - 误差过大")
        
        csv_data.append(['数值精度验证', ''])
        csv_data.append(['最大绝对误差', f"{max_diff:.6f}"])
        csv_data.append(['平均绝对误差', f"{mean_diff:.6f}"])
        csv_data.append(['验证状态', precision_status])
        csv_data.append(['', ''])
        
    except ImportError as e:
        print(f"\n无法加载自定义FlashAttention内核: {e}")
        print("\n由于内核代码不完整，仅显示标准实现的性能指标作为参考。")
        print("要测试自定义内核，需要完成以下文件的实现:")
        print("  - 补充缺失的辅助函数")
        print("  - 确保所有CUDA内核正确定义")
        
    except Exception as e:
        print(f"\n自定义FlashAttention测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("详细性能分析")
    print("="*70)
    
    total_flops = calculate_attention_flops(batch_size, seq_len, n_heads, d_head)
    memory_traffic = calculate_attention_memory_traffic(batch_size, seq_len, n_heads, d_head, 2)
    
    arithmetic_intensity = total_flops / (memory_traffic * 1e9)
    
    print(f"\n理论分析 (seq_len={seq_len}, d_head={d_head}):")
    print(f"  总FLOPs:             {total_flops:.2e}")
    print(f"  理论内存访问:        {memory_traffic:.4f} GB")
    print(f"  算术强度:            {arithmetic_intensity:.2f} FLOPs/Byte")
    
    csv_data.append(['理论分析', ''])
    csv_data.append(['总FLOPs', f"{total_flops:.2e}"])
    csv_data.append(['理论内存访问 (GB)', f"{memory_traffic:.4f}"])
    csv_data.append(['算术强度 (FLOPs/Byte)', f"{arithmetic_intensity:.2f}"])
    csv_data.append(['', ''])
    
    gpu_name = torch.cuda.get_device_name()
    print(f"\n当前GPU: {gpu_name}")
    
    csv_data.append(['GPU信息', ''])
    csv_data.append(['GPU型号', gpu_name])
    
    if 'A100' in gpu_name:
        peak_tflops_bf16 = 312
        peak_bandwidth = 1555
    elif 'V100' in gpu_name:
        peak_tflops_bf16 = 125
        peak_bandwidth = 900
    elif 'H100' in gpu_name:
        peak_tflops_bf16 = 989
        peak_bandwidth = 2000
    else:
        peak_tflops_bf16 = None
        peak_bandwidth = None
    
    if peak_tflops_bf16 and peak_bandwidth:
        print(f"  理论峰值TFLOPs:      {peak_tflops_bf16} TFLOP/s (BF16)")
        print(f"  理论峰值带宽:        {peak_bandwidth} GB/s")
        
        csv_data.append(['理论峰值TFLOPs (BF16)', f"{peak_tflops_bf16}"])
        csv_data.append(['理论峰值带宽 (GB/s)', f"{peak_bandwidth}"])
        
        if 'tflops' in metrics_standard:
            compute_util = (metrics_standard['tflops'] / peak_tflops_bf16) * 100
            bandwidth_util = (metrics_standard['bandwidth_gb_s'] / peak_bandwidth) * 100
            print(f"\n标准实现利用率:")
            print(f"  计算利用率:          {compute_util:.2f}%")
            print(f"  带宽利用率:          {bandwidth_util:.2f}%")
            
            csv_data.append(['', ''])
            csv_data.append(['标准实现利用率', ''])
            csv_data.append(['计算利用率 (%)', f"{compute_util:.2f}"])
            csv_data.append(['带宽利用率 (%)', f"{bandwidth_util:.2f}"])
    
    print("="*70)
    
    csv_file = 'result.csv'
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['指标', '数值'])
        writer.writerows(csv_data)
    
    print(f"\n结果已保存到 {csv_file}")


if __name__ == "__main__":
    print("FlashAttention 内核性能测试")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("错误: 此测试需要CUDA支持")
        exit(1)
    
    test_flash_attention_performance()
    
    print("\n测试完成!")
