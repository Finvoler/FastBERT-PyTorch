import torch
import torch.nn as nn
import bert_gemm
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_matmul_comparison():
    """对比 PyTorch matmul 和 bert_gemm 的精度"""
    # 创建测试数据
    M, K, N = 8, 3072, 768
    
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    w = torch.randn(K, N, device="cuda", dtype=torch.float16)
    b = torch.randn(N, device="cuda", dtype=torch.float16)
    
    # PyTorch 实现
    out_pytorch = torch.matmul(x, w) + b
    
    # bert_gemm 实现
    out_bert_gemm = bert_gemm.bert_gemm_forward(
        x, w, b, use_gelu=False, output_fp32=False
    )
    
    diff = (out_pytorch - out_bert_gemm).abs()
    print(f"[Matmul Comparison] M={M}, K={K}, N={N}")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  Percentile 99: {diff.flatten().float().quantile(0.99).item():.6f}")

@torch.no_grad()
def test_bias_effect():
    """测试 bias 的影响"""
    M, K, N = 8, 3072, 768
    
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    w = torch.randn(K, N, device="cuda", dtype=torch.float16)
    b = torch.randn(N, device="cuda", dtype=torch.float16)
    
    # 不加 bias
    out_no_bias_pytorch = torch.matmul(x, w)
    out_no_bias_gemm = bert_gemm.bert_gemm_forward(
        x, w, None, use_gelu=False, output_fp32=False
    )
    
    diff_no_bias = (out_no_bias_pytorch - out_no_bias_gemm).abs()
    print(f"\n[Without Bias] M={M}, K={K}, N={N}")
    print(f"  Max error: {diff_no_bias.max().item():.6f}")
    print(f"  Mean error: {diff_no_bias.mean().item():.6f}")
    
    # 加 bias
    out_with_bias_pytorch = torch.matmul(x, w) + b
    out_with_bias_gemm = bert_gemm.bert_gemm_forward(
        x, w, b, use_gelu=False, output_fp32=False
    )
    
    diff_with_bias = (out_with_bias_pytorch - out_with_bias_gemm).abs()
    print(f"\n[With Bias] M={M}, K={K}, N={N}")
    print(f"  Max error: {diff_with_bias.max().item():.6f}")
    print(f"  Mean error: {diff_with_bias.mean().item():.6f}")

@torch.no_grad()
def test_linear_comparison():
    """对比 nn.Linear 和自定义实现"""
    M, K, N = 8, 3072, 768
    
    # 创建 PyTorch Linear
    linear = nn.Linear(K, N, bias=True).cuda().half()
    linear.eval()
    
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    
    # PyTorch Linear
    out_pytorch = linear(x)
    
    # 手动实现
    w_t = linear.weight.detach().t().contiguous()
    b = linear.bias.detach()
    out_manual = torch.matmul(x, w_t) + b
    
    # 对比
    diff = (out_pytorch - out_manual).abs()
    print(f"\n[Linear vs Manual] M={M}, K={K}, N={N}")
    print(f"  Max error: {diff.max().item():.8f}")
    print(f"  Mean error: {diff.mean().item():.8f}")

if __name__ == "__main__":
    print("=" * 60)
    print("Matmul Precision Comparison")
    print("=" * 60)
    
    print("\n[1] Testing PyTorch vs bert_gemm...")
    test_matmul_comparison()
    
    print("\n[2] Testing bias effect...")
    test_bias_effect()
    
    print("\n[3] Testing PyTorch Linear vs manual...")
    test_linear_comparison()
    
    print("\n" + "=" * 60)
