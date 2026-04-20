import torch
import sys
sys.path.insert(0, '/home/stutorche/bert/submodule/bert_gemm')
import bert_gemm
import bert_gemm_optimized

@torch.no_grad()
def test_small_matrix():
    """测试一个完全规整的矩阵：所有维度都是 16 的倍数"""
    print("="*60)
    print("测试：64x64x64（完全规整）")
    print("="*60)
    
    M, K, N = 64, 64, 64
    
    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    bias = torch.randn(N, device='cuda', dtype=torch.float16)
    
    # 确保连续
    A = A.contiguous()
    B = B.contiguous()
    
    print(f"Input shape: A={A.shape}, B={B.shape}, bias={bias.shape}")
    print(f"A is_contiguous: {A.is_contiguous()}")
    print(f"B is_contiguous: {B.is_contiguous()}")
    
    # PyTorch 参考
    ref = torch.nn.functional.linear(A, B.t(), bias)
    print(f"\nPyTorch output range: [{ref.min():.4f}, {ref.max():.4f}]")
    
    # 原始版本
    orig = bert_gemm.bert_gemm_forward(
        A, B, bias, use_gelu=False, output_fp32=False
    )
    print(f"Original output range: [{orig.min():.4f}, {orig.max():.4f}]")
    diff_orig = (ref - orig).abs()
    print(f"Original - Max error: {diff_orig.max().item():.6f}, Mean error: {diff_orig.mean().item():.6f}")
    
    # 优化版本
    opt = bert_gemm_optimized.bert_gemm_forward_optimized(
        A, B, bias, use_gelu=False, output_fp32=False
    )
    print(f"Optimized output range: [{opt.min():.4f}, {opt.max():.4f}]")
    diff_opt = (ref - opt).abs()
    print(f"Optimized - Max error: {diff_opt.max().item():.6f}, Mean error: {diff_opt.mean().item():.6f}")
    
    # 原始 vs 优化
    diff = (orig - opt).abs()
    print(f"\nOriginal vs Optimized - Max error: {diff.max().item():.6f}")
    
    if torch.isnan(opt).any():
        print("❌ NaN detected!")
        return False
    else:
        print("✓ No NaN")
        return True

@torch.no_grad()
def test_with_gelu():
    """测试 GELU 融合"""
    print("\n" + "="*60)
    print("测试：GELU 融合")
    print("="*60)
    
    M, K, N = 64, 64, 64
    
    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    bias = torch.randn(N, device='cuda', dtype=torch.float16)
    
    # PyTorch 参考
    ref = torch.nn.functional.gelu(torch.nn.functional.linear(A, B.t(), bias))
    print(f"PyTorch (with GELU) output range: [{ref.min():.4f}, {ref.max():.4f}]")
    
    # 原始版本
    orig = bert_gemm.bert_gemm_forward(
        A, B, bias, use_gelu=True, output_fp32=False
    )
    diff_orig = (ref - orig).abs()
    print(f"Original - Max error: {diff_orig.max().item():.6f}, Mean error: {diff_orig.mean().item():.6f}")
    
    # 优化版本
    opt = bert_gemm_optimized.bert_gemm_forward_optimized(
        A, B, bias, use_gelu=True, output_fp32=False
    )
    diff_opt = (ref - opt).abs()
    print(f"Optimized - Max error: {diff_opt.max().item():.6f}, Mean error: {diff_opt.mean().item():.6f}")
    
    # 原始 vs 优化
    diff = (orig - opt).abs()
    print(f"\nOriginal vs Optimized - Max error: {diff.max().item():.6f}")
    
    if torch.isnan(opt).any():
        print("❌ NaN detected!")
        return False
    else:
        print("✓ No NaN")
        return True

@torch.no_grad()
def test_multiple_configs():
    """测试不同的矩阵配置"""
    print("\n" + "="*60)
    print("测试：多种矩阵配置")
    print("="*60)
    
    configs = [
        (32, 32, 32),   # 小型
        (64, 64, 64),   # 中型
        (128, 128, 128), # 大型
        (64, 768, 3072), # BERT FFN1
    ]
    
    for M, K, N in configs:
        print(f"\n--- 测试配置: M={M}, K={K}, N={N} ---")
        
        A = torch.randn(M, K, device='cuda', dtype=torch.float16).contiguous()
        B = torch.randn(K, N, device='cuda', dtype=torch.float16).contiguous()
        bias = torch.randn(N, device='cuda', dtype=torch.float16)
        
        # PyTorch 参考
        ref = torch.nn.functional.linear(A, B.t(), bias)
        
        # 原始版本
        orig = bert_gemm.bert_gemm_forward(
            A, B, bias, use_gelu=False, output_fp32=False
        )
        diff_orig = (ref - orig).abs()
        
        # 优化版本
        opt = bert_gemm_optimized.bert_gemm_forward_optimized(
            A, B, bias, use_gelu=False, output_fp32=False
        )
        diff_opt = (ref - opt).abs()
        
        # 原始 vs 优化
        diff = (orig - opt).abs()
        
        print(f"  Original - Max error: {diff_orig.max().item():.6f}")
        print(f"  Optimized - Max error: {diff_opt.max().item():.6f}")
        print(f"  Diff (orig vs opt): {diff.max().item():.6f}")
        
        if torch.isnan(opt).any():
            print(f"  ❌ NaN detected!")
        else:
            print(f"  ✓ No NaN")

if __name__ == '__main__':
    test_small_matrix()
    test_with_gelu()
    test_multiple_configs()
