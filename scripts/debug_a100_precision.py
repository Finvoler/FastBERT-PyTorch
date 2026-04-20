import torch
import sys
sys.path.insert(0, '/home/stutorche/bert/submodule/bert_gemm')
import bert_gemm
import bert_gemm_a100

# 设置随机种子，确保可复现
torch.manual_seed(42)

def test_with_random_seed():
    """使用随机种子测试"""
    
    print("=" * 70)
    print("使用随机种子测试 A100 kernel")
    print("=" * 70)
    
    configs = [
        ("简单矩阵 (32x32x32)", 32, 32, 32),
        ("中等矩阵 (64x64x64)", 64, 64, 64),
        ("BERT FFN1尺寸 (64x32x64)", 64, 32, 64),
    ]
    
    for name, M, K, N in configs:
        if K % 32 != 0:
            print(f"\n跳过 {name}: K={K} 不满足 % 32==0 要求")
            continue
        
        print(f"\n测试: {name}")
        print(f"  形状: M={M}, K={K}, N={N}")
        
        A = torch.randn(M, K, device='cuda', dtype=torch.float16).contiguous()
        B = torch.randn(K, N, device='cuda', dtype=torch.float16).contiguous()
        
        print(f"  A[0,0:4]: {A[0, :4].cpu().numpy()}")
        print(f"  B[0:4,0]: {B[:4, 0].cpu().numpy()}")
        
        # PyTorch 参考
        ref = torch.nn.functional.linear(A, B.t())
        
        print(f"  参考结果 C[0,0]: {ref[0, 0].cpu().item():.6f}")
        print(f"  参考结果 C[0,1]: {ref[0, 1].cpu().item():.6f}")
        
        # A100 版本
        a100 = bert_gemm_a100.bert_gemm_forward_a100(
            A, B, None, use_gelu=False, output_fp32=True
        )
        
        print(f"  A100结果 C[0,0]: {a100[0, 0].cpu().item():.6f}")
        print(f"  A100结果 C[0,1]: {a100[0, 1].cpu().item():.6f}")
        
        diff = (ref - a100).abs()
        print(f"\n  Max error: {diff.max().cpu().item():.6f}")
        print(f"  Mean error: {diff.mean().cpu().item():.6f}")
        
        if diff.max() < 0.01:
            print("  ✅ 精度良好")
        else:
            print("  ❌ 精度不佳")
            
            # 找到最大误差的位置
            max_idx = diff.argmax()
            max_r = max_idx // N
            max_c = max_idx % N
            print(f"  最大误差位置: ({max_r}, {max_c})")
            print(f"  参考值: {ref[max_r, max_c].cpu().item():.6f}")
            print(f"  A100值: {a100[max_r, max_c].cpu().item():.6f}")
    
    print("\n" + "=" * 70)

if __name__ == '__main__':
    test_with_random_seed()
