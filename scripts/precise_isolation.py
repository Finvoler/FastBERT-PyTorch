import torch
import bert_gemm
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_ffn1_precise():
    """精确测试 FFN1 的每一步"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    dense1 = layer.intermediate.dense
    x = torch.randn(8, dense1.in_features, device="cuda", dtype=torch.float16)
    
    # 参考：PyTorch 原生
    ref = dense1(x)
    
    # 分步测试
    w = dense1.weight.t().contiguous()
    b = dense1.bias
    
    # 1. PyTorch matmul
    matmul_pytorch = torch.matmul(x, w.half())
    diff1 = (matmul_pytorch - (torch.matmul(x, w))).abs()
    print(f"[Step 1] PyTorch matmul (FP16)")
    print(f"  Range: [{matmul_pytorch.min():.4f}, {matmul_pytorch.max():.4f}]")
    print(f"  Same as matmul(x, w.half): {diff1.max().item() < 1e-6}")
    
    # 2. PyTorch matmul + bias
    matmul_bias_pytorch = torch.matmul(x, w.half()) + b.half()
    print(f"\n[Step 2] PyTorch matmul + bias (FP16)")
    print(f"  Range: [{matmul_bias_pytorch.min():.4f}, {matmul_bias_pytorch.max():.4f}]")
    
    # 3. bert_gemm (no bias, no GELU, FP16 output)
    gemm1 = bert_gemm.bert_gemm_forward(x, w, None, False, False)
    diff_gemm1 = (matmul_pytorch - gemm1).abs()
    print(f"\n[Step 3] bert_gemm (no bias, no GELU, FP16)")
    print(f"  Range: [{gemm1.min():.4f}, {gemm1.max():.4f}]")
    print(f"  vs PyTorch matmul - Max: {diff_gemm1.max().item():.6f}, Mean: {diff_gemm1.mean().item():.6f}")
    
    # 4. bert_gemm (with bias, no GELU, FP16 output)
    gemm2 = bert_gemm.bert_gemm_forward(x, w, b, False, False)
    diff_gemm2 = (matmul_bias_pytorch - gemm2).abs()
    print(f"\n[Step 4] bert_gemm (with bias, no GELU, FP16)")
    print(f"  Range: [{gemm2.min():.4f}, {gemm2.max():.4f}]")
    print(f"  vs PyTorch matmul+bias - Max: {diff_gemm2.max().item():.6f}, Mean: {diff_gemm2.mean().item():.6f}")
    
    # 5. bert_gemm (with bias) + PyTorch GELU
    gemm3 = bert_gemm.bert_gemm_forward(x, w, b, False, False)
    gelu3 = torch.nn.functional.gelu(gemm3)
    print(f"\n[Step 5] bert_gemm(with bias) + PyTorch GELU")
    print(f"  Range: [{gelu3.min():.4f}, {gelu3.max():.4f}]")
    
    # 6. PyTorch Linear + GELU (参考)
    ref_gelu = torch.nn.functional.gelu(ref)
    print(f"\n[Step 6] PyTorch Linear + GELU (Reference)")
    print(f"  Range: [{ref_gelu.min():.4f}, {ref_gelu.max():.4f}]")
    
    # 对比最终结果
    diff_final = (ref_gelu - gelu3).abs()
    print(f"\n[Final] Reference vs bert_gemm + GELU")
    print(f"  Max error: {diff_final.max().item():.6f}")
    print(f"  Mean error: {diff_final.mean().item():.6f}")
    
    # 检查参考
    print(f"\n[Check] PyTorch Linear (without explicit GELU)")
    print(f"  Range: [{ref.min():.4f}, {ref.max():.4f}]")
    print(f"  Same as PyTorch Linear + GELU: {(ref - ref_gelu).abs().max().item() < 1e-6}")

if __name__ == "__main__":
    print("=" * 60)
    print("Precise Isolation of FFN1 Error")
    print("=" * 60)
    
    print("\nTesting FFN1 (768 -> 3072)...\n")
    test_ffn1_precise()
    
    print("\n" + "=" * 60)
