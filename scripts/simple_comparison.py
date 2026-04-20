import torch
import bert_gemm
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_ffn1_comparison():
    """直接对比 FFN1: PyTorch Linear vs bert_gemm"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    # 获取 FFN1 层
    dense = layer.intermediate.dense
    M, K, N = 8, dense.in_features, dense.out_features
    
    # 创建测试输入
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    
    # PyTorch Linear
    out_pytorch = dense(x)
    
    # bert_gemm (直接调用，不使用自定义层)
    w_t = dense.weight.detach().t().contiguous()
    b = dense.bias.detach()
    
    out_bert_gemm = bert_gemm.bert_gemm_forward(
        x, w_t.half(), b.half(), use_gelu=True, output_fp32=False
    )
    
    # 对比
    diff = (out_pytorch - out_bert_gemm).abs()
    print(f"[FFN1 Direct Comparison]")
    print(f"  Input: {x.shape}, Weight: {w_t.shape}, Output: {out_pytorch.shape}")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  Percentile 99: {diff.flatten().float().quantile(0.99).item():.6f}")
    print(f"  < 0.1: {(diff < 0.1).sum().item()} ({(diff < 0.1).float().mean().item()*100:.2f}%)")
    print(f"  < 1.0: {(diff < 1.0).sum().item()} ({(diff < 1.0).float().mean().item()*100:.2f}%)")

@torch.no_grad()
def test_ffn2_comparison():
    """直接对比 FFN2: PyTorch Linear vs bert_gemm"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    # 获取 FFN2 层
    dense = layer.output.dense
    M, K, N = 8, dense.in_features, dense.out_features
    
    # 创建测试输入
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    
    # PyTorch Linear
    out_pytorch = dense(x)
    
    # bert_gemm (直接调用)
    w_t = dense.weight.detach().t().contiguous()
    b = dense.bias.detach()
    
    out_bert_gemm = bert_gemm.bert_gemm_forward(
        x, w_t.half(), b.half(), use_gelu=False, output_fp32=False
    )
    
    # 对比
    diff = (out_pytorch - out_bert_gemm).abs()
    print(f"\n[FFN2 Direct Comparison]")
    print(f"  Input: {x.shape}, Weight: {w_t.shape}, Output: {out_pytorch.shape}")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  Percentile 99: {diff.flatten().float().quantile(0.99).item():.6f}")
    print(f"  < 0.1: {(diff < 0.1).sum().item()} ({(diff < 0.1).float().mean().item()*100:.2f}%)")
    print(f"  < 1.0: {(diff < 1.0).sum().item()} ({(diff < 1.0).float().mean().item()*100:.2f}%)")

if __name__ == "__main__":
    print("=" * 60)
    print("Direct PyTorch Linear vs bert_gemm Comparison")
    print("=" * 60)
    
    print("\n[1] Testing FFN1 (with GELU)...")
    test_ffn1_comparison()
    
    print("\n[2] Testing FFN2 (without GELU)...")
    test_ffn2_comparison()
    
    print("\n" + "=" * 60)
