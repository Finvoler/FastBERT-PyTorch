import torch
import torch.nn as nn
import bert_gemm
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.custom_layer import pad_weight_2d, pad_input_2d

@torch.no_grad()
def test_padding_effect():
    """测试 padding 对精度的影响"""
    # 创建测试数据
    M, K, N = 8, 3072, 768
    
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    w = torch.randn(K, N, device="cuda", dtype=torch.float16)
    b = torch.randn(N, device="cuda", dtype=torch.float16)
    
    # 不加 padding
    out_no_pad = bert_gemm.bert_gemm_forward(x, w, b, False, False)
    
    # 加 padding
    w_pad, K_real, N_real = pad_weight_2d(w.t())
    x_pad = pad_input_2d(x, w_pad.shape[0])
    
    b_padded = torch.zeros(w_pad.shape[1], device="cuda", dtype=torch.float16)
    b_padded[:N_real] = b
    
    out_with_pad = bert_gemm.bert_gemm_forward(x_pad, w_pad, b_padded, False, False)
    out_with_pad = out_with_pad[:, :N_real]
    
    # 对比
    diff = (out_no_pad - out_with_pad).abs()
    print(f"[Padding Effect] M={M}, K={K}, N={N}")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")

@torch.no_grad()
def test_direct_linear_comparison():
    """直接对比 PyTorch Linear 和 bert_gemm"""
    from transformers import BertModel
    
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda()
    layer = model.encoder.layer[0]
    
    # 获取 FFN1 层
    dense = layer.intermediate.dense
    M, K, N = 8, dense.in_features, dense.out_features
    
    # 创建测试输入
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    
    # PyTorch Linear
    out_pytorch = dense(x)
    
    # 直接使用 bert_gemm（不 padding）
    w_t = dense.weight.detach().t().contiguous().half()
    b = dense.bias.detach().half()
    
    out_bert_gemm = bert_gemm.bert_gemm_forward(x, w_t, b, use_gelu=True, output_fp32=False)
    
    # 对比
    diff = (out_pytorch - out_bert_gemm).abs()
    print(f"\n[Direct Comparison - FFN1]")
    print(f"  Input: {x.shape}, Weight: {w_t.shape}, Output: {out_pytorch.shape}")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  Percentile 99: {diff.flatten().float().quantile(0.99).item():.6f}")

if __name__ == "__main__":
    print("=" * 60)
    print("Padding Effect Test")
    print("=" * 60)
    
    print("\n[1] Testing padding effect on matmul...")
    test_padding_effect()
    
    print("\n[2] Testing direct PyTorch Linear vs bert_gemm...")
    test_direct_linear_comparison()
    
    print("\n" + "=" * 60)
