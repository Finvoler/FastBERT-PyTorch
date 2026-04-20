import torch
import bert_gemm
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_weight_precision():
    """测试权重精度对计算的影响"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    # 原始 dense (PyTorch Linear)
    dense = layer.intermediate.dense
    
    # FP16 权重 (需要 padding)
    from src.custom_bert.layers.custom_layer import pad_weight_2d, pad_input_2d
    w_fp16 = dense.weight.detach().t().contiguous().half()
    w_fp16_pad, K_real, N_real = pad_weight_2d(w_fp16)
    b_fp16 = dense.bias.detach().half()
    
    # FP32 权重 (需要 padding)
    w_fp32 = dense.weight.detach().t().contiguous()
    w_fp32_pad, K_real2, N_real2 = pad_weight_2d(w_fp32)
    b_fp32 = dense.bias.detach()
    
    # Pad input
    x_pad = pad_input_2d(x.view(-1, x.shape[-1]), w_fp16_pad.shape[0])
    
    print("=" * 80)
    print("Weight Precision Test")
    print("=" * 80)
    
    print(f"\nWeight shape: {w_fp16.shape}")
    print(f"Weight range (FP32): [{w_fp32.min():.6f}, {w_fp32.max():.6f}]")
    print(f"Weight range (FP16): [{w_fp16.min():.6f}, {w_fp16.max():.6f}]")
    print(f"Weight FP32-FP16 max diff: {(w_fp32 - w_fp16.half()).abs().max().item():.8f}")
    
    # PyTorch Linear (FP16 input/output)
    out_pytorch = dense(x)
    
    # bert_gemm with FP16 weights
    out_fp16 = bert_gemm.bert_gemm_forward(
        x_pad, w_fp16_pad, b_fp16, use_gelu=False, output_fp32=False
    )[:, :N_real].view(x.shape[0], x.shape[1], N_real)
    
    # bert_gemm with FP32 weights
    out_fp32 = bert_gemm.bert_gemm_forward(
        x_pad, w_fp32_pad.half(), b_fp32.half(), use_gelu=False, output_fp32=False
    )[:, :N_real].view(x.shape[0], x.shape[1], N_real)
    
    # bert_gemm with FP32 weights and FP32 output
    out_fp32_out = bert_gemm.bert_gemm_forward(
        x_pad, w_fp32_pad.half(), b_fp32.half(), use_gelu=False, output_fp32=True
    )[:, :N_real].view(x.shape[0], x.shape[1], N_real)
    
    print(f"\n[PyTorch Linear]")
    print(f"  Output range: [{out_pytorch.min():.6f}, {out_pytorch.max():.6f}]")
    
    print(f"\n[bert_gemm FP16 weights]")
    print(f"  Output range: [{out_fp16.min():.6f}, {out_fp16.max():.6f}]")
    diff_fp16 = (out_pytorch - out_fp16).abs()
    print(f"  Diff from PyTorch - Max: {diff_fp16.max().item():.6f}, Mean: {diff_fp16.mean().item():.6f}")
    
    print(f"\n[bert_gemm FP32 weights]")
    print(f"  Output range: [{out_fp32.min():.6f}, {out_fp32.max():.6f}]")
    diff_fp32 = (out_pytorch - out_fp32).abs()
    print(f"  Diff from PyTorch - Max: {diff_fp32.max().item():.6f}, Mean: {diff_fp32.mean().item():.6f}")
    
    print(f"\n[bert_gemm FP32 weights, FP32 output]")
    print(f"  Output range (FP32): [{out_fp32_out.min():.6f}, {out_fp32_out.max():.6f}]")
    out_fp32_out_h = out_fp32_out.half()
    diff_fp32_out = (out_pytorch - out_fp32_out_h).abs()
    print(f"  Output range (after half): [{out_fp32_out_h.min():.6f}, {out_fp32_out_h.max():.6f}]")
    print(f"  Diff from PyTorch - Max: {diff_fp32_out.max().item():.6f}, Mean: {diff_fp32_out.mean().item():.6f}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    test_weight_precision()
