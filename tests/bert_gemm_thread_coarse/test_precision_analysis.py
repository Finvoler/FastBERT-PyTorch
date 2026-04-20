#!/usr/bin/env python3
"""
Precision analysis tools for GELU and FFN implementations.

Provides utilities for analyzing numerical precision differences
between FP16/FP32 and step-by-step computations.
"""
import torch
from transformers import BertModel
from test_utils import get_device, print_section


@torch.no_grad()
def test_gelu_fp16_vs_fp32():
    """
    Test GELU precision in FP16 vs FP32.
    
    Analyzes precision loss when computing GELU activation
    in half precision compared to single precision.
    """
    print("\n[1] GELU FP16 vs FP32 Precision")
    print("-" * 80)
    
    device = get_device()
    
    # Create test data (simulating FFN1 output range)
    x_fp32 = torch.randn(8, 3072, device=device, dtype=torch.float32) * 2
    x_fp16 = x_fp32.half()
    
    # FP32 GELU
    gelu_fp32 = torch.nn.functional.gelu(x_fp32)
    
    # FP16 GELU
    gelu_fp16 = torch.nn.functional.gelu(x_fp16)
    
    # Compare
    diff = (gelu_fp32 - gelu_fp16.half()).abs()
    
    print(f"  Input range: [{x_fp32.min():.4f}, {x_fp32.max():.4f}]")
    print(f"  FP32 output range: [{gelu_fp32.min():.4f}, {gelu_fp32.max():.4f}]")
    print(f"  FP16 output range: [{gelu_fp16.min():.4f}, {gelu_fp16.max():.4f}]")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  Relative error: {(diff / (gelu_fp32.abs() + 1e-6)).mean().item():.6f}")


@torch.no_grad()
def test_ffn1_step_by_step():
    """
    Step-by-step comparison of FFN1: PyTorch vs manual computation.
    
    Breaks down FFN1 computation into individual steps to analyze
    precision accumulation through matmul, bias add, and GELU.
    """
    print("\n[2] FFN1 Step-by-Step Analysis")
    print("-" * 80)
    
    device = get_device()
    model_path = "ckpts/bert-base-uncased"
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model = BertModel.from_pretrained(model_path).to(device).half()
    model.eval()
    
    layer = model.encoder.layer[0]
    dense1 = layer.intermediate.dense
    x = torch.randn(8, dense1.in_features, device=device, dtype=torch.float16)
    
    # PyTorch complete computation
    out_pytorch = dense1(x)
    
    # Step-by-step computation
    w = dense1.weight.detach().t().contiguous()
    b = dense1.bias.detach()
    
    # Step 1: Matmul (FP16)
    matmul_out = torch.matmul(x, w.half())
    print(f"\n  [Step 1] Matmul output range: [{matmul_out.min():.4f}, {matmul_out.max():.4f}]")
    
    # Step 2: Add bias (FP16)
    bias_out = matmul_out + b
    print(f"  [Step 2] After bias range: [{bias_out.min():.4f}, {bias_out.max():.4f}]")
    diff_bias = (bias_out - matmul_out).abs()
    print(f"          Bias contribution range: [{diff_bias.min():.6f}, {diff_bias.max():.6f}]")
    
    # Step 3: GELU (FP16)
    gelu_out = torch.nn.functional.gelu(bias_out)
    print(f"  [Step 3] After GELU range: [{gelu_out.min():.4f}, {gelu_out.max():.4f}]")
    diff_gelu = (gelu_out - bias_out).abs()
    print(f"          GELU change range: [{diff_gelu.min():.6f}, {diff_gelu.max():.6f}]")
    
    # Compare final output
    diff_final = (out_pytorch - gelu_out).abs()
    print(f"\n  Final vs PyTorch:")
    print(f"    Max error: {diff_final.max().item():.6f}")
    print(f"    Mean error: {diff_final.mean().item():.6f}")


def main():
    """Run all precision analysis tests."""
    print_section("GELU Precision Analysis")
    
    # Test GELU precision
    test_gelu_fp16_vs_fp32()
    
    # Test FFN1 step-by-step
    test_ffn1_step_by_step()
    
    print("\n" + "=" * 80)
    print("Precision analysis complete")
    print("=" * 80)


if __name__ == "__main__":
    main()
