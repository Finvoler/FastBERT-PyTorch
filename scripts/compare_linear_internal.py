import torch
import torch.nn as nn
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_linear_accumulation():
    """测试 PyTorch Linear 是否使用 FP32 累积器"""
    # 创建 Linear 层
    linear = nn.Linear(768, 3072, bias=True).cuda().half()
    linear.eval()
    
    x = torch.randn(8, 768, device="cuda", dtype=torch.float16)
    
    # 方法 1: 直接调用 Linear
    out1 = linear(x)
    
    # 方法 2: 手动计算 (FP16)
    w = linear.weight.t().contiguous().half()
    b = linear.bias.half()
    out2 = torch.matmul(x, w) + b
    
    # 方法 3: 手动计算 (FP32 累积)
    w_fp32 = linear.weight.t().contiguous()
    b_fp32 = linear.bias
    out3 = torch.matmul(x, w_fp32).float() + b_fp32.float()
    out3 = out3.half()
    
    # 对比
    diff1_2 = (out1 - out2).abs()
    diff1_3 = (out1 - out3).abs()
    
    print(f"[Linear Accumulation Test]")
    print(f"  Output range: [{out1.min():.4f}, {out1.max():.4f}]")
    print(f"  Direct vs FP16 manual - Max error: {diff1_2.max().item():.8f}")
    print(f"  Direct vs FP32 manual - Max error: {diff1_3.max().item():.8f}")

@torch.no_grad()
def test_pytorch_linear_with_gelu():
    """测试 PyTorch Linear + GELU 的组合"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(8, layer.intermediate.dense.in_features, device="cuda", dtype=torch.float16)
    
    # 方法 1: PyTorch 原生
    out1 = layer.intermediate.dense(x)
    out1 = torch.nn.functional.gelu(out1)
    
    # 方法 2: 手动分离 (FP16)
    w = layer.intermediate.dense.weight.t().contiguous().half()
    b = layer.intermediate.dense.bias.half()
    out2 = torch.matmul(x, w)
    out2 = out2 + b
    out2 = torch.nn.functional.gelu(out2)
    
    # 方法 3: 手动分离 (FP32 累积)
    w_fp32 = layer.intermediate.dense.weight.t().contiguous()
    b_fp32 = layer.intermediate.dense.bias
    out3 = torch.matmul(x, w_fp32)
    out3 = out3.float() + b_fp32.float()
    out3 = out3.half()
    out3 = torch.nn.functional.gelu(out3)
    
    # 对比
    diff1_2 = (out1 - out2).abs()
    diff1_3 = (out1 - out3).abs()
    
    print(f"\n[PyTorch Linear + GELU]")
    print(f"  Output range: [{out1.min():.4f}, {out1.max():.4f}]")
    print(f"  Native vs FP16 manual - Max error: {diff1_2.max().item():.6f}")
    print(f"  Native vs FP32 manual - Max error: {diff1_3.max().item():.6f}")

if __name__ == "__main__":
    print("=" * 60)
    print("PyTorch Linear Internal Implementation")
    print("=" * 60)
    
    print("\n[1] Testing Linear accumulation...")
    test_linear_accumulation()
    
    print("\n[2] Testing Linear + GELU...")
    test_pytorch_linear_with_gelu()
    
    print("\n" + "=" * 60)
