import torch
import torch.nn as nn
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_bert_intermediate():
    """检查 BERT intermediate 是否自动包含 GELU"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(8, 128, layer.intermediate.dense.in_features, device="cuda", dtype=torch.float16)
    
    # 方法 1: 调用 layer.intermediate
    out1 = layer.intermediate(x)
    
    # 方法 2: 只调用 dense
    out2 = layer.intermediate.dense(x)
    
    # 方法 3: dense + 显式 GELU
    out3 = layer.intermediate.dense(x)
    out3 = torch.nn.functional.gelu(out3)
    
    # 对比
    diff1_2 = (out1 - out2).abs()
    diff1_3 = (out1 - out3).abs()
    
    print(f"[BERT Intermediate Layer]")
    print(f"  layer.intermediate(x) range: [{out1.min():.4f}, {out1.max():.4f}]")
    print(f"  layer.intermediate.dense(x) range: [{out2.min():.4f}, {out2.max():.4f}]")
    print(f"  dense + GELU range: [{out3.min():.4f}, {out3.max():.4f}]")
    print(f"\n  Is intermediate == dense? {diff1_2.max().item() < 1e-6}")
    print(f"  Is intermediate == dense+GELU? {diff1_3.max().item() < 1e-6}")

@torch.no_grad()
def test_linear_layer():
    """测试普通 Linear 层"""
    linear = nn.Linear(768, 3072, bias=True).cuda().half()
    x = torch.randn(8, 128, 768, device="cuda", dtype=torch.float16)
    
    out1 = linear(x)
    out2 = torch.matmul(x, linear.weight.t().contiguous()) + linear.bias
    out3 = torch.nn.functional.gelu(out2)
    
    diff1_2 = (out1 - out2).abs()
    diff1_3 = (out1 - out3).abs()
    
    print(f"\n[Plain Linear Layer]")
    print(f"  linear(x) range: [{out1.min():.4f}, {out1.max():.4f}]")
    print(f"  matmul+bias range: [{out2.min():.4f}, {out2.max():.4f}]")
    print(f"  + GELU range: [{out3.min():.4f}, {out3.max():.4f}]")
    print(f"\n  Is linear == matmul+bias? {diff1_2.max().item() < 1e-6}")
    print(f"  Is linear == matmul+bias+GELU? {diff1_3.max().item() < 1e-6}")

if __name__ == "__main__":
    print("=" * 60)
    print("Checking if Linear contains GELU")
    print("=" * 60)
    
    print("\n[1] Testing BERT intermediate layer...")
    test_bert_intermediate()
    
    print("\n[2] Testing plain Linear layer...")
    test_linear_layer()
    
    print("\n" + "=" * 60)
