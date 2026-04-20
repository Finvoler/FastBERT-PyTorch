import torch
from transformers import BertModel, BertTokenizer
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_pytorch_fp16_precision():
    """测试 PyTorch 模型在 FP16 模式下的精度"""
    # 创建两个相同的模型
    model_fp32 = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda()
    model_fp16 = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    
    model_fp32.eval()
    model_fp16.eval()
    
    # 创建测试输入
    tokenizer = BertTokenizer.from_pretrained("ckpts/bert-base-uncased")
    inputs = tokenizer(
        ["hello world", "this is a test", "wmma bert inference"],
        padding=True,
        return_tensors="pt"
    ).to("cuda")
    
    # 前向传播
    out_fp32 = model_fp32(**inputs).last_hidden_state
    out_fp16 = model_fp16(**inputs).last_hidden_state
    
    # 计算差异
    diff = (out_fp32 - out_fp16).abs()
    
    print(f"[PyTorch FP32 vs FP16]")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  Percentile 99: {diff.flatten().float().quantile(0.99).item():.6f}")

@torch.no_grad()
def test_single_layer_fp32_vs_fp16():
    """测试单个 FFN 层 FP32 vs FP16"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda()
    
    # 获取第一层的 FFN
    layer = model.encoder.layer[0]
    
    # 创建测试输入
    x_fp32 = torch.randn(8, 128, model.config.hidden_size, device="cuda", dtype=torch.float32)
    x_fp16 = x_fp32.half()
    
    # FP32 计算
    layer_fp32 = layer.eval()
    intermediate_fp32 = layer_fp32.intermediate.dense(x_fp32)
    output_fp32 = layer_fp32.output.dense(intermediate_fp32)
    
    # FP16 计算
    layer_fp16 = layer.eval().half()
    intermediate_fp16 = layer_fp16.intermediate.dense(x_fp16)
    output_fp16 = layer_fp16.output.dense(intermediate_fp16)
    
    # 对比 FFN1
    diff1 = (intermediate_fp32 - intermediate_fp16).abs()
    print(f"\n[FFN1 - FP32 vs FP16]")
    print(f"  Max error: {diff1.max().item():.6f}")
    print(f"  Mean error: {diff1.mean().item():.6f}")
    
    # 对比 FFN2
    diff2 = (output_fp32 - output_fp16).abs()
    print(f"\n[FFN2 - FP32 vs FP16]")
    print(f"  Max error: {diff2.max().item():.6f}")
    print(f"  Mean error: {diff2.mean().item():.6f}")

if __name__ == "__main__":
    print("=" * 60)
    print("PyTorch FP16 Precision Test")
    print("=" * 60)
    
    print("\n[1] Testing full model FP32 vs FP16...")
    test_pytorch_fp16_precision()
    
    print("\n[2] Testing single layer FP32 vs FP16...")
    test_single_layer_fp32_vs_fp16()
    
    print("\n" + "=" * 60)
