import torch
from transformers import BertModel, BertTokenizer
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.custom_layer import BertIntermediateWMMAGelu, BertOutputWMMALinear

@torch.no_grad()
def test_single_layer():
    """测试单个 FFN 层的精度"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda()
    
    # 获取第一层的 FFN
    layer = model.encoder.layer[0]
    
    # 创建测试输入
    x = torch.randn(8, 128, model.config.hidden_size, device="cuda", dtype=torch.float16)
    
    # 原始 FP16 模型 - 注意：intermediate 层内部包含 GELU
    model_ref = model.eval().half()
    intermediate_ref = layer.intermediate(x)  # 包含 GELU
    output_ref = layer.output.dense(intermediate_ref)
    
    # 使用自定义层
    model_wmma = model.eval()
    layer_wmma = model_wmma.encoder.layer[0]
    
    # 创建自定义层实例
    ffn1_custom = BertIntermediateWMMAGelu(layer_wmma.intermediate.dense)
    ffn2_custom = BertOutputWMMALinear(layer_wmma.output.dense)
    
    # 直接使用自定义层（不通过 layer.intermediate，避免重复 GELU）
    intermediate_wmma = ffn1_custom(x)  # 自定义层已包含 GELU
    output_wmma = ffn2_custom(intermediate_wmma)
    
    # 对比 FFN1
    diff1 = (intermediate_ref - intermediate_wmma).abs()
    print(f"\n[FFN1] Max error: {diff1.max().item():.6f}")
    print(f"[FFN1] Mean error: {diff1.mean().item():.6f}")
    print(f"[FFN1] Percentile 99: {diff1.flatten().float().quantile(0.99).item():.6f}")
    
    # 对比 FFN2
    diff2 = (output_ref - output_wmma).abs()
    print(f"\n[FFN2] Max error: {diff2.max().item():.6f}")
    print(f"[FFN2] Mean error: {diff2.mean().item():.6f}")
    print(f"[FFN2] Percentile 99: {diff2.flatten().float().quantile(0.99).item():.6f}")
    
    # 统计分布
    print(f"\n[FFN1] Error distribution:")
    print(f"  < 0.1: {(diff1 < 0.1).sum().item()} ({(diff1 < 0.1).float().mean().item()*100:.2f}%)")
    print(f"  < 1.0: {(diff1 < 1.0).sum().item()} ({(diff1 < 1.0).float().mean().item()*100:.2f}%)")
    
    print(f"\n[FFN2] Error distribution:")
    print(f"  < 0.1: {(diff2 < 0.1).sum().item()} ({(diff2 < 0.1).float().mean().item()*100:.2f}%)")
    print(f"  < 1.0: {(diff2 < 1.0).sum().item()} ({(diff2 < 1.0).float().mean().item()*100:.2f}%)")

@torch.no_grad()
def test_weight_precision():
    """测试权重转换前后的精度损失"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda()
    layer = model.encoder.layer[0]
    
    # 原始 FP32 权重
    w_fp32 = layer.intermediate.dense.weight.data
    b_fp32 = layer.intermediate.dense.bias.data
    
    # 转换为 FP16 再转回 FP32
    w_fp16_fp32 = w_fp32.half().float()
    b_fp16_fp32 = b_fp32.half().float()
    
    diff_w = (w_fp32 - w_fp16_fp32).abs()
    diff_b = (b_fp32 - b_fp16_fp32).abs()
    
    print(f"\n[Weight] Max error: {diff_w.max().item():.8f}")
    print(f"[Weight] Mean error: {diff_w.mean().item():.8f}")
    print(f"[Bias] Max error: {diff_b.max().item():.8f}")
    print(f"[Bias] Mean error: {diff_b.mean().item():.8f}")

if __name__ == "__main__":
    print("=" * 60)
    print("Precision Debugging")
    print("=" * 60)
    
    print("\n[1] Testing weight precision loss from FP32->FP16...")
    test_weight_precision()
    
    print("\n[2] Testing single FFN layer precision...")
    test_single_layer()
    
    print("\n" + "=" * 60)
