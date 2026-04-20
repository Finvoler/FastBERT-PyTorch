import torch
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.custom_layer import BertIntermediateWMMAGelu, BertOutputWMMALinear

@torch.no_grad()
def compare_custom_classes():
    """对比自定义类和原始类的输出"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    print("=" * 80)
    print("Custom Classes vs Original Comparison")
    print("=" * 80)
    
    # 方法 1: 使用原始层
    print("\n[Method 1: Original layer]")
    inter_orig = layer.intermediate(x)
    print(f"  Intermediate output range: [{inter_orig.min():.6f}, {inter_orig.max():.6f}]")
    
    out_orig = layer.output(inter_orig, x)
    print(f"  Final output range: [{out_orig.min():.6f}, {out_orig.max():.6f}]")
    
    # 方法 2: 使用自定义层，分别调用
    print("\n[Method 2: Custom layers - separate calls]")
    ffn1 = BertIntermediateWMMAGelu(layer.intermediate.dense)
    inter_custom = ffn1(x)
    print(f"  Intermediate output range: [{inter_custom.min():.6f}, {inter_custom.max():.6f}]")
    
    ffn2 = BertOutputWMMALinear(layer.output.dense)
    out_custom1 = ffn2(inter_custom)
    out_custom1 = layer.output.dropout(out_custom1)
    out_custom1 = layer.output.LayerNorm(out_custom1 + x)
    print(f"  Final output range: [{out_custom1.min():.6f}, {out_custom1.max():.6f}]")
    
    # 方法 3: 修改模型中的层
    print("\n[Method 3: Custom layers - replace in model]")
    model2 = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer2 = model2.encoder.layer[0]
    
    layer2.intermediate.dense = BertIntermediateWMMAGelu(layer2.intermediate.dense)
    layer2.output.dense = BertOutputWMMALinear(layer2.output.dense)
    
    inter_custom2 = layer2.intermediate(x)
    print(f"  Intermediate output range: [{inter_custom2.min():.6f}, {inter_custom2.max():.6f}]")
    
    out_custom2 = layer2.output(inter_custom2, x)
    print(f"  Final output range: [{out_custom2.min():.6f}, {out_custom2.max():.6f}]")
    
    # 对比
    print("\n" + "=" * 80)
    print("Error Analysis")
    print("=" * 80)
    
    inter_diff = (inter_orig - inter_custom).abs()
    print(f"\n[Method 2 vs Method 1]")
    print(f"  Intermediate error - Max: {inter_diff.max().item():.6f}, Mean: {inter_diff.mean().item():.6f}")
    
    out_diff = (out_orig - out_custom1).abs()
    print(f"  Final error - Max: {out_diff.max().item():.6f}, Mean: {out_diff.mean().item():.6f}")
    
    inter_diff2 = (inter_orig - inter_custom2).abs()
    print(f"\n[Method 3 vs Method 1]")
    print(f"  Intermediate error - Max: {inter_diff2.max().item():.6f}, Mean: {inter_diff2.mean().item():.6f}")
    
    out_diff2 = (out_orig - out_custom2).abs()
    print(f"  Final error - Max: {out_diff2.max().item():.6f}, Mean: {out_diff2.mean().item():.6f}")
    
    inter_diff12 = (inter_custom - inter_custom2).abs()
    print(f"\n[Method 2 vs Method 3]")
    print(f"  Intermediate error - Max: {inter_diff12.max().item():.6f}, Mean: {inter_diff12.mean().item():.6f}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    compare_custom_classes()
