import torch
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.custom_layer import BertIntermediateWMMAGelu, BertOutputWMMALinear

@torch.no_grad()
def verify_double_gelu():
    """验证是否执行了两次 GELU"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    print("=" * 80)
    print("Double GELU Verification")
    print("=" * 80)
    
    # 原始层
    inter_orig = layer.intermediate.dense(x)
    inter_orig_gelu = torch.nn.functional.gelu(inter_orig)
    
    print(f"\n[Original dense + GELU]")
    print(f"  After dense: [{inter_orig.min():.6f}, {inter_orig.max():.6f}]")
    print(f"  After GELU: [{inter_orig_gelu.min():.6f}, {inter_orig_gelu.max():.6f}]")
    
    # 自定义层（包含 GELU）
    ffn1 = BertIntermediateWMMAGelu(layer.intermediate.dense)
    inter_custom = ffn1(x)
    
    print(f"\n[Custom layer (with GELU)]")
    print(f"  After layer: [{inter_custom.min():.6f}, {inter_custom.max():.6f}]")
    
    # 如果再执行一次 GELU
    inter_custom_double = torch.nn.functional.gelu(inter_custom)
    
    print(f"\n[Custom layer + another GELU]")
    print(f"  After double GELU: [{inter_custom_double.min():.6f}, {inter_custom_double.max():.6f}]")
    
    # 对比
    diff_single = (inter_orig_gelu - inter_custom).abs()
    diff_double = (inter_orig_gelu - inter_custom_double).abs()
    
    print(f"\n[Error Analysis]")
    print(f"  Single GELU error - Max: {diff_single.max().item():.6f}, Mean: {diff_single.mean().item():.6f}")
    print(f"  Double GELU error - Max: {diff_double.max().item():.6f}, Mean: {diff_double.mean().item():.6f}")
    
    # 测试在模型中的行为
    print("\n" + "=" * 80)
    print("Test in Model")
    print("=" * 80)
    
    model2 = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer2 = model2.encoder.layer[0]
    
    # 只替换 dense
    layer2.intermediate.dense = BertIntermediateWMMAGelu(layer2.intermediate.dense)
    
    # 调用 layer2.intermediate() 会执行 dense + GELU（dense内部） + GELU（BertIntermediate.forward）
    inter_in_model = layer2.intermediate(x)
    
    print(f"\n[Replace dense in model, call layer.intermediate()]")
    print(f"  Output range: [{inter_in_model.min():.6f}, {inter_in_model.max():.6f}]")
    
    diff_model = (inter_orig_gelu - inter_in_model).abs()
    print(f"  Error - Max: {diff_model.max().item():.6f}, Mean: {diff_model.mean().item():.6f}")
    
    print(f"\n[Conclusion]")
    if diff_model.max().item() > 0.1:
        print(f"  ✗ GELU IS executed twice!")
    else:
        print(f"  ✓ GELU is executed correctly")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    verify_double_gelu()
