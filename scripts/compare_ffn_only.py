import torch
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.utils import replace_bert_ffn

@torch.no_grad()
def test_ffn_only():
    """只测试 FFN 层的精度（跳过 attention）"""
    model_path = "ckpts/bert-base-uncased"
    
    model_ref = BertModel.from_pretrained(model_path).cuda().half()
    model_wmma = BertModel.from_pretrained(model_path).cuda().half()
    replace_bert_ffn(model_wmma)
    
    # 测试数据
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    # 只测试 intermediate 和 output (FFN 部分)
    layer_ref = model_ref.encoder.layer[0]
    layer_wmma = model_wmma.encoder.layer[0]
    
    # FFN1 + FFN2 (output 需要 hidden_states 和 input_tensor 用于 skip connection)
    intermediate_ref = layer_ref.intermediate(x)
    intermediate_wmma = layer_wmma.intermediate(x)
    out_ref = layer_ref.output(intermediate_ref, x)
    out_wmma = layer_wmma.output(intermediate_wmma, x)
    
    diff = (out_ref - out_wmma).abs()
    print(f"[FFN Only (Intermediate + Output)]")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")

if __name__ == "__main__":
    print("=" * 60)
    print("FFN Only Comparison")
    print("=" * 60)
    
    print("\nTesting FFN layers only...")
    test_ffn_only()
    
    print("\n" + "=" * 60)
