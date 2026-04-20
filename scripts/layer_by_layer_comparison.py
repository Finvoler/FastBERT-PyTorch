import torch
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.utils import replace_bert_ffn

@torch.no_grad()
def compare_layer_by_layer():
    """逐层对比原始模型和 WMMA 模型的输出"""
    model_path = "ckpts/bert-base-uncased"
    
    # 创建两个模型
    model_ref = BertModel.from_pretrained(model_path).cuda().half()
    model_wmma = BertModel.from_pretrained(model_path).cuda().half()
    replace_bert_ffn(model_wmma)
    
    # 测试输入
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    # 设置模型为评估模式
    model_ref.eval()
    model_wmma.eval()
    
    print("=" * 80)
    print("Layer-by-Layer Comparison")
    print("=" * 80)
    
    # 逐层对比
    hidden_ref = x.clone()
    hidden_wmma = x.clone()
    
    for layer_idx in range(model_ref.config.num_hidden_layers):
        layer_ref = model_ref.encoder.layer[layer_idx]
        layer_wmma = model_wmma.encoder.layer[layer_idx]
        
        # 通过完整的 layer（包含 attention + FFN）
        # 直接使用 model() 的 forward，让它自己处理 attention mask
        # 这里我们手动分步执行来定位问题
        
        # 方法：构建一个简化的测试，只对比 FFN 部分
        # 因为只有 FFN 被替换了
        
        # FFN 输入（使用各自的 attention 输出）
        att_ref = layer_ref.attention(hidden_ref, attention_mask=None)[0]
        att_wmma = layer_wmma.attention(hidden_wmma, attention_mask=None)[0]
        
        # FFN1 + FFN2（各自的 attention + 各自的 FFN）
        ffn_out_ref = layer_ref.output(layer_ref.intermediate(att_ref), att_ref)
        ffn_out_wmma = layer_wmma.output(layer_wmma.intermediate(att_wmma), att_wmma)
        
        diff = (ffn_out_ref - ffn_out_wmma).abs()
        print(f"\nLayer {layer_idx:2d}:")
        print(f"  FFN output range - Ref: [{ffn_out_ref.min():.4f}, {ffn_out_ref.max():.4f}]")
        print(f"  FFN output range - WMMA: [{ffn_out_wmma.min():.4f}, {ffn_out_wmma.max():.4f}]")
        print(f"  Max error: {diff.max().item():.6f}")
        print(f"  Mean error: {diff.mean().item():.6f}")
        print(f"  P99 error: {diff.flatten().float().quantile(0.99).item():.6f}")
        
        # 更新 hidden states
        hidden_ref = ffn_out_ref
        hidden_wmma = ffn_out_wmma
        
        # 检查误差是否超过阈值
        if diff.max().item() > 0.1:
            print(f"  ⚠️  Large error detected!")
    
    print("\n" + "=" * 80)

@torch.no_grad()
def compare_full_model():
    """对比完整模型的输出"""
    model_path = "ckpts/bert-base-uncased"
    
    model_ref = BertModel.from_pretrained(model_path).cuda().half()
    model_wmma = BertModel.from_pretrained(model_path).cuda().half()
    replace_bert_ffn(model_wmma)
    
    # 测试输入
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    model_ref.eval()
    model_wmma.eval()
    
    print("\n" + "=" * 80)
    print("Full Model Comparison")
    print("=" * 80)
    
    # 完整模型前向传播
    out_ref = model_ref(inputs_embeds=x)
    out_wmma = model_wmma(inputs_embeds=x)
    
    diff = (out_ref.last_hidden_state - out_wmma.last_hidden_state).abs()
    
    print(f"\nFinal hidden state comparison:")
    print(f"  Output range - Ref: [{out_ref.last_hidden_state.min():.4f}, {out_ref.last_hidden_state.max():.4f}]")
    print(f"  Output range - WMMA: [{out_wmma.last_hidden_state.min():.4f}, {out_wmma.last_hidden_state.max():.4f}]")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")
    print(f"  P99 error: {diff.flatten().float().quantile(0.99).item():.6f}")
    
    # 误差分布
    print(f"\nError distribution:")
    for threshold in [0.01, 0.1, 1.0, 5.0]:
        count = (diff < threshold).sum().item()
        percent = (diff < threshold).float().mean().item() * 100
        print(f"  < {threshold:5.2f}: {count:8d} ({percent:6.2f}%)")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("Layer-by-Layer Precision Analysis")
    print("=" * 80)
    
    compare_layer_by_layer()
    compare_full_model()
