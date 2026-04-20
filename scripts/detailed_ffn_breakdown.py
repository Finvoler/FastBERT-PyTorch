import torch
import bert_gemm
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.custom_bert.layers.custom_layer import BertIntermediateWMMAGelu, BertOutputWMMALinear

@torch.no_grad()
def detailed_ffn_comparison():
    """详细分解 FFN 的每个步骤"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(2, 16, 768, device="cuda", dtype=torch.float16)
    
    # 使用原始 attention（两者相同）
    attention_output = layer.attention(x, attention_mask=None)[0]
    
    print("=" * 80)
    print("Detailed FFN Breakdown - Layer 0")
    print("=" * 80)
    
    print(f"\n[Input] Attention output range: [{attention_output.min():.4f}, {attention_output.max():.4f}]")
    
    # ===== FFN1 =====
    print("\n" + "=" * 80)
    print("FFN1: 768 -> 3072 (with GELU)")
    print("=" * 80)
    
    # Reference
    intermediate_ref = layer.intermediate.dense(attention_output)
    intermediate_ref_after_gelu = torch.nn.functional.gelu(intermediate_ref)
    
    print(f"\n[Reference]")
    print(f"  After dense: [{intermediate_ref.min():.4f}, {intermediate_ref.max():.4f}]")
    print(f"  After GELU: [{intermediate_ref_after_gelu.min():.4f}, {intermediate_ref_after_gelu.max():.4f}]")
    
    # Custom
    dense1_custom = BertIntermediateWMMAGelu(layer.intermediate.dense)
    intermediate_custom = dense1_custom(attention_output)
    
    print(f"\n[Custom]")
    print(f"  Final output: [{intermediate_custom.min():.4f}, {intermediate_custom.max():.4f}]")
    
    # 对比
    diff_ffn1 = (intermediate_ref_after_gelu - intermediate_custom).abs()
    print(f"\n[FFN1 Error]")
    print(f"  Max error: {diff_ffn1.max().item():.6f}")
    print(f"  Mean error: {diff_ffn1.mean().item():.6f}")
    
    # ===== FFN2 =====
    print("\n" + "=" * 80)
    print("FFN2: 3072 -> 768 (dense + LayerNorm + skip)")
    print("=" * 80)
    
    # Reference
    dense_out_ref = layer.output.dense(intermediate_ref_after_gelu)
    dense_out_ref = layer.output.dropout(dense_out_ref)
    final_ref = layer.output.LayerNorm(dense_out_ref + attention_output)
    
    print(f"\n[Reference]")
    print(f"  Dense output: [{layer.output.dense(intermediate_ref_after_gelu).min():.4f}, {layer.output.dense(intermediate_ref_after_gelu).max():.4f}]")
    print(f"  After dropout: [{dense_out_ref.min():.4f}, {dense_out_ref.max():.4f}]")
    print(f"  Skip add (dense + attention): [{(dense_out_ref + attention_output).min():.4f}, {(dense_out_ref + attention_output).max():.4f}]")
    print(f"  After LayerNorm: [{final_ref.min():.4f}, {final_ref.max():.4f}]")
    
    # Custom
    dense2_custom = BertOutputWMMALinear(layer.output.dense)
    dense_out_custom = dense2_custom(intermediate_custom)
    dense_out_custom = layer.output.dropout(dense_out_custom)
    final_custom = layer.output.LayerNorm(dense_out_custom + attention_output)
    
    print(f"\n[Custom]")
    print(f"  Dense output: [{dense2_custom(intermediate_custom).min():.4f}, {dense2_custom(intermediate_custom).max():.4f}]")
    print(f"  After dropout: [{dense_out_custom.min():.4f}, {dense_out_custom.max():.4f}]")
    print(f"  Skip add (dense + attention): [{(dense_out_custom + attention_output).min():.4f}, {(dense_out_custom + attention_output).max():.4f}]")
    print(f"  After LayerNorm: [{final_custom.min():.4f}, {final_custom.max():.4f}]")
    
    # 对比 dense 输出
    dense_only_ref = layer.output.dense(intermediate_ref_after_gelu)
    dense_only_custom = dense2_custom(intermediate_custom)
    diff_dense = (dense_only_ref - dense_only_custom).abs()
    print(f"\n[FFN2 Dense Only Error]")
    print(f"  Max error: {diff_dense.max().item():.6f}")
    print(f"  Mean error: {diff_dense.mean().item():.6f}")
    
    # 对比 skip add
    skip_ref = dense_only_ref + attention_output
    skip_custom = dense_only_custom + attention_output
    diff_skip = (skip_ref - skip_custom).abs()
    print(f"\n[Skip Add Error]")
    print(f"  Max error: {diff_skip.max().item():.6f}")
    print(f"  Mean error: {diff_skip.mean().item():.6f}")
    
    # 对比 LayerNorm
    ln_ref = layer.output.LayerNorm(skip_ref)
    ln_custom = layer.output.LayerNorm(skip_custom)
    diff_ln = (ln_ref - ln_custom).abs()
    print(f"\n[LayerNorm Error]")
    print(f"  Max error: {diff_ln.max().item():.6f}")
    print(f"  Mean error: {diff_ln.mean().item():.6f}")
    
    # 最终对比
    diff_final = (final_ref - final_custom).abs()
    print(f"\n[Final Layer Output Error]")
    print(f"  Max error: {diff_final.max().item():.6f}")
    print(f"  Mean error: {diff_final.mean().item():.6f}")
    print(f"  P99 error: {diff_final.flatten().float().quantile(0.99).item():.6f}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    detailed_ffn_comparison()
