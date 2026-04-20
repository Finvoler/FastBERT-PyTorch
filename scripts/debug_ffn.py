#!/usr/bin/env python3
"""
调试 FFN 替换实现
"""
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from transformers import BertTokenizer, BertModel
from custom_bert.layers import customize_bert

# 加载模型
print("加载模型...")
model_path = "ckpts/bert-base-uncased"
device = torch.device("cuda")
tokenizer = BertTokenizer.from_pretrained(model_path)

original_model = BertModel.from_pretrained(model_path)
original_model.to(device)
original_model.eval()

custom_model = BertModel.from_pretrained(model_path)
custom_model.to(device)
custom_model.eval()

# 应用替换
print("\n应用 FFN 替换...")
customize_bert(custom_model, verbose=False)

# 检查第一层的详细信息
print("\n检查第一层 FFN...")
layer = original_model.encoder.layer[0]
print(f"原始 intermediate dense dtype: {layer.intermediate.dense.weight.dtype}")
print(f"原始 intermediate dense weight shape: {layer.intermediate.dense.weight.shape}")
print(f"原始 intermediate dense bias dtype: {layer.intermediate.dense.bias.dtype}")

custom_layer = custom_model.encoder.layer[0].intermediate.dense
print(f"自定义 intermediate dense weight shape: {custom_layer.weight.shape}")
print(f"自定义 intermediate dense weight dtype: {custom_layer.weight.dtype}")
print(f"自定义 intermediate dense bias dtype: {custom_layer.bias.dtype}")

# 测试单个 FFN 层
print("\n" + "="*80)
print("测试单个 FFN 层")
print("="*80)

# 创建测试输入
batch_size = 1
seq_len = 128
hidden_size = 768

# 生成随机输入
test_input = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32)
print(f"测试输入 shape: {test_input.shape}, dtype: {test_input.dtype}")

# 原始层推理
original_intermediate = layer.intermediate(test_input)
print(f"原始输出 shape: {original_intermediate.shape}, dtype: {original_intermediate.dtype}")
print(f"原始输出 范围: [{original_intermediate.min():.4f}, {original_intermediate.max():.4f}]")

# 自定义层推理
custom_intermediate = custom_layer(test_input)
print(f"自定义输出 shape: {custom_intermediate.shape}, dtype: {custom_intermediate.dtype}")
print(f"自定义输出 范围: [{custom_intermediate.min():.4f}, {custom_intermediate.max():.4f}]")

# 计算差异
diff = torch.abs(original_intermediate - custom_intermediate)
print(f"\n差异统计:")
print(f"  最大差异: {diff.max().item():.6f}")
print(f"  平均差异: {diff.mean().item():.6f}")
print(f"  中位数差异: {diff.median().item():.6f}")

# 检查是否是 dtype 问题
print(f"\n检查 dtype 转换:")
print(f"  原始输出转换为 half: {original_intermediate.half().dtype}")
print(f"  差异 (half): {torch.abs(original_intermediate.half() - custom_intermediate).max().item():.6f}")

# 测试完整的 encoder 层
print("\n" + "="*80)
print("测试完整的 encoder 层")
print("="*80)

# 创建完整的测试输入
test_input_full = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.float32)

# 原始层推理
original_output = layer(test_input_full)[0]
print(f"原始层输出 shape: {original_output.shape}, dtype: {original_output.dtype}")
print(f"原始层输出 范围: [{original_output.min():.4f}, {original_output.max():.4f}]")

# 自定义层推理
custom_output = custom_model.encoder.layer[0](test_input_full)[0]
print(f"自定义层输出 shape: {custom_output.shape}, dtype: {custom_output.dtype}")
print(f"自定义层输出 范围: [{custom_output.min():.4f}, {custom_output.max():.4f}]")

# 计算差异
diff_full = torch.abs(original_output - custom_output)
print(f"\n完整层差异统计:")
print(f"  最大差异: {diff_full.max().item():.6f}")
print(f"  平均差异: {diff_full.mean().item():.6f}")
print(f"  中位数差异: {diff_full.median().item():.6f}")

# 检查每个组件的差异
print("\n" + "="*80)
print("检查每个组件")
print("="*80)

# 手动计算原始路径
x = test_input_full
print(f"输入 shape: {x.shape}, dtype: {x.dtype}")

# Original FFN
original_ffn1 = layer.intermediate(x)
original_ffn2 = layer.output(original_ffn1)
print(f"原始 FFN1 输出: {original_ffn1.shape}, dtype: {original_ffn1.dtype}")
print(f"原始 FFN2 输出: {original_ffn2.shape}, dtype: {original_ffn2.dtype}")

# Custom FFN
custom_ffn1 = custom_model.encoder.layer[0].intermediate(x)
custom_ffn2 = custom_model.encoder.layer[0].output(custom_ffn1)
print(f"自定义 FFN1 输出: {custom_ffn1.shape}, dtype: {custom_ffn1.dtype}")
print(f"自定义 FFN2 输出: {custom_ffn2.shape}, dtype: {custom_ffn2.dtype}")

# 比较
print(f"\nFFN1 差异: {torch.abs(original_ffn1 - custom_ffn1).max().item():.6f}")
print(f"FFN2 差异: {torch.abs(original_ffn2 - custom_ffn2).max().item():.6f}")
