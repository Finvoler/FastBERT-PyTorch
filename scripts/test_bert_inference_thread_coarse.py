#!/usr/bin/env python3
"""
BERT 推理验证 - 线程粗化 FFN (FP32)
测试线程粗化版本的 BERT 推理正确性
"""
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from transformers import BertTokenizer, BertModel
from custom_bert.layers import customize_bert

print("=" * 80)
print("BERT 推理验证 - 线程粗化 FFN (FP32)")
print("=" * 80)

# 配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "ckpts/bert-base-uncased"

print(f"\n设备: {device}")
print(f"模型路径: {model_path}")

# 加载原始模型
print("\n加载原始 BERT 模型...")
original_model = BertModel.from_pretrained(model_path)
original_model.to(device)
original_model.eval()

# 加载自定义模型（线程粗化）
print("加载自定义 BERT 模型（线程粗化）...")
custom_model = BertModel.from_pretrained(model_path)
custom_model.to(device)
custom_model.eval()

# 应用线程粗化 FFN 替换
print("\n应用线程粗化 FFN 替换...")
customize_bert(custom_model, verbose=True, use_thread_coarse=True)

# 测试配置
test_cases = [
    {
        "name": "小批次短序列",
        "batch_size": 2,
        "seq_len": 32
    },
    {
        "name": "中等批次中等序列",
        "batch_size": 8,
        "seq_len": 128
    },
    {
        "name": "大批次长序列",
        "batch_size": 16,
        "seq_len": 256
    },
    {
        "name": "BERT 典型 AG News",
        "batch_size": 128,
        "seq_len": 512
    }
]

# 设置随机种子以保证一致性
torch.manual_seed(42)

print("\n" + "=" * 80)
print("开始推理测试")
print("=" * 80)

all_passed = True

for i, test_case in enumerate(test_cases):
    batch_size = test_case["batch_size"]
    seq_len = test_case["seq_len"]
    name = test_case["name"]
    
    print(f"\n测试 {i+1}/{len(test_cases)}: {name}")
    print(f"  批次大小: {batch_size}, 序列长度: {seq_len}")
    
    # 创建测试输入（FP32）
    input_ids = torch.randint(0, 30000, (batch_size, seq_len), device=device)
    attention_mask = torch.ones(batch_size, seq_len, device=device)
    token_type_ids = torch.zeros(batch_size, seq_len, device=device, dtype=torch.long)
    
    # 原始模型推理
    print("  运行原始模型...")
    with torch.no_grad():
        original_output = original_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
    
    # 自定义模型推理
    print("  运行自定义模型（线程粗化）...")
    with torch.no_grad():
        custom_output = custom_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
    
    # 比较 last_hidden_state
    original_hidden = original_output.last_hidden_state
    custom_hidden = custom_output.last_hidden_state
    
    # 计算差异
    abs_diff = torch.abs(original_hidden - custom_hidden)
    max_abs_diff = abs_diff.max().item()
    mean_abs_diff = abs_diff.mean().item()
    median_abs_diff = abs_diff.median().item()
    
    # 相对差异（稳健版本）
    rel_diff = abs_diff / (torch.abs(original_hidden) + 1e-6)
    max_rel_diff = rel_diff.max().item()
    mean_rel_diff = rel_diff.mean().item()
    
    # 余弦相似度
    original_flat = original_hidden.view(-1)
    custom_flat = custom_hidden.view(-1)
    cosine_sim = torch.nn.functional.cosine_similarity(
        original_flat.unsqueeze(0),
        custom_flat.unsqueeze(0)
    ).item()
    
    print(f"\n  误差分析:")
    print(f"    最大绝对误差: {max_abs_diff:.6e}")
    print(f"    平均绝对误差: {mean_abs_diff:.6e}")
    print(f"    中位数绝对误差: {median_abs_diff:.6e}")
    print(f"    最大相对误差: {max_rel_diff:.6e}")
    print(f"    平均相对误差: {mean_rel_diff:.6e}")
    print(f"    余弦相似度: {cosine_sim:.8f}")
    
    # 判断是否通过
    passed = max_abs_diff < 1e-3 and cosine_sim > 0.9999
    
    if passed:
        print(f"  ✓ 测试通过")
    else:
        print(f"  ✗ 测试失败")
        all_passed = False
    
    # 额外检查：逐层比较（仅比较 FFN 部分）
    print(f"\n  逐层 FFN 差异:")
    with torch.no_grad():
        for layer_idx in range(min(3, len(original_model.encoder.layer))):
            # 原始层（intermediate 是 BertIntermediate，包含 dense + GELU）
            # 自定义层（intermediate 是 BertIntermediateThreadCoarse，已融合 GELU）
            ffn_input = torch.randn(batch_size * seq_len, 768, device=device, dtype=torch.float32)
            original_ffn_up = original_model.encoder.layer[layer_idx].intermediate(ffn_input)
            custom_ffn_up = custom_model.encoder.layer[layer_idx].intermediate(ffn_input)
            
            original_ffn_down = original_model.encoder.layer[layer_idx].output.dense(original_ffn_up)
            custom_ffn_down = custom_model.encoder.layer[layer_idx].output.dense(custom_ffn_up)
            
            up_diff = torch.abs(original_ffn_up - custom_ffn_up).max().item()
            down_diff = torch.abs(original_ffn_down - custom_ffn_down).max().item()
            print(f"    Layer {layer_idx} FFN Up 差异: {up_diff:.6e}")
            print(f"    Layer {layer_idx} FFN Down 差异: {down_diff:.6e}")

print("\n" + "=" * 80)
if all_passed:
    print("✓ 所有测试通过！线程粗化 BERT 推理验证成功。")
else:
    print("✗ 部分测试失败，请检查实现。")
print("=" * 80)

# 性能测试
print("\n" + "=" * 80)
print("性能对比测试")
print("=" * 80)

import time

# 预热
print("预热...")
test_input = {
    "input_ids": torch.randint(0, 30000, (16, 128), device=device),
    "attention_mask": torch.ones(16, 128, device=device),
    "token_type_ids": torch.zeros(16, 128, device=device, dtype=torch.long)
}

with torch.no_grad():
    for _ in range(3):
        _ = original_model(**test_input)
        _ = custom_model(**test_input)

if torch.cuda.is_available():
    torch.cuda.synchronize()

# 测试原始模型
print("\n测试原始模型性能...")
num_iters = 20
start_time = time.time()
with torch.no_grad():
    for _ in range(num_iters):
        _ = original_model(**test_input)
if torch.cuda.is_available():
    torch.cuda.synchronize()
original_time = (time.time() - start_time) / num_iters

# 测试自定义模型
print("测试线程粗化模型性能...")
start_time = time.time()
with torch.no_grad():
    for _ in range(num_iters):
        _ = custom_model(**test_input)
if torch.cuda.is_available():
    torch.cuda.synchronize()
custom_time = (time.time() - start_time) / num_iters

print(f"\n性能结果:")
print(f"  原始模型: {original_time*1000:.2f} ms/iter")
print(f"  线程粗化: {custom_time*1000:.2f} ms/iter")
print(f"  加速比: {original_time/custom_time:.2f}x")
print("=" * 80)

print("\n测试完成！")
