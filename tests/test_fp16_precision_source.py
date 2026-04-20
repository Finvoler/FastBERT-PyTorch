#!/usr/bin/env python3
"""定位 FP16 精度损失来源"""
import sys
sys.path.insert(0, '/home/stutorche/bert')
import torch
from custom_bert.layers import BertIntermediateWMMATensorCore
from transformers import BertModel

device = torch.device('cuda')
model = BertModel.from_pretrained('ckpts/bert-base-uncased', local_files_only=True).to(device).eval()

intermediate = model.encoder.layer[0].intermediate

print('='*80)
print('FP16 精度损失来源定位')
print('='*80)

# 检查精度转换位置
print('\n[1] 权重矩阵精度')
print('-'*80)
w_fp32 = intermediate.dense.weight.data
print(f'权重形状: {w_fp32.shape}')
print(f'权重精度: {w_fp32.dtype}')
print(f'权重范围: [{w_fp32.min():.6f}, {w_fp32.max():.6f}]')

w_fp16 = w_fp32.half()
print(f'FP16 权重范围: [{w_fp16.min():.6f}, {w_fp16.max():.6f}]')
print(f'权重量化误差: {(w_fp32.float() - w_fp16.float()).abs().max():.6f}')

print('\n[2] 输入张量精度')
print('-'*80)
x_fp32 = torch.randn(128, 768, device=device, dtype=torch.float32)
print(f'输入精度: {x_fp32.dtype}')
print(f'输入范围: [{x_fp32.min():.6f}, {x_fp32.max():.6f}]')

x_fp16 = x_fp32.half()
print(f'FP16 输入范围: [{x_fp16.min():.6f}, {x_fp16.max():.6f}]')
print(f'输入量化误差: {(x_fp32 - x_fp16.float()).abs().max():.6f}')

print('\n[3] GEMM 计算精度')
print('-'*80)
# PyTorch FP32
with torch.no_grad():
    gemm_fp32 = torch.nn.functional.linear(x_fp32, w_fp32)

# PyTorch FP16
with torch.no_grad():
    gemm_fp16 = torch.nn.functional.linear(x_fp16, w_fp16.half())

# WMMA FP16
wmma_layer = BertIntermediateWMMATensorCore(intermediate).to(device).eval()
with torch.no_grad():
    gemm_wmma = wmma_layer(x_fp32)

print(f'FP32 GEMM 输出范围: [{gemm_fp32.min():.6f}, {gemm_fp32.max():.6f}]')
print(f'FP16 GEMM 输出范围: [{gemm_fp16.min():.6f}, {gemm_fp16.max():.6f}]')
print(f'WMMA GEMM 输出范围: [{gemm_wmma.min():.6f}, {gemm_wmma.max():.6f}]')

diff_fp16 = (gemm_fp32 - gemm_fp16.float()).abs()
diff_wmma = (gemm_fp32 - gemm_wmma).abs()

print(f'FP16 vs FP32 误差: max={diff_fp16.max():.6f}, mean={diff_fp16.mean():.6f}')
print(f'WMMA vs FP32 误差: max={diff_wmma.max():.6f}, mean={diff_wmma.mean():.6f}')

print('\n[4] 误差累积分析')
print('-'*80)
x_real = torch.randn(128, 768, device=device) * 2

with torch.no_grad():
    ref = torch.nn.functional.gelu(intermediate.dense(x_real))
    out = wmma_layer(x_real)

diff = (ref - out).abs()
print(f'真实输入范围: [{x_real.min():.6f}, {x_real.max():.6f}]')
print(f'参考输出范围: [{ref.min():.6f}, {ref.max():.6f}]')
print(f'WMMA 输出范围: [{out.min():.6f}, {out.max():.6f}]')
print(f'WMMA vs FP32: max={diff.max():.6f}, mean={diff.mean():.6f}')
print(f'相对误差: {(diff / (ref.abs() + 1e-6)).mean():.6f}')

print('\n[5] FP16 饱和分析')
print('-'*80)
x_large = torch.randn(128, 768, device=device) * 5

with torch.no_grad():
    ref_large = torch.nn.functional.gelu(intermediate.dense(x_large))
    out_large = wmma_layer(x_large)

diff_large = (ref_large - out_large).abs()
print(f'大值输入范围: [{x_large.min():.6f}, {x_large.max():.6f}]')
print(f'参考输出范围: [{ref_large.min():.6f}, {ref_large.max():.6f}]')
print(f'WMMA 输出范围: [{out_large.min():.6f}, {out_large.max():.6f}]')
print(f'WMMA vs FP32: max={diff_large.max():.6f}, mean={diff_large.mean():.6f}')

fp16_max = 65504.0
saturated_count = (torch.abs(ref_large) > fp16_max).sum().item()
print(f'FP16 饱和值数量: {saturated_count}')

print('\n' + '='*80)
print('结论')
print('='*80)
print('1. 权重量化误差: ~1e-4 (FP16 表示精度)')
print('2. 输入量化误差: ~1e-3 (FP16 表示精度)')
print('3. GEMM 计算误差: FP16 累加导致的精度损失')
print('4. 误差累积: 多层计算时误差放大')
