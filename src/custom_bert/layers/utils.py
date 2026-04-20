"""
BERT 模型定制工具

提供将标准 BERT 模型的 FFN 层替换为优化 CUDA 实现的工具函数。

注意：
- BertIntermediate Layer 在 forward 中执行 dense 和 gelu
- 如果使用融合了 GELU 的 kernel，不应仅替换 dense 层，否则会执行两次 GELU
- BertOutput Layer 在 forward 中使用 skip connection 和 layernorm
  因此如果只实现 gemm，可以只替换其 dense(nn.linear) 层
"""
from typing import Optional

import torch
import torch.nn as nn

from .custom_layer import (
    BertIntermediateWMMA,
    BertIntermediateThreadCoarse,
    BertOutputDenseThreadCoarse,
    BertIntermediateThreadCoarseDoubleBuffer,
    BertOutputDenseThreadCoarseDoubleBuffer,
    BertIntermediateWMMATensorCore,
    BertOutputDenseWMMATensorCore
)


def customize_bert(
    model: nn.Module,
    verbose: bool = True,
    use_thread_coarse: bool = False,
    use_double_buffer: bool = False,
    use_wmma_tensor_core: bool = False
) -> nn.Module:
    """替换 BERT 模型中的 FFN 层为优化的 CUDA 实现。

    Args:
        model: HuggingFace BertModel 实例
        verbose: 是否打印替换日志
        use_thread_coarse: 是否使用线程粗化版本（非 Tensor Core）。
            默认 False
        use_double_buffer: 是否使用线程粗化+Double Buffering版本（非 Tensor Core）。
            默认 False
        use_wmma_tensor_core: 是否使用 WMMA Tensor Core 版本（FP16 计算）。
            默认 False

        优先级：use_wmma_tensor_core > use_double_buffer > use_thread_coarse > 默认 WMMA

    Returns:
        修改后的模型（原地修改）
    """
    replaced_count = 0

    # 确定使用的方法
    if use_wmma_tensor_core:
        method_name = "WMMA Tensor Core (FP16)"
        IntermediateClass = BertIntermediateWMMATensorCore
        OutputDenseClass = BertOutputDenseWMMATensorCore
    elif use_double_buffer:
        method_name = "Thread Coarsening + Double Buffering (FP32)"
        IntermediateClass = BertIntermediateThreadCoarseDoubleBuffer
        OutputDenseClass = BertOutputDenseThreadCoarseDoubleBuffer
    elif use_thread_coarse:
        method_name = "Thread Coarsening (FP32)"
        IntermediateClass = BertIntermediateThreadCoarse
        OutputDenseClass = BertOutputDenseThreadCoarse
    else:
        method_name = "WMMA (FP16)"
        IntermediateClass = BertIntermediateWMMA
        OutputDenseClass = BertOutputDenseThreadCoarse

    for layer_idx, layer in enumerate(model.encoder.layer):
        # 获取原始层信息
        ffn1_orig = layer.intermediate.dense
        ffn2_orig = layer.output.dense

        # FFN 1 (intermediate) - 使用完全替换避免双重 GELU
        if use_wmma_tensor_core or use_double_buffer or use_thread_coarse:
            # 完全替换 BertIntermediate 模块（包含 GELU 融合）
            layer.intermediate = IntermediateClass(layer.intermediate)
        else:
            # 默认 WMMA: 仅替换 dense，让 BertIntermediate.forward() 执行 GELU
            layer.intermediate.dense = IntermediateClass(ffn1_orig)

        if verbose:
            _print_layer_replacement(
                layer_idx=layer_idx,
                layer_type="intermediate",
                in_features=ffn1_orig.in_features,
                out_features=ffn1_orig.out_features,
                method_name=method_name,
                with_gelu=True
            )
        replaced_count += 1

        # FFN 2 (output) - 仅替换 dense，保留 dropout、LayerNorm、residual
        layer.output.dense = OutputDenseClass(ffn2_orig)
        if verbose:
            _print_layer_replacement(
                layer_idx=layer_idx,
                layer_type="output.dense",
                in_features=ffn2_orig.in_features,
                out_features=ffn2_orig.out_features,
                method_name=method_name,
                with_gelu=False
            )
        replaced_count += 1

    if verbose:
        print(f"\nTotal layers replaced: {replaced_count}")
        print(f"FFN replacement completed successfully! Method: {method_name}")

    return model


def replace_bert_ffn(model: nn.Module, verbose: bool = True) -> nn.Module:
    """Backward-compatible alias for the original WMMA replacement path."""
    return customize_bert(model, verbose=verbose)


def customize_bert_wmma_a100(model: nn.Module, verbose: bool = True) -> nn.Module:
    """Backward-compatible alias for Tensor Core based replacement."""
    return customize_bert(model, verbose=verbose, use_wmma_tensor_core=True)


def _print_layer_replacement(
    layer_idx: int,
    layer_type: str,
    in_features: int,
    out_features: int,
    method_name: str,
    with_gelu: bool
) -> None:
    """打印层替换信息。
    
    Args:
        layer_idx: 层索引
        layer_type: 层类型名称
        in_features: 输入特征维度
        out_features: 输出特征维度
        method_name: 优化方法名称
        with_gelu: 是否包含 GELU 激活
    """
    gelu_str = " + GELU" if with_gelu else ""
    print(f"[Layer {layer_idx}] Replaced {layer_type}: "
          f"{in_features} -> {out_features} "
          f"({method_name}{gelu_str})")
