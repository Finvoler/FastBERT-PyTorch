"""
自定义 BERT 层模块

提供基于 CUDA 优化的 BERT FFN 层实现。
"""
from .custom_layer import (
    BertIntermediateWMMAGelu,
    BertIntermediateWMMA,
    BertIntermediateThreadCoarse,
    BertOutputDenseThreadCoarse,
    BertIntermediateThreadCoarseDoubleBuffer,
    BertOutputDenseThreadCoarseDoubleBuffer,
    BertIntermediateWMMATensorCore,
    BertOutputDenseWMMATensorCore,
    BertOutputWMMALinear,
    BaseWMMA
)
from .utils import customize_bert, customize_bert_wmma_a100, replace_bert_ffn

__all__ = [
    'BertIntermediateWMMAGelu',
    'BertIntermediateWMMA',
    'BertIntermediateThreadCoarse',
    'BertOutputDenseThreadCoarse',
    'BertIntermediateThreadCoarseDoubleBuffer',
    'BertOutputDenseThreadCoarseDoubleBuffer',
    'BertIntermediateWMMATensorCore',
    'BertOutputDenseWMMATensorCore',
    'BertOutputWMMALinear',
    'BaseWMMA',
    'customize_bert',
    'customize_bert_wmma_a100',
    'replace_bert_ffn'
]
