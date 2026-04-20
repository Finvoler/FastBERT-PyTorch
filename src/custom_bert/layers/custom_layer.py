"""
自定义 BERT 层实现

提供基于 CUDA 优化的 BERT FFN 层，包括：
- WMMA (Warp Matrix Multiply-Accumulate) Tensor Core 实现
- 线程粗化 (Thread Coarsening) 实现
"""
import importlib
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn


# 确保导入的是根目录的模块
bert_module_path = os.path.join(os.path.dirname(__file__), '..', '..')
if bert_module_path not in sys.path:
    sys.path.insert(0, bert_module_path)


def _load_extension(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _require_extension(module, module_name: str):
    if module is None:
        raise RuntimeError(
            f"CUDA extension '{module_name}' is not installed. "
            f"Build it from submodule/{module_name}/ with `python setup.py build` "
            f"and `python setup.py install` before using this backend."
        )
    return module


bert_gemm = _load_extension('bert_gemm')
bert_gemm_thread_coarse = _load_extension('bert_gemm_thread_coarse')
bert_gemm_thread_coarse_double_buffer = _load_extension('bert_gemm_thread_coarse_double_buffer')
bert_gemm_wmma = _load_extension('bert_gemm_wmma')


# 常量定义
PADDING_SIZE = 16


def pad_to_16(x: int) -> int:
    """将数值填充到 16 的倍数。
    
    Args:
        x: 原始数值
        
    Returns:
        填充后的数值
    """
    return (PADDING_SIZE - x % PADDING_SIZE) % PADDING_SIZE


def pad_weight_2d(w: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    """将权重矩阵填充到 16 的倍数维度。
    
    Args:
        w: 权重张量，形状为 [K, N] (已转置)
        
    Returns:
        Tuple containing:
        - 填充后的权重张量
        - 原始 K 维度
        - 原始 N 维度
    """
    K, N = w.shape
    K_pad = pad_to_16(K)
    N_pad = pad_to_16(N)

    if K_pad == 0 and N_pad == 0:
        return w, K, N

    w_pad = torch.zeros(
        (K + K_pad, N + N_pad),
        device=w.device,
        dtype=w.dtype
    )
    w_pad[:K, :N] = w
    return w_pad, K, N


class BaseWMMA(nn.Module):
    """WMMA 基类，封装公共逻辑。"""
    
    def __init__(self, dense: nn.Linear):
        """初始化 WMMA 基类。
        
        Args:
            dense: 原始的 nn.Linear 层
        """
        super().__init__()
        assert dense.bias is not None, "Dense layer must have bias"
        
        # 保持权重为 FP32 以避免初始化时的精度损失
        w_fp32 = dense.weight.detach().t().contiguous()
        w_pad, self.K_real, self.N_real = pad_weight_2d(w_fp32)
        
        # 存储为 FP32 参数
        self.weight = nn.Parameter(w_pad, requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)

        self.K_padded = self.weight.shape[0]
        self.N_padded = self.weight.shape[1]
        
        # 预计算 padding 参数
        self.K_pad_size = self.K_padded - self.K_real
        
    def _prepare_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        """准备输入数据，处理 3D 张量和 padding。
        
        Args:
            x: 输入张量，形状为 [batch, seq, features] 或 [batch, features]
            
        Returns:
            Tuple containing:
            - 处理后的 2D 输入张量
            - 原始形状
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, orig_shape[-1])
        
        # 使用 F.pad 替代 pad_input_2d，减少函数调用开销
        if self.K_pad_size > 0:
            x = torch.nn.functional.pad(x, (0, self.K_pad_size))
        
        return x, orig_shape
    
    def _restore_output(self, x: torch.Tensor, orig_shape: Tuple[int, ...]) -> torch.Tensor:
        """恢复输出到原始形状。
        
        Args:
            x: 输出张量，形状为 [M, N_padded]
            orig_shape: 原始输入形状
            
        Returns:
            恢复形状后的输出张量
        """
        x = x[:, :self.N_real]
        
        if len(orig_shape) == 3:
            x = x.view(orig_shape[0], orig_shape[1], self.N_real)
        
        return x


class BertIntermediateWMMAGelu(BaseWMMA):
    """WMMA + GELU 融合的中间层。
    
    注意：这个类在 forward 中执行 GELU，应该只被直接调用，
    不应该替换 BertIntermediate.dense（因为 BertIntermediate.forward() 也会执行 GELU）
    
    优化：
    1. GELU 融合到 CUDA kernel 中，减少 kernel launch 开销
    2. 预计算 padding，减少运行时内存分配
    3. 预转换权重为 half，避免 forward 中重复转换
    """
    
    def __init__(self, dense: nn.Linear):
        """初始化 BertIntermediateWMMAGelu。
        
        Args:
            dense: 原始的 nn.Linear 层
        """
        super().__init__(dense)
        # 预转换为 half，避免 forward 中重复转换
        self.weight_half = nn.Parameter(self.weight.half(), requires_grad=False)
        self.bias_half = nn.Parameter(self.bias.half(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        x, orig_shape = self._prepare_input(x)
        
        # WMMA kernel 需要 FP16 输入
        x = x.half()
        
        # 在 CUDA kernel 中融合 GELU，减少一次 kernel launch
        module = _require_extension(bert_gemm, 'bert_gemm')
        out = module.bert_gemm_forward(
            x,
            self.weight_half,
            self.bias_half,
            use_gelu=True,
            output_fp32=False
        )
        
        return self._restore_output(out, orig_shape)


class BertIntermediateWMMA(BaseWMMA):
    """WMMA 中间层，不执行 GELU。
    
    用于替换 BertIntermediate.dense 的版本。
    不执行 GELU，让 BertIntermediate.forward() 来执行。
    
    优化：
    1. 预计算 padding，减少运行时内存分配
    2. 预转换权重为 half，避免 forward 中重复转换
    """
    
    def __init__(self, dense: nn.Linear):
        """初始化 BertIntermediateWMMA。
        
        Args:
            dense: 原始的 nn.Linear 层
        """
        super().__init__(dense)
        # 预转换为 half，避免 forward 中重复转换
        self.weight_half = nn.Parameter(self.weight.half(), requires_grad=False)
        self.bias_half = nn.Parameter(self.bias.half(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        x, orig_shape = self._prepare_input(x)
        
        # WMMA kernel 需要 FP16 输入
        x = x.half()
        
        # 不执行 GELU，让 BertIntermediate.forward() 来执行
        module = _require_extension(bert_gemm, 'bert_gemm')
        out = module.bert_gemm_forward(
            x,
            self.weight_half,
            self.bias_half,
            use_gelu=False,
            output_fp32=False
        )
        
        return self._restore_output(out, orig_shape)


class BertIntermediateThreadCoarse(nn.Module):
    """线程粗化 + GELU 融合的中间层。
    
    用于完全替换 BertIntermediate 模块。
    GELU 已经融合到 CUDA kernel 中，不需要 BertIntermediate.forward() 再执行 GELU。
    仅支持 FP32 输入（kernel 期望 FP32）。
    Kernel 内部已处理边界情况，不需要 Python 层 padding。
    """
    
    def __init__(self, orig_intermediate):
        """初始化 BertIntermediateThreadCoarse。
        
        Args:
            orig_intermediate: 原始的 BertIntermediate 对象（包含 dense 层）
        """
        super().__init__()
        dense = orig_intermediate.dense
        assert dense.bias is not None, "Dense layer must have bias"
        
        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)
        
        # 存储形状信息用于 __repr__
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])

        # 使用线程粗化 + 精确 GELU（使用 erff）融合的 kernel（FP32 输入，FP32 输出）
        module = _require_extension(bert_gemm_thread_coarse, 'bert_gemm_thread_coarse')
        out = module.bert_gemm_thread_coarse_forward(
            x,
            self.weight,
            self.bias,
            use_gelu=True,
            use_exact_gelu=True,  # 使用精确 GELU（erff）而不是近似（tanh）
            output_fp32=True
        )

        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)

        return out
    
    def __repr__(self) -> str:
        """返回对象的字符串表示。"""
        return (f"BertIntermediateThreadCoarse("
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias=True)")


class BertOutputDenseThreadCoarse(nn.Module):
    """线程粗化的输出密集层。
    
    用于替换 BertOutput.dense。
    不执行激活函数，仅执行矩阵乘法。
    """
    
    def __init__(self, dense: nn.Linear):
        """初始化 BertOutputDenseThreadCoarse。
        
        Args:
            dense: 原始的 nn.Linear 层
        """
        super().__init__()
        assert dense.bias is not None, "Dense layer must have bias"
        
        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)
        
        # 存储形状信息用于 __repr__
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])

        # 使用线程粗化 kernel（FP32 输入，FP32 输出）
        module = _require_extension(bert_gemm_thread_coarse, 'bert_gemm_thread_coarse')
        out = module.bert_gemm_thread_coarse_forward(
            x,
            self.weight,
            self.bias,
            use_gelu=False,
            output_fp32=True
        )
        
        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)

        return out
    
    def __repr__(self) -> str:
        """返回对象的字符串表示。"""
        return (f"BertOutputDenseThreadCoarse("
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias=True)")


class BertIntermediateThreadCoarseDoubleBuffer(nn.Module):
    """线程粗化 + Double Buffering + GELU 融合的中间层。

    用于完全替换 BertIntermediate 模块。
    使用双缓冲技术重叠内存访问和计算，隐藏延迟。
    GELU 已经融合到 CUDA kernel 中，不需要 BertIntermediate.forward() 再执行 GELU。
    仅支持 FP32 输入（kernel 期望 FP32）。
    Kernel 内部已处理边界情况，不需要 Python 层 padding。
    """

    def __init__(self, orig_intermediate):
        """初始化 BertIntermediateThreadCoarseDoubleBuffer。

        Args:
            orig_intermediate: 原始的 BertIntermediate 对象（包含 dense 层）
        """
        super().__init__()
        dense = orig_intermediate.dense
        assert dense.bias is not None, "Dense layer must have bias"

        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)

        # 存储形状信息用于 __repr__
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量

        Returns:
            输出张量
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])

        # 使用线程粗化 + Double Buffering + 精确 GELU（使用 erff）融合的 kernel（FP32 输入，FP32 输出）
        module = _require_extension(
            bert_gemm_thread_coarse_double_buffer,
            'bert_gemm_thread_coarse_double_buffer',
        )
        out = module.bert_gemm_thread_coarse_async_forward(
            x,
            self.weight,
            self.bias,
            use_gelu=True,
            output_fp32=True
        )

        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)

        return out

    def __repr__(self) -> str:
        """返回对象的字符串表示。"""
        return (f"BertIntermediateThreadCoarseDoubleBuffer("
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias=True)")


class BertOutputDenseThreadCoarseDoubleBuffer(nn.Module):
    """线程粗化 + Double Buffering 的输出密集层。

    用于替换 BertOutput.dense。
    使用双缓冲技术重叠内存访问和计算，隐藏延迟。
    不执行激活函数，仅执行矩阵乘法。
    """

    def __init__(self, dense: nn.Linear):
        """初始化 BertOutputDenseThreadCoarseDoubleBuffer。

        Args:
            dense: 原始的 nn.Linear 层
        """
        super().__init__()
        assert dense.bias is not None, "Dense layer must have bias"

        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)

        # 存储形状信息用于 __repr__
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量

        Returns:
            输出张量
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])

        # 使用线程粗化 + Double Buffering kernel（FP32 输入，FP32 输出）
        module = _require_extension(
            bert_gemm_thread_coarse_double_buffer,
            'bert_gemm_thread_coarse_double_buffer',
        )
        out = module.bert_gemm_thread_coarse_async_forward(
            x,
            self.weight,
            self.bias,
            use_gelu=False,
            output_fp32=True
        )

        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)

        return out

    def __repr__(self) -> str:
        """返回对象的字符串表示。"""
        return (f"BertOutputDenseThreadCoarseDoubleBuffer("
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias=True)")


class BertIntermediateWMMATensorCore(nn.Module):
    """WMMA Tensor Core + GELU 融合的中间层。

    使用 WMMA API 调用 Tensor Core 进行加速计算。
    FP32 输入 -> FP16 计算（Tensor Core） -> FP32 输出。
    GELU 已融合到 CUDA kernel 中。

    相比 Thread Coarsening 版本的优势：
    - 使用 Tensor Core 硬件加速，理论计算吞吐量更高
    - 更好的数据重用和内存访问模式

    限制：
    - 需要 Ampere (sm_80) 或更新架构的 GPU
    - 输入会被转换为 FP16 进行计算，可能有微小精度损失
    """

    def __init__(self, orig_intermediate):
        """初始化 BertIntermediateWMMATensorCore。

        Args:
            orig_intermediate: 原始的 BertIntermediate 对象（包含 dense 层）
        """
        super().__init__()
        dense = orig_intermediate.dense
        assert dense.bias is not None, "Dense layer must have bias"

        # 保存权重和偏置（FP32，kernel 内部会转换为 FP16）
        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)

        # 存储形状信息用于 __repr__
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量（FP32）

        Returns:
            输出张量（FP32）
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])

        # 使用 WMMA Tensor Core + GELU 融合的 kernel
        # FP32 输入 -> FP16 计算 -> FP32 输出
        # 注意：WMMA kernel 默认使用精确 GELU（erff）
        module = _require_extension(bert_gemm_wmma, 'bert_gemm_wmma')
        out = module.bert_gemm_wmma_forward(
            x,
            self.weight,
            self.bias,
            use_gelu=True,
            output_fp32=True
        )

        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)

        return out

    def __repr__(self) -> str:
        """返回对象的字符串表示。"""
        return (f"BertIntermediateWMMATensorCore("
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias=True)")


class BertOutputDenseWMMATensorCore(nn.Module):
    """WMMA Tensor Core 的输出密集层。

    使用 WMMA API 调用 Tensor Core 进行加速计算。
    FP32 输入 -> FP16 计算（Tensor Core） -> FP32 输出。
    不执行激活函数，仅执行矩阵乘法。

    相比 Thread Coarsening 版本的优势：
    - 使用 Tensor Core 硬件加速
    - 更好的内存访问模式

    限制：
    - 需要 Ampere (sm_80) 或更新架构的 GPU
    """

    def __init__(self, dense: nn.Linear):
        """初始化 BertOutputDenseWMMATensorCore。

        Args:
            dense: 原始的 nn.Linear 层
        """
        super().__init__()
        assert dense.bias is not None, "Dense layer must have bias"

        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)

        # 存储形状信息用于 __repr__
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量（FP32）

        Returns:
            输出张量（FP32）
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])

        # 使用 WMMA Tensor Core kernel（不使用 GELU）
        # FP32 输入 -> FP16 计算 -> FP32 输出
        module = _require_extension(bert_gemm_wmma, 'bert_gemm_wmma')
        out = module.bert_gemm_wmma_forward(
            x,
            self.weight,
            self.bias,
            use_gelu=False,
            output_fp32=True
        )

        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)

        return out

    def __repr__(self) -> str:
        """返回对象的字符串表示。"""
        return (f"BertOutputDenseWMMATensorCore("
                f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias=True)")


# Backward-compatible aliases used by older scripts in this repository.
BertOutputWMMALinear = BertOutputDenseWMMATensorCore
