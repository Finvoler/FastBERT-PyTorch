from __future__ import annotations
import torch
import typing
__all__: list[str] = ['bert_gemm_thread_coarse_forward']
def bert_gemm_thread_coarse_forward(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, use_gelu: bool = False, use_exact_gelu: bool = True, output_fp32: bool = True) -> torch.Tensor:
    ...
