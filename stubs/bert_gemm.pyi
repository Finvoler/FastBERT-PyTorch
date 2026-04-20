from __future__ import annotations
import torch
import typing
__all__: list[str] = ['bert_gemm_forward']
def bert_gemm_forward(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, use_gelu: bool = False, output_fp32: bool = True) -> torch.Tensor:
    ...
