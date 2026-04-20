"""
Type stubs for bert_gemm_a100 CUDA extension.
"""

from typing import Optional
import torch

def bert_gemm_a100_forward(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    use_gelu: bool = False,
    use_exact_gelu: bool = True,
    output_fp32: bool = True
) -> torch.Tensor: ...
