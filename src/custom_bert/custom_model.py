"""High-level wrapper around HuggingFace BERT with custom FFN backends."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from transformers import BertModel

from .layers import customize_bert


class CustomBertModel(nn.Module):
    """Wrap a HuggingFace ``BertModel`` and optionally replace FFN layers."""

    def __init__(
        self,
        model_path: str = "bert-base-uncased",
        use_custom_layers: bool = True,
        backend: str = "wmma",
        local_files_only: bool = False,
        verbose: bool = False,
        **from_pretrained_kwargs: Any,
    ) -> None:
        super().__init__()
        self.model = BertModel.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            **from_pretrained_kwargs,
        )
        self.backend = backend
        self.use_custom_layers = use_custom_layers

        if use_custom_layers:
            self.apply_backend(verbose=verbose)

    def apply_backend(self, verbose: bool = False) -> None:
        """Apply the selected FFN replacement backend in place."""
        backend = self.backend.lower()
        customize_bert(
            self.model,
            verbose=verbose,
            use_thread_coarse=backend == "thread_coarse",
            use_double_buffer=backend == "double_buffer",
            use_wmma_tensor_core=backend in {"wmma_tensor_core", "tensor_core"},
        )

    def forward(self, *args: Any, **kwargs: Any):
        return self.model(*args, **kwargs)

    def __getattr__(self, name: str):
        if name in {"model", "backend", "use_custom_layers"}:
            return super().__getattr__(name)
        return getattr(self.model, name)