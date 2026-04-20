"""Top-level package for FastBERT PyTorch integration."""

__version__ = "0.1.0"

from .custom_model import CustomBertModel
from .layers import customize_bert

__all__ = ["CustomBertModel", "customize_bert"]
