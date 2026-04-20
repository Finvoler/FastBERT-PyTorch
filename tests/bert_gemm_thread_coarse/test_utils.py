#!/usr/bin/env python3
"""
Utility functions for testing BERT thread-coarsened GEMM kernels.

Provides common functionality for error metrics, device management,
and test reporting.
"""

import torch
import time
from typing import Dict, Tuple, Optional


def get_device() -> torch.device:
    """Get the best available device (CUDA or CPU)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def compute_error_metrics(
    ref: torch.Tensor,
    test: torch.Tensor,
    threshold: float = 1e-5
) -> Dict[str, float]:
    """
    Compute comprehensive error metrics between two tensors.
    
    Args:
        ref: Reference tensor
        test: Test tensor to compare
        threshold: Threshold for relative error computation
    
    Returns:
        Dictionary containing error metrics
    """
    abs_error = torch.abs(ref - test)
    max_abs_error = abs_error.max().item()
    mean_abs_error = abs_error.mean().item()
    
    # Robust relative error (ignore values close to zero)
    mask = torch.abs(ref) > threshold
    if mask.any():
        rel_error = abs_error[mask] / torch.abs(ref[mask])
        max_rel_error = rel_error.max().item()
        mean_rel_error = rel_error.mean().item()
    else:
        max_rel_error = 0.0
        mean_rel_error = 0.0
    
    # Cosine similarity
    ref_flat = ref.flatten()
    test_flat = test.flatten()
    cosine_sim = torch.nn.functional.cosine_similarity(
        ref_flat.unsqueeze(0),
        test_flat.unsqueeze(0)
    ).item()
    
    return {
        'max_abs_error': max_abs_error,
        'mean_abs_error': mean_abs_error,
        'max_rel_error': max_rel_error,
        'mean_rel_error': mean_rel_error,
        'cosine_similarity': cosine_sim
    }


def print_section(title: str, width: int = 80) -> None:
    """Print a formatted section header."""
    print("=" * width)
    print(title)
    print("=" * width)


def print_test_header(name: str, config: Dict[str, any]) -> None:
    """Print test configuration header."""
    print(f"\nTest: {name}")
    for key, value in config.items():
        if key == 'batch_size':
            print(f"  Batch size: {value}")
        elif key == 'seq_len':
            print(f"  Sequence length: {value}")
        elif key == 'hidden_size':
            print(f"  Hidden size: {value}")
        else:
            print(f"  {key}: {value}")


def print_error_metrics(
    metrics: Dict[str, float],
    label: str = "Error metrics"
) -> None:
    """Print formatted error metrics."""
    print(f"\n{label}:")
    print(f"  Max absolute error: {metrics['max_abs_error']:.6e}")
    print(f"  Mean absolute error: {metrics['mean_abs_error']:.6e}")
    print(f"  Max relative error: {metrics['max_rel_error']:.6e}")
    print(f"  Mean relative error: {metrics['mean_rel_error']:.6e}")
    print(f"  Cosine similarity: {metrics['cosine_similarity']:.8f}")


def print_result(passed: bool) -> None:
    """Print test result with symbol."""
    symbol = "✓" if passed else "✗"
    print(f"\n  {symbol} Test {'PASSED' if passed else 'FAILED'}")


def benchmark_model(
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    num_iters: int = 20,
    warmup_iters: int = 3
) -> float:
    """
    Benchmark a model inference.
    
    Args:
        model: Model to benchmark
        inputs: Dictionary of input tensors
        num_iters: Number of iterations to time
        warmup_iters: Number of warmup iterations
    
    Returns:
        Average time per iteration in seconds
    """
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(**inputs)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iters):
            _ = model(**inputs)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    return (time.time() - start_time) / num_iters


def create_bert_inputs(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    vocab_size: int = 30000
) -> Dict[str, torch.Tensor]:
    """
    Create dummy BERT model inputs.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        device: Device to create tensors on
        vocab_size: Vocabulary size for token IDs
    
    Returns:
        Dictionary with input_ids, attention_mask, token_type_ids
    """
    return {
        'input_ids': torch.randint(0, vocab_size, (batch_size, seq_len), device=device),
        'attention_mask': torch.ones(batch_size, seq_len, device=device),
        'token_type_ids': torch.zeros(batch_size, seq_len, device=device, dtype=torch.long)
    }
