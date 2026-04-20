#!/usr/bin/env python3
"""
Utility functions for BERT benchmarking.

Extended from tests/bert_gemm_thread_coarse/test_utils.py
with dataset loading and additional performance metrics.
"""

import torch
import time
import os
import json
from typing import Dict, Tuple, Optional, List
from datetime import datetime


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
    
    # L2 norm
    l2_error = torch.norm(ref - test).item()
    
    return {
        'max_abs_error': max_abs_error,
        'mean_abs_error': mean_abs_error,
        'max_rel_error': max_rel_error,
        'mean_rel_error': mean_rel_error,
        'cosine_similarity': cosine_sim,
        'l2_error': l2_error
    }


def print_section(title: str, width: int = 80) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * width)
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
    print(f"  L2 error: {metrics['l2_error']:.6e}")


def print_result(passed: bool) -> None:
    """Print test result with symbol."""
    symbol = "✓" if passed else "✗"
    print(f"\n  {symbol} Test {'PASSED' if passed else 'FAILED'}")


def benchmark_model(
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    num_iters: int = 20,
    warmup_iters: int = 3,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Benchmark a model inference.
    
    Args:
        model: Model to benchmark
        inputs: Dictionary of input tensors
        num_iters: Number of iterations to time
        warmup_iters: Number of warmup iterations
        verbose: Print detailed timing information
    
    Returns:
        Dictionary with timing statistics
    """
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(**inputs)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(num_iters):
            start = time.time()
            _ = model(**inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.time() - start)
    
    times_tensor = torch.tensor(times)
    
    return {
        'mean_time': times_tensor.mean().item(),
        'std_time': times_tensor.std().item(),
        'min_time': times_tensor.min().item(),
        'max_time': times_tensor.max().item(),
        'total_time': sum(times)
    }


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


def get_memory_usage() -> Dict[str, float]:
    """
    Get current GPU memory usage in MB.
    
    Returns:
        Dictionary with memory usage metrics
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        max_allocated = torch.cuda.max_memory_allocated() / 1024**2
        max_reserved = torch.cuda.max_memory_reserved() / 1024**2
        return {
            'allocated_mb': allocated,
            'reserved_mb': reserved,
            'max_allocated_mb': max_allocated,
            'max_reserved_mb': max_reserved
        }
    else:
        return {
            'allocated_mb': 0,
            'reserved_mb': 0,
            'max_allocated_mb': 0,
            'max_reserved_mb': 0
        }


def reset_memory_stats():
    """Reset GPU memory statistics."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def compute_throughput(
    batch_size: int,
    mean_time: float
) -> float:
    """
    Compute throughput in samples per second.
    
    Args:
        batch_size: Batch size
        mean_time: Mean time per iteration in seconds
    
    Returns:
        Throughput in samples/second
    """
    return batch_size / mean_time


def save_results_to_json(results: Dict, filepath: str) -> None:
    """
    Save benchmark results to JSON file.
    
    Args:
        results: Dictionary containing results
        filepath: Path to save the JSON file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {filepath}")


def load_imdb_dataset(dataset_path: str = "datasets/aclImdb"):
    """
    Load IMDB dataset for benchmarking.
    
    Args:
        dataset_path: Path to the IMDB dataset
    
    Returns:
        List of (text, label) tuples
    """
    from pathlib import Path
    
    texts = []
    labels = []
    
    # Load test data
    test_path = Path(dataset_path) / "test"
    
    # Load positive samples
    pos_path = test_path / "pos"
    for file in sorted(pos_path.glob("*.txt")):
        with open(file, 'r', encoding='utf-8') as f:
            texts.append(f.read())
            labels.append(1)
    
    # Load negative samples
    neg_path = test_path / "neg"
    for file in sorted(neg_path.glob("*.txt")):
        with open(file, 'r', encoding='utf-8') as f:
            texts.append(f.read())
            labels.append(0)
    
    print(f"Loaded {len(texts)} samples from IMDB dataset")
    return texts, labels


def load_ag_news_dataset(dataset_path: str = "datasets/ag_news"):
    """
    Load AG News dataset for benchmarking.
    
    Args:
        dataset_path: Path to the AG News dataset
    
    Returns:
        List of (text, label) tuples
    """
    from pathlib import Path
    import csv
    
    texts = []
    labels = []
    
    # AG News typically has classes.csv and test.csv
    test_file = Path(dataset_path) / "test.csv"
    
    if test_file.exists():
        with open(test_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 3:
                    # Format: class_index, title, description
                    class_idx = int(row[0]) - 1  # Convert to 0-based
                    title = row[1]
                    description = row[2]
                    texts.append(f"{title} {description}")
                    labels.append(class_idx)
    
    print(f"Loaded {len(texts)} samples from AG News dataset")
    return texts, labels


def create_results_directory(base_dir: str = "benchmark/thread_coarse/results") -> str:
    """
    Create results directory with timestamp.
    
    Args:
        base_dir: Base directory for results
    
    Returns:
        Path to the created results directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(base_dir, timestamp)
    os.makedirs(result_dir, exist_ok=True)
    return result_dir


def print_performance_stats(
    original_time: Dict[str, float],
    custom_time: Dict[str, float],
    batch_size: int
) -> None:
    """
    Print performance comparison statistics.
    
    Args:
        original_time: Timing stats for original model
        custom_time: Timing stats for custom model
        batch_size: Batch size used
    """
    original_throughput = compute_throughput(batch_size, original_time['mean_time'])
    custom_throughput = compute_throughput(batch_size, custom_time['mean_time'])
    speedup = original_time['mean_time'] / custom_time['mean_time']
    
    print(f"\nPerformance Results:")
    print(f"  Original model:")
    print(f"    Mean time: {original_time['mean_time']*1000:.2f} ms")
    print(f"    Std dev: {original_time['std_time']*1000:.2f} ms")
    print(f"    Throughput: {original_throughput:.2f} samples/sec")
    print(f"  Custom model (thread-coarsened):")
    print(f"    Mean time: {custom_time['mean_time']*1000:.2f} ms")
    print(f"    Std dev: {custom_time['std_time']*1000:.2f} ms")
    print(f"    Throughput: {custom_throughput:.2f} samples/sec")
    print(f"  Speedup: {speedup:.2f}x")


def print_memory_stats(original_mem: Dict[str, float], custom_mem: Dict[str, float]) -> None:
    """
    Print memory usage comparison.
    
    Args:
        original_mem: Memory stats for original model
        custom_mem: Memory stats for custom model
    """
    print(f"\nMemory Usage:")
    print(f"  Original model:")
    print(f"    Allocated: {original_mem['allocated_mb']:.2f} MB")
    print(f"    Peak allocated: {original_mem['max_allocated_mb']:.2f} MB")
    print(f"  Custom model (thread-coarsened):")
    print(f"    Allocated: {custom_mem['allocated_mb']:.2f} MB")
    print(f"    Peak allocated: {custom_mem['max_allocated_mb']:.2f} MB")
    print(f"  Memory reduction: {(1 - custom_mem['max_allocated_mb']/original_mem['max_allocated_mb'])*100:.2f}%")
