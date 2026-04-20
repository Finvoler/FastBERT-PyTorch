#!/usr/bin/env python3
"""
Performance benchmark for thread-coarsened BERT implementation.

Benchmarks custom thread-coarsened implementation against PyTorch original
implementation across various batch sizes and sequence lengths.
"""

import torch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

# Get project root directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

from transformers import BertModel
from custom_bert.layers import customize_bert
from utils import (
    get_device,
    print_section,
    create_bert_inputs,
    benchmark_model,
    get_memory_usage,
    reset_memory_stats,
    compute_throughput,
    save_results_to_json,
    create_results_directory,
    print_performance_stats,
    print_memory_stats
)


def test_performance(
    model_path: str = None,
    result_dir: str = None
) -> dict:
    """
    Test performance of thread-coarsened BERT implementation.
    
    Args:
        model_path: Path to pre-trained BERT model
        result_dir: Directory to save results
    
    Returns:
        Dictionary containing all benchmark results
    """
    # Set default model path relative to project root
    if model_path is None:
        model_path = os.path.join(PROJECT_ROOT, "ckpts", "bert-base-uncased")
    
    print_section("BERT Performance Benchmark - Thread-Coarsening")
    
    # Configuration
    device = get_device()
    
    print(f"\nConfiguration:")
    print(f"  Model path: {model_path}")
    print(f"  Device: {device}")
    
    # Load original model
    print("\nLoading original BERT model...")
    original_model = BertModel.from_pretrained(model_path, local_files_only=True)
    original_model.to(device)
    original_model.eval()
    print("  Original model loaded")
    
    # Load custom model
    print("\nLoading custom BERT model (thread-coarsened)...")
    custom_model = BertModel.from_pretrained(model_path, local_files_only=True)
    custom_model.to(device)
    custom_model.eval()
    print("  Custom model loaded")
    
    # Apply thread-coarsened FFN replacement
    print("\nApplying thread-coarsened FFN replacement...")
    customize_bert(custom_model, verbose=False, use_thread_coarse=True)
    print("  Thread-coarsened FFN applied")
    
    # Test configurations
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    seq_lengths = [32, 64, 128, 256, 512]
    
    # Fixed configuration for detailed analysis
    fixed_batch_size = 16
    fixed_seq_len = 128
    
    # Warmup
    print("\n" + "=" * 80)
    print("Warmup")
    print("=" * 80)
    warmup_inputs = create_bert_inputs(fixed_batch_size, fixed_seq_len, device)
    print(f"\nWarming up with batch_size={fixed_batch_size}, seq_len={fixed_seq_len}...")
    benchmark_model(original_model, warmup_inputs, num_iters=5, warmup_iters=2)
    benchmark_model(custom_model, warmup_inputs, num_iters=5, warmup_iters=2)
    print("Warmup complete")
    
    # Benchmark 1: Varying batch sizes (fixed sequence length)
    print("\n" + "=" * 80)
    print("Benchmark 1: Varying Batch Sizes")
    print(f"Fixed sequence length: {fixed_seq_len}")
    print("=" * 80)
    
    batch_size_results = []
    
    for batch_size in batch_sizes:
        print(f"\nBenchmarking batch_size={batch_size}...")
        
        inputs = create_bert_inputs(batch_size, fixed_seq_len, device)
        
        # Benchmark original model
        reset_memory_stats()
        original_time = benchmark_model(original_model, inputs, num_iters=30, warmup_iters=5)
        original_mem = get_memory_usage()
        
        # Benchmark custom model
        reset_memory_stats()
        custom_time = benchmark_model(custom_model, inputs, num_iters=30, warmup_iters=5)
        custom_mem = get_memory_usage()
        
        # Compute throughput
        original_throughput = compute_throughput(batch_size, original_time['mean_time'])
        custom_throughput = compute_throughput(batch_size, custom_time['mean_time'])
        speedup = original_time['mean_time'] / custom_time['mean_time']
        
        print_performance_stats(original_time, custom_time, batch_size)
        print_memory_stats(original_mem, custom_mem)
        
        batch_size_results.append({
            'batch_size': batch_size,
            'seq_len': fixed_seq_len,
            'original_time_ms': original_time['mean_time'] * 1000,
            'custom_time_ms': custom_time['mean_time'] * 1000,
            'original_throughput': original_throughput,
            'custom_throughput': custom_throughput,
            'speedup': speedup,
            'original_memory_mb': original_mem['max_allocated_mb'],
            'custom_memory_mb': custom_mem['max_allocated_mb'],
            'memory_reduction_pct': (
                1 - custom_mem['max_allocated_mb'] / original_mem['max_allocated_mb']
            ) * 100 if original_mem['max_allocated_mb'] > 0 else 0
        })
    
    # Benchmark 2: Varying sequence lengths (fixed batch size)
    print("\n" + "=" * 80)
    print("Benchmark 2: Varying Sequence Lengths")
    print(f"Fixed batch size: {fixed_batch_size}")
    print("=" * 80)
    
    seq_len_results = []
    
    for seq_len in seq_lengths:
        print(f"\nBenchmarking seq_len={seq_len}...")
        
        inputs = create_bert_inputs(fixed_batch_size, seq_len, device)
        
        # Benchmark original model
        reset_memory_stats()
        original_time = benchmark_model(original_model, inputs, num_iters=30, warmup_iters=5)
        original_mem = get_memory_usage()
        
        # Benchmark custom model
        reset_memory_stats()
        custom_time = benchmark_model(custom_model, inputs, num_iters=30, warmup_iters=5)
        custom_mem = get_memory_usage()
        
        # Compute throughput
        original_throughput = compute_throughput(fixed_batch_size, original_time['mean_time'])
        custom_throughput = compute_throughput(fixed_batch_size, custom_time['mean_time'])
        speedup = original_time['mean_time'] / custom_time['mean_time']
        
        print_performance_stats(original_time, custom_time, fixed_batch_size)
        print_memory_stats(original_mem, custom_mem)
        
        seq_len_results.append({
            'batch_size': fixed_batch_size,
            'seq_len': seq_len,
            'original_time_ms': original_time['mean_time'] * 1000,
            'custom_time_ms': custom_time['mean_time'] * 1000,
            'original_throughput': original_throughput,
            'custom_throughput': custom_throughput,
            'speedup': speedup,
            'original_memory_mb': original_mem['max_allocated_mb'],
            'custom_memory_mb': custom_mem['max_allocated_mb'],
            'memory_reduction_pct': (
                1 - custom_mem['max_allocated_mb'] / original_mem['max_allocated_mb']
            ) * 100 if original_mem['max_allocated_mb'] > 0 else 0
        })
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    
    # Batch size benchmark summary
    avg_speedup_batch = sum(r['speedup'] for r in batch_size_results) / len(batch_size_results)
    max_speedup_batch = max(r['speedup'] for r in batch_size_results)
    min_speedup_batch = min(r['speedup'] for r in batch_size_results)
    
    print(f"\nVarying Batch Sizes (seq_len={fixed_seq_len}):")
    print(f"  Average speedup: {avg_speedup_batch:.2f}x")
    print(f"  Max speedup: {max_speedup_batch:.2f}x (batch_size={batch_size_results[[r['speedup'] for r in batch_size_results].index(max_speedup_batch)]['batch_size']})")
    print(f"  Min speedup: {min_speedup_batch:.2f}x (batch_size={batch_size_results[[r['speedup'] for r in batch_size_results].index(min_speedup_batch)]['batch_size']})")
    
    avg_memory_reduction_batch = sum(r['memory_reduction_pct'] for r in batch_size_results) / len(batch_size_results)
    print(f"  Average memory reduction: {avg_memory_reduction_batch:.2f}%")
    
    # Sequence length benchmark summary
    avg_speedup_seq = sum(r['speedup'] for r in seq_len_results) / len(seq_len_results)
    max_speedup_seq = max(r['speedup'] for r in seq_len_results)
    min_speedup_seq = min(r['speedup'] for r in seq_len_results)
    
    print(f"\nVarying Sequence Lengths (batch_size={fixed_batch_size}):")
    print(f"  Average speedup: {avg_speedup_seq:.2f}x")
    print(f"  Max speedup: {max_speedup_seq:.2f}x (seq_len={seq_len_results[[r['speedup'] for r in seq_len_results].index(max_speedup_seq)]['seq_len']})")
    print(f"  Min speedup: {min_speedup_seq:.2f}x (seq_len={seq_len_results[[r['speedup'] for r in seq_len_results].index(min_speedup_seq)]['seq_len']})")
    
    avg_memory_reduction_seq = sum(r['memory_reduction_pct'] for r in seq_len_results) / len(seq_len_results)
    print(f"  Average memory reduction: {avg_memory_reduction_seq:.2f}%")
    
    # Save results
    if result_dir is None:
        result_dir = create_results_directory()
    
    results_summary = {
        'model_path': model_path,
        'device': str(device),
        'benchmark_1': {
            'name': 'Varying Batch Sizes',
            'fixed_seq_len': fixed_seq_len,
            'results': batch_size_results,
            'summary': {
                'avg_speedup': float(avg_speedup_batch),
                'max_speedup': float(max_speedup_batch),
                'min_speedup': float(min_speedup_batch),
                'avg_memory_reduction': float(avg_memory_reduction_batch)
            }
        },
        'benchmark_2': {
            'name': 'Varying Sequence Lengths',
            'fixed_batch_size': fixed_batch_size,
            'results': seq_len_results,
            'summary': {
                'avg_speedup': float(avg_speedup_seq),
                'max_speedup': float(max_speedup_seq),
                'min_speedup': float(min_speedup_seq),
                'avg_memory_reduction': float(avg_memory_reduction_seq)
            }
        }
    }
    
    # Save JSON
    json_path = os.path.join(result_dir, 'performance_results.json')
    save_results_to_json(results_summary, json_path)
    
    # Save text report
    text_path = os.path.join(result_dir, 'performance_report.txt')
    with open(text_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("BERT Performance Benchmark Report - Thread-Coarsening\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model path: {model_path}\n")
        f.write(f"Device: {device}\n\n")
        
        f.write("Benchmark 1: Varying Batch Sizes\n")
        f.write(f"Fixed sequence length: {fixed_seq_len}\n\n")
        for r in batch_size_results:
            f.write(f"Batch size {r['batch_size']}:\n")
            f.write(f"  Original: {r['original_time_ms']:.2f} ms, {r['original_throughput']:.2f} samples/sec\n")
            f.write(f"  Custom: {r['custom_time_ms']:.2f} ms, {r['custom_throughput']:.2f} samples/sec\n")
            f.write(f"  Speedup: {r['speedup']:.2f}x\n")
            f.write(f"  Memory: {r['original_memory_mb']:.2f} -> {r['custom_memory_mb']:.2f} MB "
                   f"({r['memory_reduction_pct']:.2f}% reduction)\n\n")
        
        f.write(f"Summary: Avg speedup={avg_speedup_batch:.2f}x, "
               f"Max speedup={max_speedup_batch:.2f}x, "
               f"Avg memory reduction={avg_memory_reduction_batch:.2f}%\n\n")
        
        f.write("Benchmark 2: Varying Sequence Lengths\n")
        f.write(f"Fixed batch size: {fixed_batch_size}\n\n")
        for r in seq_len_results:
            f.write(f"Sequence length {r['seq_len']}:\n")
            f.write(f"  Original: {r['original_time_ms']:.2f} ms, {r['original_throughput']:.2f} samples/sec\n")
            f.write(f"  Custom: {r['custom_time_ms']:.2f} ms, {r['custom_throughput']:.2f} samples/sec\n")
            f.write(f"  Speedup: {r['speedup']:.2f}x\n")
            f.write(f"  Memory: {r['original_memory_mb']:.2f} -> {r['custom_memory_mb']:.2f} MB "
                   f"({r['memory_reduction_pct']:.2f}% reduction)\n\n")
        
        f.write(f"Summary: Avg speedup={avg_speedup_seq:.2f}x, "
               f"Max speedup={max_speedup_seq:.2f}x, "
               f"Avg memory reduction={avg_memory_reduction_seq:.2f}%\n")
    
    print(f"\nPerformance report saved to: {text_path}")
    
    return results_summary


if __name__ == "__main__":
    results = test_performance()
