#!/usr/bin/env python3
"""
Quick performance benchmark for thread-coarsened BERT implementation.

Reduced configuration for faster testing.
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

# Import utility functions inline to avoid path issues
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def create_bert_inputs(batch_size, seq_len, device, vocab_size=30000):
    return {
        'input_ids': torch.randint(0, vocab_size, (batch_size, seq_len), device=device),
        'attention_mask': torch.ones(batch_size, seq_len, device=device),
        'token_type_ids': torch.zeros(batch_size, seq_len, device=device, dtype=torch.long)
    }

def benchmark_model(model, inputs, num_iters=20, warmup_iters=3):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(**inputs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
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
        'std_time': times_tensor.std().item()
    }

import time


def test_performance_quick():
    """Quick performance test with reduced configurations."""
    
    print("=" * 80)
    print("Quick Performance Benchmark - Thread-Coarsened BERT")
    print("=" * 80)
    
    device = get_device()
    model_path = os.path.join(PROJECT_ROOT, "ckpts", "bert-base-uncased")
    
    print(f"\nConfiguration:")
    print(f"  Model path: {model_path}")
    print(f"  Device: {device}")
    
    # Load models
    print("\nLoading models...")
    original_model = BertModel.from_pretrained(model_path, local_files_only=True)
    original_model.to(device)
    original_model.eval()
    
    custom_model = BertModel.from_pretrained(model_path, local_files_only=True)
    custom_model.to(device)
    custom_model.eval()
    
    customize_bert(custom_model, verbose=False, use_thread_coarse=True)
    print("  Models loaded and thread-coarsened FFN applied")
    
    # Reduced test configurations
    test_configs = [
        (1, 128),   # Small batch
        (4, 128),   # Medium batch
        (16, 128),   # Large batch
        (16, 512),   # Long sequence
    ]
    
    results = []
    
    for batch_size, seq_len in test_configs:
        print(f"\n{'=' * 80}")
        print(f"Testing: batch_size={batch_size}, seq_len={seq_len}")
        print('=' * 80)
        
        inputs = create_bert_inputs(batch_size, seq_len, device)
        
        # Benchmark original
        original_time = benchmark_model(original_model, inputs, num_iters=20, warmup_iters=3)
        print(f"\nOriginal model:")
        print(f"  Mean time: {original_time['mean_time']*1000:.2f} ms")
        print(f"  Std dev: {original_time['std_time']*1000:.2f} ms")
        
        # Benchmark custom
        custom_time = benchmark_model(custom_model, inputs, num_iters=20, warmup_iters=3)
        print(f"\nCustom model (thread-coarsened):")
        print(f"  Mean time: {custom_time['mean_time']*1000:.2f} ms")
        print(f"  Std dev: {custom_time['std_time']*1000:.2f} ms")
        
        # Compute speedup
        speedup = original_time['mean_time'] / custom_time['mean_time']
        throughput_original = batch_size / original_time['mean_time']
        throughput_custom = batch_size / custom_time['mean_time']
        
        print(f"\nComparison:")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Original throughput: {throughput_original:.2f} samples/sec")
        print(f"  Custom throughput: {throughput_custom:.2f} samples/sec")
        print(f"  Throughput improvement: {(throughput_custom/throughput_original-1)*100:.2f}%")
        
        results.append({
            'batch_size': batch_size,
            'seq_len': seq_len,
            'original_time_ms': original_time['mean_time'] * 1000,
            'custom_time_ms': custom_time['mean_time'] * 1000,
            'speedup': speedup,
            'throughput_original': throughput_original,
            'throughput_custom': throughput_custom
        })
    
    # Summary
    print(f"\n{'=' * 80}")
    print("Summary")
    print('=' * 80)
    
    avg_speedup = sum(r['speedup'] for r in results) / len(results)
    max_speedup = max(r['speedup'] for r in results)
    min_speedup = min(r['speedup'] for r in results)
    
    print(f"\nAverage speedup: {avg_speedup:.2f}x")
    print(f"Max speedup: {max_speedup:.2f}x")
    print(f"Min speedup: {min_speedup:.2f}x")
    
    return results


if __name__ == "__main__":
    results = test_performance_quick()
