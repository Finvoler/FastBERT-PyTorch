#!/usr/bin/env python3
"""
Test BERT inference with automatic thread-coarsened layer replacement.

Uses customize_bert() utility to automatically replace FFN layers
with thread-coarsened implementations.
"""
import torch
from transformers import BertModel
from custom_bert.layers import customize_bert
from test_utils import (
    get_device,
    compute_error_metrics,
    print_section,
    print_test_header,
    print_error_metrics,
    print_result,
    create_bert_inputs,
    benchmark_model
)


def test_bert_inference():
    """Test BERT inference with automatic thread-coarsened replacement."""
    
    print_section("BERT Inference Test - Automatic Thread-Coarsening")
    
    # Configuration
    device = get_device()
    model_path = "ckpts/bert-base-uncased"
    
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
    test_configs = [
        {
            "name": "Small Batch Short Sequence",
            "batch_size": 2,
            "seq_len": 32,
            "hidden_size": 768
        },
        {
            "name": "Medium Batch Medium Sequence",
            "batch_size": 8,
            "seq_len": 128,
            "hidden_size": 768
        },
        {
            "name": "Large Batch Long Sequence",
            "batch_size": 16,
            "seq_len": 256,
            "hidden_size": 768
        },
        {
            "name": "BERT Typical (AG News)",
            "batch_size": 128,
            "seq_len": 512,
            "hidden_size": 768
        }
    ]
    
    # Set random seed for consistency
    torch.manual_seed(42)
    
    all_passed = True
    
    print("\n" + "=" * 80)
    print("Starting inference tests")
    print("=" * 80)
    
    for i, config in enumerate(test_configs, 1):
        print(f"\nTest {i}/{len(test_configs)}: {config['name']}")
        print_test_header(config['name'], config)
        
        # Create test inputs (FP32)
        inputs = create_bert_inputs(
            config['batch_size'],
            config['seq_len'],
            device
        )
        
        # Run original model
        print("\n  Running original model...")
        with torch.no_grad():
            original_output = original_model(**inputs)
        
        # Run custom model
        print("  Running custom model (thread-coarsened)...")
        with torch.no_grad():
            custom_output = custom_model(**inputs)
        
        # Compare last_hidden_state
        original_hidden = original_output.last_hidden_state
        custom_hidden = custom_output.last_hidden_state
        
        # Compute errors
        metrics = compute_error_metrics(original_hidden, custom_hidden)
        print_error_metrics(metrics, "Thread-coarsened vs Original")
        
        # Check if passed
        passed = metrics['max_abs_error'] < 1e-3 and metrics['cosine_similarity'] > 0.9999
        print_result(passed)
        
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 80)
    if all_passed:
        print("All tests PASSED")
    else:
        print("Some tests FAILED")
    print("=" * 80)
    
    # Performance benchmark
    print("\n" + "=" * 80)
    print("Performance Comparison")
    print("=" * 80)
    
    # Warmup
    print("\nWarmup...")
    benchmark_inputs = create_bert_inputs(16, 128, device)
    benchmark_model(original_model, benchmark_inputs, num_iters=3)
    benchmark_model(custom_model, benchmark_inputs, num_iters=3)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark original model
    print("\nBenchmarking original model...")
    original_time = benchmark_model(original_model, benchmark_inputs, num_iters=20)
    
    # Benchmark custom model
    print("Benchmarking thread-coarsened model...")
    custom_time = benchmark_model(custom_model, benchmark_inputs, num_iters=20)
    
    # Print results
    print(f"\nPerformance Results:")
    print(f"  Original model: {original_time*1000:.2f} ms/iter")
    print(f"  Thread-coarsened model: {custom_time*1000:.2f} ms/iter")
    print(f"  Speedup: {original_time/custom_time:.2f}x")
    print("=" * 80)
    
    return all_passed


if __name__ == "__main__":
    test_bert_inference()
