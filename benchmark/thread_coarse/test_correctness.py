#!/usr/bin/env python3
"""
Correctness test for thread-coarsened BERT implementation.

Tests custom thread-coarsened implementation against PyTorch original
implementation across various configurations.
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
    compute_error_metrics,
    print_section,
    print_test_header,
    print_error_metrics,
    print_result,
    create_bert_inputs,
    save_results_to_json,
    create_results_directory
)


def test_correctness(
    model_path: str = None,
    result_dir: str = None
) -> dict:
    """
    Test correctness of thread-coarsened BERT implementation.
    
    Args:
        model_path: Path to pre-trained BERT model
        result_dir: Directory to save results
    
    Returns:
        Dictionary containing all test results
    """
    # Set default model path relative to project root
    if model_path is None:
        model_path = os.path.join(PROJECT_ROOT, "ckpts", "bert-base-uncased")
    
    print_section("BERT Correctness Test - Thread-Coarsening")
    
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
    test_configs = [
        {
            "name": "Small Batch Short Sequence",
            "batch_size": 1,
            "seq_len": 32,
            "hidden_size": 768
        },
        {
            "name": "Medium Batch Medium Sequence",
            "batch_size": 4,
            "seq_len": 128,
            "hidden_size": 768
        },
        {
            "name": "Large Batch Long Sequence",
            "batch_size": 8,
            "seq_len": 256,
            "hidden_size": 768
        },
        {
            "name": "BERT Typical (AG News)",
            "batch_size": 16,
            "seq_len": 512,
            "hidden_size": 768
        },
        {
            "name": "Very Large Batch",
            "batch_size": 32,
            "seq_len": 128,
            "hidden_size": 768
        }
    ]
    
    # Set random seed for consistency
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    all_results = []
    all_passed = True
    
    print("\n" + "=" * 80)
    print("Starting correctness tests")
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
        passed = (
            metrics['max_abs_error'] < 1e-3 and 
            metrics['cosine_similarity'] > 0.9999
        )
        print_result(passed)
        
        if not passed:
            all_passed = False
        
        # Store results
        result = {
            'test_name': config['name'],
            'config': config,
            'metrics': {
                'max_abs_error': float(metrics['max_abs_error']),
                'mean_abs_error': float(metrics['mean_abs_error']),
                'max_rel_error': float(metrics['max_rel_error']),
                'mean_rel_error': float(metrics['mean_rel_error']),
                'cosine_similarity': float(metrics['cosine_similarity']),
                'l2_error': float(metrics['l2_error'])
            },
            'passed': passed
        }
        all_results.append(result)
    
    print("\n" + "=" * 80)
    if all_passed:
        print("All tests PASSED ✓")
    else:
        print("Some tests FAILED ✗")
    print("=" * 80)
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    
    max_abs_errors = [r['metrics']['max_abs_error'] for r in all_results]
    mean_abs_errors = [r['metrics']['mean_abs_error'] for r in all_results]
    cosine_sims = [r['metrics']['cosine_similarity'] for r in all_results]
    
    print(f"\nAcross all tests:")
    print(f"  Max absolute error: {max(max_abs_errors):.6e}")
    print(f"  Mean absolute error: {sum(mean_abs_errors)/len(mean_abs_errors):.6e}")
    print(f"  Min cosine similarity: {min(cosine_sims):.8f}")
    print(f"  Mean cosine similarity: {sum(cosine_sims)/len(cosine_sims):.8f}")
    
    # Save results
    if result_dir is None:
        result_dir = create_results_directory()
    
    results_summary = {
        'model_path': model_path,
        'device': str(device),
        'all_passed': all_passed,
        'summary_stats': {
            'max_max_abs_error': float(max(max_abs_errors)),
            'mean_mean_abs_error': float(sum(mean_abs_errors)/len(mean_abs_errors)),
            'min_cosine_similarity': float(min(cosine_sims)),
            'mean_cosine_similarity': float(sum(cosine_sims)/len(cosine_sims))
        },
        'tests': all_results
    }
    
    # Save JSON
    json_path = os.path.join(result_dir, 'correctness_results.json')
    save_results_to_json(results_summary, json_path)
    
    # Save text report
    text_path = os.path.join(result_dir, 'correctness_report.txt')
    with open(text_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("BERT Correctness Test Report - Thread-Coarsening\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model path: {model_path}\n")
        f.write(f"Device: {device}\n")
        f.write(f"All tests passed: {all_passed}\n\n")
        
        f.write("Summary Statistics:\n")
        f.write(f"  Max absolute error: {max(max_abs_errors):.6e}\n")
        f.write(f"  Mean absolute error: {sum(mean_abs_errors)/len(mean_abs_errors):.6e}\n")
        f.write(f"  Min cosine similarity: {min(cosine_sims):.8f}\n")
        f.write(f"  Mean cosine similarity: {sum(cosine_sims)/len(cosine_sims):.8f}\n\n")
        
        f.write("Detailed Results:\n")
        for result in all_results:
            f.write(f"\nTest: {result['test_name']}\n")
            f.write(f"  Config: batch_size={result['config']['batch_size']}, "
                   f"seq_len={result['config']['seq_len']}\n")
            f.write(f"  Max absolute error: {result['metrics']['max_abs_error']:.6e}\n")
            f.write(f"  Mean absolute error: {result['metrics']['mean_abs_error']:.6e}\n")
            f.write(f"  Max relative error: {result['metrics']['max_rel_error']:.6e}\n")
            f.write(f"  Mean relative error: {result['metrics']['mean_rel_error']:.6e}\n")
            f.write(f"  Cosine similarity: {result['metrics']['cosine_similarity']:.8f}\n")
            f.write(f"  L2 error: {result['metrics']['l2_error']:.6e}\n")
            f.write(f"  Passed: {result['passed']}\n")
    
    print(f"\nCorrectness report saved to: {text_path}")
    
    return results_summary


if __name__ == "__main__":
    results = test_correctness()
