#!/usr/bin/env python3
"""
Run all BERT benchmarks and generate comprehensive report.

This script runs:
1. Correctness tests
2. Performance benchmarks
3. End-to-end benchmarks on real datasets

And generates a comprehensive summary report.
"""

import sys
import os
import json
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from test_correctness import test_correctness
from test_performance import test_performance
from benchmark_end_to_end import benchmark_end_to_end
from utils import create_results_directory, print_section


def generate_summary_report(
    correctness_results: dict,
    performance_results: dict,
    end_to_end_results: dict,
    result_dir: str
) -> None:
    """
    Generate a comprehensive summary report.
    
    Args:
        correctness_results: Results from correctness tests
        performance_results: Results from performance benchmarks
        end_to_end_results: Results from end-to-end benchmarks
        result_dir: Directory to save the report
    """
    report_path = os.path.join(result_dir, 'summary_report.txt')
    
    with open(report_path, 'w') as f:
        # Header
        f.write("=" * 80 + "\n")
        f.write("BERT Thread-Coarsened Implementation - Comprehensive Benchmark Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: {correctness_results.get('model_path', 'N/A')}\n")
        f.write(f"Device: {correctness_results.get('device', 'N/A')}\n\n")
        
        # Executive Summary
        f.write("=" * 80 + "\n")
        f.write("EXECUTIVE SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        # Correctness Summary
        f.write("1. Correctness Test Results:\n")
        f.write("-" * 80 + "\n")
        all_passed = correctness_results.get('all_passed', False)
        f.write(f"   Overall Status: {'✓ PASSED' if all_passed else '✗ FAILED'}\n\n")
        
        summary_stats = correctness_results.get('summary_stats', {})
        f.write("   Error Metrics:\n")
        f.write(f"   - Max absolute error: {summary_stats.get('max_max_abs_error', 0):.6e}\n")
        f.write(f"   - Mean absolute error: {summary_stats.get('mean_mean_abs_error', 0):.6e}\n")
        f.write(f"   - Min cosine similarity: {summary_stats.get('min_cosine_similarity', 0):.8f}\n")
        f.write(f"   - Mean cosine similarity: {summary_stats.get('mean_cosine_similarity', 0):.8f}\n\n")
        
        # Performance Summary
        f.write("2. Performance Benchmark Results:\n")
        f.write("-" * 80 + "\n")
        
        benchmark1 = performance_results.get('benchmark_1', {})
        summary1 = benchmark1.get('summary', {})
        f.write("   Varying Batch Sizes (fixed seq_len=128):\n")
        f.write(f"   - Average speedup: {summary1.get('avg_speedup', 0):.2f}x\n")
        f.write(f"   - Max speedup: {summary1.get('max_speedup', 0):.2f}x\n")
        f.write(f"   - Min speedup: {summary1.get('min_speedup', 0):.2f}x\n")
        f.write(f"   - Average memory reduction: {summary1.get('avg_memory_reduction', 0):.2f}%\n\n")
        
        benchmark2 = performance_results.get('benchmark_2', {})
        summary2 = benchmark2.get('summary', {})
        f.write("   Varying Sequence Lengths (fixed batch_size=16):\n")
        f.write(f"   - Average speedup: {summary2.get('avg_speedup', 0):.2f}x\n")
        f.write(f"   - Max speedup: {summary2.get('max_speedup', 0):.2f}x\n")
        f.write(f"   - Min speedup: {summary2.get('min_speedup', 0):.2f}x\n")
        f.write(f"   - Average memory reduction: {summary2.get('avg_memory_reduction', 0):.2f}%\n\n")
        
        # End-to-End Summary
        f.write("3. End-to-End Dataset Results:\n")
        f.write("-" * 80 + "\n")
        
        if 'imdb' in end_to_end_results.get('results', {}):
            imdb = end_to_end_results['results']['imdb']
            imdb_comp = imdb.get('comparison', {})
            f.write("   IMDB Dataset:\n")
            f.write(f"   - Accuracy difference: {imdb_comp.get('accuracy_diff', 0):+.4f}\n")
            f.write(f"   - Speedup: {imdb_comp.get('time_speedup', 0):.2f}x\n")
            f.write(f"   - Throughput improvement: {imdb_comp.get('throughput_improvement', 0):.2f}%\n\n")
        
        if 'ag_news' in end_to_end_results.get('results', {}):
            ag_news = end_to_end_results['results']['ag_news']
            ag_news_comp = ag_news.get('comparison', {})
            f.write("   AG News Dataset:\n")
            f.write(f"   - Accuracy difference: {ag_news_comp.get('accuracy_diff', 0):+.4f}\n")
            f.write(f"   - Speedup: {ag_news_comp.get('time_speedup', 0):.2f}x\n")
            f.write(f"   - Throughput improvement: {ag_news_comp.get('throughput_improvement', 0):.2f}%\n\n")
        
        # Conclusions
        f.write("=" * 80 + "\n")
        f.write("CONCLUSIONS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("1. Correctness:\n")
        if all_passed:
            f.write("   ✓ The thread-coarsened implementation produces results that are\n")
            f.write("     numerically equivalent to the PyTorch original implementation.\n")
            f.write("   ✓ All error metrics are within acceptable thresholds.\n")
        else:
            f.write("   ✗ Some tests failed. Please review the correctness report for details.\n")
        
        f.write("\n2. Performance:\n")
        avg_speedup = (summary1.get('avg_speedup', 0) + summary2.get('avg_speedup', 0)) / 2
        if avg_speedup > 1.0:
            f.write(f"   ✓ The thread-coarsened implementation achieves an average\n")
            f.write(f"     speedup of {avg_speedup:.2f}x compared to the original.\n")
            f.write(f"   ✓ Memory usage is reduced by approximately\n")
            f.write(f"     {summary1.get('avg_memory_reduction', 0):.2f}% on average.\n")
        else:
            f.write(f"   ✗ The thread-coarsened implementation shows no significant\n")
            f.write(f"     speedup (average: {avg_speedup:.2f}x).\n")
        
        f.write("\n3. Real-World Performance:\n")
        if 'imdb' in end_to_end_results.get('results', {}):
            imdb_acc_diff = imdb_comp.get('accuracy_diff', 0)
            if abs(imdb_acc_diff) < 0.01:
                f.write(f"   ✓ On IMDB dataset, accuracy is virtually identical\n")
                f.write(f"     (difference: {imdb_acc_diff:+.4f}).\n")
        
        if 'ag_news' in end_to_end_results.get('results', {}):
            ag_news_acc_diff = ag_news_comp.get('accuracy_diff', 0)
            if abs(ag_news_acc_diff) < 0.01:
                f.write(f"   ✓ On AG News dataset, accuracy is virtually identical\n")
                f.write(f"     (difference: {ag_news_acc_diff:+.4f}).\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("DETAILED REPORTS\n")
        f.write("=" * 80 + "\n\n")
        f.write("For detailed results, please refer to the following files:\n")
        f.write(f"  - correctness_report.txt: Detailed correctness test results\n")
        f.write(f"  - performance_report.txt: Detailed performance benchmark results\n")
        f.write(f"  - end_to_end_report.txt: Detailed end-to-end dataset results\n")
        f.write(f"  - correctness_results.json: Machine-readable correctness results\n")
        f.write(f"  - performance_results.json: Machine-readable performance results\n")
        f.write(f"  - end_to_end_results.json: Machine-readable end-to-end results\n")
    
    print(f"\n" + "=" * 80)
    print(f"Summary report generated: {report_path}")
    print("=" * 80)


def run_all_benchmarks(
    model_path: str = "ckpts/bert-base-uncased",
    max_samples_per_dataset: int = 1000
) -> dict:
    """
    Run all benchmarks and generate comprehensive report.
    
    Args:
        model_path: Path to pre-trained BERT model
        max_samples_per_dataset: Maximum samples to test per dataset
    
    Returns:
        Dictionary containing all benchmark results
    """
    
    print_section("Running All BERT Benchmarks")
    
    print(f"\nConfiguration:")
    print(f"  Model path: {model_path}")
    print(f"  Max samples per dataset: {max_samples_per_dataset}")
    
    # Create results directory
    result_dir = create_results_directory()
    print(f"\nResults will be saved to: {result_dir}")
    
    all_results = {
        'result_dir': result_dir,
        'model_path': model_path
    }
    
    # Run correctness tests
    print("\n" + "=" * 80)
    print("STEP 1/3: Running Correctness Tests")
    print("=" * 80)
    correctness_results = test_correctness(model_path, result_dir)
    all_results['correctness'] = correctness_results
    
    # Run performance benchmarks
    print("\n" + "=" * 80)
    print("STEP 2/3: Running Performance Benchmarks")
    print("=" * 80)
    performance_results = test_performance(model_path, result_dir)
    all_results['performance'] = performance_results
    
    # Run end-to-end benchmarks
    print("\n" + "=" * 80)
    print("STEP 3/3: Running End-to-End Benchmarks")
    print("=" * 80)
    end_to_end_results = benchmark_end_to_end(
        model_path, 
        result_dir, 
        max_samples_per_dataset
    )
    all_results['end_to_end'] = end_to_end_results
    
    # Generate summary report
    print("\n" + "=" * 80)
    print("Generating Summary Report")
    print("=" * 80)
    generate_summary_report(
        correctness_results,
        performance_results,
        end_to_end_results,
        result_dir
    )
    
    # Save all results as JSON
    all_results_json_path = os.path.join(result_dir, 'all_results.json')
    with open(all_results_json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\nAll results saved as JSON: {all_results_json_path}")
    
    print("\n" + "=" * 80)
    print("ALL BENCHMARKS COMPLETED")
    print("=" * 80)
    print(f"\nResults directory: {result_dir}")
    print("\nSummary of Results:")
    print(f"  Correctness: {'✓ PASSED' if correctness_results.get('all_passed') else '✗ FAILED'}")
    
    perf_summary = performance_results.get('benchmark_1', {}).get('summary', {})
    avg_speedup = perf_summary.get('avg_speedup', 0)
    print(f"  Avg Speedup: {avg_speedup:.2f}x")
    
    if 'imdb' in end_to_end_results.get('results', {}):
        imdb_comp = end_to_end_results['results']['imdb']['comparison']
        print(f"  IMDB Speedup: {imdb_comp.get('time_speedup', 0):.2f}x")
        print(f"  IMDB Accuracy Diff: {imdb_comp.get('accuracy_diff', 0):+.4f}")
    
    if 'ag_news' in end_to_end_results.get('results', {}):
        ag_news_comp = end_to_end_results['results']['ag_news']['comparison']
        print(f"  AG News Speedup: {ag_news_comp.get('time_speedup', 0):.2f}x")
        print(f"  AG News Accuracy Diff: {ag_news_comp.get('accuracy_diff', 0):+.4f}")
    
    print("=" * 80)
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run all BERT benchmarks')
    parser.add_argument(
        '--model-path',
        type=str,
        default='ckpts/bert-base-uncased',
        help='Path to pre-trained BERT model'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=1000,
        help='Maximum samples per dataset (None for full dataset)'
    )
    
    args = parser.parse_args()
    
    # Convert None string to actual None
    max_samples = None if args.max_samples is None else args.max_samples
    
    results = run_all_benchmarks(args.model_path, max_samples)
