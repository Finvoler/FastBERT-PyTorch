#!/usr/bin/env python3
"""
Direct comparison script: WMMA vs Thread-Coarsening implementations.

This script provides detailed comparison between different CUDA implementations
of the same operator, including:
- Performance metrics (time, speedup, throughput)
- Hardware utilization (GPU, memory, power)
- Numerical accuracy

Usage:
    python -m benchmark.operator_benchmark.compare_implementations
    python -m benchmark.operator_benchmark.compare_implementations --plot
    python -m benchmark.operator_benchmark.compare_implementations --export-csv
"""

import sys
import os
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Any

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from benchmark.operator_benchmark import OperatorBenchmark, BenchmarkConfig

# Import implementations
try:
    from custom_bert.layers import (
        BertIntermediateThreadCoarse,
        BertIntermediateWMMAGelu,
        BertIntermediateWMMA
    )
    CUSTOM_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Custom operators not available: {e}")
    CUSTOM_AVAILABLE = False

try:
    from transformers import BertModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Warning: transformers not available")
    TRANSFORMERS_AVAILABLE = False


# ============================================================================
# Test Configurations
# ============================================================================

COMPARISON_CONFIGS = [
    # Format: (name, batch, seq_len)
    ("tiny", 1, 64),
    ("small", 4, 128),
    ("medium", 8, 256),
    ("large", 16, 512),
    ("xlarge", 32, 256),
    ("inference", 1, 512),
    ("training", 32, 128),
]

# BERT dimensions
HIDDEN_SIZE = 768
INTERMEDIATE_SIZE = 3072


# ============================================================================
# Comparison Results
# ============================================================================

@dataclass
class ComparisonMetrics:
    """Metrics from comparing two implementations."""
    name: str
    config: Dict[str, Any]

    # Thread-coarsening metrics
    tc_time_ms: float
    tc_throughput: Dict[str, float]
    tc_memory_mb: float

    # WMMA metrics
    wmma_time_ms: float
    wmma_throughput: Dict[str, float]
    wmma_memory_mb: float

    # Comparison
    speedup: float  # WMMA / TC (or TC / WMMA if > 1)
    winner: str

    # Hardware
    tc_gpu_util: float
    wmma_gpu_util: float


# ============================================================================
# Benchmark Functions
# ============================================================================

def run_comparison(
    bench: OperatorBenchmark,
    intermediate_layer,
    configs: List[tuple] = None
) -> List[Dict[str, Any]]:
    """Run direct comparison between WMMA and Thread-Coarsening."""
    if not CUSTOM_AVAILABLE:
        print("Error: Custom operators not available")
        return []

    print("\n" + "="*100)
    print("DIRECT COMPARISON: WMMA vs THREAD-COARSENING")
    print("="*100)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create both implementations
    tc_layer = BertIntermediateThreadCoarse(intermediate_layer)
    tc_layer.to(device)
    tc_layer.eval()

    wmma_layer = BertIntermediateWMMAGelu(intermediate_layer.dense)
    wmma_layer.to(device)
    wmma_layer.eval()

    # PyTorch reference
    def pytorch_reference(x):
        with torch.no_grad():
            out = intermediate_layer.dense(x)
            return torch.nn.functional.gelu(out)

    # Custom ops
    def tc_op(x):
        with torch.no_grad():
            return tc_layer(x)

    def wmma_op(x):
        with torch.no_grad():
            return wmma_layer(x)

    configs = configs or COMPARISON_CONFIGS
    comparison_results = []

    print("\n" + "-"*100)
    print(f"{'Config':<15} {'TC Time (ms)':<15} {'WMMA Time (ms)':<15} {'Speedup':<12} {'Winner':<10}")
    print("-"*100)

    for name, batch, seq_len in configs:
        # Create inputs
        x = torch.randn(batch, seq_len, HIDDEN_SIZE, device=device)

        # Benchmark Thread-Coarsening
        tc_result = bench.benchmark(
            op_fn=tc_op,
            op_name=f"TC_{name}",
            inputs=(x,),
            config={
                'batch': batch,
                'seq_len': seq_len,
                'm': batch * seq_len,
                'n': INTERMEDIATE_SIZE,
                'k': HIDDEN_SIZE
            },
            reference_fn=pytorch_reference
        )

        # Benchmark WMMA
        wmma_result = bench.benchmark(
            op_fn=wmma_op,
            op_name=f"WMMA_{name}",
            inputs=(x,),
            config={
                'batch': batch,
                'seq_len': seq_len,
                'm': batch * seq_len,
                'n': INTERMEDIATE_SIZE,
                'k': HIDDEN_SIZE
            },
            reference_fn=pytorch_reference
        )

        # Extract metrics
        tc_time = tc_result.custom_result.mean_time * 1000
        wmma_time = wmma_result.custom_result.mean_time * 1000
        speedup = tc_time / wmma_time
        winner = "WMMA" if speedup > 1 else "TC"

        # GPU utilization
        tc_util = tc_result.custom_result.hardware_stats.gpu_utilization.get('mean', 0) if tc_result.custom_result.hardware_stats else 0
        wmma_util = wmma_result.custom_result.hardware_stats.gpu_utilization.get('mean', 0) if wmma_result.custom_result.hardware_stats else 0

        print(f"{name:<15} {tc_time:<15.3f} {wmma_time:<15.3f} {speedup:<12.2f}x {winner:<10}")

        comparison_results.append({
            'name': name,
            'batch': batch,
            'seq_len': seq_len,
            'tc_time_ms': tc_time,
            'wmma_time_ms': wmma_time,
            'speedup': speedup,
            'winner': winner,
            'tc_gpu_util': tc_util,
            'wmma_gpu_util': wmma_util,
            'tc_memory_mb': tc_result.custom_result.peak_memory_mb,
            'wmma_memory_mb': wmma_result.custom_result.peak_memory_mb,
            'tc_throughput': tc_result.custom_result.throughput,
            'wmma_throughput': wmma_result.custom_result.throughput,
        })

    print("-"*100)

    # Summary statistics
    speedups = [r['speedup'] for r in comparison_results]
    wmma_wins = sum(1 for r in comparison_results if r['winner'] == 'WMMA')
    tc_wins = len(comparison_results) - wmma_wins

    print(f"\nSummary:")
    print(f"  Average speedup: {np.mean(speedups):.2f}x")
    print(f"  WMMA wins: {wmma_wins}/{len(comparison_results)}")
    print(f"  TC wins: {tc_wins}/{len(comparison_results)}")

    return comparison_results


def run_accuracy_comparison(
    intermediate_layer,
    configs: List[tuple] = None
):
    """Compare numerical accuracy between implementations."""
    if not CUSTOM_AVAILABLE:
        print("Error: Custom operators not available")
        return

    print("\n" + "="*80)
    print("ACCURACY COMPARISON")
    print("="*80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tc_layer = BertIntermediateThreadCoarse(intermediate_layer)
    tc_layer.to(device)
    tc_layer.eval()

    wmma_layer = BertIntermediateWMMAGelu(intermediate_layer.dense)
    wmma_layer.to(device)
    wmma_layer.eval()

    configs = configs or COMPARISON_CONFIGS[:3]  # Test a few configs

    print(f"\n{'Config':<15} {'TC vs Torch':<20} {'WMMA vs Torch':<20} {'TC vs WMMA':<20}")
    print("-"*80)

    for name, batch, seq_len in configs:
        x = torch.randn(batch, seq_len, HIDDEN_SIZE, device=device)

        with torch.no_grad():
            ref_out = intermediate_layer.dense(x)
            ref_out = torch.nn.functional.gelu(ref_out)

            tc_out = tc_layer(x)
            wmma_out = wmma_layer(x)

        # Compute errors
        tc_vs_ref = float(torch.abs(tc_out - ref_out).max())
        wmma_vs_ref = float(torch.abs(wmma_out - ref_out).max())
        tc_vs_wmma = float(torch.abs(tc_out - wmma_out).max())

        print(f"{name:<15} {tc_vs_ref:<20.6e} {wmma_vs_ref:<20.6e} {tc_vs_wmma:<20.6e}")

    print("-"*80)


def export_comparison_csv(results: List[Dict[str, Any]], output_path: str):
    """Export comparison results to CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'name', 'batch', 'seq_len',
            'tc_time_ms', 'wmma_time_ms', 'speedup', 'winner',
            'tc_gpu_util', 'wmma_gpu_util',
            'tc_memory_mb', 'wmma_memory_mb'
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nResults exported to: {output_path}")


def plot_comparison(results: List[Dict[str, Any]], output_path: str):
    """Generate comparison plots."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not available. Install with: pip install matplotlib")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('WMMA vs Thread-Coarsening Comparison', fontsize=16)

    configs = [r['name'] for r in results]
    x_pos = np.arange(len(configs))

    # 1. Execution time
    ax = axes[0, 0]
    tc_times = [r['tc_time_ms'] for r in results]
    wmma_times = [r['wmma_time_ms'] for r in results]

    width = 0.35
    ax.bar(x_pos - width/2, tc_times, width, label='Thread-Coarsening', alpha=0.8)
    ax.bar(x_pos + width/2, wmma_times, width, label='WMMA', alpha=0.8)
    ax.set_ylabel('Time (ms)')
    ax.set_title('Execution Time')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 2. Speedup
    ax = axes[0, 1]
    speedups = [r['speedup'] for r in results]
    colors = ['green' if s > 1 else 'red' for s in speedups]
    ax.bar(configs, speedups, color=colors, alpha=0.7)
    ax.axhline(y=1, color='black', linestyle='--', alpha=0.5)
    ax.set_ylabel('Speedup (TC/WMMA)')
    ax.set_title('Speedup ( >1 means WMMA faster)')
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)

    # 3. GPU Utilization
    ax = axes[1, 0]
    tc_util = [r['tc_gpu_util'] for r in results]
    wmma_util = [r['wmma_gpu_util'] for r in results]

    ax.bar(x_pos - width/2, tc_util, width, label='Thread-Coarsening', alpha=0.8)
    ax.bar(x_pos + width/2, wmma_util, width, label='WMMA', alpha=0.8)
    ax.set_ylabel('GPU Utilization (%)')
    ax.set_title('GPU Utilization')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 4. Memory Usage
    ax = axes[1, 1]
    tc_mem = [r['tc_memory_mb'] for r in results]
    wmma_mem = [r['wmma_memory_mb'] for r in results]

    ax.bar(x_pos - width/2, tc_mem, width, label='Thread-Coarsening', alpha=0.8)
    ax.bar(x_pos + width/2, wmma_mem, width, label='WMMA', alpha=0.8)
    ax.set_ylabel('Peak Memory (MB)')
    ax.set_title('Memory Usage')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compare WMMA vs Thread-Coarsening implementations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run comparison
  python -m benchmark.operator_benchmark.compare_implementations

  # Include accuracy test
  python -m benchmark.operator_benchmark.compare_implementations --accuracy

  # Export results to CSV
  python -m benchmark.operator_benchmark.compare_implementations --export-csv -o results/comparison.csv

  # Generate plots
  python -m benchmark.operator_benchmark.compare_implementations --plot -o results/comparison_plot.png
        """
    )

    parser.add_argument(
        '--accuracy',
        action='store_true',
        help="Run accuracy comparison"
    )
    parser.add_argument(
        '--export-csv',
        action='store_true',
        help="Export results to CSV"
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help="Generate comparison plots"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help="Output path for CSV/plot"
    )
    parser.add_argument(
        '--num-iters',
        type=int,
        default=100,
        help="Number of benchmark iterations"
    )
    parser.add_argument(
        '--warmup-iters',
        type=int,
        default=20,
        help="Number of warmup iterations"
    )
    parser.add_argument(
        '--no-hw-monitor',
        action='store_true',
        help="Disable hardware monitoring"
    )

    args = parser.parse_args()

    # Check availability
    if not CUSTOM_AVAILABLE:
        print("Error: Custom operators not available")
        return 1

    if not TRANSFORMERS_AVAILABLE:
        print("Error: transformers library not available")
        return 1

    # Load model
    model_path = project_root / "ckpts" / "bert-base-uncased"
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return 1

    print(f"Loading BERT model from {model_path}...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = BertModel.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()

    intermediate_layer = model.encoder.layer[0].intermediate

    # Configure benchmark
    config = BenchmarkConfig(
        name="wmma_vs_thread_coarse",
        num_iters=args.num_iters,
        warmup_iters=args.warmup_iters,
        enable_hardware_monitor=not args.no_hw_monitor,
        hardware_sample_interval_ms=5,
        verbose=False  # We'll print our own summary
    )

    bench = OperatorBenchmark(config)

    # Run accuracy comparison first
    if args.accuracy:
        run_accuracy_comparison(intermediate_layer)

    # Run performance comparison
    results = run_comparison(bench, intermediate_layer)

    # Export results
    if args.export_csv:
        output_path = args.output or "benchmark/operator_benchmark/results/comparison.csv"
        export_comparison_csv(results, output_path)

    if args.plot:
        output_path = args.output or "benchmark/operator_benchmark/results/comparison_plot.png"
        plot_comparison(results, output_path)

    # Save benchmark results
    bench.save_results()

    return 0


if __name__ == "__main__":
    # Need to import dataclass for the script
    from dataclasses import dataclass
    sys.exit(main())
