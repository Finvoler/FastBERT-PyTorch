#!/usr/bin/env python3
"""
Benchmark script for BERT custom operators.

Tests:
- BertIntermediateThreadCoarse (Thread-coarsened FFN + GELU)
- BertIntermediateWMMAGelu (WMMA Tensor Core + GELU)
- BertOutputDenseThreadCoarse (Thread-coarsened output layer)

Usage:
    python -m benchmark.operator_benchmark.benchmark_bert_operators
    python -m benchmark.operator_benchmark.benchmark_bert_operators --operator intermediate --sweep
    python -m benchmark.operator_benchmark.benchmark_bert_operators --compare
"""

import sys
import os
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from benchmark.operator_benchmark import OperatorBenchmark, BenchmarkConfig

# Import custom operators
try:
    from custom_bert.layers import (
        BertIntermediateThreadCoarse,
        BertIntermediateWMMAGelu,
        BertOutputDenseThreadCoarse
    )
    CUSTOM_OPERATORS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import custom operators: {e}")
    CUSTOM_OPERATORS_AVAILABLE = False

try:
    from transformers import BertModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Warning: transformers not available")
    TRANSFORMERS_AVAILABLE = False


# ============================================================================
# Configuration
# ============================================================================

# BERT-base dimensions
BERT_HIDDEN_SIZE = 768
BERT_INTERMEDIATE_SIZE = 3072

# Test configurations covering various batch sizes and sequence lengths
TEST_CONFIGS = [
    # Small batch, short sequence
    {'batch': 1, 'seq_len': 64, 'name': 'tiny'},
    # Medium batch, medium sequence
    {'batch': 8, 'seq_len': 128, 'name': 'medium'},
    # Large batch, long sequence
    {'batch': 16, 'seq_len': 256, 'name': 'large'},
    # Inference-like: batch=1, long sequence
    {'batch': 1, 'seq_len': 512, 'name': 'inference'},
    # Training-like: larger batch
    {'batch': 32, 'seq_len': 128, 'name': 'training'},
]

# Parameter sweep configurations
SWEEP_CONFIGS = {
    'batch': [1, 2, 4, 8, 16, 32, 64],
    'seq_len': [32, 64, 128, 256, 512],
}


# ============================================================================
# Test Functions
# ============================================================================

def create_intermediate_inputs(config):
    """Create inputs for intermediate layer benchmark."""
    batch = config['batch']
    seq_len = config['seq_len']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    x = torch.randn(batch, seq_len, BERT_HIDDEN_SIZE, device=device)
    return (x,)


def create_output_inputs(config):
    """Create inputs for output layer benchmark."""
    batch = config['batch']
    seq_len = config['seq_len']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    x = torch.randn(batch, seq_len, BERT_INTERMEDIATE_SIZE, device=device)
    return (x,)


def benchmark_thread_coarse_intermediate(
    bench: OperatorBenchmark,
    original_intermediate,
    configs: list = None
):
    """Benchmark BertIntermediateThreadCoarse operator."""
    if not CUSTOM_OPERATORS_AVAILABLE:
        print("Skipping thread-coarse intermediate: custom operators not available")
        return

    print("\n" + "="*80)
    print("BERT INTERMEDIATE LAYER - THREAD-COARSENING")
    print("="*80)

    # Create custom layer
    custom_layer = BertIntermediateThreadCoarse(original_intermediate)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    custom_layer.to(device)
    custom_layer.eval()

    # Reference function (original dense + GELU)
    def reference_fn(x):
        with torch.no_grad():
            out = original_intermediate.dense(x)
            return torch.nn.functional.gelu(out)

    # Custom function
    def custom_fn(x):
        with torch.no_grad():
            return custom_layer(x)

    configs = configs or TEST_CONFIGS

    for cfg in configs:
        batch, seq_len = cfg['batch'], cfg['seq_len']

        inputs = create_intermediate_inputs(cfg)

        bench.benchmark(
            op_fn=custom_fn,
            op_name=f"ThreadCoarseIntermediate_{cfg['name']}" if 'name' in cfg else f"ThreadCoarseIntermediate_b{batch}_s{seq_len}",
            inputs=inputs,
            config={
                'batch': batch,
                'seq_len': seq_len,
                'm': batch * seq_len,
                'n': BERT_INTERMEDIATE_SIZE,
                'k': BERT_HIDDEN_SIZE
            },
            reference_fn=reference_fn
        )


def benchmark_wmma_intermediate(
    bench: OperatorBenchmark,
    original_dense,
    configs: list = None
):
    """Benchmark BertIntermediateWMMAGelu operator."""
    if not CUSTOM_OPERATORS_AVAILABLE:
        print("Skipping WMMA intermediate: custom operators not available")
        return

    print("\n" + "="*80)
    print("BERT INTERMEDIATE LAYER - WMMA TENSOR CORE")
    print("="*80)

    # Create custom layer
    custom_layer = BertIntermediateWMMAGelu(original_dense)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    custom_layer.to(device)
    custom_layer.eval()

    # Reference function (original dense + GELU)
    def reference_fn(x):
        with torch.no_grad():
            out = original_dense(x)
            return torch.nn.functional.gelu(out)

    # Custom function
    def custom_fn(x):
        with torch.no_grad():
            return custom_layer(x)

    configs = configs or TEST_CONFIGS

    for cfg in configs:
        batch, seq_len = cfg['batch'], cfg['seq_len']

        inputs = create_intermediate_inputs(cfg)

        bench.benchmark(
            op_fn=custom_fn,
            op_name=f"WMMAIntermediate_{cfg['name']}" if 'name' in cfg else f"WMMAIntermediate_b{batch}_s{seq_len}",
            inputs=inputs,
            config={
                'batch': batch,
                'seq_len': seq_len,
                'm': batch * seq_len,
                'n': BERT_INTERMEDIATE_SIZE,
                'k': BERT_HIDDEN_SIZE
            },
            reference_fn=reference_fn
        )


def benchmark_thread_coarse_output(
    bench: OperatorBenchmark,
    original_output_dense,
    configs: list = None
):
    """Benchmark BertOutputDenseThreadCoarse operator."""
    if not CUSTOM_OPERATORS_AVAILABLE:
        print("Skipping thread-coarse output: custom operators not available")
        return

    print("\n" + "="*80)
    print("BERT OUTPUT DENSE LAYER - THREAD-COARSENING")
    print("="*80)

    # Create custom layer
    custom_layer = BertOutputDenseThreadCoarse(original_output_dense)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    custom_layer.to(device)
    custom_layer.eval()

    # Reference function (just dense, no activation)
    def reference_fn(x):
        with torch.no_grad():
            return original_output_dense(x)

    # Custom function
    def custom_fn(x):
        with torch.no_grad():
            return custom_layer(x)

    configs = configs or TEST_CONFIGS

    for cfg in configs:
        batch, seq_len = cfg['batch'], cfg['seq_len']

        inputs = create_output_inputs(cfg)

        bench.benchmark(
            op_fn=custom_fn,
            op_name=f"ThreadCoarseOutput_{cfg['name']}" if 'name' in cfg else f"ThreadCoarseOutput_b{batch}_s{seq_len}",
            inputs=inputs,
            config={
                'batch': batch,
                'seq_len': seq_len,
                'm': batch * seq_len,
                'n': BERT_HIDDEN_SIZE,
                'k': BERT_INTERMEDIATE_SIZE
            },
            reference_fn=reference_fn
        )


def sweep_intermediate(bench: OperatorBenchmark, original_intermediate, use_wmma=False):
    """Parameter sweep for intermediate layer."""
    if not CUSTOM_OPERATORS_AVAILABLE:
        print("Skipping sweep: custom operators not available")
        return

    print("\n" + "="*80)
    print(f"PARAMETER SWEEP - {'WMMA' if use_wmma else 'Thread-Coarsening'} INTERMEDIATE")
    print("="*80)

    if use_wmma:
        custom_layer = BertIntermediateWMMAGelu(original_intermediate.dense)
        name_prefix = "WMMAIntermediate"
    else:
        custom_layer = BertIntermediateThreadCoarse(original_intermediate)
        name_prefix = "ThreadCoarseIntermediate"

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    custom_layer.to(device)
    custom_layer.eval()

    def custom_fn(x):
        with torch.no_grad():
            return custom_layer(x)

    def reference_fn(x):
        with torch.no_grad():
            out = original_intermediate.dense(x)
            return torch.nn.functional.gelu(out)

    # Sweep over batch sizes
    print("\n--- Sweeping batch sizes ---")
    bench.sweep(
        op_fn=custom_fn,
        op_name=f"{name_prefix}_batch_sweep",
        input_generator=create_intermediate_inputs,
        param_grid={'batch': SWEEP_CONFIGS['batch'], 'seq_len': [128]},
        reference_fn=reference_fn
    )

    # Sweep over sequence lengths
    print("\n--- Sweeping sequence lengths ---")
    bench.sweep(
        op_fn=custom_fn,
        op_name=f"{name_prefix}_seq_sweep",
        input_generator=create_intermediate_inputs,
        param_grid={'batch': [16], 'seq_len': SWEEP_CONFIGS['seq_len']},
        reference_fn=reference_fn
    )


def compare_implementations(bench: OperatorBenchmark, original_intermediate):
    """Compare Thread-Coarsening vs WMMA implementations."""
    if not CUSTOM_OPERATORS_AVAILABLE:
        print("Skipping comparison: custom operators not available")
        return

    print("\n" + "="*80)
    print("COMPARISON: THREAD-COARSENING vs WMMA")
    print("="*80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create both implementations
    thread_coarse_layer = BertIntermediateThreadCoarse(original_intermediate)
    thread_coarse_layer.to(device)
    thread_coarse_layer.eval()

    wmma_layer = BertIntermediateWMMAGelu(original_intermediate.dense)
    wmma_layer.to(device)
    wmma_layer.eval()

    # Reference
    def reference_fn(x):
        with torch.no_grad():
            out = original_intermediate.dense(x)
            return torch.nn.functional.gelu(out)

    def thread_coarse_fn(x):
        with torch.no_grad():
            return thread_coarse_layer(x)

    def wmma_fn(x):
        with torch.no_grad():
            return wmma_layer(x)

    # Test configurations
    compare_configs = [
        {'batch': 1, 'seq_len': 64, 'name': 'tiny'},
        {'batch': 8, 'seq_len': 128, 'name': 'medium'},
        {'batch': 16, 'seq_len': 256, 'name': 'large'},
        {'batch': 32, 'seq_len': 128, 'name': 'training'},
    ]

    print("\n--- Thread-Coarsening ---")
    for cfg in compare_configs:
        inputs = create_intermediate_inputs(cfg)
        bench.benchmark(
            op_fn=thread_coarse_fn,
            op_name=f"Compare_TC_{cfg['name']}",
            inputs=inputs,
            config={
                'batch': cfg['batch'],
                'seq_len': cfg['seq_len'],
                'm': cfg['batch'] * cfg['seq_len'],
                'n': BERT_INTERMEDIATE_SIZE,
                'k': BERT_HIDDEN_SIZE
            },
            reference_fn=reference_fn
        )

    print("\n--- WMMA ---")
    for cfg in compare_configs:
        inputs = create_intermediate_inputs(cfg)
        bench.benchmark(
            op_fn=wmma_fn,
            op_name=f"Compare_WMMA_{cfg['name']}",
            inputs=inputs,
            config={
                'batch': cfg['batch'],
                'seq_len': cfg['seq_len'],
                'm': cfg['batch'] * cfg['seq_len'],
                'n': BERT_INTERMEDIATE_SIZE,
                'k': BERT_HIDDEN_SIZE
            },
            reference_fn=reference_fn
        )


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark BERT custom operators",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Benchmark all operators
  python -m benchmark.operator_benchmark.benchmark_bert_operators --all

  # Benchmark only intermediate layer with thread-coarsening
  python -m benchmark.operator_benchmark.benchmark_bert_operators --operator intermediate --method thread-coarse

  # Parameter sweep
  python -m benchmark.operator_benchmark.benchmark_bert_operators --operator intermediate --sweep

  # Compare implementations
  python -m benchmark.operator_benchmark.benchmark_bert_operators --compare

  # Save results to specific directory
  python -m benchmark.operator_benchmark.benchmark_bert_operators --all -o results/my_run
        """
    )

    parser.add_argument(
        '--operator', '-o',
        choices=['intermediate', 'output', 'all'],
        default='all',
        help="Which operator to benchmark"
    )
    parser.add_argument(
        '--method', '-m',
        choices=['thread-coarse', 'wmma', 'all'],
        default='all',
        help="Which implementation method to use"
    )
    parser.add_argument(
        '--sweep',
        action='store_true',
        help="Run parameter sweep instead of fixed configs"
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help="Compare thread-coarsening vs WMMA implementations"
    )
    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help="Run all benchmarks (intermediate, output, comparison)"
    )
    parser.add_argument(
        '--output-dir', '-out',
        type=str,
        default=None,
        help="Output directory for results"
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
    if not CUSTOM_OPERATORS_AVAILABLE:
        print("Error: Custom operators not available. Please compile the CUDA extensions first.")
        return 1

    if not TRANSFORMERS_AVAILABLE:
        print("Error: transformers library not available. Install with: pip install transformers")
        return 1

    # Load model
    model_path = project_root / "ckpts" / "bert-base-uncased"
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please download the model first:")
        print("  from transformers import BertModel")
        print("  BertModel.from_pretrained('bert-base-uncased').save_pretrained('ckpts/bert-base-uncased')")
        return 1

    print(f"Loading BERT model from {model_path}...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = BertModel.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()

    # Get reference layers
    intermediate_layer = model.encoder.layer[0].intermediate
    output_dense_layer = model.encoder.layer[0].output.dense

    # Configure benchmark
    config = BenchmarkConfig(
        name="bert_operators",
        num_iters=args.num_iters,
        warmup_iters=args.warmup_iters,
        enable_hardware_monitor=not args.no_hw_monitor,
        hardware_sample_interval_ms=5,
        output_dir=args.output_dir,
        verbose=True
    )

    bench = OperatorBenchmark(config)

    # Run benchmarks
    if args.all or args.compare:
        compare_implementations(bench, intermediate_layer)

    if args.all:
        # Thread-coarsening
        benchmark_thread_coarse_intermediate(bench, intermediate_layer)
        benchmark_wmma_intermediate(bench, intermediate_layer.dense)
        benchmark_thread_coarse_output(bench, output_dense_layer)
    else:
        if args.operator in ['intermediate', 'all']:
            if args.sweep:
                if args.method in ['thread-coarse', 'all']:
                    sweep_intermediate(bench, intermediate_layer, use_wmma=False)
                if args.method in ['wmma', 'all']:
                    sweep_intermediate(bench, intermediate_layer, use_wmma=True)
            else:
                if args.method in ['thread-coarse', 'all']:
                    benchmark_thread_coarse_intermediate(bench, intermediate_layer)
                if args.method in ['wmma', 'all']:
                    benchmark_wmma_intermediate(bench, intermediate_layer.dense)

        if args.operator in ['output', 'all']:
            if not args.sweep:
                benchmark_thread_coarse_output(bench, output_dense_layer)

    # Save and print summary
    bench.save_results()
    bench.print_summary()

    return 0


if __name__ == "__main__":
    sys.exit(main())
