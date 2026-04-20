#!/usr/bin/env python3
"""
Example script demonstrating the operator benchmark framework.

Run this script to benchmark your custom operators against PyTorch reference.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from benchmark.operator_benchmark import (
    OperatorBenchmark,
    BenchmarkConfig
)


# ============================================================================
# Example 1: Simple Linear Layer Comparison
# ============================================================================

def create_linear_inputs(config):
    """Create inputs for linear layer benchmark."""
    batch = config['batch']
    in_features = config['in_features']
    out_features = config['out_features']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create layer and inputs
    layer = torch.nn.Linear(in_features, out_features, bias=True).to(device).eval()
    x = torch.randn(batch, in_features, device=device)

    return (layer, x)


def linear_torch_reference(layer, x):
    """Reference PyTorch linear implementation."""
    return layer(x)


# Example: Using custom thread-coarsened implementation
def linear_custom_reference(layer, x):
    """Custom linear implementation placeholder."""
    # Replace this with your actual custom operator
    # For example:
    # import bert_gemm_thread_coarse
    # return bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
    #     x, layer.weight.t(), layer.bias, use_gelu=False, output_fp32=True
    # )
    return layer(x)  # Placeholder


def benchmark_linear():
    """Benchmark linear layer with various configurations."""
    print("\n" + "="*80)
    print("LINEAR LAYER BENCHMARK")
    print("="*80)

    # Configure benchmark
    config = BenchmarkConfig(
        name="linear_layer",
        num_iters=50,
        warmup_iters=10,
        num_repeats=3,
        enable_hardware_monitor=True,
        hardware_sample_interval_ms=5,
        verbose=True
    )

    # Create benchmark instance
    bench = OperatorBenchmark(config)

    # Single configuration benchmark
    print("\n--- Single Configuration ---")
    inputs = create_linear_inputs({
        'batch': 16,
        'in_features': 768,
        'out_features': 3072
    })

    bench.benchmark(
        op_fn=linear_custom_reference,  # Replace with your custom op
        op_name="Linear_768_3072",
        inputs=inputs,
        config={'batch': 16, 'm': 16, 'n': 3072, 'k': 768},
        reference_fn=linear_torch_reference
    )

    # Parameter sweep
    print("\n--- Parameter Sweep ---")
    param_grid = {
        'batch': [1, 4, 8, 16, 32, 64],
        'in_features': [768],
        'out_features': [3072]
    }

    bench.sweep(
        op_fn=linear_custom_reference,
        op_name="Linear_sweep",
        input_generator=create_linear_inputs,
        param_grid=param_grid,
        reference_fn=linear_torch_reference
    )

    # Save results
    bench.save_results()
    bench.print_summary()


# ============================================================================
# Example 2: GEMM (Matrix Multiplication) Comparison
# ============================================================================

def create_gemm_inputs(config):
    """Create inputs for GEMM benchmark."""
    batch = config.get('batch', 1)
    m = config['m']
    n = config['n']
    k = config['k']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    A = torch.randn(batch, m, k, device=device)
    B = torch.randn(batch, k, n, device=device)

    return (A, B)


def gemm_torch_reference(A, B):
    """Reference PyTorch matmul."""
    return torch.bmm(A, B)


def gemm_custom(A, B):
    """Custom GEMM placeholder - replace with your implementation."""
    # Example:
    # import custom_gemm
    # return custom_gemm.gemm_forward(A, B)
    return torch.bmm(A, B)  # Placeholder


def benchmark_gemm():
    """Benchmark GEMM with various sizes."""
    print("\n" + "="*80)
    print("GEMM BENCHMARK")
    print("="*80)

    config = BenchmarkConfig(
        name="gemm",
        num_iters=100,
        warmup_iters=20,
        enable_hardware_monitor=True,
        verbose=True
    )

    bench = OperatorBenchmark(config)

    # Define size configurations
    # Typical BERT sizes: M varies with batch*seq, N=3072 (intermediate), K=768 (hidden)
    size_configs = [
        {'batch': 1, 'm': 128, 'n': 3072, 'k': 768},    # Small
        {'batch': 1, 'm': 512, 'n': 3072, 'k': 768},    # Medium
        {'batch': 16, 'm': 128, 'n': 3072, 'k': 768},   # Large batch
        {'batch': 1, 'm': 1024, 'n': 3072, 'k': 768},   # Long sequence
    ]

    for size_config in size_configs:
        inputs = create_gemm_inputs(size_config)

        bench.benchmark(
            op_fn=gemm_custom,
            op_name=f"GEMM_{size_config['batch']}x{size_config['m']}x{size_config['k']}x{size_config['n']}",
            inputs=inputs,
            config=size_config,
            reference_fn=gemm_torch_reference
        )

    bench.save_results()
    bench.print_summary()


# ============================================================================
# Example 3: Using Your Custom Operators
# ============================================================================

def benchmark_custom_operators():
    """Benchmark your actual custom operators.

    This example shows how to benchmark the thread-coarsened BERT operators.
    """
    print("\n" + "="*80)
    print("CUSTOM OPERATOR BENCHMARK")
    print("="*80)

    try:
        import bert_gemm_thread_coarse
        from custom_bert.layers import BertIntermediateThreadCoarse
        from transformers import BertModel

        # Load model
        model_path = project_root / "ckpts" / "bert-base-uncased"
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Loading model from {model_path}...")
        original_model = BertModel.from_pretrained(model_path, local_files_only=True)
        original_model.to(device)
        original_model.eval()

        # Get the intermediate layer
        intermediate = original_model.encoder.layer[0].intermediate

        # Create custom version
        custom_intermediate = BertIntermediateThreadCoarse(intermediate).to(device)
        custom_intermediate.eval()

        # Reference function
        def intermediate_reference(x):
            with torch.no_grad():
                return intermediate.dense(x)

        # Custom function
        def intermediate_custom(x):
            with torch.no_grad():
                return custom_intermediate(x)

        # Benchmark configurations
        configs = [
            {'batch': 1, 'seq_len': 128, 'hidden': 768, 'intermediate': 3072},
            {'batch': 8, 'seq_len': 128, 'hidden': 768, 'intermediate': 3072},
            {'batch': 16, 'seq_len': 256, 'hidden': 768, 'intermediate': 3072},
            {'batch': 32, 'seq_len': 512, 'hidden': 768, 'intermediate': 3072},
        ]

        bench_config = BenchmarkConfig(
            name="bert_intermediate",
            num_iters=100,
            warmup_iters=20,
            enable_hardware_monitor=True,
            verbose=True
        )

        bench = OperatorBenchmark(bench_config)

        for cfg in configs:
            batch, seq_len, hidden, intermediate_size = (
                cfg['batch'], cfg['seq_len'], cfg['hidden'], cfg['intermediate']
            )

            x = torch.randn(batch, seq_len, hidden, device=device)

            bench.benchmark(
                op_fn=intermediate_custom,
                op_name=f"BertIntermediate_{batch}x{seq_len}",
                inputs=(x,),
                config={
                    'batch': batch,
                    'seq_len': seq_len,
                    'm': batch * seq_len,
                    'n': intermediate_size,
                    'k': hidden
                },
                reference_fn=intermediate_reference
            )

        bench.save_results()
        bench.print_summary()

    except Exception as e:
        print(f"Could not run custom operator benchmark: {e}")
        print("Make sure the custom operators are compiled and available.")


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Run all benchmark examples."""
    import argparse

    parser = argparse.ArgumentParser(description="Operator Benchmark Examples")
    parser.add_argument(
        '--example', '-e',
        choices=['linear', 'gemm', 'custom', 'all'],
        default='all',
        help="Which example to run"
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help="Output directory for results"
    )
    parser.add_argument(
        '--no-hw-monitor',
        action='store_true',
        help="Disable hardware monitoring"
    )

    args = parser.parse_args()

    # Override config based on args
    if args.output_dir:
        BenchmarkConfig.output_dir = args.output_dir

    if args.example == 'linear' or args.example == 'all':
        benchmark_linear()

    if args.example == 'gemm' or args.example == 'all':
        benchmark_gemm()

    if args.example == 'custom' or args.example == 'all':
        benchmark_custom_operators()


if __name__ == "__main__":
    main()
