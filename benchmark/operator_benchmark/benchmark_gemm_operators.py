#!/usr/bin/env python3
"""
Benchmark script for GEMM operators.

Tests various GEMM implementations:
- PyTorch native (torch.nn.Linear, torch.bmm, torch.matmul)
- Custom CUDA implementations (bert_gemm, bert_gemm_thread_coarse)

Usage:
    python -m benchmark.operator_benchmark.benchmark_gemm_operators
    python -m benchmark.operator_benchmark.benchmark_gemm_operators --sweep
    python -m benchmark.operator_benchmark.benchmark_gemm_operators --sizes 128,3072,768
"""

import sys
import os
import argparse
from pathlib import Path
from itertools import product

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from benchmark.operator_benchmark import OperatorBenchmark, BenchmarkConfig

# Try to import custom GEMM implementations
try:
    import bert_gemm
    BERT_GEMM_AVAILABLE = True
except ImportError:
    print("Warning: bert_gemm not available")
    BERT_GEMM_AVAILABLE = False

try:
    import bert_gemm_thread_coarse
    BERT_GEMM_THREAD_COARSE_AVAILABLE = True
except ImportError:
    print("Warning: bert_gemm_thread_coarse not available")
    BERT_GEMM_THREAD_COARSE_AVAILABLE = False


# ============================================================================
# Configuration
# ============================================================================

# Common GEMM sizes for BERT
# Format: (name, M, N, K)
BERT_GEMM_SIZES = [
    # Intermediate layer (768 -> 3072)
    ("bert_inter_tiny", 128, 3072, 768),     # batch=1, seq=128
    ("bert_inter_small", 512, 3072, 768),    # batch=4, seq=128
    ("bert_inter_medium", 1024, 3072, 768),  # batch=8, seq=128
    ("bert_inter_large", 2048, 3072, 768),   # batch=16, seq=128
    ("bert_inter_xlarge", 4096, 3072, 768),  # batch=32, seq=128

    # Output layer (3072 -> 768)
    ("bert_output_tiny", 128, 768, 3072),
    ("bert_output_small", 512, 768, 3072),
    ("bert_output_medium", 1024, 768, 3072),
    ("bert_output_large", 2048, 768, 3072),
    ("bert_output_xlarge", 4096, 768, 3072),
]

# Parameter sweep ranges
SWEEP_RANGES = {
    'M': [64, 128, 256, 512, 1024, 2048, 4096, 8192],
    'N': [256, 512, 768, 1024, 2048, 3072, 4096],
    'K': [256, 512, 768, 1024, 2048],
}


# ============================================================================
# Input Generators
# ============================================================================

def create_gemm_inputs(config):
    """Create inputs for GEMM benchmark: C = A @ B where A is (M, K), B is (K, N)"""
    M = config['M']
    N = config['N']
    K = config['K']
    batch = config.get('batch', 1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if batch > 1:
        A = torch.randn(batch, M, K, device=device)
        B = torch.randn(batch, K, N, device=device)
    else:
        A = torch.randn(M, K, device=device)
        B = torch.randn(K, N, device=device)

    return (A, B)


def create_linear_inputs(config):
    """Create inputs for Linear layer benchmark."""
    batch = config['batch']
    in_features = config['K']  # K
    out_features = config['N']  # N
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    layer = torch.nn.Linear(in_features, out_features, bias=True).to(device).eval()
    x = torch.randn(batch, in_features, device=device)

    return (layer, x)


# ============================================================================
# Reference Implementations
# ============================================================================

def gemm_torch_bmm(A, B):
    """Reference GEMM using torch.bmm for batched, torch.mm for single."""
    if A.dim() == 3:
        return torch.bmm(A, B)
    else:
        return torch.mm(A, B)


def gemm_torch_matmul(A, B):
    """Reference GEMM using torch.matmul."""
    return torch.matmul(A, B)


def linear_torch_reference(layer, x):
    """Reference Linear layer."""
    return layer(x)


# ============================================================================
# Custom Implementations
# ============================================================================

def gemm_bert_gemm_forward(A, B, use_gelu=False, output_fp32=False):
    """Wrapper for bert_gemm forward."""
    if not BERT_GEMM_AVAILABLE:
        raise RuntimeError("bert_gemm not available")

    # bert_gemm expects weight to be transposed (K, N) format
    # Our B is (K, N) or (batch, K, N)

    # For now, fall back to torch
    return torch.matmul(A, B)


def gemm_thread_coarse_forward(A, B, use_gelu=False, output_fp32=True):
    """Wrapper for bert_gemm_thread_coarse forward."""
    if not BERT_GEMM_THREAD_COARSE_AVAILABLE:
        raise RuntimeError("bert_gemm_thread_coarse not available")

    # bert_gemm_thread_coarse expects:
    # - x: (M, K)
    # - weight: (K, N)
    # - bias: (N,)

    # Create dummy bias
    device = A.device
    if A.dim() == 3:
        batch, M, K = A.shape
        N = B.shape[-1]
        bias = torch.zeros(N, device=device)
        # Reshape for batched
        A_flat = A.view(-1, K)
        B_flat = B.view(-1, K, N) if B.dim() == 3 else B.unsqueeze(0).expand(A.shape[0], -1, -1)

        # For batched, process each
        results = []
        for i in range(batch):
            out = bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
                A[i], B[i] if B.dim() == 3 else B,
                bias, use_gelu=use_gelu, output_fp32=output_fp32
            )
            results.append(out)
        return torch.stack(results)
    else:
        M, K = A.shape
        N = B.shape[-1]
        bias = torch.zeros(N, device=device)

        return bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
            A, B if B.dim() == 2 else B.squeeze(0),
            bias, use_gelu=use_gelu, output_fp32=output_fp32
        )


# ============================================================================
# Benchmark Functions
# ============================================================================

def benchmark_gemm_pytorch(bench: OperatorBenchmark, sizes: list = None):
    """Benchmark PyTorch GEMM implementations."""
    print("\n" + "="*80)
    print("PyTorch GEMM BENCHMARK")
    print("="*80)

    sizes = sizes or BERT_GEMM_SIZES

    for name, M, N, K in sizes:
        config = {'M': M, 'N': N, 'K': K, 'batch': 1}
        inputs = create_gemm_inputs(config)

        # Benchmark torch.bmm
        bench.benchmark(
            op_fn=gemm_torch_bmm,
            op_name=f"torch_bmm_{name}",
            inputs=inputs,
            config=config
        )

        # Also benchmark torch.matmul for comparison
        bench.benchmark(
            op_fn=gemm_torch_matmul,
            op_name=f"torch_matmul_{name}",
            inputs=inputs,
            config=config
        )


def benchmark_gemm_custom(bench: OperatorBenchmark, sizes: list = None):
    """Benchmark custom GEMM implementations."""
    print("\n" + "="*80)
    print("CUSTOM GEMM BENCHMARK")
    print("="*80)

    sizes = sizes or BERT_GEMM_SIZES

    if not BERT_GEMM_THREAD_COARSE_AVAILABLE:
        print("Skipping custom GEMM: implementations not available")
        print("To enable, compile the CUDA extensions first.")
        return

    for name, M, N, K in sizes:
        config = {'M': M, 'N': N, 'K': K, 'batch': 1}
        inputs = create_gemm_inputs(config)

        # Benchmark thread-coarsened
        try:
            bench.benchmark(
                op_fn=lambda A, B: gemm_thread_coarse_forward(A, B, use_gelu=False),
                op_name=f"thread_coarse_{name}",
                inputs=inputs,
                config=config,
                reference_fn=gemm_torch_bmm
            )
        except Exception as e:
            print(f"  Error benchmarking thread_coarse_{name}: {e}")


def benchmark_linear_comparison(bench: OperatorBenchmark):
    """Compare PyTorch Linear vs manual GEMM."""
    print("\n" + "="*80)
    print("LINEAR LAYER COMPARISON")
    print("="*80)

    # Test various input/output sizes
    test_sizes = [
        {'batch': 1, 'K': 768, 'N': 3072, 'name': 'bert_inter'},
        {'batch': 16, 'K': 768, 'N': 3072, 'name': 'bert_inter_batch16'},
        {'batch': 1, 'K': 3072, 'N': 768, 'name': 'bert_output'},
        {'batch': 16, 'K': 3072, 'N': 768, 'name': 'bert_output_batch16'},
    ]

    for cfg in test_sizes:
        inputs = create_linear_inputs(cfg)

        # PyTorch Linear
        bench.benchmark(
            op_fn=linear_torch_reference,
            op_name=f"Linear_{cfg['name']}",
            inputs=inputs,
            config=cfg
        )


def sweep_gemm_sizes(bench: OperatorBenchmark, sweep_config: dict = None):
    """Parameter sweep over GEMM sizes."""
    print("\n" + "="*80)
    print("GEMM PARAMETER SWEEP")
    print("="*80)

    sweep_config = sweep_config or SWEEP_RANGES

    # Sweep M (rows)
    print("\n--- Sweeping M (rows) ---")
    bench.sweep(
        op_fn=gemm_torch_bmm,
        op_name="gemm_sweep_M",
        input_generator=create_gemm_inputs,
        param_grid={'M': sweep_config['M'], 'N': [3072], 'K': [768], 'batch': [1]}
    )

    # Sweep N (columns/hidden size)
    print("\n--- Sweeping N (columns) ---")
    bench.sweep(
        op_fn=gemm_torch_bmm,
        op_name="gemm_sweep_N",
        input_generator=create_gemm_inputs,
        param_grid={'M': [1024], 'N': sweep_config['N'], 'K': [768], 'batch': [1]}
    )

    # Sweep K (inner dimension)
    print("\n--- Sweeping K (inner dim) ---")
    bench.sweep(
        op_fn=gemm_torch_bmm,
        op_name="gemm_sweep_K",
        input_generator=create_gemm_inputs,
        param_grid={'M': [1024], 'N': [3072], 'K': sweep_config['K'], 'batch': [1]}
    )


def sweep_batch_size(bench: OperatorBenchmark):
    """Sweep batch sizes for batched GEMM."""
    print("\n" + "="*80)
    print("BATCH SIZE SWEEP")
    print("="*80)

    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]

    print("\n--- PyTorch bmm ---")
    bench.sweep(
        op_fn=gemm_torch_bmm,
        op_name="bmm_batch_sweep",
        input_generator=create_gemm_inputs,
        param_grid={'M': [128], 'N': [3072], 'K': [768], 'batch': batch_sizes}
    )

    if BERT_GEMM_THREAD_COARSE_AVAILABLE:
        print("\n--- Thread-Coarsened ---")
        # Note: batched operation needs special handling
        for batch in batch_sizes:
            config = {'M': 128, 'N': 3072, 'K': 768, 'batch': batch}
            inputs = create_gemm_inputs(config)

            try:
                bench.benchmark(
                    op_fn=lambda A, B: gemm_thread_coarse_forward(A, B, use_gelu=False),
                    op_name=f"thread_coarse_batch_{batch}",
                    inputs=inputs,
                    config=config,
                    reference_fn=gemm_torch_bmm
                )
            except Exception as e:
                print(f"  Error at batch={batch}: {e}")


def analyze_roofline(bench: OperatorBenchmark):
    """Run specific benchmarks for roofline model analysis."""
    print("\n" + "="*80)
    print("ROOFLINE ANALYSIS BENCHMARKS")
    print("="*80)

    # Arithmetic intensity = FLOPs / Bytes
    # For GEMM: FLOPs = 2*M*N*K, Bytes = M*K + K*N + M*N (assuming FP32)

    # Compute-bound: large matrices
    compute_bound_sizes = [
        ("compute_large", 4096, 4096, 4096),
        ("compute_medium", 2048, 2048, 2048),
    ]

    # Memory-bound: small matrices or skinny matrices
    memory_bound_sizes = [
        ("mem Skinny", 8192, 128, 128),
        ("mem_small", 128, 128, 128),
        ("mem_vec", 1, 4096, 4096),  # Vector-matrix
    ]

    print("\n--- Compute-bound ---")
    for name, M, N, K in compute_bound_sizes:
        config = {'M': M, 'N': N, 'K': K, 'batch': 1}
        inputs = create_gemm_inputs(config)

        bench.benchmark(
            op_fn=gemm_torch_bmm,
            op_name=f"roofline_compute_{name}",
            inputs=inputs,
            config=config
        )

    print("\n--- Memory-bound ---")
    for name, M, N, K in memory_bound_sizes:
        config = {'M': M, 'N': N, 'K': K, 'batch': 1}
        inputs = create_gemm_inputs(config)

        bench.benchmark(
            op_fn=gemm_torch_bmm,
            op_name=f"roofline_mem_{name}",
            inputs=inputs,
            config=config
        )


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark GEMM operators",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Benchmark all GEMM implementations
  python -m benchmark.operator_benchmark.benchmark_gemm_operators --all

  # Parameter sweep
  python -m benchmark.operator_benchmark.benchmark_gemm_operators --sweep

  # Test specific sizes
  python -m benchmark.operator_benchmark.benchmark_gemm_operators --sizes 1024,3072,768

  # Batch size sweep
  python -m benchmark.operator_benchmark.benchmark_gemm_operators --batch-sweep

  # Roofline analysis
  python -m benchmark.operator_benchmark.benchmark_gemm_operators --roofline
        """
    )

    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help="Run all benchmarks"
    )
    parser.add_argument(
        '--pytorch-only',
        action='store_true',
        help="Only benchmark PyTorch implementations"
    )
    parser.add_argument(
        '--custom-only',
        action='store_true',
        help="Only benchmark custom implementations"
    )
    parser.add_argument(
        '--sweep',
        action='store_true',
        help="Run parameter sweep"
    )
    parser.add_argument(
        '--batch-sweep',
        action='store_true',
        help="Sweep batch sizes"
    )
    parser.add_argument(
        '--roofline',
        action='store_true',
        help="Run roofline analysis benchmarks"
    )
    parser.add_argument(
        '--sizes',
        type=str,
        help="Specific sizes to test (format: M,N,K or name1:M,N,K;name2:M,N,K)"
    )
    parser.add_argument(
        '--linear',
        action='store_true',
        help="Benchmark Linear layer"
    )
    parser.add_argument(
        '--output-dir', '-o',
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

    # Parse custom sizes
    custom_sizes = None
    if args.sizes:
        custom_sizes = []
        parts = args.sizes.split(';')
        for part in parts:
            if ':' in part:
                name, sizes = part.split(':')
                M, N, K = map(int, sizes.split(','))
            else:
                M, N, K = map(int, part.split(','))
                name = f"custom_{M}x{N}x{K}"
            custom_sizes.append((name, M, N, K))

    # Configure benchmark
    config = BenchmarkConfig(
        name="gemm_operators",
        num_iters=args.num_iters,
        warmup_iters=args.warmup_iters,
        enable_hardware_monitor=not args.no_hw_monitor,
        hardware_sample_interval_ms=5,
        output_dir=args.output_dir,
        verbose=True
    )

    bench = OperatorBenchmark(config)

    # Run benchmarks
    if args.all:
        benchmark_gemm_pytorch(bench)
        benchmark_gemm_custom(bench)
        benchmark_linear_comparison(bench)
    elif args.pytorch_only:
        benchmark_gemm_pytorch(bench, custom_sizes)
    elif args.custom_only:
        benchmark_gemm_custom(bench, custom_sizes)
    elif args.sweep:
        sweep_gemm_sizes(bench)
    elif args.batch_sweep:
        sweep_batch_size(bench)
    elif args.roofline:
        analyze_roofline(bench)
    elif args.linear:
        benchmark_linear_comparison(bench)
    elif custom_sizes:
        benchmark_gemm_pytorch(bench, custom_sizes)
        benchmark_gemm_custom(bench, custom_sizes)
    else:
        # Default: run PyTorch benchmarks
        benchmark_gemm_pytorch(bench)

    # Save and print summary
    bench.save_results()
    bench.print_summary()

    return 0


if __name__ == "__main__":
    sys.exit(main())
