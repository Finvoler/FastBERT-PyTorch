#!/usr/bin/env python3
"""
Precision analysis for WMMA A100 kernel.

Analyzes the numerical precision of the WMMA A100 implementation
compared to PyTorch FP32 and FP16 baselines.
"""

import torch
import os

# Try to import the WMMA A100 kernel
try:
    import bert_gemm_a100
except ImportError:
    print("Warning: bert_gemm_a100 module not found.")
    bert_gemm_a100 = None

from test_utils import (
    get_device,
    compute_error_metrics,
    print_section
)


def analyze_precision_vs_fp32():
    """Analyze precision compared to PyTorch FP32 baseline."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("Precision Analysis: WMMA A100 vs PyTorch FP32")

    device = get_device()
    print(f"\nDevice: {device}")

    # Test various matrix sizes
    test_cases = [
        (64, 768, 3072),   # FFN1 small
        (128, 768, 3072),  # FFN1 medium
        (256, 768, 3072),  # FFN1 large
        (128, 3072, 768),  # FFN2
    ]

    print("\nMatrix Size (M, K, N) | Max Abs Error | Mean Abs Error | Max Rel Error | Cosine Similarity")
    print("-" * 100)

    for M, K, N in test_cases:
        # Create test data
        x_fp32 = torch.randn(M, K, device=device)
        w_fp32 = torch.randn(K, N, device=device)
        b_fp32 = torch.randn(N, device=device)

        # Reference: PyTorch FP32
        with torch.no_grad():
            ref_out = torch.nn.functional.linear(x_fp32, w_fp32.t(), b_fp32)
            ref_out = torch.nn.functional.gelu(ref_out)

        # WMMA A100 (FP16 computation)
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x_fp32.half(), w_fp32.half().t(), b_fp32.half(),
                use_gelu=True, output_fp32=True
            )

        metrics = compute_error_metrics(ref_out, wmma_out)

        print(f"({M:4d}, {K:4d}, {N:4d})    | "
              f"{metrics['max_abs_error']:.6e}  | "
              f"{metrics['mean_abs_error']:.6e}  | "
              f"{metrics['max_rel_error']:.6e}  | "
              f"{metrics['cosine_similarity']:.8f}")

    return True


def analyze_precision_vs_fp16():
    """Analyze precision compared to PyTorch FP16 baseline."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("Precision Analysis: WMMA A100 vs PyTorch FP16")

    device = get_device()
    print(f"\nDevice: {device}")

    test_cases = [
        (64, 768, 3072),
        (128, 768, 3072),
        (256, 768, 3072),
        (128, 3072, 768),
    ]

    print("\nMatrix Size (M, K, N) | Max Abs Error | Mean Abs Error | Max Rel Error | Cosine Similarity")
    print("-" * 100)

    for M, K, N in test_cases:
        # Create test data
        x_fp32 = torch.randn(M, K, device=device)
        w_fp32 = torch.randn(K, N, device=device)
        b_fp32 = torch.randn(N, device=device)

        # Reference: PyTorch FP16
        with torch.no_grad():
            ref_out = torch.nn.functional.linear(x_fp32.half(), w_fp32.half().t(), b_fp32.half())
            ref_out = torch.nn.functional.gelu(ref_out)

        # WMMA A100
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x_fp32.half(), w_fp32.half().t(), b_fp32.half(),
                use_gelu=True, output_fp32=True
            )

        metrics = compute_error_metrics(ref_out.float(), wmma_out)

        print(f"({M:4d}, {K:4d}, {N:4d})    | "
              f"{metrics['max_abs_error']:.6e}  | "
              f"{metrics['mean_abs_error']:.6e}  | "
              f"{metrics['max_rel_error']:.6e}  | "
              f"{metrics['cosine_similarity']:.8f}")

    return True


def analyze_gelu_accuracy():
    """Analyze GELU activation accuracy."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("GELU Activation Accuracy Analysis")

    device = get_device()
    print(f"\nDevice: {device}")

    # Test GELU accuracy across different input ranges
    print("\nInput Range      | Max Error | Mean Error | Cosine Similarity")
    print("-" * 70)

    test_ranges = [
        ("Large (>5)", lambda: torch.randn(1000, 768, device=device) * 10),
        ("Medium (1-5)", lambda: torch.randn(1000, 768, device=device) * 3),
        ("Small (<1)", lambda: torch.randn(1000, 768, device=device) * 0.5),
        ("Mixed", lambda: torch.randn(1000, 768, device=device)),
    ]

    for name, input_fn in test_ranges:
        x = input_fn()
        w = torch.randn(768, 3072, device=device)
        b = torch.randn(3072, device=device)

        # Reference: PyTorch FP32
        with torch.no_grad():
            gemm_ref = torch.nn.functional.linear(x, w.t(), b)
            ref_out = torch.nn.functional.gelu(gemm_ref)

        # WMMA A100 with GELU
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x.half(), w.half().t(), b.half(),
                use_gelu=True, output_fp32=True
            )

        metrics = compute_error_metrics(ref_out, wmma_out)

        print(f"{name:<16} | {metrics['max_abs_error']:.6e} | {metrics['mean_abs_error']:.6e} | {metrics['cosine_similarity']:.8f}")

    return True


def analyze_error_distribution():
    """Analyze error distribution across output elements."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("Error Distribution Analysis")

    device = get_device()
    print(f"\nDevice: {device}")

    # Create test data
    M, K, N = 128, 768, 3072
    x = torch.randn(M, K, device=device)
    w = torch.randn(K, N, device=device)
    b = torch.randn(N, device=device)

    # Reference: PyTorch FP32
    with torch.no_grad():
        ref_out = torch.nn.functional.linear(x, w.t(), b)
        ref_out = torch.nn.functional.gelu(ref_out)

    # WMMA A100
    with torch.no_grad():
        wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
            x.half(), w.half().t(), b.half(),
            use_gelu=True, output_fp32=True
        )

    # Compute error
    abs_error = torch.abs(ref_out - wmma_out)
    rel_error = abs_error / (torch.abs(ref_out) + 1e-8)

    print("\nAbsolute Error Statistics:")
    print(f"  Min:     {abs_error.min().item():.6e}")
    print(f"  25th:    {abs_error.quantile(0.25).item():.6e}")
    print(f"  Median:  {abs_error.median().item():.6e}")
    print(f"  75th:    {abs_error.quantile(0.75).item():.6e}")
    print(f"  95th:    {abs_error.quantile(0.95).item():.6e}")
    print(f"  99th:    {abs_error.quantile(0.99).item():.6e}")
    print(f"  Max:     {abs_error.max().item():.6e}")
    print(f"  Mean:    {abs_error.mean().item():.6e}")

    print("\nRelative Error Statistics:")
    print(f"  Min:     {rel_error.min().item():.6e}")
    print(f"  25th:    {rel_error.quantile(0.25).item():.6e}")
    print(f"  Median:  {rel_error.median().item():.6e}")
    print(f"  75th:    {rel_error.quantile(0.75).item():.6e}")
    print(f"  95th:    {rel_error.quantile(0.95).item():.6e}")
    print(f"  99th:    {rel_error.quantile(0.99).item():.6e}")
    print(f"  Max:     {rel_error.max().item():.6e}")
    print(f"  Mean:    {rel_error.mean().item():.6e}")

    # Error threshold analysis
    print("\nError Threshold Analysis:")
    thresholds = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
    for thresh in thresholds:
        count = (abs_error < thresh).sum().item()
        pct = count / abs_error.numel() * 100
        print(f"  < {thresh:.1e}: {count:10d} / {abs_error.numel():10d} ({pct:6.2f}%)")

    return True


if __name__ == "__main__":
    analyze_precision_vs_fp32()
    print()
    analyze_precision_vs_fp16()
    print()
    analyze_gelu_accuracy()
    print()
    analyze_error_distribution()
