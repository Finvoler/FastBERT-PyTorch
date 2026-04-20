#!/usr/bin/env python3
"""
Test FFN (Feed-Forward Network) correctness for WMMA A100 kernel.

Tests the individual components of the BERT FFN:
- FFN1: intermediate expansion (768 -> 3072) with GELU activation
- FFN2: output projection (3072 -> 768) without activation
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
    print_section,
    print_error_metrics,
    print_result
)


def test_ffn1_correctness():
    """Test FFN1 (intermediate) layer with GELU activation."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("FFN1 Correctness Test - WMMA A100")

    device = get_device()
    print(f"\nDevice: {device}")
    print(f"Kernel module: {bert_gemm_a100.__file__}")

    # BERT-base FFN1 configuration: 768 -> 3072
    M = 128  # Batch * Sequence length
    K = 768  # Hidden size
    N = 3072  # Intermediate size

    test_configs = [
        {"name": "Small", "M": 64, "K": K, "N": N},
        {"name": "Medium", "M": 128, "K": K, "N": N},
        {"name": "Large", "M": 256, "K": K, "N": N},
        {"name": "XL", "M": 512, "K": K, "N": N},
    ]

    all_passed = True

    for config in test_configs:
        print(f"\n--- Test: {config['name']} (M={config['M']}, K={config['K']}, N={config['N']}) ---")

        # Create test data
        x_fp32 = torch.randn(config['M'], config['K'], device=device)
        w_fp32 = torch.randn(config['K'], config['N'], device=device)
        b_fp32 = torch.randn(config['N'], device=device)

        # Convert to FP16
        x_fp16 = x_fp32.half().contiguous()
        w_fp16 = w_fp32.half().t().contiguous()  # Pre-transpose for kernel
        b_fp16 = b_fp32.half()

        # Reference: PyTorch FP32
        with torch.no_grad():
            ref_out = torch.nn.functional.linear(x_fp32, w_fp32.t(), b_fp32)
            ref_out = torch.nn.functional.gelu(ref_out)

        # WMMA A100 kernel
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x_fp16, w_fp16, b_fp16,
                use_gelu=True, output_fp32=True
            )

        # Compare
        metrics = compute_error_metrics(ref_out, wmma_out)
        print_error_metrics(metrics, "WMMA A100 vs PyTorch FP32")

        # FP16 has lower precision, so we use a relaxed threshold
        passed = metrics['max_abs_error'] < 5e-2 and metrics['cosine_similarity'] > 0.999
        print_result(passed)

        if not passed:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("All FFN1 tests PASSED")
    else:
        print("Some FFN1 tests FAILED")
    print("=" * 80)

    return all_passed


def test_ffn2_correctness():
    """Test FFN2 (output) layer without activation."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("FFN2 Correctness Test - WMMA A100")

    device = get_device()

    # BERT-base FFN2 configuration: 3072 -> 768
    M = 128
    K = 3072  # Intermediate size
    N = 768   # Hidden size

    test_configs = [
        {"name": "Small", "M": 64, "K": K, "N": N},
        {"name": "Medium", "M": 128, "K": K, "N": N},
        {"name": "Large", "M": 256, "K": K, "N": N},
        {"name": "XL", "M": 512, "K": K, "N": N},
    ]

    all_passed = True

    for config in test_configs:
        print(f"\n--- Test: {config['name']} (M={config['M']}, K={config['K']}, N={config['N']}) ---")

        # Create test data
        x_fp32 = torch.randn(config['M'], config['K'], device=device)
        w_fp32 = torch.randn(config['K'], config['N'], device=device)
        b_fp32 = torch.randn(config['N'], device=device)

        # Convert to FP16
        x_fp16 = x_fp32.half().contiguous()
        w_fp16 = w_fp32.half().t().contiguous()  # Pre-transpose for kernel
        b_fp16 = b_fp32.half()

        # Reference: PyTorch FP32 (no activation)
        with torch.no_grad():
            ref_out = torch.nn.functional.linear(x_fp32, w_fp32.t(), b_fp32)

        # WMMA A100 kernel
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x_fp16, w_fp16, b_fp16,
                use_gelu=False, output_fp32=True
            )

        # Compare
        metrics = compute_error_metrics(ref_out, wmma_out)
        print_error_metrics(metrics, "WMMA A100 vs PyTorch FP32")

        # FFN2 doesn't have activation, so we expect higher precision
        passed = metrics['max_abs_error'] < 5e-2 and metrics['cosine_similarity'] > 0.999
        print_result(passed)

        if not passed:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("All FFN2 tests PASSED")
    else:
        print("Some FFN2 tests FAILED")
    print("=" * 80)

    return all_passed


def test_combined_ffn():
    """Test combined FFN1 + FFN2 (full feed-forward block)."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("Combined FFN Correctness Test - WMMA A100")

    device = get_device()

    # BERT-base FFN configuration
    M = 128
    K = 768   # Hidden size
    I = 3072  # Intermediate size

    print(f"\nConfiguration: M={M}, K={K}, I={I}")

    # Create test data
    x = torch.randn(M, K, device=device)

    # FFN1: 768 -> 3072 with GELU
    w1 = torch.randn(K, I, device=device)
    b1 = torch.randn(I, device=device)

    # FFN2: 3072 -> 768
    w2 = torch.randn(I, K, device=device)
    b2 = torch.randn(K, device=device)

    # Reference: PyTorch FP32
    with torch.no_grad():
        ref_out = torch.nn.functional.linear(x, w1.t(), b1)
        ref_out = torch.nn.functional.gelu(ref_out)
        ref_out = torch.nn.functional.linear(ref_out, w2.t(), b2)

    # WMMA A100 kernel
    with torch.no_grad():
        wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
            x.half(), w1.half().t(), b1.half(),
            use_gelu=True, output_fp32=True
        )
        wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
            wmma_out.half(), w2.half().t(), b2.half(),
            use_gelu=False, output_fp32=True
        )

    # Compare
    metrics = compute_error_metrics(ref_out, wmma_out)
    print_error_metrics(metrics, "WMMA A100 vs PyTorch FP32 (Combined FFN)")

    # Relaxed threshold for combined operations
    passed = metrics['max_abs_error'] < 1e-1 and metrics['cosine_similarity'] > 0.998
    print_result(passed)

    print("\n" + "=" * 80)
    if passed:
        print("Combined FFN test PASSED")
    else:
        print("Combined FFN test FAILED")
    print("=" * 80)

    return passed


if __name__ == "__main__":
    results = []

    results.append(("FFN1", test_ffn1_correctness()))
    results.append(("FFN2", test_ffn2_correctness()))
    results.append(("Combined", test_combined_ffn()))

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for name, passed in results:
        status = "[v]" if passed else "[x]"
        print(f"{status} {name}: {'PASSED' if passed else 'FAILED'}")

    all_passed = all(r[1] for r in results)
    print("\n" + ("All tests PASSED" if all_passed else "Some tests FAILED"))
    print("=" * 80)
