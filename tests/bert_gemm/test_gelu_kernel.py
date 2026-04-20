#!/usr/bin/env python3
"""
Test GELU kernel functionality for WMMA A100.

Tests the GELU activation fusion in the WMMA A100 kernel,
comparing against PyTorch's GELU implementation.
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
    print_result
)


def test_gelu_fusion_correctness():
    """Test GELU fusion correctness."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("GELU Fusion Correctness Test")

    device = get_device()
    print(f"\nDevice: {device}")

    # Test configurations
    test_configs = [
        (64, 768, 3072),
        (128, 768, 3072),
        (256, 768, 3072),
    ]

    all_passed = True

    for M, K, N in test_configs:
        print(f"\n--- Test: M={M}, K={K}, N={N} ---")

        # Create test data
        x = torch.randn(M, K, device=device)
        w = torch.randn(K, N, device=device)
        b = torch.randn(N, device=device)

        # Reference: GEMM + GELU (separate)
        with torch.no_grad():
            gemm_out = torch.nn.functional.linear(x, w.t(), b)
            ref_out = torch.nn.functional.gelu(gemm_out)

        # WMMA A100: GEMM + GELU (fused)
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x.half(), w.half().t(), b.half(),
                use_gelu=True, output_fp32=True
            )

        # Compare
        metrics = compute_error_metrics(ref_out, wmma_out)
        print(f"  Max absolute error: {metrics['max_abs_error']:.6e}")
        print(f"  Cosine similarity:  {metrics['cosine_similarity']:.8f}")

        # FP16 precision threshold
        passed = metrics['max_abs_error'] < 5e-2 and metrics['cosine_similarity'] > 0.999
        print_result(passed)

        if not passed:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("All GELU fusion tests PASSED")
    else:
        print("Some GELU fusion tests FAILED")
    print("=" * 80)

    return all_passed


def test_gelu_no_gelu_comparison():
    """Compare output with and without GELU."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("GELU vs No-GELU Comparison")

    device = get_device()

    M, K, N = 128, 768, 3072

    print(f"\nConfiguration: M={M}, K={K}, N={N}")

    # Create test data
    x = torch.randn(M, K, device=device)
    w = torch.randn(K, N, device=device)
    b = torch.randn(N, device=device)

    # WMMA A100 with GELU
    with torch.no_grad():
        wmma_gelu = bert_gemm_a100.bert_gemm_forward_a100(
            x.half(), w.half().t(), b.half(),
            use_gelu=True, output_fp32=True
        )

    # WMMA A100 without GELU
    with torch.no_grad():
        wmma_no_gelu = bert_gemm_a100.bert_gemm_forward_a100(
            x.half(), w.half().t(), b.half(),
            use_gelu=False, output_fp32=True
        )

    # Apply PyTorch GELU to no_gelu output
    with torch.no_grad():
        pytorch_gelu = torch.nn.functional.gelu(wmma_no_gelu)

    # Compare fused vs separated GELU
    metrics = compute_error_metrics(wmma_gelu, pytorch_gelu)

    print(f"\nFused GELU vs Separated GELU:")
    print(f"  Max absolute error: {metrics['max_abs_error']:.6e}")
    print(f"  Cosine similarity:  {metrics['cosine_similarity']:.8f}")

    # They should be very close (ideally identical)
    passed = metrics['max_abs_error'] < 1e-5
    print_result(passed)

    print("\n" + "=" * 80)
    if passed:
        print("GELU consistency test PASSED")
    else:
        print("GELU consistency test FAILED")
    print("=" * 80)

    return passed


def test_gelu_edge_cases():
    """Test GELU with edge case inputs."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("GELU Edge Cases Test")

    device = get_device()

    M, K, N = 64, 768, 3072

    edge_cases = [
        ("All zeros", torch.zeros(M, K, device=device)),
        ("All ones", torch.ones(M, K, device=device)),
        ("Large positive", torch.ones(M, K, device=device) * 10),
        ("Large negative", -torch.ones(M, K, device=device) * 10),
        ("Very small", torch.ones(M, K, device=device) * 1e-6),
    ]

    all_passed = True

    for name, x in edge_cases:
        print(f"\n--- Test: {name} ---")

        w = torch.randn(K, N, device=device)
        b = torch.randn(N, device=device)

        # Reference
        with torch.no_grad():
            ref_out = torch.nn.functional.gelu(torch.nn.functional.linear(x, w.t(), b))

        # WMMA A100
        with torch.no_grad():
            wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
                x.half(), w.half().t(), b.half(),
                use_gelu=True, output_fp32=True
            )

        metrics = compute_error_metrics(ref_out, wmma_out)
        print(f"  Max absolute error: {metrics['max_abs_error']:.6e}")
        print(f"  Cosine similarity:  {metrics['cosine_similarity']:.8f}")

        # Edge cases might have higher relative error
        passed = metrics['cosine_similarity'] > 0.99
        print_result(passed)

        if not passed:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("All edge case tests PASSED")
    else:
        print("Some edge case tests FAILED")
    print("=" * 80)

    return all_passed


def test_gelu_values():
    """Test GELU output values for known inputs."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("GELU Value Verification")

    device = get_device()

    # Single element test for detailed analysis
    print("\nTesting individual GELU values:")

    # Test values: GELU(0) ≈ 0, GELU(1) ≈ 0.841, GELU(-1) ≈ 0.159
    test_values = torch.tensor([
        [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5],
        [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5]
    ], device=device)

    # Identity weights and zero bias
    K, N = 7, 7
    w = torch.eye(K, device=device)
    b = torch.zeros(N, device=device)

    # Reference GELU
    with torch.no_grad():
        ref_out = torch.nn.functional.gelu(test_values)

    # WMMA A100 GELU
    with torch.no_grad():
        wmma_out = bert_gemm_a100.bert_gemm_forward_a100(
            test_values.half(), w.half().t(), b.half(),
            use_gelu=True, output_fp32=True
        )

    print("\nInput          | PyTorch GELU  | WMMA GELU     | Absolute Error")
    print("-" * 65)

    for i in range(test_values.shape[1]):
        inp = test_values[0, i].item()
        ref = ref_out[0, i].item()
        wmma = wmma_out[0, i].item()
        err = abs(ref - wmma)
        print(f"{inp:14.2f} | {ref:13.6f} | {wmma:13.6f} | {err:.6e}")

    # Overall check
    metrics = compute_error_metrics(ref_out, wmma_out)
    passed = metrics['max_abs_error'] < 1e-3

    print("\n" + "=" * 80)
    if passed:
        print("GELU value verification PASSED")
    else:
        print("GELU value verification FAILED")
    print("=" * 80)

    return passed


if __name__ == "__main__":
    results = []

    results.append(("Fusion", test_gelu_fusion_correctness()))
    results.append(("Consistency", test_gelu_no_gelu_comparison()))
    results.append(("Edge Cases", test_gelu_edge_cases()))
    results.append(("Values", test_gelu_values()))

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for name, passed in results:
        status = "[v]" if passed else "[x]"
        print(f"{status} {name}: {'PASSED' if passed else 'FAILED'}")

    all_passed = all(r[1] for r in results)
    print("\n" + ("All tests PASSED" if all_passed else "Some tests FAILED"))
    print("=" * 80)
