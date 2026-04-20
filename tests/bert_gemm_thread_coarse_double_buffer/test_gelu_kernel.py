#!/usr/bin/env python3
"""
Test GELU kernel implementation for double-buffered thread-coarsened GEMM.

Compares the double-buffered thread-coarsened implementation with GELU fusion
against PyTorch's reference implementation to verify numerical accuracy.

The double-buffered implementation:
- Overlaps memory access and computation using double buffering
- Uses exact GELU (erff) for numerical accuracy
- Fuses GELU activation into the GEMM kernel
"""
import torch
import torch.nn as nn
import bert_gemm_thread_coarse_double_buffer
from test_utils import (
    get_device,
    compute_error_metrics,
    print_section,
    print_error_metrics,
    print_result
)


def test_gelu_with_bias():
    """Test GEMM + Bias + GELU: double-buffered vs PyTorch."""
    print("\n[1] Testing GEMM + Bias + GELU...")
    print("-" * 80)

    # Test configuration
    M, N, K = 128, 3072, 768
    device = get_device()

    print(f"  Configuration: M={M}, N={N}, K={K}")
    print(f"  Device: {device}")

    # Generate test data
    torch.manual_seed(42)
    input = torch.randn(M, K, device=device, dtype=torch.float32)
    weight = torch.randn(K, N, device=device, dtype=torch.float32)
    bias = torch.randn(N, device=device, dtype=torch.float32)

    # PyTorch reference
    print("\n  Running PyTorch reference...")
    with torch.no_grad():
        ref_output = torch.nn.functional.gelu(input @ weight + bias)

    print(f"    Output shape: {ref_output.shape}")
    print(f"    Mean: {ref_output.mean():.6f}")
    print(f"    Range: [{ref_output.min():.6f}, {ref_output.max():.6f}]")

    # Double-buffered thread-coarsened implementation
    print("\n  Running double-buffered thread-coarsened kernel...")
    try:
        with torch.no_grad():
            test_output = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
                input, weight, bias,
                use_gelu=True,
                output_fp32=True
            )

        print(f"    Output shape: {test_output.shape}")
        print(f"    Mean: {test_output.mean():.6f}")
        print(f"    Range: [{test_output.min():.6f}, {test_output.max():.6f}]")

        # Compute errors
        metrics = compute_error_metrics(ref_output, test_output)
        print_error_metrics(metrics, "  Error metrics")

        # Check if passed
        passed = metrics['max_abs_error'] < 5e-3
        print_result(passed)

        return passed

    except Exception as e:
        print(f"  ✗ Double-buffered kernel test failed: {e}")
        return False


def test_gemm_without_bias():
    """Test GEMM without bias: double-buffered vs PyTorch."""
    print("\n[2] Testing GEMM without bias...")
    print("-" * 80)

    # Test configuration
    M, N, K = 128, 768, 3072
    device = get_device()

    print(f"  Configuration: M={M}, N={N}, K={K}")
    print(f"  Device: {device}")

    # Generate test data
    torch.manual_seed(42)
    input = torch.randn(M, K, device=device, dtype=torch.float32)
    weight = torch.randn(K, N, device=device, dtype=torch.float32)

    # PyTorch reference
    print("\n  Running PyTorch reference...")
    with torch.no_grad():
        ref_output = input @ weight

    print(f"    Output shape: {ref_output.shape}")
    print(f"    Mean: {ref_output.mean():.6f}")
    print(f"    Range: [{ref_output.min():.6f}, {ref_output.max():.6f}]")

    # Double-buffered thread-coarsened implementation
    print("\n  Running double-buffered thread-coarsened kernel...")
    try:
        with torch.no_grad():
            test_output = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
                input, weight, None,
                use_gelu=False,
                output_fp32=True
            )

        print(f"    Output shape: {test_output.shape}")
        print(f"    Mean: {test_output.mean():.6f}")
        print(f"    Range: [{test_output.min():.6f}, {test_output.max():.6f}]")

        # Compute errors
        metrics = compute_error_metrics(ref_output, test_output)
        print_error_metrics(metrics, "  Error metrics")

        # Check if passed (should be very accurate for pure GEMM)
        passed = metrics['max_abs_error'] < 1e-3
        print_result(passed)

        return passed

    except Exception as e:
        print(f"  ✗ Double-buffered kernel test failed: {e}")
        return False


def test_gelu_fusion():
    """Test GELU fusion accuracy: separate ops vs fused kernel."""
    print("\n[3] Testing GELU fusion accuracy...")
    print("-" * 80)

    # Test configuration - BERT FFN up dimensions
    M, N, K = 64, 3072, 768
    device = get_device()

    print(f"  Configuration: M={M}, N={N}, K={K} (FFN up)")
    print(f"  Device: {device}")

    # Generate test data
    torch.manual_seed(42)
    input = torch.randn(M, K, device=device, dtype=torch.float32)
    weight = torch.randn(K, N, device=device, dtype=torch.float32)
    bias = torch.randn(N, device=device, dtype=torch.float32)

    # PyTorch reference: GEMM + Bias + GELU (separate operations)
    print("\n  Running PyTorch reference (separate ops)...")
    with torch.no_grad():
        matmul_out = input @ weight
        bias_out = matmul_out + bias
        ref_output = torch.nn.functional.gelu(bias_out)

    print(f"    Output shape: {ref_output.shape}")
    print(f"    Mean: {ref_output.mean():.6f}")

    # Double-buffered thread-coarsened: fused kernel
    print("\n  Running double-buffered thread-coarsened kernel (fused)...")
    try:
        with torch.no_grad():
            test_output = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
                input, weight, bias,
                use_gelu=True,
                output_fp32=True
            )

        print(f"    Output shape: {test_output.shape}")
        print(f"    Mean: {test_output.mean():.6f}")

        # Compute errors
        metrics = compute_error_metrics(ref_output, test_output)
        print_error_metrics(metrics, "  Error metrics")

        # Check if passed
        passed = metrics['max_abs_error'] < 5e-3
        print_result(passed)

        return passed

    except Exception as e:
        print(f"  ✗ Fused kernel test failed: {e}")
        return False


def test_edge_cases():
    """Test edge cases: small matrices, non-aligned dimensions."""
    print("\n[4] Testing edge cases...")
    print("-" * 80)

    device = get_device()

    # Test cases
    test_cases = [
        {"name": "Small square", "M": 16, "N": 16, "K": 16},
        {"name": "Single row", "M": 1, "N": 768, "K": 3072},
        {"name": "Single column", "M": 128, "N": 1, "K": 768},
        {"name": "Non-aligned", "M": 17, "N": 31, "K": 63},
    ]

    all_passed = True

    for test_case in test_cases:
        print(f"\n  Testing {test_case['name']}: M={test_case['M']}, N={test_case['N']}, K={test_case['K']}")

        M, N, K = test_case['M'], test_case['N'], test_case['K']

        # Generate test data
        torch.manual_seed(42)
        input = torch.randn(M, K, device=device, dtype=torch.float32)
        weight = torch.randn(K, N, device=device, dtype=torch.float32)
        bias = torch.randn(N, device=device, dtype=torch.float32)

        # PyTorch reference
        with torch.no_grad():
            ref_output = torch.nn.functional.gelu(input @ weight + bias)

        # Double-buffered implementation
        try:
            with torch.no_grad():
                test_output = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
                    input, weight, bias,
                    use_gelu=True,
                    output_fp32=True
                )

            # Compute errors
            metrics = compute_error_metrics(ref_output, test_output)
            passed = metrics['max_abs_error'] < 5e-3

            symbol = "  ✓" if passed else "  ✗"
            print(f"    {symbol} Max error: {metrics['max_abs_error']:.6e}")

            if not passed:
                all_passed = False

        except Exception as e:
            print(f"    ✗ Test failed: {e}")
            all_passed = False

    return all_passed


def main():
    """Run all GELU kernel tests."""
    print_section("GELU Kernel Test - Double Buffering")

    results = []

    # Test 1: GEMM + Bias + GELU
    results.append(("GEMM + Bias + GELU", test_gelu_with_bias()))

    # Test 2: GEMM without bias
    results.append(("GEMM without bias", test_gemm_without_bias()))

    # Test 3: GELU fusion
    results.append(("GELU fusion", test_gelu_fusion()))

    # Test 4: Edge cases
    results.append(("Edge cases", test_edge_cases()))

    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)

    for name, passed in results:
        symbol = "✓" if passed else "✗"
        status = "PASSED" if passed else "FAILED"
        print(f"  {symbol} {name}: {status}")

    all_passed = all(passed for _, passed in results)

    print("\n" + "=" * 80)
    if all_passed:
        print("All tests PASSED")
    else:
        print("Some tests FAILED")
    print("=" * 80)

    return all_passed


if __name__ == "__main__":
    main()
