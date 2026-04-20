#!/usr/bin/env python3
"""
Test GELU kernel implementations.

Compares exact (erff) and approximate (tanh) GELU implementations
to verify numerical accuracy of the thread-coarsened GEMM kernel.
"""
import torch
import bert_gemm_thread_coarse
from test_utils import get_device, print_section, print_result


def test_gelu_accuracy():
    """Test accuracy between exact and approximate GELU."""
    print_section("GELU Kernel Test")
    
    # Test configuration
    M, N, K = 128, 128, 768
    device = get_device()
    
    print(f"\nConfiguration:")
    print(f"  M={M}, N={N}, K={K}")
    print(f"  Device: {device}")
    
    # Generate test data
    input = torch.randn(M, K, device=device, dtype=torch.float32)
    weight = torch.randn(K, N, device=device, dtype=torch.float32)
    bias = torch.randn(N, device=device, dtype=torch.float32)
    
    # Test exact GELU (erff)
    print("\n[1] Testing exact GELU (erff)...")
    try:
        output_exact = bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
            input, weight, bias, 
            use_gelu=True, use_exact_gelu=True, output_fp32=True
        )
        print(f"  Output shape: {output_exact.shape}")
        print(f"  Mean: {output_exact.mean():.6f}")
        print(f"  Range: [{output_exact.min():.6f}, {output_exact.max():.6f}]")
        print("  ✓ Exact GELU test passed")
    except Exception as e:
        print(f"  ✗ Exact GELU test failed: {e}")
        return False
    
    # Test approximate GELU (tanh)
    print("\n[2] Testing approximate GELU (tanh)...")
    try:
        output_approx = bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
            input, weight, bias, 
            use_gelu=True, use_exact_gelu=False, output_fp32=True
        )
        print(f"  Output shape: {output_approx.shape}")
        print(f"  Mean: {output_approx.mean():.6f}")
        print(f"  Range: [{output_approx.min():.6f}, {output_approx.max():.6f}]")
        print("  ✓ Approximate GELU test passed")
    except Exception as e:
        print(f"  ✗ Approximate GELU test failed: {e}")
        return False
    
    # Compare differences
    print("\n[3] Comparing exact vs approximate GELU...")
    diff = torch.abs(output_exact - output_approx)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    
    print(f"  Max difference: {max_diff:.6e}")
    print(f"  Mean difference: {mean_diff:.6e}")
    
    # Check if difference is acceptable
    passed = max_diff < 1e-3
    print_result(passed)
    
    return passed


if __name__ == "__main__":
    success = test_gelu_accuracy()
    print("\n" + "=" * 80)
    if success:
        print("All tests PASSED")
    else:
        print("Some tests FAILED")
    print("=" * 80)
