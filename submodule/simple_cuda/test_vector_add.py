#!/usr/bin/env python3
"""
Test script for the vector_add CUDA extension
"""
import torch
import sys
import os

def test_vector_add():
    """Test the vector addition CUDA kernel"""
    print("Testing vector addition CUDA extension...")
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. Skipping test.")
        return False
    
    try:
        # Import the built extension
        import vector_add
        
        # Create test tensors
        device = torch.device('cuda')
        size = 1000
        
        a = torch.randn(size, dtype=torch.float32, device=device)
        b = torch.randn(size, dtype=torch.float32, device=device)
        
        print(f"Input tensors created with shape: {a.shape}")
        print(f"Device: {a.device}")
        
        # Test the CUDA vector addition
        c_cuda = vector_add.vector_add_cuda(a, b)
        
        # Compare with PyTorch's built-in addition
        c_torch = a + b
        
        # Check if results are close
        if torch.allclose(c_cuda, c_torch, atol=1e-6):
            print("✓ CUDA vector addition test PASSED!")
            print(f"Max difference: {torch.max(torch.abs(c_cuda - c_torch)).item()}")
            return True
        else:
            print("✗ CUDA vector addition test FAILED!")
            print(f"Max difference: {torch.max(torch.abs(c_cuda - c_torch)).item()}")
            return False
            
    except ImportError as e:
        print(f"Failed to import vector_add extension: {e}")
        print("Please build the extension first with: python setup.py build_ext --inplace")
        return False
    except Exception as e:
        print(f"Test failed with error: {e}")
        return False

if __name__ == "__main__":
    success = test_vector_add()
    sys.exit(0 if success else 1)
