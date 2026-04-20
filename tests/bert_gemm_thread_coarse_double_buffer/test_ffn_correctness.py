#!/usr/bin/env python3
"""
Test FFN correctness (without skip connection and layernorm): double-buffered thread-coarsened vs PyTorch.

FFN structure:
    FFN(x) = GELU(x @ W1 + b1) @ W2 + b2

Where:
- FFN up: x @ [hidden, 4*hidden] + bias, then GELU
- FFN down: gelu_output @ [4*hidden, hidden] + bias

This test uses the double-buffered thread-coarsened implementation which:
- Overlaps memory access and computation using double buffering
- Reduces synchronization overhead
- Improves GPU utilization
"""
import torch
import torch.nn as nn
from custom_bert.layers.custom_layer import (
    BertIntermediateThreadCoarseDoubleBuffer,
    BertOutputDenseThreadCoarseDoubleBuffer
)
from test_utils import (
    get_device,
    compute_error_metrics,
    print_section,
    print_test_header,
    print_error_metrics,
    print_result
)


def create_pytorch_ffn(hidden_size: int, intermediate_size: int) -> nn.Module:
    """Create standard PyTorch FFN model."""

    class PyTorchFFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense_up = nn.Linear(hidden_size, intermediate_size, bias=True)
            self.act_fn = nn.GELU()
            self.dense_down = nn.Linear(intermediate_size, hidden_size, bias=True)

        def forward(self, x):
            # FFN up projection + GELU
            intermediate = self.dense_up(x)
            intermediate = self.act_fn(intermediate)

            # FFN down projection
            output = self.dense_down(intermediate)
            return output

    model = PyTorchFFN()
    model.eval()
    return model


def create_double_buffer_ffn(pytorch_ffn: nn.Module) -> nn.Module:
    """Create double-buffered thread-coarsened FFN model (up and down both use double-buffering)."""

    # Mock intermediate to match BertIntermediate interface
    class MockIntermediate(nn.Module):
        def __init__(self, dense: nn.Linear):
            super().__init__()
            self.dense = dense

    class DoubleBufferFFN(nn.Module):
        def __init__(self):
            super().__init__()
            # Replace dense_up with double-buffered thread-coarsened version
            mock_intermediate = MockIntermediate(pytorch_ffn.dense_up)
            self.dense_up = BertIntermediateThreadCoarseDoubleBuffer(mock_intermediate)

            # Replace dense_down with double-buffered thread-coarsened version
            self.dense_down = BertOutputDenseThreadCoarseDoubleBuffer(pytorch_ffn.dense_down)

        def forward(self, x):
            # FFN up projection + GELU (fused in double-buffered thread-coarsened kernel)
            intermediate = self.dense_up(x)

            # FFN down projection (double-buffered thread-coarsened, no GELU)
            output = self.dense_down(intermediate)
            return output

    model = DoubleBufferFFN()
    model.eval()
    return model


def test_ffn_correctness():
    """Test FFN correctness: double-buffered thread-coarsened vs PyTorch."""

    print_section("FFN Correctness Test - Double Buffering")

    # BERT configuration
    hidden_size = 768
    intermediate_size = 3072
    device = get_device()

    print(f"\nConfiguration:")
    print(f"  hidden_size: {hidden_size}")
    print(f"  intermediate_size: {intermediate_size}")
    print(f"  device: {device}")

    # Create models
    print("\nCreating models...")
    pytorch_ffn = create_pytorch_ffn(hidden_size, intermediate_size).to(device)
    double_buffer_ffn = create_double_buffer_ffn(pytorch_ffn).to(device)
    print("  Created PyTorch FFN")
    print("  Created double-buffered thread-coarsened FFN (up + down)")

    # Test configurations
    test_configs = [
        {
            'name': 'BERT Typical (batch=128, seq=512)',
            'batch_size': 128,
            'seq_len': 512,
            'hidden_size': hidden_size
        },
        {
            'name': 'Small Batch (batch=16, seq=128)',
            'batch_size': 16,
            'seq_len': 128,
            'hidden_size': hidden_size
        },
        {
            'name': 'Large Batch (batch=256, seq=256)',
            'batch_size': 256,
            'seq_len': 256,
            'hidden_size': hidden_size
        },
        {
            'name': 'Long Sequence (batch=32, seq=1024)',
            'batch_size': 32,
            'seq_len': 1024,
            'hidden_size': hidden_size
        }
    ]

    all_passed = True

    for i, config in enumerate(test_configs, 1):
        print(f"\n{'-' * 80}")
        print_test_header(config['name'], config)

        # Create random input (FP32 precision)
        torch.manual_seed(12345)
        x = torch.randn(
            config['batch_size'],
            config['seq_len'],
            hidden_size,
            dtype=torch.float32,
            device=device
        )

        # Run PyTorch
        with torch.no_grad():
            out_pytorch = pytorch_ffn(x)

        # Run double-buffered thread-coarsened
        with torch.no_grad():
            out_double_buffer = double_buffer_ffn(x)

        # Compute errors
        err_db = compute_error_metrics(out_pytorch.float(), out_double_buffer.float())
        print_error_metrics(err_db, "Double-buffered vs PyTorch")

        # Check if passed
        passed = err_db['max_abs_error'] < 5e-3
        print_result(passed)

        if not passed:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("All tests PASSED")
    else:
        print("Some tests FAILED")
    print("=" * 80)

    return all_passed


if __name__ == "__main__":
    test_ffn_correctness()
