#!/usr/bin/env python3
"""
Test BERT inference with manual WMMA A100 layer replacement.

Manually replaces FFN layers without using customize_bert() utility.
This is useful for understanding low-level kernel integration.
"""

import torch
from transformers import BertModel
import os

# Try to import the WMMA A100 kernel
try:
    import bert_gemm_a100
except ImportError:
    print("Warning: bert_gemm_a100 module not found. Make sure it's installed.")
    print("  cd /home/stutorche/bert/submodule/bert_gemm && python setup_a100.py install --user")
    bert_gemm_a100 = None

from test_utils import (
    get_device,
    compute_error_metrics,
    print_section,
    print_test_header,
    print_error_metrics,
    print_result,
    create_bert_inputs
)


class BertIntermediateWMMAA100(torch.nn.Module):
    """WMMA A100 + GELU fused (FP16)."""

    def __init__(self, orig_intermediate):
        super().__init__()
        dense = orig_intermediate.dense
        # Weight needs to be pre-transposed and converted to FP16 for the kernel
        self.weight = torch.nn.Parameter(
            dense.weight.detach().t().contiguous().half(),
            requires_grad=False
        )
        # Convert bias to FP16
        self.bias = torch.nn.Parameter(
            dense.bias.detach().half(),
            requires_grad=False
        )

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
        # Convert input to FP16
        x_fp16 = x.half()
        out = bert_gemm_a100.bert_gemm_forward_a100(
            x_fp16, self.weight, self.bias,
            use_gelu=True, output_fp32=True
        )
        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)
        return out


class BertOutputDenseWMMAA100(torch.nn.Module):
    """WMMA A100 without activation (FP16)."""

    def __init__(self, dense):
        super().__init__()
        # Weight needs to be pre-transposed and converted to FP16 for the kernel
        self.weight = torch.nn.Parameter(
            dense.weight.detach().t().contiguous().half(),
            requires_grad=False
        )
        # Convert bias to FP16
        self.bias = torch.nn.Parameter(
            dense.bias.detach().half(),
            requires_grad=False
        )

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
        # Input from intermediate layer is already FP32, convert to FP16
        x_fp16 = x.half()
        out = bert_gemm_a100.bert_gemm_forward_a100(
            x_fp16, self.weight, self.bias,
            use_gelu=False, output_fp32=True
        )
        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)
        return out


def test_bert_inference():
    """Test BERT inference with manual WMMA A100 replacement."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("BERT Inference Test - Manual WMMA A100")

    # Configuration
    device = get_device()
    # Get absolute path to model (supports running from any directory)
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "ckpts", "bert-base-uncased"))

    print(f"\nConfiguration:")
    print(f"  Model path: {model_path}")
    print(f"  Device: {device}")
    print(f"  Kernel module: {bert_gemm_a100.__file__}")

    # Load original model
    print("\nLoading original BERT model...")
    original_model = BertModel.from_pretrained(model_path, local_files_only=True)
    original_model.to(device)
    original_model.eval()
    print("  Original model loaded")

    # Load custom model
    print("\nLoading custom BERT model (WMMA A100)...")
    custom_model = BertModel.from_pretrained(model_path, local_files_only=True)
    custom_model.to(device)
    custom_model.eval()
    print("  Custom model loaded")

    # Apply manual WMMA A100 FFN replacement
    print("\nApplying manual WMMA A100 FFN replacement...")
    for i, layer in enumerate(custom_model.encoder.layer):
        # Replace intermediate (FFN first layer with GELU)
        layer.intermediate = BertIntermediateWMMAA100(layer.intermediate)
        # Replace output.dense (FFN second layer)
        layer.output.dense = BertOutputDenseWMMAA100(layer.output.dense)
        print(f"  [Layer {i}] Replaced intermediate and output.dense")

    # Test configurations
    test_configs = [
        {
            "name": "Small Batch Short Sequence",
            "batch_size": 2,
            "seq_len": 32,
            "hidden_size": 768
        },
        {
            "name": "Medium Batch Medium Sequence",
            "batch_size": 8,
            "seq_len": 128,
            "hidden_size": 768
        },
        {
            "name": "Large Batch Long Sequence",
            "batch_size": 16,
            "seq_len": 256,
            "hidden_size": 768
        }
    ]

    # Set random seed
    torch.manual_seed(42)

    all_passed = True

    print("\n" + "=" * 80)
    print("Starting inference tests")
    print("=" * 80)

    for i, config in enumerate(test_configs, 1):
        print(f"\nTest {i}/{len(test_configs)}: {config['name']}")
        print_test_header(config['name'], config)

        # Create test inputs
        inputs = create_bert_inputs(
            config['batch_size'],
            config['seq_len'],
            device
        )

        # Run original model
        print("\n  Running original model...")
        with torch.no_grad():
            original_output = original_model(**inputs)

        # Run custom model
        print("  Running custom model (WMMA A100)...")
        with torch.no_grad():
            custom_output = custom_model(**inputs)

        # Compare last_hidden_state
        original_hidden = original_output.last_hidden_state
        custom_hidden = custom_output.last_hidden_state

        # Compute errors
        metrics = compute_error_metrics(original_hidden, custom_hidden)
        print_error_metrics(metrics, "WMMA A100 vs Original")

        # Check if passed (FP16 has lower precision)
        passed = metrics['max_abs_error'] < 5e-2 and metrics['cosine_similarity'] > 0.999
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
    test_bert_inference()
