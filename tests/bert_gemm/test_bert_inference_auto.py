#!/usr/bin/env python3
"""
Test BERT inference with WMMA A100 layer replacement (High-level API).

This module provides a high-level API for testing BERT inference
with WMMA A100 optimized layers, similar to the thread-coarsened version.
"""

import torch
from transformers import BertModel
import os
import time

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
    print_test_header,
    print_error_metrics,
    print_result,
    create_bert_inputs,
    benchmark_model
)


class BertIntermediateWMMAA100(torch.nn.Module):
    """WMMA A100 + GELU fused (FP16)."""

    def __init__(self, orig_intermediate):
        super().__init__()
        dense = orig_intermediate.dense
        self.weight = torch.nn.Parameter(
            dense.weight.detach().t().contiguous().half(),
            requires_grad=False
        )
        self.bias = torch.nn.Parameter(
            dense.bias.detach().half(),
            requires_grad=False
        )
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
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
        self.weight = torch.nn.Parameter(
            dense.weight.detach().t().contiguous().half(),
            requires_grad=False
        )
        self.bias = torch.nn.Parameter(
            dense.bias.detach().half(),
            requires_grad=False
        )
        self.in_features = dense.in_features
        self.out_features = dense.out_features

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
        x_fp16 = x.half()
        out = bert_gemm_a100.bert_gemm_forward_a100(
            x_fp16, self.weight, self.bias,
            use_gelu=False, output_fp32=True
        )
        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)
        return out


def customize_bert_wmma_a100(model: torch.nn.Module, verbose: bool = True) -> torch.nn.Module:
    """Replace BERT model's FFN layers with WMMA A100 implementations.

    Args:
        model: HuggingFace BertModel instance
        verbose: Whether to print replacement logs

    Returns:
        Modified model (in-place modification)
    """
    if bert_gemm_a100 is None:
        raise ImportError("bert_gemm_a100 module not available")

    replaced_count = 0

    for layer_idx, layer in enumerate(model.encoder.layer):
        # FFN 1 (intermediate) - complete replacement with GELU fusion
        ffn1_orig = layer.intermediate.dense
        layer.intermediate = BertIntermediateWMMAA100(layer.intermediate)
        if verbose:
            print(f"[Layer {layer_idx}] Replaced intermediate: "
                  f"{ffn1_orig.in_features} -> {ffn1_orig.out_features} "
                  f"(WMMA A100 + GELU)")
        replaced_count += 1

        # FFN 2 (output) - replace dense layer
        ffn2_orig = layer.output.dense
        layer.output.dense = BertOutputDenseWMMAA100(ffn2_orig)
        if verbose:
            print(f"[Layer {layer_idx}] Replaced output.dense: "
                  f"{ffn2_orig.in_features} -> {ffn2_orig.out_features} "
                  f"(WMMA A100)")
        replaced_count += 1

    if verbose:
        print(f"\nTotal layers replaced: {replaced_count}")
        print("FFN replacement completed successfully! Method: WMMA A100")

    return model


def test_bert_inference():
    """Test BERT inference with WMMA A100 replacement."""

    if bert_gemm_a100 is None:
        print("Cannot run test: bert_gemm_a100 module not available")
        return False

    print_section("BERT Inference Test - WMMA A100 (Auto)")

    # Configuration
    device = get_device()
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

    # Apply WMMA A100 FFN replacement
    print("\nApplying WMMA A100 FFN replacement...")
    customize_bert_wmma_a100(custom_model, verbose=True)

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
        },
        {
            "name": "BERT Typical (AG News)",
            "batch_size": 128,
            "seq_len": 512,
            "hidden_size": 768
        }
    ]

    # Set random seed for consistency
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

    # Performance benchmark
    print("\n" + "=" * 80)
    print("Performance Comparison")
    print("=" * 80)

    # Warmup
    print("\nWarmup...")
    benchmark_inputs = create_bert_inputs(16, 128, device)
    benchmark_model(original_model, benchmark_inputs, num_iters=3)
    benchmark_model(custom_model, benchmark_inputs, num_iters=3)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Benchmark original model
    print("\nBenchmarking original model...")
    original_time = benchmark_model(original_model, benchmark_inputs, num_iters=20)

    # Benchmark custom model
    print("Benchmarking WMMA A100 model...")
    custom_time = benchmark_model(custom_model, benchmark_inputs, num_iters=20)

    # Print results
    print(f"\nPerformance Results:")
    print(f"  Original model:    {original_time*1000:.2f} ms/iter")
    print(f"  WMMA A100 model:   {custom_time*1000:.2f} ms/iter")
    print(f"  Speedup:           {original_time/custom_time:.2f}x")
    print("=" * 80)

    return all_passed


if __name__ == "__main__":
    test_bert_inference()
