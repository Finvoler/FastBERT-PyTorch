#!/usr/bin/env python3
"""
Test BERT inference with manual thread-coarsened layer replacement.

Manually replaces FFN layers without using customize_bert() utility.
This is useful for understanding low-level kernel integration.
"""
import torch
from transformers import BertModel
import bert_gemm_thread_coarse
from test_utils import (
    get_device,
    compute_error_metrics,
    print_section,
    print_test_header,
    print_error_metrics,
    print_result,
    create_bert_inputs
)


class BertIntermediateThreadCoarse(torch.nn.Module):
    """Thread-coarsened + exact GELU fused."""
    
    def __init__(self, orig_intermediate):
        super().__init__()
        dense = orig_intermediate.dense
        self.weight = torch.nn.Parameter(
            dense.weight.detach().t().contiguous(),
            requires_grad=False
        )
        self.bias = torch.nn.Parameter(
            dense.bias.detach(),
            requires_grad=False
        )

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
        out = bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
            x, self.weight, self.bias,
            use_gelu=True, use_exact_gelu=True, output_fp32=True
        )
        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)
        return out


class BertOutputDenseThreadCoarse(torch.nn.Module):
    """Thread-coarsened without activation."""
    
    def __init__(self, dense):
        super().__init__()
        self.weight = torch.nn.Parameter(
            dense.weight.detach().t().contiguous(),
            requires_grad=False
        )
        self.bias = torch.nn.Parameter(
            dense.bias.detach(),
            requires_grad=False
        )

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.view(-1, x.shape[-1])
        out = bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
            x, self.weight, self.bias,
            use_gelu=False, output_fp32=True
        )
        if len(orig_shape) == 3:
            out = out.view(orig_shape[0], orig_shape[1], -1)
        return out


def test_bert_inference():
    """Test BERT inference with manual thread-coarsened replacement."""
    
    print_section("BERT Inference Test - Manual Thread-Coarsening")
    
    # Configuration
    device = get_device()
    # Get absolute path to model (supports running from any directory)
    import os
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "ckpts", "bert-base-uncased"))
    
    print(f"\nConfiguration:")
    print(f"  Model path: {model_path}")
    print(f"  Device: {device}")
    print(f"  Kernel module: {bert_gemm_thread_coarse.__file__}")
    
    # Load original model
    print("\nLoading original BERT model...")
    original_model = BertModel.from_pretrained(model_path, local_files_only=True)
    original_model.to(device)
    original_model.eval()
    print("  Original model loaded")

    # Load custom model
    print("\nLoading custom BERT model (thread-coarsened)...")
    custom_model = BertModel.from_pretrained(model_path, local_files_only=True)
    custom_model.to(device)
    custom_model.eval()
    print("  Custom model loaded")
    
    # Apply manual thread-coarsened FFN replacement
    print("\nApplying manual thread-coarsened FFN replacement...")
    for i, layer in enumerate(custom_model.encoder.layer):
        # Replace intermediate
        layer.intermediate = BertIntermediateThreadCoarse(layer.intermediate)
        # Replace output.dense
        layer.output.dense = BertOutputDenseThreadCoarse(layer.output.dense)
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
        print("  Running custom model (thread-coarsened)...")
        with torch.no_grad():
            custom_output = custom_model(**inputs)
        
        # Compare last_hidden_state
        original_hidden = original_output.last_hidden_state
        custom_hidden = custom_output.last_hidden_state
        
        # Compute errors
        metrics = compute_error_metrics(original_hidden, custom_hidden)
        print_error_metrics(metrics, "Thread-coarsened vs Original")
        
        # Check if passed
        passed = metrics['max_abs_error'] < 1e-3 and metrics['cosine_similarity'] > 0.9999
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
