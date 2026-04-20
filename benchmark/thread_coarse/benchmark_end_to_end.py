#!/usr/bin/env python3
"""
End-to-end benchmark for thread-coarsened BERT implementation.

Benchmarks on real datasets (IMDB and AG News) to evaluate accuracy and
inference performance.
"""

import torch
import torch.nn as nn
import sys
import os
import time

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from transformers import BertModel, BertTokenizer
from custom_bert.layers import customize_bert
from utils import (
    get_device,
    print_section,
    load_imdb_dataset,
    load_ag_news_dataset,
    benchmark_model,
    save_results_to_json,
    create_results_directory
)


class SimpleClassifier(nn.Module):
    """Simple classifier on top of BERT pooler output."""
    
    def __init__(self, hidden_size: int, num_labels: int):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_labels)
    
    def forward(self, pooled_output):
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits


def preprocess_texts(
    texts: list,
    tokenizer: BertTokenizer,
    max_length: int = 512,
    batch_size: int = 32,
    device: torch.device = None
):
    """
    Preprocess texts into batches.
    
    Args:
        texts: List of text strings
        tokenizer: BERT tokenizer
        max_length: Maximum sequence length
        batch_size: Batch size
        device: Device to create tensors on
    
    Yields:
        Batches of preprocessed inputs
    """
    all_inputs = []
    
    for text in texts:
        encoded = tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        all_inputs.append({
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'token_type_ids': encoded.get('token_type_ids', torch.zeros(max_length, dtype=torch.long)).squeeze(0)
        })
    
    # Batch inputs
    for i in range(0, len(all_inputs), batch_size):
        batch = all_inputs[i:i+batch_size]
        batch_inputs = {
            'input_ids': torch.stack([item['input_ids'] for item in batch]),
            'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
            'token_type_ids': torch.stack([item['token_type_ids'] for item in batch])
        }
        if device is not None:
            batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
        yield batch_inputs


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute accuracy from logits and labels.
    
    Args:
        logits: Model predictions [batch_size, num_labels]
        labels: Ground truth labels [batch_size]
    
    Returns:
        Accuracy as float
    """
    predictions = torch.argmax(logits, dim=-1)
    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    return correct / total


def benchmark_dataset(
    model: nn.Module,
    classifier: nn.Module,
    texts: list,
    labels: list,
    tokenizer: BertTokenizer,
    dataset_name: str,
    batch_size: int = 32,
    max_length: int = 512,
    device: torch.device = None
) -> dict:
    """
    Benchmark model on a dataset.
    
    Args:
        model: BERT model
        classifier: Classification head
        texts: List of text strings
        labels: List of labels
        tokenizer: BERT tokenizer
        dataset_name: Name of dataset
        batch_size: Batch size
        max_length: Maximum sequence length
        device: Device to run on
    
    Returns:
        Dictionary with benchmark results
    """
    print(f"\nBenchmarking on {dataset_name}")
    print(f"  Dataset size: {len(texts)} samples")
    print(f"  Batch size: {batch_size}")
    print(f"  Max sequence length: {max_length}")
    
    model.eval()
    classifier.eval()
    
    all_predictions = []
    all_labels = []
    
    # Warmup
    print("\n  Warmup...")
    warmup_batches = list(preprocess_texts(
        texts[:batch_size*2], tokenizer, max_length, batch_size, device
    ))
    for batch in warmup_batches[:2]:
        with torch.no_grad():
            outputs = model(**batch)
            _ = classifier(outputs.pooler_output)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark inference
    print(f"  Running inference on {len(texts)} samples...")
    start_time = time.time()
    total_samples = 0
    
    with torch.no_grad():
        for batch_inputs in preprocess_texts(texts, tokenizer, max_length, batch_size, device):
            # Get BERT outputs
            outputs = model(**batch_inputs)
            pooled_output = outputs.pooler_output
            
            # Get classifier predictions
            logits = classifier(pooled_output)
            predictions = torch.argmax(logits, dim=-1)
            
            # Store results
            all_predictions.extend(predictions.cpu().tolist())
            
            batch_size_actual = batch_inputs['input_ids'].size(0)
            total_samples += batch_size_actual
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    total_time = time.time() - start_time
    
    # Convert labels to match predictions length
    all_labels = labels[:len(all_predictions)]
    
    # Compute accuracy
    correct = sum(1 for p, l in zip(all_predictions, all_labels) if p == l)
    accuracy = correct / len(all_predictions)
    
    results = {
        'dataset_name': dataset_name,
        'num_samples': len(all_predictions),
        'accuracy': accuracy,
        'total_time_sec': total_time,
        'avg_time_per_sample_ms': (total_time / len(all_predictions)) * 1000,
        'throughput_samples_per_sec': len(all_predictions) / total_time
    }
    
    print(f"\n  Results:")
    print(f"    Accuracy: {accuracy:.4f}")
    print(f"    Total time: {total_time:.2f} sec")
    print(f"    Avg time per sample: {results['avg_time_per_sample_ms']:.2f} ms")
    print(f"    Throughput: {results['throughput_samples_per_sec']:.2f} samples/sec")
    
    return results


def benchmark_end_to_end(
    model_path: str = "ckpts/bert-base-uncased",
    result_dir: str = None,
    max_samples_per_dataset: int = None
) -> dict:
    """
    Run end-to-end benchmarks on IMDB and AG News datasets.
    
    Args:
        model_path: Path to pre-trained BERT model
        result_dir: Directory to save results
        max_samples_per_dataset: Maximum samples to test per dataset (for faster testing)
    
    Returns:
        Dictionary containing all benchmark results
    """
    
    print_section("BERT End-to-End Benchmark - Thread-Coarsening")
    
    # Configuration
    device = get_device()
    batch_size = 32
    max_length = 512
    
    print(f"\nConfiguration:")
    print(f"  Model path: {model_path}")
    print(f"  Device: {device}")
    print(f"  Batch size: {batch_size}")
    print(f"  Max sequence length: {max_length}")
    if max_samples_per_dataset:
        print(f"  Max samples per dataset: {max_samples_per_dataset}")
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(model_path, local_files_only=True)
    print("  Tokenizer loaded")
    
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
    
    # Apply thread-coarsened FFN replacement
    print("\nApplying thread-coarsened FFN replacement...")
    customize_bert(custom_model, verbose=False, use_thread_coarse=True)
    print("  Thread-coarsened FFN applied")
    
    # Load datasets
    print("\nLoading datasets...")
    try:
        imdb_texts, imdb_labels = load_imdb_dataset()
        if max_samples_per_dataset:
            imdb_texts = imdb_texts[:max_samples_per_dataset]
            imdb_labels = imdb_labels[:max_samples_per_dataset]
        print(f"  IMDB: {len(imdb_texts)} samples loaded")
    except Exception as e:
        print(f"  Warning: Could not load IMDB dataset: {e}")
        imdb_texts, imdb_labels = [], []
    
    try:
        ag_news_texts, ag_news_labels = load_ag_news_dataset()
        if max_samples_per_dataset:
            ag_news_texts = ag_news_texts[:max_samples_per_dataset]
            ag_news_labels = ag_news_labels[:max_samples_per_dataset]
        print(f"  AG News: {len(ag_news_texts)} samples loaded")
    except Exception as e:
        print(f"  Warning: Could not load AG News dataset: {e}")
        ag_news_texts, ag_news_labels = [], []
    
    all_results = {}
    
    # Test on IMDB
    if imdb_texts and imdb_labels:
        print("\n" + "=" * 80)
        print("IMDB Dataset Benchmark")
        print("=" * 80)
        
        # Original model
        imdb_classifier_original = SimpleClassifier(768, 2).to(device)
        imdb_original_results = benchmark_dataset(
            original_model,
            imdb_classifier_original,
            imdb_texts,
            imdb_labels,
            tokenizer,
            "IMDB (Original)",
            batch_size,
            max_length,
            device
        )
        
        # Custom model
        imdb_classifier_custom = SimpleClassifier(768, 2).to(device)
        imdb_custom_results = benchmark_dataset(
            custom_model,
            imdb_classifier_custom,
            imdb_texts,
            imdb_labels,
            tokenizer,
            "IMDB (Thread-Coarsened)",
            batch_size,
            max_length,
            device
        )
        
        # Compare
        imdb_comparison = {
            'accuracy_diff': imdb_custom_results['accuracy'] - imdb_original_results['accuracy'],
            'time_speedup': imdb_original_results['total_time_sec'] / imdb_custom_results['total_time_sec'],
            'throughput_improvement': (
                (imdb_custom_results['throughput_samples_per_sec'] / 
                 imdb_original_results['throughput_samples_per_sec']) - 1
            ) * 100
        }
        
        print(f"\n  Comparison:")
        print(f"    Accuracy difference: {imdb_comparison['accuracy_diff']:+.4f}")
        print(f"    Speedup: {imdb_comparison['time_speedup']:.2f}x")
        print(f"    Throughput improvement: {imdb_comparison['throughput_improvement']:.2f}%")
        
        all_results['imdb'] = {
            'original': imdb_original_results,
            'custom': imdb_custom_results,
            'comparison': imdb_comparison
        }
    
    # Test on AG News
    if ag_news_texts and ag_news_labels:
        print("\n" + "=" * 80)
        print("AG News Dataset Benchmark")
        print("=" * 80)
        
        # Original model
        ag_news_classifier_original = SimpleClassifier(768, 4).to(device)
        ag_news_original_results = benchmark_dataset(
            original_model,
            ag_news_classifier_original,
            ag_news_texts,
            ag_news_labels,
            tokenizer,
            "AG News (Original)",
            batch_size,
            max_length,
            device
        )
        
        # Custom model
        ag_news_classifier_custom = SimpleClassifier(768, 4).to(device)
        ag_news_custom_results = benchmark_dataset(
            custom_model,
            ag_news_classifier_custom,
            ag_news_texts,
            ag_news_labels,
            tokenizer,
            "AG News (Thread-Coarsened)",
            batch_size,
            max_length,
            device
        )
        
        # Compare
        ag_news_comparison = {
            'accuracy_diff': ag_news_custom_results['accuracy'] - ag_news_original_results['accuracy'],
            'time_speedup': ag_news_original_results['total_time_sec'] / ag_news_custom_results['total_time_sec'],
            'throughput_improvement': (
                (ag_news_custom_results['throughput_samples_per_sec'] / 
                 ag_news_original_results['throughput_samples_per_sec']) - 1
            ) * 100
        }
        
        print(f"\n  Comparison:")
        print(f"    Accuracy difference: {ag_news_comparison['accuracy_diff']:+.4f}")
        print(f"    Speedup: {ag_news_comparison['time_speedup']:.2f}x")
        print(f"    Throughput improvement: {ag_news_comparison['throughput_improvement']:.2f}%")
        
        all_results['ag_news'] = {
            'original': ag_news_original_results,
            'custom': ag_news_custom_results,
            'comparison': ag_news_comparison
        }
    
    # Save results
    if result_dir is None:
        result_dir = create_results_directory()
    
    results_summary = {
        'model_path': model_path,
        'device': str(device),
        'batch_size': batch_size,
        'max_length': max_length,
        'results': all_results
    }
    
    # Save JSON
    json_path = os.path.join(result_dir, 'end_to_end_results.json')
    save_results_to_json(results_summary, json_path)
    
    # Save text report
    text_path = os.path.join(result_dir, 'end_to_end_report.txt')
    with open(text_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("BERT End-to-End Benchmark Report - Thread-Coarsening\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model path: {model_path}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"Max sequence length: {max_length}\n\n")
        
        if 'imdb' in all_results:
            f.write("IMDB Dataset:\n")
            f.write(f"  Original: Accuracy={all_results['imdb']['original']['accuracy']:.4f}, "
                   f"Time={all_results['imdb']['original']['total_time_sec']:.2f}s, "
                   f"Throughput={all_results['imdb']['original']['throughput_samples_per_sec']:.2f} samples/sec\n")
            f.write(f"  Custom: Accuracy={all_results['imdb']['custom']['accuracy']:.4f}, "
                   f"Time={all_results['imdb']['custom']['total_time_sec']:.2f}s, "
                   f"Throughput={all_results['imdb']['custom']['throughput_samples_per_sec']:.2f} samples/sec\n")
            f.write(f"  Comparison: Accuracy diff={all_results['imdb']['comparison']['accuracy_diff']:+.4f}, "
                   f"Speedup={all_results['imdb']['comparison']['time_speedup']:.2f}x, "
                   f"Throughput improvement={all_results['imdb']['comparison']['throughput_improvement']:.2f}%\n\n")
        
        if 'ag_news' in all_results:
            f.write("AG News Dataset:\n")
            f.write(f"  Original: Accuracy={all_results['ag_news']['original']['accuracy']:.4f}, "
                   f"Time={all_results['ag_news']['original']['total_time_sec']:.2f}s, "
                   f"Throughput={all_results['ag_news']['original']['throughput_samples_per_sec']:.2f} samples/sec\n")
            f.write(f"  Custom: Accuracy={all_results['ag_news']['custom']['accuracy']:.4f}, "
                   f"Time={all_results['ag_news']['custom']['total_time_sec']:.2f}s, "
                   f"Throughput={all_results['ag_news']['custom']['throughput_samples_per_sec']:.2f} samples/sec\n")
            f.write(f"  Comparison: Accuracy diff={all_results['ag_news']['comparison']['accuracy_diff']:+.4f}, "
                   f"Speedup={all_results['ag_news']['comparison']['time_speedup']:.2f}x, "
                   f"Throughput improvement={all_results['ag_news']['comparison']['throughput_improvement']:.2f}%\n")
    
    print(f"\nEnd-to-end report saved to: {text_path}")
    
    return results_summary


if __name__ == "__main__":
    # Use smaller dataset for faster testing by default
    # Set max_samples_per_dataset=None to test on full datasets
    results = benchmark_end_to_end(max_samples_per_dataset=1000)
