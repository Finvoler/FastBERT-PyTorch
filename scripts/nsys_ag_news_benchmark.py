#!/usr/bin/env python3
"""
Run BERT inference on AG News test set with NVTX markers for Nsight Systems profiling.
Modified to use native torch.cuda.nvtx for guaranteed compatibility.
"""

import torch
import pandas as pd
from transformers import BertModel, BertTokenizer
from torch.utils.data import Dataset, DataLoader
import os

# === 核心修改：使用 PyTorch 原生 NVTX ===
class NvtxRange:
    """
    Context manager for NVTX ranges using native PyTorch bindings.
    """
    def __init__(self, name, color=None):
        self.name = name
        # 注意: PyTorch 的 python 端 nvtx 接口简化了颜色处理，
        # 为了兼容性保留 color 参数但不生效，主要依赖 name 做区分。
        self.color = color

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_push(self.name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_pop()
        return False
# ==========================================

# Configuration
MODEL_PATH = "./ckpts/bert-base-uncased"
DATA_PATH = "./datasets/ag_news/test.parquet"
BATCH_SIZE = 32
NUM_BATCHES = 10 
MAX_SEQ_LENGTH = 128
WARMUP_ITERS = 3


class AGNewsDataset(Dataset):
    """AG News dataset wrapper."""

    def __init__(self, parquet_path, max_length=128):
        # 增加容错：如果找不到文件，生成假数据以便测试流程
        if not os.path.exists(parquet_path):
            print(f"Warning: {parquet_path} not found. Generating dummy data.")
            self.df = pd.DataFrame({
                'text': ["This is a test sentence for benchmarking."] * 1000,
                'label': [0] * 1000
            })
        else:
            self.df = pd.read_parquet(parquet_path)
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df.iloc[idx]['text']
        label = self.df.iloc[idx]['label']
        return text, label


def collate_fn(batch, tokenizer, max_length, device):
    """Collate function for DataLoader."""
    texts = [str(item[0]) for item in batch] # Ensure string

    inputs = tokenizer(
        texts,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=max_length
    )

    return {key: val.to(device) for key, val in inputs.items()}


def load_model_and_tokenizer(model_path, device):
    """Load BERT model and tokenizer."""
    with NvtxRange("Load Model and Tokenizer"):
        print(f"Loading model: {model_path}")
        try:
            tokenizer = BertTokenizer.from_pretrained(model_path)
            model = BertModel.from_pretrained(model_path)
        except OSError:
            # Fallback for demo if internet/path issues
            print("Model path not found/offline. Using bert-base-uncased from Hub...")
            tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            model = BertModel.from_pretrained("bert-base-uncased")
            
        model = model.to(device)
        model.eval()
        print(f"Model loaded on device: {device}")

    return model, tokenizer


def warmup(model, dataloader, num_iters):
    """Warmup CUDA kernels."""
    with NvtxRange("Warmup"):
        print(f"Warming up with {num_iters} iterations...")
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_iters:
                    break
                _ = model(**batch)

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def benchmark_inference(model, dataloader, num_batches):
    """Benchmark BERT inference on multiple batches."""
    # 外层 NVTX，包含整个 benchmark 过程
    with NvtxRange("Benchmark Loop"):
        results = []
        print(f"Running benchmark on {num_batches} batches...")

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_batches:
                    break

                # 每一个 Batch 的 NVTX 标记
                with NvtxRange(f"Batch Processing"): 
                    # 你可以在这里再细分，比如 "Model Forward"
                    
                    # Forward pass
                    outputs = model(**batch)

                    # 只有在最后同步，模拟真实生产环境吞吐
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    results.append({
                        'batch': i,
                        'seq_len': batch['input_ids'].shape[1],
                        'batch_size': batch['input_ids'].shape[0]
                    })
    return results


def main():
    """Main entry point."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("BERT Benchmark with Native PyTorch NVTX")
    print("=" * 80)
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(MODEL_PATH, device)

    # Create dataset
    with NvtxRange("Create DataLoader"):
        dataset = AGNewsDataset(DATA_PATH, max_length=MAX_SEQ_LENGTH)
        dataloader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=lambda x: collate_fn(x, tokenizer, MAX_SEQ_LENGTH, device)
        )

    # Warmup
    warmup(model, dataloader, WARMUP_ITERS)

    # Benchmark
    results = benchmark_inference(model, dataloader, NUM_BATCHES)

    print("\n" + "=" * 80)
    print("Profiling complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()