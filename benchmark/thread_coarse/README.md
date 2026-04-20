# BERT Thread-Coarsened Implementation Benchmark

This directory contains comprehensive benchmarks for testing the thread-coarsened BERT implementation against the PyTorch original implementation.

## Overview

The benchmark suite includes:

1. **Correctness Tests** (`test_correctness.py`) - Verifies numerical equivalence
2. **Performance Benchmarks** (`test_performance.py`) - Measures speedup and memory usage
3. **End-to-End Tests** (`benchmark_end_to_end.py`) - Tests on real datasets (IMDB, AG News)
4. **All-in-One Script** (`run_all_benchmarks.py`) - Runs all tests and generates comprehensive report

## Requirements

- PyTorch with CUDA support
- Transformers library
- Pre-trained BERT model at `ckpts/bert-base-uncased`
- IMDB dataset at `datasets/aclImdb/`
- AG News dataset at `datasets/ag_news/`

## Quick Start

### Run All Benchmarks

```bash
cd benchmark/thread_coarse
python run_all_benchmarks.py
```

This will:
- Run correctness tests
- Run performance benchmarks
- Run end-to-end tests on datasets
- Generate comprehensive reports

### Run Individual Tests

#### Correctness Test Only

```bash
python test_correctness.py
```

#### Performance Benchmark Only

```bash
python test_performance.py
```

#### End-to-End Test Only

```bash
python benchmark_end_to_end.py
```

### With Custom Parameters

```bash
# Specify model path
python run_all_benchmarks.py --model-path /path/to/bert-model

# Test on full datasets (no sample limit)
python run_all_benchmarks.py --max-samples None

# Test on limited number of samples for faster testing
python run_all_benchmarks.py --max-samples 500
```

## Output

All results are saved to `benchmark/thread_coarse/results/<timestamp>/` with the following files:

### Text Reports
- `correctness_report.txt` - Detailed correctness test results
- `performance_report.txt` - Detailed performance benchmark results
- `end_to_end_report.txt` - Detailed end-to-end dataset results
- `summary_report.txt` - Comprehensive summary with conclusions

### JSON Files
- `correctness_results.json` - Machine-readable correctness results
- `performance_results.json` - Machine-readable performance results
- `end_to_end_results.json` - Machine-readable end-to-end results
- `all_results.json` - All results combined

## Test Details

### Correctness Tests

Tests numerical equivalence across various configurations:
- Batch sizes: 1, 4, 8, 16, 32
- Sequence lengths: 32, 128, 256, 512

**Pass criteria:**
- Max absolute error < 1e-3
- Cosine similarity > 0.9999

### Performance Benchmarks

Two benchmarks are performed:

1. **Varying Batch Sizes** (fixed seq_len=128)
   - Tests: batch_size ∈ [1, 2, 4, 8, 16, 32, 64, 128]

2. **Varying Sequence Lengths** (fixed batch_size=16)
   - Tests: seq_len ∈ [32, 64, 128, 256, 512]

**Metrics:**
- Mean time per iteration
- Throughput (samples/second)
- Memory usage (MB)
- Speedup ratio

### End-to-End Tests

Tests on real datasets:

1. **IMDB Dataset** (Sentiment classification, 2 classes)
   - Default: 25,000 test samples
   - Batch size: 32
   - Max sequence length: 512

2. **AG News Dataset** (News classification, 4 classes)
   - Default: 7,600 test samples
   - Batch size: 32
   - Max sequence length: 512

**Metrics:**
- Classification accuracy
- Total inference time
- Average time per sample
- Throughput

## Interpreting Results

### Correctness

- **PASSED**: Implementation is numerically equivalent to PyTorch original
- **FAILED**: Implementation has significant numerical differences

### Performance

- **Speedup > 1.0x**: Custom implementation is faster
- **Speedup ≈ 1.0x**: No significant performance difference
- **Speedup < 1.0x**: Custom implementation is slower

### End-to-End

- **Accuracy difference ≈ 0**: Implementation maintains accuracy
- **Speedup > 1.0x**: Faster inference on real data

## Troubleshooting

### CUDA Out of Memory

Reduce batch size or sequence length:
```bash
# Modify batch_size in test scripts
# Or test on smaller subset
python run_all_benchmarks.py --max-samples 100
```

### Dataset Not Found

Ensure datasets are in the correct location:
```
datasets/
├── aclImdb/
│   ├── test/
│   │   ├── pos/
│   │   └── neg/
└── ag_news/
    └── test.csv
```

### Model Not Found

Ensure pre-trained model is at:
```
ckpts/bert-base-uncased/
```

## Development

### Adding New Tests

1. Create new test script in `benchmark/thread_coarse/`
2. Use utility functions from `utils.py`
3. Follow existing test structure
4. Update `run_all_benchmarks.py` if needed

### Modifying Test Parameters

Edit the test scripts directly:
- `test_correctness.py`: Modify `test_configs`
- `test_performance.py`: Modify `batch_sizes` and `seq_lengths`
- `benchmark_end_to_end.py`: Modify `batch_size` and `max_length`

## License

Same as parent project.
