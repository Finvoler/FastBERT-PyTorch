# FastBERT-PyTorch

FastBERT-PyTorch is a CUDA kernel optimization project that replaces the feed-forward network path in BERT with custom PyTorch extensions on NVIDIA A100.

The project started from a practical question: why does end-to-end BERT inference still leave performance on the table even when the model is already highly optimized by the framework? Instead of treating PyTorch and cuBLAS as black boxes, this repo opens the bottleneck, re-implements core FFN operators, and tracks how each low-level optimization changes correctness, throughput, and hardware utilization.

## Why this project exists

BERT inference is not limited by one single issue. In practice, three pain points show up repeatedly:

1. The FFN path dominates a large share of compute in transformer encoder layers.
2. A naive custom GEMM quickly becomes memory-bound on A100, so extra arithmetic alone does not produce speedup.
3. End-to-end optimization is hard to reason about without combining operator-level validation, numerical analysis, and system profiling.

This repository is the result of attacking those three problems in sequence.

## What we built

We implemented and evaluated three CUDA operator families for BERT FFN replacement:

| Variant | Core idea | Precision | Goal |
| --- | --- | --- | --- |
| `bert_gemm` | WMMA / Tensor Core based GEMM with fused Bias + GELU | FP16 input, FP32 accumulation | Explore tensor-core acceleration |
| `bert_gemm_thread_coarse` | Shared-memory tiling + thread coarsening + register blocking | FP32 | Increase arithmetic intensity |
| `bert_gemm_thread_coarse_double_buffer` | Double buffering + software pipeline + overlapped load/compute | FP32 | Hide memory latency and reduce memory stalls |

On top of the CUDA kernels, we added Python integration layers that replace HuggingFace BERT FFN modules while preserving the rest of the model graph.

## Key contributions

- Re-implemented BERT FFN linear layers as custom CUDA extensions using PyTorch `CUDAExtension`.
- Fused Bias and GELU into GEMM epilogues to reduce kernel launch overhead and global memory traffic.
- Built a thread-coarsened FP32 kernel with shared-memory tiling and register blocking.
- Built a double-buffered version that shifts the kernel from memory-bound behavior toward compute-bound behavior on A100.
- Integrated the kernels into HuggingFace BERT with layer replacement utilities for end-to-end inference experiments.
- Added correctness tests, precision analysis, operator benchmarks, and Nsight-based profiling workflows.

## Main technical challenges

### 1. Memory-bound kernels on A100

The first custom GEMM versions did not accelerate end-to-end inference because SMs spent too much time waiting on data movement. Nsight Compute showed high memory pressure and low compute utilization, which made it clear that more arithmetic was not enough.

### 2. Tensor Core alignment constraints

WMMA-based kernels require shape and memory-layout alignment. For BERT workloads, sequence lengths are dynamic, so the Python layer had to handle padding and layout adaptation before dispatching the operator.

### 3. Numerical correctness under fused kernels

Fusing GEMM, bias addition, and GELU improves performance, but it also makes correctness debugging harder. The project therefore includes operator-level tests, FFN-level tests, and full-model comparisons against reference PyTorch implementations.

### 4. System-level evaluation, not just micro-benchmarks

A faster kernel does not automatically mean faster BERT inference. This repo combines kernel profiling, end-to-end timing, and precision checks so optimization decisions are evidence-driven rather than anecdotal.

## Results snapshot

Based on the experiment report included in `docs/`, the optimization path was:

- Baseline custom GEMM: functionally correct, but slower than the framework baseline.
- Thread coarsening: improved compute density, but still heavily limited by memory behavior.
- Double buffering: substantially reduced memory pressure and increased compute utilization, demonstrating the right direction for A100-oriented kernel design.

Representative observations from the report:

- `bert_gemm` correctness stayed high across multiple batch and sequence configurations with cosine similarity around `0.999`.
- The thread-coarsened version remained correct and improved kernel structure, but did not yet surpass cuBLAS-backed baselines end-to-end.
- The double-buffered version significantly improved hardware utilization, with compute throughput rising and memory pressure dropping sharply in Nsight Compute.

The project does not claim to beat cuBLAS. Its contribution is more defensible and more interesting: it shows a complete optimization trail from a naive custom kernel to a software-pipelined implementation, with the evidence needed to explain why each step helped or failed.

## Repository structure

```text
.
├── benchmark/                         # Operator and end-to-end benchmarking code
├── docs/                              # Research notes, report drafts, and analysis
├── playground/                        # One-off CUDA experiments and local diagnostics
├── scripts/                           # Debugging, profiling, and comparison scripts
├── src/custom_bert/                   # Python integration for custom BERT layers
├── stubs/                             # Type stubs for compiled CUDA extensions
├── submodule/
│   ├── bert_gemm/                     # WMMA / Tensor Core GEMM
│   ├── bert_gemm_thread_coarse/       # FP32 thread-coarsened GEMM
│   ├── bert_gemm_thread_coarse_double_buffer/
│   │                                   # Double-buffered FP32 GEMM
│   └── bert_gemm_wmma/                # Additional WMMA experiments
├── tests/                             # Kernel, FFN, and BERT-level tests
├── CMakeLists.txt                     # C/CUDA tooling support
├── pyproject.toml                     # Python package metadata
├── setup.py                           # Editable installation entry
└── run_all_test_and_benches.sh        # Batch test and profiling script
```

## Environment

This project was developed for Linux + CUDA 11.8 + NVIDIA A100.

### 1. Conda environment

Recommended Python version: `3.10.18`

Install cuDNN in the conda environment:

```bash
conda install cudnn=8.9.2.26 -c conda-forge
```

### 2. CUDA

```bash
export CUDA_HOME=/usr/local/cuda-11.8
export CUDA_PATH=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
```

### 3. PyTorch

The original course setup used PyTorch `v2.1.0` built from source so that custom CUDA operators could be compiled against a matching environment.

```bash
cd /path/to/pytorch
git checkout v2.1.0

rm -rf build torch.egg-info
export TORCH_BUILD_VERSION=2.1.0
export TORCH_BUILD_NUMBER=1
export PYTORCH_BUILD_VERSION=2.1.0
export PYTORCH_BUILD_NUMBER=1
export CMAKE_PREFIX_PATH=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}

python setup.py develop
```

### 4. Python dependencies

```bash
pip install --force-reinstall "numpy>=1.21,<2.0"
pip install --force-reinstall transformers==4.36.2
```

## Build CUDA extensions

Build each extension from its own directory:

```bash
cd submodule/bert_gemm
python setup.py build
python setup.py install

cd ../bert_gemm_thread_coarse
python setup.py build
python setup.py install

cd ../bert_gemm_thread_coarse_double_buffer
python setup.py build
python setup.py install

cd ../bert_gemm_wmma
python setup.py build
python setup.py install
```

Then install the Python package itself:

```bash
pip install -e .
```

## Quick start

Use the helper wrapper to load a HuggingFace BERT model and swap in custom FFN layers:

```python
from custom_bert.custom_model import CustomBertModel

model = CustomBertModel(
	model_path="ckpts/bert-base-uncased",
	use_custom_layers=True,
	backend="double_buffer",
)
```

Or customize an existing model in place:

```python
from transformers import BertModel
from custom_bert.layers import customize_bert

model = BertModel.from_pretrained("ckpts/bert-base-uncased")
customize_bert(model, use_double_buffer=True)
```

## Reproducibility

Representative test entry points:

```bash
python tests/bert_gemm/test_ffn_correctness.py
python tests/bert_gemm_thread_coarse/test_bert_inference_auto.py
python tests/bert_gemm_thread_coarse_double_buffer/test_ffn_correctness.py
```

Representative profiling entry points:

```bash
bash run_all_test_and_benches.sh
bash submodule/bert_gemm_thread_coarse_double_buffer/run_double_buffer_benchmark.sh
```

## Resume-ready summary

If you need to describe this project in a resume, the strongest version is not “I wrote a CUDA kernel”. The stronger version is:

> Built an A100-oriented BERT inference optimization project in PyTorch/CUDA, re-implementing FFN operators with thread coarsening, WMMA, and double buffering; integrated custom kernels into HuggingFace BERT, validated numerical correctness, and used Nsight profiling to diagnose and relieve memory-bound bottlenecks.

Suggested resume bullets:

- Designed and implemented custom CUDA kernels for BERT FFN inference, including fused GEMM + Bias + GELU paths for A100.
- Built a software-pipelined double-buffered kernel that reduced memory stalls and improved compute utilization versus earlier custom implementations.
- Integrated low-level CUDA extensions into HuggingFace BERT and constructed correctness, precision, benchmark, and profiling workflows using PyTorch, Nsight Compute, and Nsight Systems.

## Limitations and future work

- Tensor Core kernels still require stronger shape-alignment and layout handling for broader dynamic-sequence workloads.
- cuBLAS remains the performance ceiling; this repo focuses on transparent optimization methodology rather than beating vendor libraries in every case.
- Auto-tuning for tile sizes and occupancy-aware parameter search is not yet implemented.
- System-level analysis with richer NVTX + Nsight Systems instrumentation can be extended further.

## Acknowledgment

This repository preserves the core code, tests, and experiment materials from a course project on CUDA operator optimization for transformer inference. The value of the project is not only the final kernel, but the engineering trail from bottleneck discovery to architecture-aware optimization.
