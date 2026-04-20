#!/bin/bash
# Batch=4 Fixed GEMM Benchmark - Reproducible Test Script
#
# This script benchmarks GEMM operators with fixed batch size of 4
# to compare custom implementation against PyTorch (cuBLAS)
#
# Usage: cd /bert && bash benchmark/operator_benchmark/run_batch4_fixed.sh

set -e  # Exit on error

echo "=================================="
echo "Batch=4 Fixed GEMM Benchmark"
echo "=================================="
echo ""

# Configuration
NUM_ITERS=100         # Number of measurement iterations
WARMUP_ITERS=20       # Number of warmup iterations
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="benchmark/operator_benchmark/results/batch4_fixed_${TIMESTAMP}"

echo "Configuration:"
echo "  Batch Size: 4"
echo "  Iterations: ${NUM_ITERS}"
echo "  Warmup: ${WARMUP_ITERS}"
echo "  Output: ${OUTPUT_DIR}"
echo ""

# Check dependencies
echo "Checking dependencies..."
python -c "import torch; print('PyTorch:', torch.__version__)" || exit 1
python -c "import pynvml; print('nvidia-ml-py: OK')" 2>/dev/null || echo "Warning: nvidia-ml-py not available"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
echo ""

# Run the benchmark
echo "Running batch=4 fixed benchmark..."
echo ""

python -c "
import sys
sys.path.insert(0, '/home/stutorche/bert')

import torch
from benchmark.operator_benchmark import OperatorBenchmark, BenchmarkConfig

def gemm_torch_bmm(A, B):
    if A.dim() == 3:
        return torch.bmm(A, B)
    else:
        return torch.mm(A, B)

try:
    import bert_gemm_thread_coarse
    def gemm_thread_coarse(A, B):
        batch = A.shape[0] if A.dim() == 3 else 1
        if A.dim() == 3:
            M, K = A.shape[1], A.shape[2]
            N = B.shape[2]
            results = []
            bias = torch.zeros(N, device=A.device, dtype=torch.float32)
            for i in range(batch):
                out = bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
                    A[i], B[i] if B.dim() == 3 else B.squeeze(0),
                    bias, use_gelu=False, output_fp32=True
                )
                results.append(out)
            return torch.stack(results)
        else:
            M, K = A.shape
            N = B.shape[1]
            bias = torch.zeros(N, device=A.device, dtype=torch.float32)
            return bert_gemm_thread_coarse.bert_gemm_thread_coarse_forward(
                A, B if B.dim() == 2 else B.squeeze(0),
                bias, use_gelu=False, output_fp32=True
            )
    CUSTOM_AVAILABLE = True
except:
    CUSTOM_AVAILABLE = False
    print('Warning: Custom implementation not available')

config = BenchmarkConfig(
    name='gemm_batch4_fixed',
    num_iters=${NUM_ITERS},
    warmup_iters=${WARMUP_ITERS},
    enable_hardware_monitor=True,
    output_dir='${OUTPUT_DIR}',
    verbose=True
)

bench = OperatorBenchmark(config)

# Test configurations for batch=4
bert_sizes = [
    ('inter_tiny', 128, 3072, 768),
    ('inter_small', 512, 3072, 768),
    ('inter_medium', 1024, 3072, 768),
    ('inter_large', 2048, 3072, 768),
    ('inter_xlarge', 4096, 3072, 768),
    ('output_tiny', 128, 768, 3072),
    ('output_small', 512, 768, 3072),
    ('output_medium', 1024, 768, 3072),
    ('output_large', 2048, 768, 3072),
    ('output_xlarge', 4096, 768, 3072),
]

device = torch.device('cuda')
batch = 4

print('='*100)
print(f'BATCH=4 GEMM BENCHMARK')
print('='*100)
print()

for name, M, N, K in bert_sizes:
    print(f'\\n--- {name}: M={M}, N={N}, K={K}, batch={batch} ---')

    A = torch.randn(batch, M, K, device=device)
    B = torch.randn(batch, K, N, device=device)

    result = bench.benchmark(
        op_fn=gemm_torch_bmm,
        op_name=f'bmm_{name}_batch4',
        inputs=(A, B),
        config={'batch': batch, 'M': M, 'N': N, 'K': K}
    )

    if CUSTOM_AVAILABLE:
        result = bench.benchmark(
            op_fn=gemm_thread_coarse,
            op_name=f'thread_coarse_{name}_batch4',
            inputs=(A, B),
            config={'batch': batch, 'M': M, 'N': N, 'K': K},
            reference_fn=gemm_torch_bmm
        )

print()
bench.save_results()
bench.print_summary()
" 2>&1 | tee "${OUTPUT_DIR}/benchmark_log.txt"

echo ""
echo "=================================="
echo "Benchmark Complete!"
echo "=================================="
echo ""
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "To analyze results:"
echo "  python -m benchmark.operator_benchmark.analyze_results ${OUTPUT_DIR}/benchmark_*.json --sort speedup"
echo ""

# Find and analyze the latest result
LATEST_RESULT=$(ls -t ${OUTPUT_DIR}/benchmark_*.json 2>/dev/null | head -1)
if [ -n "$LATEST_RESULT" ]; then
    echo "Quick Analysis:"
    python -m benchmark.operator_benchmark.analyze_results "$LATEST_RESULT" --sort speedup
fi
