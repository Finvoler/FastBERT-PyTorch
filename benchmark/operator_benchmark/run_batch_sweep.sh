#!/bin/bash
# Batch Size Sweep Benchmark - Reproducible Test Script
#
# This script benchmarks GEMM operators across different batch sizes
# to compare custom implementation against PyTorch (cuBLAS)
#
# Usage: cd /bert && bash benchmark/operator_benchmark/run_batch_sweep.sh

set -e  # Exit on error

echo "=================================="
echo "Batch Size Sweep Benchmark"
echo "=================================="
echo ""

# Configuration
NUM_ITERS=50          # Number of measurement iterations
WARMUP_ITERS=10       # Number of warmup iterations
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="benchmark/operator_benchmark/results/batch_sweep_${TIMESTAMP}"

echo "Configuration:"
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
echo "Running batch sweep benchmark..."
echo ""

python -m benchmark.operator_benchmark.benchmark_gemm_operators \
    --batch-sweep \
    --num-iters ${NUM_ITERS} \
    --warmup-iters ${WARMUP_ITERS} \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${OUTPUT_DIR}/benchmark_log.txt"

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
