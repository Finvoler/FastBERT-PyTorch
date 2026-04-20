#!/bin/bash
# NCU Profile for Double Buffer GEMM
#
# This script uses NCU to analyze the double buffer GEMM kernel performance
#
# Usage: cd /home/stutorche/bert/submodule/bert_gemm_thread_coarse_double_buffer && bash run_ncu_profile.sh

set -e

echo "=================================="
echo "NCU Profile: Double Buffer GEMM"
echo "=================================="
echo ""

# Configuration
M=512
N=3072
K=768
NUM_ITERS=50

OUTPUT_DIR="ncu_results"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_FILE="${OUTPUT_DIR}/double_buffer_M${M}_N${N}_K${K}_${TIMESTAMP}"

echo "Configuration:"
echo "  Size: M=${M}, N=${N}, K=${K}"
echo "  Iterations: ${NUM_ITERS}"
echo "  Output: ${OUTPUT_FILE}"
echo ""

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Check NCU availability
if ! command -v ncu &> /dev/null; then
    echo "Error: ncu not found. Please install Nsight Compute"
    exit 1
fi

echo "Running NCU profiling..."
echo ""

# Run NCU with key metrics
ncu --set full \
    --section SpeedOfLight \
    --section Occupancy \
    --section LaunchStats \
    --section ComputeWorkloadAnalysis \
    --section MemoryWorkloadAnalysis \
    -o "${OUTPUT_FILE}" \
    --force-overwrite \
    python -c "
import sys
sys.path.insert(0, '/home/stutorche/bert')

import torch
import bert_gemm_thread_coarse_double_buffer

device = torch.device('cuda')
M = ${M}
N = ${N}
K = ${K}

A = torch.randn(M, K, device=device)
B = torch.randn(K, N, device=device)
bias = torch.randn(N, device=device)

# Warmup
for _ in range(5):
    _ = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
        A, B, bias, use_gelu=False, output_fp32=True
    )
torch.cuda.synchronize()

# Profile iterations
for _ in range(${NUM_ITERS}):
    _ = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
        A, B, bias, use_gelu=False, output_fp32=True
    )
torch.cuda.synchronize()
"

echo ""
echo "=================================="
echo "NCU Profile Complete!"
echo "=================================="
echo ""
echo "Results saved to: ${OUTPUT_FILE}.ncu-rep"
echo ""
echo "To view in GUI:"
echo "  ncu-ui --import ${OUTPUT_FILE}.ncu-rep"
echo ""
echo "To view summary:"
echo "  ncu --import ${OUTPUT_FILE}.ncu-rep --queryfile:query.txt"
echo ""
