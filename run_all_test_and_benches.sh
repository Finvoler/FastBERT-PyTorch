# ===== correctness test with torch =====
python tests/bert_gemm/test_bert_inference_auto.py


# ===== GPU performance test with nvidia-ml-py =====
# this is for batch-swing check
bash benchmark/operator_benchmark/run_batch_sweep.sh

# this is for fixed batch=4 check
bash benchmark/operator_benchmark/run_batch4_fixed.sh


# ===== thread profiling with ncu =====
ncu --set full \
    -o reports/bert_ag_news_ncu_gemm \
    python tests/bert_gemm/test_bert_inference_auto.py

ncu --set full \
    -o reports/bert_ag_news_ncu_coarse \
    python tests/bert_gemm_thread_coarse/test_bert_inference_auto.py


# ===== thread profiling with nsys test =====
# optional: basic profiling
nsys profile \
    --trace=cuda,nvtx \
    --force-overwrite=true \
    -o reports/bert_ag_news_baseline \
    python scripts/nsys_ag_news_benchmark.py

# optional: detailed profiling
nsys profile \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --force-overwrite=true \
    -o reports/bert_ag_news_detailed \
    python scripts/nsys_ag_news_benchmark.py

# optional: GPU metric profiling
nsys profile \
    --trace=cuda,nvtx \
    --stats=true \
    --gpu-metrics-device=all \
    --force-overwrite=true \
    -o reports/bert_ag_news_gpumetrics \
    python scripts/nsys_ag_news_benchmark.py

# optional: delay profiling
nsys profile \
    --delay=10 \
    --duration=30 \
    --trace=cuda,nvtx \
    --force-overwrite=true \
    -o reports/bert_ag_news_latency \
    python scripts/nsys_ag_news_benchmark.py

# optional: all metrics
nsys profile \
    --trace=cuda,nvtx,cudnn,cublas \
    --cuda-graph-edges=1 \
    --gpu-metrics-device=all \
    --force-overwrite=true \
    -o reports/bert_ag_news_full \
    python scripts/nsys_ag_news_benchmark.py


# ===== double loading opt =====
bash submodule/bert_gemm_thread_coarse_double_buffer/run_double_buffer_benchmark.sh

# ===== correctness part1: compiling =====
cd /home/stutorche/bert/submodule/bert_gemm_thread_coarse_double_buffer
python setup.py install --user

# ===== correctness part2: testing =====
cd /home/stutorche/bert
export PYTHONPATH=/home/stutorche/bert/src:$PYTHONPATH

# 1.GELU 2. FFN 3. BERT
python tests/bert_gemm_thread_coarse_double_buffer/test_gelu_kernel.py
python tests/bert_gemm_thread_coarse_double_buffer/test_ffn_correctness.py
python tests/bert_gemm_thread_coarse_double_buffer/test_bert_inference_auto.py