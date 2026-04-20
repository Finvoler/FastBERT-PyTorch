#!/bin/bash
# CUDA 语法检查脚本

NVCC=/usr/local/cuda-11.8/bin/nvcc
CUDA_ARCH=80
PYTORCH_DIR=/home/stutorche/pytorch
TEMP_DIR=/tmp/cuda_check_$$

# 查找 gcc（优先使用 conda 环境中的）
if [ -n "$CONDA_PREFIX" ]; then
    GCC=$CONDA_PREFIX/bin/gcc
else
    GCC=gcc
fi

# 创建临时目录
mkdir -p "$TEMP_DIR"
trap "rm -rf $TEMP_DIR" EXIT

# 获取 Python include 路径
PYTHON_INCLUDE=$(python -c "import sysconfig; print(sysconfig.get_path('include'))" 2>/dev/null)

# nvcc 语法检查选项（编译到临时目录，不链接）
NVCC_OPTS="-std=c++17 \
    -gencode arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH} \
    --expt-relaxed-constexpr \
    --expt-extended-lambda \
    -I/usr/local/cuda/include \
    -I${PYTORCH_DIR}/torch/include \
    -I${PYTORCH_DIR}/torch/include/torch/csrc/api/include \
    -I${PYTHON_INCLUDE} \
    -ccbin $GCC \
    -D__CUDA_ARCH__=${CUDA_ARCH}00 \
    -c -o $TEMP_DIR/temp.o"

# 检查单个文件
check_file() {
    local file=$1
    echo "Checking: $file"
    if $NVCC $NVCC_OPTS "$file" 2>&1; then
        echo "✓ No errors"
    else
        local exit_code=$?
        echo "✗ Errors found (exit code: $exit_code)"
    fi
    echo "---"
}

# 检查所有 .cu 文件
if [ $# -eq 0 ]; then
    find submodule -name "*.cu" -type f | while read file; do
        check_file "$file"
    done
else
    check_file "$1"
fi
