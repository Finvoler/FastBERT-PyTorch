#!/bin/bash
# 自动更新 CUDA 扩展的类型存根文件

STUB_DIR="/home/stutorche/bert/stubs"

# 需要生成存根的模块
MODULES=(
    "bert_gemm"
    "bert_gemm_a100"
    "bert_gemm_thread_coarse"
    "bert_gemm_wmma"
)

# 创建临时目录
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

echo "Generating type stubs for CUDA extensions..."

for module in "${MODULES[@]}"; do
    echo "  Processing: $module"

    # 使用 pybind11-stubgen 生成存根
    if pybind11-stubgen "$module" -o "$TEMP_DIR" 2>/dev/null; then
        # 复制到项目 stubs 目录
        cp "$TEMP_DIR/$module.pyi" "$STUB_DIR/"
        echo "    ✓ Updated: $STUB_DIR/$module.pyi"
    else
        echo "    ✗ Failed: $module (module not installed?)"
    fi
done

echo "Done!"
