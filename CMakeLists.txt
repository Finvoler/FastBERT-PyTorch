cmake_minimum_required(VERSION 3.18)
project(bert_cuda LANGUAGES CXX CUDA)

# 指定编译器 (与 PyTorch 保持一致)
set(CMAKE_C_COMPILER gcc)
set(CMAKE_CXX_COMPILER g++)
set(CMAKE_CUDA_HOST_COMPILER g++)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_ARCHITECTURES 80)  # A100 (compute_80)

# 自动生成 compile_commands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# PyTorch 路径
set(PYTORCH_DIR /home/stutorche/pytorch)
set(CUDA_INCLUDE_DIR /usr/local/cuda/include)

# 包含路径
include_directories(
    ${CUDA_INCLUDE_DIR}
    ${PYTORCH_DIR}/torch/include
    ${PYTORCH_DIR}/torch/include/torch/csrc/api/include
)

# CUDA 文件（根据需要添加）
file(GLOB_RECURSE CUDA_SOURCES
    "submodule/*.cu"
)

# 为每个 .cu 文件创建对象库
foreach(cu_file ${CUDA_SOURCES})
    get_filename_component(target_name ${cu_file} NAME_WE)
    add_library(${target_name} OBJECT ${cu_file})

    # CUDA 编译选项
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            -O3
            -gencode arch=compute_80,code=sm_80
            --expt-relaxed-constexpr
            --expt-extended-lambda
        >
        $<$<COMPILE_LANGUAGE:CXX>:
            -O3
            -fms-extensions
        >
    )

    # 预处理器定义
    target_compile_definitions(${target_name} PRIVATE
        __CUDA_ARCH__=800
        CUDA_VERSION=11080
        TORCH_USE_CUDA_DSA
    )
endforeach()
