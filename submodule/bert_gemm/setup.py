from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
import torch

# 优化的 NVCC 编译标志，针对 A100 和现代 GPU
nvcc_flags = [
    '-O3',
    '-gencode', 'arch=compute_80,code=sm_80',  # A100 支持
    '--expt-relaxed-constexpr',
    '--expt-extended-lambda',
    '-U__CUDA_NO_HALF_OPERATORS__',
    '-U__CUDA_NO_HALF_CONVERSIONS__',
    '-U__CUDA_NO_HALF2_OPERATORS__',
    '-D__CUDA_NO_BFLOAT16_CONVERSIONS__',
    '-DCUDA_HAS_HALF_MATH=1',
    '-DCUDA_HAS_HALF2_MATH=1',
    '-DTORCH_USE_CUDA_DSA'
]

torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")

setup(
    name='bert_gemm',
    version='0.1.0',
    description='BERT GEMM optimized CUDA extension with Tensor Core support',
    author='BERT CUDA Team',
    
    # CUDA 扩展模块
    ext_modules=[
        CUDAExtension(
            name='bert_gemm',
            sources=[
                'bert_gemm.cu'
            ],
            runtime_library_dirs=[torch_lib_path],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': nvcc_flags
            }
        )
    ],
    
    cmdclass={'build_ext': BuildExtension},
    zip_safe=False,
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0.0',
    ],
)
