from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
import torch

# NVCC flags for WMMA Tensor Core support (requires sm_70+)
nvcc_flags = [
    '-O3',
    '-gencode', 'arch=compute_70,code=sm_70',  # V100
    '-gencode', 'arch=compute_75,code=sm_75',  # T4
    '-gencode', 'arch=compute_80,code=sm_80',  # A100
    '-gencode', 'arch=compute_86,code=sm_86',  # A6000/RTX 3090
    '-gencode', 'arch=compute_89,code=sm_89',  # RTX 4090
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
    name='bert_gemm_wmma',
    version='0.1.0',
    description='BERT GEMM with WMMA Tensor Core optimized CUDA extension',
    author='BERT CUDA Team',

    # CUDA extension module
    ext_modules=[
        CUDAExtension(
            name='bert_gemm_wmma',
            sources=[
                'bert_gemm_wmma.cu'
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
