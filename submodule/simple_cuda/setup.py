from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

nvcc_flags = [
    '-O3',
    '--expt-relaxed-constexpr',
    '--expt-extended-lambda',
]

setup(
    name='vector_add',
    version='0.1.0',
    description='Simple vector addition CUDA extension',
    author='CUDA Tutorial',
    
    # CUDA 扩展模块
    ext_modules=[
        CUDAExtension(
            name='vector_add',
            sources=[
                'vector_add.cu'
            ],
            runtime_library_dirs=['/home/stutorche/pytorch/torch/lib'],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': nvcc_flags
            }
        )
    ],
    
    cmdclass={'build_ext': BuildExtension},
)
