from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

# Get the directory of this file
setup_dir = os.path.dirname(os.path.abspath(__file__))

ext_modules = [
    CUDAExtension(
        name='bert_gemm_thread_coarse_double_buffer',
        sources=[
            'bert_gemm_thread_coarse_double_buffer.cu',
        ],
        extra_compile_args={
            'cxx': ['-O3'],
            'nvcc': [
                '-O3',
                '-gencode=arch=compute_80,code=sm_80',  # A100 (Ampere)
                '-gencode=arch=compute_75,code=sm_75',  # T4 (Turing)
                '-use_fast_math',
                '--expt-relaxed-constexpr',
                '-Xptxas=-v',
            ]
        }
    )
]

setup(
    name='bert_gemm_thread_coarse_double_buffer',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension}
)
