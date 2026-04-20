from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='bert_gemm_a100',
    ext_modules=[
        CUDAExtension(
            name='bert_gemm_a100',
            sources=['bert_gemm_a100.cu'],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-O3',
                    '-gencode=arch=compute_80,code=sm_80',
                    '-U__CUDA_NO_HALF_OPERATORS__',
                    '-U__CUDA_NO_HALF_CONVERSIONS__',
                    '-U__CUDA_NO_HALF2_OPERATORS__',
                    '-D__CUDA_NO_BFLOAT16_CONVERSIONS__',
                    '-DCUDA_HAS_HALF_MATH=1',
                    '-DCUDA_HAS_HALF2_MATH=1',
                ]
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
