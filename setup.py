from setuptools import setup, find_packages

setup(
    name='fastbert-pytorch',
    version='0.1.0',
    description='A100-oriented BERT FFN optimization with custom CUDA kernels for PyTorch',
    author='FastBERT-PyTorch contributors',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0.0',
        'transformers>=4.0.0',
        'numpy',
    ],
)
