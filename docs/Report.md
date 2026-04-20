# Report (on going...)

分为 CUDA 算子、torch layer、custom Bert 三步走：
+ submodule/ 为 CUDA 算子实现
    + bert_gemm: 使用 wmma 的 gemm 实现，融合 gelu 和 bias addition，仅 fp16
    + bert_gemm_thread_coarse: 使用 tiled mma 的 gemm 实现，利用共享内存和合并访问加速，支持精确和近似 gelu，支持 fp32；由于 register tiling 和 bias，对寄存器压力较大。
    + bert_gemm_wmma: 尝试使用共享内存加速 wmma 的数据搬运
+ src/ 为自定义层和 bert 替换方法的实现

## Env cfg

### CUDA

使用系统目录下的 CUDA 11.8，修改环境变量进行链接

```
export CUDA_HOME=/usr/local/cuda-11.8
export CUDA_PATH=/usr/local/cuda-11.8
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
```

在 conda 环境中安装 Python 3.10.18 对应的 cudnn 库

```
conda install cudnn=8.9.2.26 -c conda-forge
```

### pytroch

> 理论上直接安装编译好的 torch 也行，我们使用另外的 setup.py 安装自定义 CUDA 算子

切换到 v2.1.0 分支。需要修改版本号，取消编译后的哈希码后缀，以便通过 transformers 库的版本检查

> 这里需要确认一下修改了哪些文件，如 version.py

```
rm -rf build torch.egg-info
export TORCH_BUILD_VERSION=2.1.0
export TORCH_BUILD_NUMBER=1
export PYTORCH_BUILD_VERSION=2.1.0
export PYTORCH_BUILD_NUMBER=1
export CMAKE_PREFIX_PATH=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}
rm -rf build/
python setup.py develop
```

### python lib

主要确保 numpy 的版本，实际使用为 numpy 1.26.4

```
pip install "numpy>=1.21,<2.0" --force-reinstall
pip install  --force-reinstall transformers==4.36.2
```

另外装一个 transformers 便于调用 bert，注意不要修改 numpy 版本。

## CUDA extension

使用 pytorch 的 cudaextension 模块，将 cuda 代码编译为 python 可链接的 .so 库

```
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
```

进入对应 submodule/xxx/ 目录下，使用 setup.py 进行标准安装（可编辑安装存在一些问题，让我们朴实的编译好，再添加到 site-packages/ 路径下，便于到处 import 该算子）

```
python setup.py build
python setup.py install
```

<!-- 当使用半精度时，需要考虑 cpp 的模板分发。pytorch 仅支持特定类型，需要使用其定义的半精度类型

```
#include <ATen/ATen.h>          // for at::Half
``` -->

## GEMM impl

### matrix shape

先考虑一些矩阵形状问题，pytorch 的线性层 nn.linear(in, out) 的运算过程如下：

```
if (input.dim() == 2 && bias->defined()) {
    // Fused op is marginally faster.
    return at::addmm(*bias, input, weight.t());
  }
  auto output = at::matmul(input, weight.t());
  if (bias->defined()) {
    output.add_(*bias);
  }
```

为了使用 C=A*B 的形式，使得输入 x: (num sample, in)，输出 o: (num sample, out)，我们令 A=x, B=w^T，则 w: (out, in)。为简便起见，在权重加载阶段进行转置，不影响 GEMM 实现。

下面我们统一使用行优先的方式描述和存储矩阵，这意味着后续 WMMA 的 fragment 也为 row_major，即内存地址的连续增加意味着列索引增加（在同一行内移动）。

### wmma

使用 wmma 接口调用 tensor core，其一般使用流程为

```
int M=16, N=16, K=16;

// Declare the fragments
wmma::fragment<wmma::matrix_a, M, N, K, half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, M, N, K, half, wmma::row_major> b_frag;
wmma::fragment<wmma::accumulator, M, N, K, float> c_frag;

// Initialize the output to zero
wmma::fill_fragment(c_frag, 0.0f);

// Load the inputs
wmma::load_matrix_sync(a_frag, a, M);
wmma::load_matrix_sync(b_frag, b, K);

// Perform the matrix multiplication
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

// Store the output
wmma::store_matrix_sync(c, c_frag, M, wmma::col__major);
```

### bias and gelu confusion

Bert 的 FFN 有两个线性层，第一个线性层可以融合 bias 和 gelu，第二个线性层后紧跟 layernorm，必须保持精度。