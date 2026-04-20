# 并行计算报告 Part2: Kernel 实现

本实验旨在通过自定义 CUDA Kernel 优化 BERT 模型中的前馈神经网络（FFN）层。采用层替换策略，保留 BERT 整体架构，重点针对 Linear 层与 GELU 激活函数进行算子融合与底层优化。本研究实现了三种不同粒度的优化方案：基于寄存器分块的线程粗化、基于双缓冲的软件流水线优化以及基于 Tensor Core 的混合精度计算（WMMA）。

实验通过 Nsight Compute (NCU) 进行细粒度性能分析，识别出访存瓶颈，并通过双缓冲技术成功将 Kernel 从 Memory-Bound 转化为 Compute-Bound。最终测试表明，自定义算子在保证端到端推理精度的前提下，有效提升了计算资源利用率。

## 实现方案概述

BERT 模型的前馈层（FFN）由两个线性层及中间的激活函数组成，是计算密集型任务的核心。为了探索不同优化策略对性能的影响，我们实现了三种方案，并将其与 BERT 原始架构中的层进行替换：

 方案 | 对应源文件 | 关键技术 | 精度 |
  |------|-----------|----------|------|
  | Baseline (TC) | bert_gemm_thread_coarse.cu | 线程粗化 + Shared Memory Tiling | FP32 |
  | Optimized (DB) | bert_gemm_thread_coarse_double_buffer.cu | 线程粗化 + 软件流水线 (Double Buffer) | FP32 |
  | Tensor Core | bert_gemm.cu | WMMA API (FP16 Input / FP32 Accum) | FP16 |

层替换逻辑如下：

+ BertIntermediate: 替换为 GEMM + Bias + GELU。
+ BertOutput: 替换为 GEMM + Bias。

## Kernel 实现

在分块 GEMM 的实现中，首先需要线程协作将数据搬运到寄存器，接着各线程计算自己负责的部分。为了区分计算阶段的线程分工，我们定义了以下两个层级的参数：

- Tile Size ($T_M, T_N, T_K$): 描述矩阵分块的大小。
- Block Size ($B_x, B_y$): 描述线程块的布局。

### 线程粗化

在朴素版本的自实现 GEMM 中，Block Size 与 Tile Size 相同，每一线程负责一个输出元素的计算，在测试中呈现出明显的访存瓶颈。针对朴素 GEMM 实现中计算访存比较低的问题，引入合并访问与寄存器分块技术。

#### 访存合并

A100 能将 128 Bytes 的连续显存访问合并为一次访存事务。为利用 A100 的 128 Bytes 显存事务，我们将 Block Size 与 Tile Size 对齐至 Warp Size (32)。 在共享内存加载阶段，同一 Warp 内的线程在 Dim3 的 x 维度上连续，负责从全局内存加载连续数据块。即使 Tile 维度与 Warp 不完全匹配，通过这种对齐策略也能显著减少非合并访存带来的带宽浪费。

```cpp
// submodule/bert_gemm_thread_coarse/bert_gemm_thread_coarse.cu:36-47
constexpr int TC_TILE_M = 64;
constexpr int TC_TILE_N = 64;
constexpr int TC_TILE_K = 32;
__shared__ float tileA[TC_TILE_M][TC_TILE_K];
__shared__ float tileB[TC_TILE_K][TC_TILE_N];

// thread block size
constexpr int BLOCK_DIM_X = 32;
constexpr int BLOCK_DIM_Y = 32;
dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);
dim3 grid((N + TC_TILE_N - 1) / TC_TILE_N, (M + TC_TILE_M - 1) / TC_TILE_M);
```

将数据搬运至共享内存时，统一保持原数据的行优先存储。同一 warp 内的线程负责相邻列的数据，同一 warp 负责若干相邻行的数据。以 tile B 为例，首先计算该 warp 负责的起始行，接着计算每一线程在 j 索引上负责的元素个数。即将数据搬运视为每一 warp 从内存中获取一段数据，则计算 warp 沿列维度需要排几段数据。在具体实现中，由于在设置 TILE Size 时采取 32 对齐的形式，往往能简化一个维度的迭代。

```cpp
// submodule/bert_gemm_thread_coarse/bert_gemm_thread_coarse.cu:114-127
const int k_row = k_base + ty;
const int elements_per_thread = (TC_TILE_N + BLOCK_DIM_X - 1) / BLOCK_DIM_X;  // = 2

#pragma unroll
for (int j = 0; j < elements_per_thread; j++) {
    const int col = blockIdx.x * TC_TILE_N + j * BLOCK_DIM_X + tx;
    const int shmem_col = j * BLOCK_DIM_X + tx;

    if (k_row < K && col < N) {
        tileB[ty][shmem_col] = B[k_row * N + col];
    } else {
        tileB[ty][shmem_col] = 0.0f;
    }
}
```

#### 寄存器分块

计算阶段，每个线程负责计算 $T_{thread\_M} \times T_{thread\_N}$ 的输出子块。实验中设置 $2\times 2$ 的分块大小，利用寄存器文件（Register File）作为最高速缓存累加中间结果。

```cpp
// submodule/bert_gemm_thread_coarse/bert_gemm_thread_coarse.cu:76-98
constexpr int TC_THREAD_M = 2;
constexpr int TC_THREAD_N = 2;
// register tiling
float accum[TC_THREAD_M][TC_THREAD_N];
#pragma unroll
for (int i = 0; i < TC_THREAD_M; i++) {
    #pragma unroll
    for (int j = 0; j < TC_THREAD_N; j++) {
        accum[i][j] = 0.0f;
    }
}
// compute
#pragma unroll
for (int k = 0; k < TC_TILE_K; k++) {
    #pragma unroll
    for (int i = 0; i < TC_THREAD_M; i++) {
        float a_val = tileA[ty * TC_THREAD_M + i][k];
        #pragma unroll
        for (int j = 0; j < TC_THREAD_N; j++) {
            accum[i][j] += a_val * tileB[k][tx * TC_THREAD_N + j];
        }
    }
}
```

该策略显著减少了对共享内存的重复读取，但同时也增加了寄存器压力。在加入偏置加法运算后，$4\times 4$ 的粗化将无法通过编译。

### 双缓冲

为掩盖全局内存的访问延迟，本方案在线程粗化的基础上引入双缓冲技术，构建软件流水线。流水线被划分为三个阶段：

+ Prolog: 预加载第一个 Tile 到 Buffer 0。
+ Main Loop: 在计算 Buffer $i$ 的同时，异步加载下一块数据到 Buffer $1-i$。
+ Epilog: 计算最后一个 Tile。

通过 __syncthreads() 的精细控制，实现了计算指令与访存指令的重叠执行。

#### 软件流水线

软件流水线分为三个阶段：Prolog（预加载第一个 tile）、Main loop（计算当前 tile + 预加载下一 tile）、Epilog（计算最后一个 tile）。

```cpp
// submodule/bert_gemm_thread_coarse_double_buffer/bert_gemm_thread_coarse_double_buffer.cu
constexpr int NUM_BUFFERS = 2;
__shared__ float tileA_buf[NUM_BUFFERS][TC_TILE_M][TC_TILE_K];
__shared__ float tileB_buf[NUM_BUFFERS][TC_TILE_K][TC_TILE_N];
```

### WMMA (Tensor Core)

利用 NVIDIA Ampere 架构的 Tensor Core，采用 nvcuda::wmma API 进行混合精度计算。

+ 计算模式: 输入为 FP16，累加器为 FP32。
+ 分块策略: Block 级分块设为 $64\times 64$，每个 block 包含 4 个 warp，每个 warp 负责一个 $32\times 32$ 的输出区域，以匹配 WMMA 指令的 $16\times 16\times 16$ 固有维度。
+ 内存旁路: 为简化访存操作，该实现直接从全局内存加载至 Tensor Core 片上缓存，跳过 Shared Memory 以最大化吞吐量。

```cpp
// submodule/bert_gemm/bert_gemm.cu:121-147
wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];

for(int k0=0;k0<K;k0+=16){
    if (k0 + 15 >= K) break; // 边界检查

    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            if (c_row + i*16 < M && c_col + j*16 < N) {
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag;

                const half* a_ptr = A + (c_row + i*16) * K + k0;
                const half* b_ptr = B + k0 * N + (c_col + j*16);

                wmma::load_matrix_sync(a_frag, a_ptr, K);
                wmma::load_matrix_sync(b_frag, b_ptr, N);
                wmma::mma_sync(acc[i][j], a_frag, b_frag, acc[i][j]);
            }
        }
    }
}
```

### 算子融合

为减少 Kernel 启动开销和显存读写，我们在 GEMM 的 Epilogue 阶段融合了 Bias 和 GELU 操作

#### GELU

对于 BERT 使用的 GELU 激活函数，提供两种实现方式：

```cpp
// submodule/bert_gemm_thread_coarse/bert_gemm_thread_coarse.cu
// 精确 GELU using erf（与 PyTorch 一致）
__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678f));
}

// 近似 GELU using tanh（计算更快）
__device__ __forceinline__ float gelu_approximate(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}
```

我们评估了 GELU 近似实现在不同精度条件下的数值特性，涵盖算子层级和网络层级两个层面。在 CUDA 算子层级，我们使用随机生成的输入张量（形状 $[1000]$）分别测试精确实现（基于 `erff`）与近似实现（基于 `tanh`）在不同输入范围和数值精度下的误差特性。

- FP32 精度下：近似实现的最大误差约为 $4.73 \times 10^{-4}$，主要出现在出现在非线性激活区间。
- FP16 精度下：数值格式转换本身引入的精度损失（$5.17 \times 10^{-4}$ 至 $7.47 \times 10^{-3}$）显著大于 GELU 近似引入的误差（$4.88 \times 10^{-4}$ 至 $1.95 \times 10^{-3}$）。

为评估 GELU 近似误差在深度神经网络中的累积效应，我们在网络层级进行了传播测试。实验配置为：输入形状 $[8, 128, 768]$，模拟 BERT FFN 层的中间激活值分布，通过 12 层连续传播后统计误差变化，发现在网络层级传播中，GELU 近似误差不会随层数增加而单调累积，而是保持相对稳定，即在 fp16 精度的推理中，GELU 近似误差不是造成整体精度损失的主要因素。


#### Bias

偏置项对输出特征维度进行广播，形状为 [N]，与 GEMM 输出的列维度对应。

```cpp
// submodule/bert_gemm_thread_coarse/bert_gemm_thread_coarse.cu:72-86
// 每个线程负责 TC_THREAD_N 个输出元素，预加载对应的 bias 值到寄存器
float bias_vals[TC_THREAD_N] = {0.0f, 0.0f};

if constexpr (UseBias) {
    #pragma unroll
    for (int j = 0; j < TC_THREAD_N; j++) {
        int col = col_base + j;
        if (col < N && bias != nullptr) {
            bias_vals[j] = bias[col];  // 直接从全局内存加载
        }
    }
}
```

Epilogue 阶段应用偏置：

```cpp
// submodule/bert_gemm_thread_coarse/bert_gemm_thread_coarse.cu:163-166
// Add bias
if constexpr (UseBias) {
    v += bias_vals[j];  // 寄存器访问，延迟低
}
```

偏置项在 kernel 启动前从全局内存直接加载到寄存器，每个线程仅加载其负责的输出元素对应的偏置值。寄存器缓存避免了重复的全局内存访问。

#### 模板分发

借鉴 CuBLAS 的实现，采用模板分发的形式进行编译器优化，决定是否进行偏置加法和算子融合

```
template <bool UseBias, bool UseGelu, bool UseExactGelu, bool OutputFP32>
__global__ void gemm_thread_coarse(
    const float* __restrict__ A,   // [M, K]
    const float* __restrict__ B,   // [K, N]
    const float* __restrict__ bias, // [N] or nullptr
    void* __restrict__ C,       // [M, N] - float or half
    int M, int N, int K
)

```



### 系统集成

PyTorch 接口与内存布局通过 PyBind11 与 torch.utils.cpp_extension 构建 Python 接口。由于自定义 Kernel 仅支持二维矩阵运算，在 forward 阶段需对输入张量进行维度变换：$$[Batch, Seq, Hidden] \rightarrow [Batch \times Seq, Hidden]$$此外，为满足 Tensor Core 的对齐要求，在 Python 端实现了自动 Padding 机制，确保 $K, N$ 维度为 16 的倍数。

使用 transformers 库调用 Bert 推理，加载预训练权重后，替换相应网络层为自实现版本。考虑到注意力层的复杂性，此处仅替换 FFN 层的线性层及其激活函数部分的功能。Bert 的前馈层为瓶颈结构，由两个线性层堆叠而成，中间层仅含激活函数，输出层含残差连接和层归一化。

```python
class BertIntermediateThreadCoarse(nn.Module):
	def __init__(self, orig_intermediate):
        """
        Args:
            orig_intermediate: 原始的 BertIntermediate 对象（包含 dense 层）
        """
        super().__init__()
        dense = orig_intermediate.dense
        self.weight = nn.Parameter(dense.weight.detach().t().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(dense.bias.detach(), requires_grad=False)
    def forward(self, x):
```

+ 在初始化线性层时，为保证输出的第一个维度为 batch size，需要对权重矩阵进行预转置，并保证内存排布连续。

+ 由于仅实现了二维矩阵乘法，在 forward 中，需要将 batch 维度平铺。batch 维度的并行将导致该实现在大 batch 下性能远低于 Pytorch 原始实现。

## 正确性验证

### 三层级精度检验

在 CUDA 算子、FFN Layer 和 BERT 端到端推理三个层级检验精度损失，使用随机矩阵测试前两个层级，端到端推理使用真实数据输入。

#### CUDA 算子层级

单次 GEMM + GELU 融合算子的精度对比（输入形状：[128, 128, 768]）：

**GELU Kernel 测试结果**：

| 测试项 |  输出均值 | 输出范围 |
|:-------|:---------|:---------|
| Exact GELU (erff) |  11.090222 | [-0.169970, 109.477661] |
| Approx GELU (tanh) |  11.090233 | [-0.170039, 109.477661] |

| 实现方案 | 最大误差 | 平均误差 | 相对误差 | 输出范围 |
|:--------|:--------|:--------|:--------|:--------|
| Thread Coarse (FP32) | **4.732e-04** | **2.195e-05** | < 0.0005% | [-0.1700, 109.4777] |
| Thread Coarse + DB (FP32) | **4.732e-04** | **2.195e-05** | < 0.0005% | [-0.1700, 109.4777] |
| 参考 (PyTorch FP32) | - | - | - | [-0.1700, 109.4777] |

#### FFN Layer 层级

FFN Up (GEMM+GELU) + FFN Down (GEMM+Bias) 的完整 FFN 层精度对比：

| 测试配置 | Batch | Seq Len | Max Abs Error | Mean Abs Error | Max Rel Error | Cosine Similarity |
|:---------|:------|:--------|:--------------|:---------------|:--------------|:------------------|
| BERT Typical | 128 | 512 | **0.0** | **0.0** | **0.0** | **1.0** |
| Small Batch | 16 | 128 | **0.0** | **0.0** | **0.0** | **1.0** |
| Large Batch | 256 | 256 | **0.0** | **0.0** | **0.0** | **1.0** |
| Long Sequence | 32 | 1024 | **0.0** | **0.0** | **0.0** | **1.0** |

**结论**：Thread-coarsened FFN 实现与 PyTorch **完全一致**（误差为 0.0），使用精确 GELU (`erff`)，全程 FP32 计算。

# 附录

## Env config

### A100

```
A100 关键参数:
  - SM 数量:                     108
  - 每个 SM 最大 Block 数:       32
  - 每个 Block 最大线程数:       1024
  - 每个 SM 最大线程数:         2048
  - Shared Memory (per Block):    49152 bytes (48.0 KB)
  - Shared Memory (per SM):       167936 bytes (164.0 KB)
  - Warp Size:                   32
  - Registers (per Block):       65536
  - Registers (per SM):          65536
  - L2 Cache:                   41943040 bytes (40960.0 KB)
  - Compute Capability:           8.0 (sm_80)
```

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

### PyTroch

> 理论上直接安装编译好的 torch 也行，我们使用另外的 setup.py 安装自定义 CUDA 算子

切换到 v2.1.0 分支。需要修改版本号（`version.py`），取消编译后的哈希码后缀，以便通过 transformers 库的版本检查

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

### other libs

主要确保 numpy 的版本，实际使用为 numpy 1.26.4

```
pip install "numpy>=1.21,<2.0" --force-reinstall
pip install  --force-reinstall transformers==4.36.2
```

另外装一个 transformers 便于调用 bert，注意不要修改 numpy 版本。

### CUDA extension

使用 pybind11 为 cuda 代码提供 python 接口

```
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bert_gemm_forward",
        [](torch::Tensor input,
           torch::Tensor weight,
           c10::optional<torch::Tensor> bias,
           bool use_gelu,
           bool output_fp32) {
            return bert_gemm_forward(input, weight, bias, use_gelu, output_fp32);
        },
        py::arg("input"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("use_gelu") = false,
        py::arg("output_fp32") = true
    );
}
```



使用 PyTorch 的 CUDAExtension 模块，将 CUDA 代码编译为 python 可链接的 .so 库

```
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
```

编译方式：进入对应 `submodule/xxx/` 目录，使用 `setup.py` 进行标准安装。编译完成后将生成的 `.so` 库添加到 `site-packages/` 路径下即可。

```
python setup.py build
python setup.py install
```
