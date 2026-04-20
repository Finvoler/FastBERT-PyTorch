# CUDA 算子调研

## 测试

使用 `profiler`，在执行 BERT 模型推理过程中统计各个算子的使用情况，包括

- 总用时：调用该算子总时间
- 平均用时：调用一次算子平均用时
- 调用次数
- CPU/GPU 使用比例：该算子在 CPU 和 GPU 上运算的时间比
- 输入形状：输入该算子的张量形状

| 算子名称 | 总用时 (Total Time) | 平均用时 (Avg Time) | 调用次数 (Calls) | CPU/GPU 使用比 (Ratio) | 输入形状 (Input Shapes) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`aten::addmm`** | **1159.66 ms** | **805.32 µs** | **1440** | **0.12** | `[[768], [4096, 768], [768, 768]]`<br>`[[768], [4096, 3072], [3072, 768]]`<br>`[[3072], [4096, 768], [768, 3072]]` |
| `aten::linear` | 1159.66 ms | 805.32 µs | 1440 | 0.17 | `[[32, 128, 768], [768, 768], [768]]`<br>`[[32, 128, 3072], [768, 3072], [768]]`<br>`[[32, 128, 768], [3072, 768], [3072]]` |
| `aten::matmul` | 105.35 ms | 219.48 µs | 480 | 2.76 | `[[32, 12, 128, 64], [32, 12, 64, 128]]`<br>`[[32, 12, 128, 128], [32, 12, 128, 64]]` |
| `aten::bmm` | 63.35 ms | 131.98 µs | 480 | 0.46 | `[[384, 128, 128], [384, 128, 64]]`<br>`[[384, 128, 64], [384, 64, 128]]` |
| `aten::clone` | 46.34 ms | 96.54 µs | 480 | 5.47 | `[[32, 12, 64, 128]]`<br>`[[32, 128, 12, 64]]` |
| `aten::reshape` | 25.08 ms | 104.51 µs | 240 | 0.57 | `[[32, 12, 64, 128]]` |
| `aten::add` | 23.41 ms | 46.81 µs | 500 | 0.59 | `[[32, 128, 768], [32, 128, 768]]` |
| **`aten::native_layer_norm`** | **22.14 ms** | **44.28 µs** | **500** | **3.53** | `[[32, 128, 768], [768], [768]]` |
| `aten::layer_norm` | 21.79 ms | 43.58 µs | 500 | 3.64 | `[[32, 128, 768], [768], [768]]` |
| `aten::copy_` | 21.52 ms | 89.68 µs | 240 | 0.21 | `[[32, 12, 64, 128]]` |
| **`aten::gelu`** | **19.96 ms** | **83.17 µs** | **240** | **3.14** | `[[32, 128, 3072]]` |
| `aten::contiguous` | 19.53 ms | 81.38 µs | 240 | 11.40 | `[[32, 128, 12, 64]]` |

经过分析后，我们决定调研 `addmm`，`native_layer_norm` 和 `gelu` 这三个算子的并行实现，其中 `addmm` 为带偏置的矩阵乘法，为大模型训练中使用得最频繁的算子，`native_layer_norm` 和 `gelu` 分别为归一化函数和激活函数，也是神经网络中非常重要的组件。这三个算子分别代表三种不同的算子类型：计算密集型、归约型和访存密集型，我们认为比较具有代表性。

## 算子调研

### Tensor Core

Tenor Core 为 NVIDIA GPU中的硬件执行单元。与传统的 CUDA Core 不同，Tensor Core 是为矩阵运算设计的 Warp 级计算单元，能够在单个时钟周期内完成矩阵累加操作，吞吐量远超于 CUDA Core。因此，*在 BERT 模型推理加速中，要达到极致的并行加速，最底层使用 Tensor Core 是必须的*。

Tensor Core 执行的矩阵乘法公式为
$$D = A\times B + C$$

最典型的是针对 FP16/BF16 的形状 `m16n8k16`，也是我们后续调研算子的最底层调用对象。

在 Tensor Core 中，必须由一个线程束协同工作。Tensor Core 会预先定义指令执行时的数据分布，矩阵 $A,B,C$ 的数据需要按照特定的映射规则储存在线程束内 32 个线程的寄存器中。*在调用 Tensor Core 的指令前，我们需要先将数据按照其规定的映射规则搬运至对应的寄存器内，才能得到正确的运算结果*。

由于底层的矩阵乘法已经由 Tensor Core 完成，本次调研涉及的内容主要为*数据的搬运、加载、同步*。如何使 Tensor Core 的运行尽可能的掩盖这些数据的搬运操作，使得 Tensor Core 能够时刻保证满载，这直接决定的算子的运算速度。

### Ampere 架构

本次项目使用的 GPU 为 A100，为 NVIDIA Ampere 架构。相比于前一代 Volta 架构，Ampere 的高性能来源于*异步流水线*。

在 Volta 架构中，数据的搬运路线为

Global Memory -> Register -> Shared Memory -> Register -> Tensor Core

在 Ampere 架构中

Global Memory -> Shared Memory -> Register -> Tensor Core

可以发现，由于涉及寄存器的中转，Volta 架构中数据的搬运和 Tensor Core 运算不能同时进行。而在 Ampere 架构中，我们可以设计流水线，来让 Tensor Core 的运算时间掩盖数据搬运的时间。在后续的算子调研和优化中，Ampere 的这个特性将会被广泛的提及。

### `addmm`

该算子实现以下的矩阵计算
$$\text{Output} = \beta\times\text{input} + \alpha\times(\text{mat1}@\text{mat2}$$

其中：

- mat1 和 mat2 为矩阵
- input 为偏置量，将会被加到乘法结果上
- $\alpha$ 和 $\beta$ 为缩放系数

在 `aten/src/ATen/native/cuda/Blas.cpp` 中可以看到 `pytorch` 调用该算子的逻辑

```c
void addmm_out_cuda_impl(
    const Tensor& result,
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha) {
  // ... 前面会有很多 check，比如维度检查、类型检查 ...

  // 调用 blas::gemm 算子
  at::cuda::blas::gemm(
      transa, transb,
      m, n, k,
      alpha_val,
      mat1_ptr, lda,
      mat2_ptr, ldb,
      beta_val,
      result_ptr, ldc);
}
```

**并行思路及可能实现**
`addmm` 算子本质上就是在 `gemm` 算子的基础上添加了偏置的过程，这个添加偏置的过程被称为*尾部处理*，在调研尾部处理的高效并行实现之前，我们先研究 `gemm` 的并行思路。

`gemm` 主要的并行思路基于分块矩阵乘法，对于 $C=A\times B$（$(M,N)=(M,K)\times(K,N)$），以下为算子的主要实现流程：

1. 将 $C$ 切分成几个大块（以 $128\times 128$ 举例），每个 Blcok 分别*独占*负责其中一块，因此每个 Block 的 Shared Memory 中只会加载 $A$ 的 $128\times K$ 和 $B$ 的 $K\times 128$ 数据。
2. 由于 Shared Memory 容量有限，无法一次性加载完整的 $A$ 行带和 $B$ 列带。需要在 K 维度上进行切分（以 32 为例）：
    - 算子进入*外层主循环*，循环的每一步，仅搬运 $A$ 的 $128\times 32$ 和 $B$ 的 $32\times 128$ 分块进入 Shared Memory。
    - 计算
3. 在计算时，Block 负责的 $128\times 128$ 会被进一步切块（以 $64\times64$ 为例），每个 Warp 分别*独占*计算其中一块，每个 Warp 计算时：
    - 进入*内层循环*，由于 Tensor Core 只能计算 $(16\times 16)\times(16\times 8)$ 的矩阵运算，首先会将 K 维度切分为 $32/16=2$ 次循环，然后将 M 维度 切分为 $64/16=4$ 次循环，N 维度切分为 $64/8=8$ 次循环。每次循环从 Shared Memory 搬运需要的数据至寄存器后调用 Tensor Core。
    - 每个 Warp 内部维护的*累加器*会将内层循环的结果累加为最终的 $64\times 64$ 的矩阵。
4. 内层循环完全结束后，结果仍然保存在 Warp 内部的*累加器*中，此时外层循环进入下一次迭代，在 K 维度上进行滑动，随后重复以上步骤，此时每个 Warp 中的*累加器*持续累加。
5. 外层循环结束后，将每个 Warp 的累加器内的值写回对应位置的 Global Memory，完成该 Block 的运算。

在以上流程中，有几个地方可以加速计算的进行
> 1. 由于 Ampere 的架构特性，可以在进行外层循环内部的计算时提前将下一轮循环需要的数据搬运到 Shared Memory，从而减少数据搬运时间。
> 2. 在内层循环进行迭代时，寄存器可以复用以减少从 Shared Memory 搬运数据至寄存器的次数。
> 3. 无论内层还是外层循环，所有的中间结果均驻留在 Warp 的累加器中，只再完成外层循环后才会一次性搬运至 Global Memory。

以下为代码实现（未实现流水线）

```c
#include <cuda_runtime.h>

// Block 级分块
#define BLOCK_M 128
#define BLOCK_N 128
#define BLOCK_K 32   // K 维度切分步长

// Warp 级分块
#define WARP_M 64
#define WARP_N 64

// Tensor Core 指令级分块
#define MMA_M 16
#define MMA_N 8
#define MMA_K 16

// 流水线级数
#define STAGES 2

__global__ void gemm_kernel(
    const half* __restrict__ A, 
    const half* __restrict__ B, 
    float* __restrict__ C,
    int M, int N, int K,
) {
    // 声明 Shared Memory: 加载 128x32 的 A 和 32x128 的 B
    __shared__ half smem_A[STAGES][BLOCK_M][BLOCK_K];
    __shared__ half smem_B[STAEGS][BLOCK_K][BLOCK_N];

    // 声明寄存器 - 累加器: Warp 维护的 64x64 结果
    // 这里的 accumulator 必须初始化为 0，
    //且在整个 Kernel 生命周期全程驻留
    float accumulator[WARP_M * WARP_N / 32] = {0.0f}; 

    // 声明寄存器 - 输入片段: Tensor Core 使用的寄存器
    unsigned int frag_A[4]; // 对应 A 的 16x16 片段
    unsigned int frag_B[2]; // 对应 B 的 16x8 片段

    // 计算当前 Warp 需要负责的区域偏移
    // 用于判断将 Shared Memory 中哪些数据搬运至 Warp 寄存器
    int warp_id = threadIdx.y; 
    // ...省略复杂的坐标计算，假设已定位到当前 Warp 负责的 64x64 区域...

    // 外层循环
    for (int k_step = 0; k_step < K; k_step += BLOCK_K) {

        // 数据搬运
        // 使用 A100 专用的异步拷贝指令 (cp.async)

        // 发起搬运 A 的分块 (128x32)
        // __pipeline_memcpy_async(&smem_A[...], &A[...], ...); 
        
        // 发起搬运 B 的分块 (32x128)
        // __pipeline_memcpy_async(&smem_B[...], &B[...], ...);

        // 提交搬运任务
        // __pipeline_commit();

        // 等待搬运完成 (同步点)
        // __pipeline_wait_prior(0); 

        __syncthreads(); // 确保数据已全部进入 Shared Memory

        // 内层循环
        // K 维度切分: 32 / 16 = 2 次循环
        for (int k_frag = 0; k_frag < BLOCK_K / MMA_K; ++k_frag) {
            
            // M 维度切分: 64 / 16 = 4 次循环
            for (int m_frag = 0; m_frag < WARP_M / MMA_M; ++m_frag) {
                
                // 加载 A 的片段: Shared Memory -> Register (frag_A)
                // 使用 ldmatrix 指令，无冲突加载
                // ldmatrix.sync.aligned.m8n8.x4.shared.b16(...);
                
                // N 维度切分: 64 / 8 = 8 次循环
                for (int n_frag = 0; n_frag < WARP_N / MMA_N; ++n_frag) {
                    
                    // 加载 B 的片段: Shared Memory -> Register (frag_B)
                    // ldmatrix.sync.aligned.m8n8.x2.shared.b16(...);
                    
                    // 调用 Tensor Core 进行乘累加
                    // 结果直接累加到 accumulator 寄存器中
                    // D = A * B + C (C 就是当前的 accumulator)
                    // mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                    //     accumulator[...], frag_A, frag_B, accumulator[...]
                    // );
                }
            }
        }

        // 外层循环结束前同步
        // 防止下一轮加载覆盖了还没算完的 Shared Memory 数据
        __syncthreads();
    }

    // 遍历当前线程持有的所有累加器片段
    for (int i = 0; i < REG_PER_THREAD; ++i) {

        // 计算对应的 Global Memory 地址
        // global_idx = ...
          
        // 写回 Global Memory
        C[global_idx] = accumulator[i];
    }
}
```

在 `addmm` 的实现中，还有进行尾部融合的过程。由于 Tensor Core 中的位置映射较为复杂，矩阵乘法的运算结果数据在寄存器中*碎片化分布*，不能简单的相加。一般考虑在 Shared Memory 中实现重排：

1. 线程按照 Tensor Core 映射关系将寄存器数据写入 Shared Memory，此时 Shared Memory 中的数据排列是规律的。
2. 线程按照行优先布局将数据从 Shared Memory 写回寄存器，此时线程持有连续的输出元素。
3. 将偏置项从 Global Memory 中写入寄存器，执行并行的加法。
4. 将结果写回 Global Memory。

> 2, 3, 4 步均可以使用向量化写入和写回，因为此时的数据排布已经是连续的了。

### `layer_norm`

该算子实现向量的归一化
$$y = \frac{x-\mu}{\sqrt{\sigma^2}}*\gamma+\beta$$

其中：

- $x$ 形状为 $(N,D)$，$N$ 为批次大小，$D$ 为向量维度
- $\mu$ 为每行的平均值
- $\sigma^2$ 为每行的方差
- $\gamma$ 和 $\beta$ 为缩放系数和偏置量。

与 `addmm` 最终调用闭源的 cuBLAS 不同，`layer_norm` 的实现是开源的。可以在 `aten/src/ATen/native/cuda/layer_norm_kernel.cu` 中找到它的源码，

**并行思路及实现**
与矩阵乘法算子不同，归一化算子是访存密集型算子，它的计算过程可以简单的并行，加速的难点主要在于如何高效的进行显存的访问。以下为该算子的实现逻辑：

1. 一个 Block 负责 1 行数据的归一化计算。向量化加载，Block 内的每个线程读取 `float4`（4 个元素），这样可以最大化 GPU 的带宽。
2. 传统的方差计算公式为

    $$\sigma^2=\mathbf{E}[X^2]-\mathbf{E}^2[X]$$

    但是在数值很大方差很小的时候，两个大数相减会导致浮点数精度丢失，可能导致算出的方差为负数。因此算子中使用 *Welford 在线算法* 来计算方差。

    每个线程维护一个结构体 `(mean, m2, count)`，`m2` 为差平方和 $\sum(x_i-\mu)^2$，当读入一个新的数值 $x$ 时，会进行以下更新：

    - $n \rightarrow n+1$
    - $\delta = x-\mu$
    - $\mu \rightarrow \mu + \frac{\delta}{n}$
    - $M_2\rightarrow M_2+\delta\times(x-\mu)$

    每个线程按照这个公式计算自己读取的四个元素的局部统计量。

3. 在一个 Warp 的 32 个线程各自持有自己的局部统计量后，现在继续使用 Welford 算法来计算这个 Warp 的内部统计量。对于两个集合合并时的更新：

    - $n\rightarrow n_1+n_2$
    - $\mu\rightarrow\mu_1+\frac{n_2}{n}(\mu_2-\mu_1)$
    - $M_2\rightarrow M_{2,1}+M_{2,2}+(\mu_2-\mu_1)^2\times\frac{n_1n_2}{n}

    将寄存器数据搬运至 Shared Memory 再读取合并显然是非常耗时的行为，这里使用 GPU 硬件支持的 `__shfl_down_sync(mask, var, offset)` 指令，线程可以直接读取其他线程的寄存器数据。

    对于一个 Warp 中的 32 个线程，我们可以进行 5 轮归约：
    - 线程 0~15 读取 16~31 的数据
    - 线程 0~7 读取 8~15 的数据
    - 线程 0~3 读取 4~7 的数据
    - 线程 0~1 读取 2~3 的数据
    - 线程 0 读取 1 的数据

    最终，线程 0 就会持有 Warp 内读取的所有数据的统计量

4. Block 内的每个 Warp 将自己的计算结果写入 Shared Memory，随后由第 0 号 Warp 读取这些数据，并在该 Warp 内进行归约计算，最终的结果保存在这个 Warp 的第 0 号线程中，这就是该行数据的全局均值、$M_2$ 和计数。将 $M_2$ 除去计数再开根得到全局标准差，*由于除法和开根号速度慢，因此只在最后一步计算*。
5. 由于原始的数据很大，无法储存在 Shared Memory 中，我们需要重新从 Global Memory 中获取。此时使用向量化读写来增大带宽。

    - 所有线程向量化读写，从 Global Memory 中再次读入自己负责的 4 个元素
    - 从 Shared Memory 中读取均值和*标准差的倒数*
    - 计算，使用乘法以加速

        $$y=(x-\mu)\times\frac{1}{\sigma}\times\gamma+\beta$$

以下为简化后的代码实现
```c
#include<cuda_runtime.h>

__global__ void layer_norm_kernel(
    const T* __restrict__ X, 
    T* __restrict__ Y, 
    const T* gamma, const T* beta, 
    int N, int D) 
{
    // 定位当前行，每个 Block 一行
    int row_idx = blockIdx.x;
    int tid = threadIdx.x;
    
    // 指向当前行的数据起点
    const T* row_input = X + row_idx * D;
    T* row_output = Y + row_idx * D;

    // 初始化 Welford 状态 (均值=0, m2=0, count=0)
    WelfordData val_state = {0.f, 0.f, 0.f};

    // 向量化加载 + 线程内规约
    // 假设 D 能被 blockDim.x * 4 整除 (理想情况)
    // 每个线程处理 4 个元素 (float4)
    for (int i = tid * 4; i < D; i += blockDim.x * 4) {
        T vals[4];
        load_float4(vals, row_input + i); // 向量化读取
        
        // 更新局部状态
        for(int k=0; k<4; ++k) {
            welford_update(val_state, vals[k]);
        }
    }

    // Warp 内规约
    // 让 Warp 中 Lane 0 汇总其他 31 个线程的结果
    // 略过具体实现
    val_state = warp_reduce_welford(val_state);

    // Block 内规约
    __shared__ WelfordData shared_welford[32]; // 假设最多32个Warp
    int lane_id = tid % 32;
    int warp_id = tid / 32;

    if (lane_id == 0) {
        shared_welford[warp_id] = val_state; // 每个Warp的代表把结果交上去
    }
    __syncthreads();

    // 让第一个 Warp 把 Shared Memory 里的结果再汇总一次
    if (warp_id == 0) {
        val_state = (tid < blockDim.x / 32) ? shared_welford[lane_id] : {0,0,0};
        val_state = warp_reduce_welford(val_state);
        
        // 此时，线程 0 持有全行的 μ 和 σ
        if (tid == 0) {
            shared_final_mean = val_state.mean;
            shared_final_var  = val_state.m2 / val_state.count;
        }
    }
    __syncthreads(); 

    // 读取均值方差，再次遍历数据进行归一化
    // 只在这里进行除法和开根号
    float mu = shared_final_mean;
    float sigma = rsqrt(shared_final_var + epsilon);

    for (int i = tid * 4; i < D; i += blockDim.x * 4) {
        // 由于显存不足，这里必须重新读一遍数据
        T vals[4];
        load_float4(vals, row_input + i);
        
        T out_vals[4];
        for(int k=0; k<4; ++k) {
            out_vals[k] = (vals[k] - mu) * sigma * gamma[i+k] + beta[i+k];
        }
        
        // 向量化写回
        store_float4(row_output + i, out_vals);
    }
}
```

### `gelu`

高斯误差线性算子为神经网络中常用的激活函数，对输入张量进行以下的逐元素操作：

$$\text{GELU}(x)=x\cdot\frac{1}{2}\left[1+\text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

该算子也可以在 Pytorch 源码中找到开源实现，位于 `aten/src/ATen/native/cuda/ActivationGeluKernel.cu`。

**并行实现思路**
与 `addmm` 和 `layer_norm` 都不同的点在于，`gelu` 为逐元素算子，线程之间不需要任何的通信。该算子可以完全并行实行，尽管包含 `exp` 等超越函数计算，*但是在现代 GPU（包括本次实验使用的 A100）上存在专门进行特殊计算的单元 SFU*，可以极快的进行计算；因此相比之下数据的读取和写回占据了主要的执行时间。

该算子的实现逻辑如下：

1. 将输入的张量展平为一维数组，Grid 中的每个线程负责计算数组中的一个元素。
2. 从 Global Memory 搬运数据时，采用*向量化读写*，加速数据加载。
3. 使用 GPU 内建函数 `__expf` 进行超越函数计算，这些计算由 SFU 执行，不占用 CUDA 内核资源，因此可以提高指令吞吐率。

> 在高性能计算场景下，`gelu` 极少单独存在，因为没调用一次该算子，就会经历一次数据从 Global Memory 到寄存器再回到 Global Memory 的过程，这个过程将带来严重的性能损耗。所以 `gelu` 算子一般会放在类似 `addmm` 的算子中一起执行，当完成 `addmm` 的计算且结果还保留在寄存器或 Shared Memory 中时，直接进行 `gelu` 的计算。这被称为**算子融合**。

简单的 `gelu` 实现如下：

```c
#include <cuda_runtime.h>

// 常量预计算
#define SQRT_2_OVER_PI 0.7978845608028654f
#define COEF 0.044715f

// 使用内建指令
__device__ __forceinline__ float gelu_compute(float x) {
    float x_cube = x * x * x;
    float inner = SQRT_2_OVER_PI * (x + COEF * x_cube);
    return 0.5f * x * (1.0f + __tanhf(inner));
}

__global__ void gelu_kernel_vectorized(
    const float* __restrict__ input, 
    float* __restrict__ output, 
    int N) 
{
    // 线程索引计算
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    int vec_loops = N / 4;
    for (int i = idx; i < vec_loops; i += stride) {
        // 向量化读取
        float4 in_vec = reinterpret_cast<const float4*>(input)[i];
        float4 out_vec;

        // 寄存器内计算
        out_vec.x = gelu_compute(in_vec.x);
        out_vec.y = gelu_compute(in_vec.y);
        out_vec.z = gelu_compute(in_vec.z);
        out_vec.w = gelu_compute(in_vec.w);

        // 向量化写回
        reinterpret_cast<float4*>(output)[i] = out_vec;
    }

    // 处理无法被 4 整除的剩余数据
    int remainder_start = vec_loops * 4;
    for (int i = remainder_start + idx; i < N; i += stride) {
        output[i] = gelu_compute(input[i]);
    }
}
```

## CUDA Runtime API 调用

在本节中，我们调研了 Pytorch 框架对 CUDA Runtime API 的调用。Pytorch 为了最大化性能和易用性，将只有基础功能的 CUDA Runtime API 封装在最底层，暴露给用户的则是定制了各种功能的易用 Python 模块，同时，Pytorch 框架还会根据用户的代码来更加高效的利用 CUDA Runtime 进行计算。

**Pytorch 架构**
Pytorch 架构可以大致分为三层：

- Python 层：`torch.cuda` 提供的接口，暴露给用户进行调用。
- Dispatcher（分发器）层：Python 与 C++ 的连接层，识别出设备是 CUDA 后，将路由到 C++ 层的 CUDA 实现。
- C++ 层：Pytorch 封装 CUDA Runtime API 的地方，由分发层路由来调用。

**机制**
Pytorch 并非只是简单的讲 CUDA Runtime API 包装为 Python 接口，它通过实现了以下的一些机制来大幅度提升运行时的性能：

- 显存管理

    原生的 `cudaMalloc` 与 `cudaFree` 操作耗时较大，若每在 Python 中声明一个 GPU 变量便申请一次空间，将会带来巨大的耗时。Pytorch 会一次性向 CUDA Runtime 申请大块的显存，后续声明变量是会优先分配这块已申请显存中的地址（简单的分配指针即可）。只有在空闲显存不够的时候才会再次向 CUDA Runtime 申请。

- 异步执行

    调用一个 CUDA 算子时，CPU 会将指令发射到 GPU 的工作队列，并且不等 GPU 执行完毕就直接返回，继续执行代码中的下一行语句。只有在打印结果或调用 `torch.cuda.synchronize()` 的需要强制同步的时候才会调用 `cudaStreamSynchronize` 或 `cudaDeviceSynchronize` 阻塞 CPU 等待结果。这样子可以时刻让 GPU 处于满负荷运转。

以下以一个简单的 Pytorch 矩阵乘法的例子来说明 CUDA Runtime API 的调用流程。

```python
import torch

a = torch.randn(1024, 1024, device='cuda')
b = torch.randn(1024, 1024, device='cuda')

c = torch.matmul(a, b)

print(c[0, 0])
```

在执行这段代码时，底层的 CUDA Runtime API 调用顺序如下，

1. 数据准备，执行 `a=torch.randn(...)` 时

    - 惰性初始化，这是程序首次调用 GPU，在这里 Pytorch 会调用 `cudaGetDeviceCount` 和 `cudaSetDevice` 初始化上下文，建立内部资源池（流管理器，句柄池）。
    - 显存分配，即使只需要 4MB 的显存，但是 Pytorch 会调用 `cudaMalloc` 一次性向设备申请一块较大的显存，并将其中 4MB 的指针返回给 `a`，后续为 `b` 分配显存时，直接从剩余的已分配现存中切分，不再调用 `cudaMalloc`。
    - Kernel 发射，调用 `cudaLanuchKernel` 启动随机数生成器，CPU 将指令发射至 GPU 的工作队列（默认流）上。

2. 矩阵乘法

    - 路由，分发器识别这是 CUDA 张量的矩阵乘法，路由至 `aten::mm` 实现。
    - Pytorch 从线程池中获取一个 `cublasHandle_t`，调用 `cudlasSetStream` 将该句柄绑定到默认流上。
    - 调用 `cublasSgemm` 将计算指令发送到 GPU 的工作队列上，这保证了矩阵乘法必须等待前面的随机数生成完毕后才能进行。

3. 结果获取，执行 `print(...)` 时

    - 数据写回，Pytorch 调用 `cudaMemcpyAsync` 将结果从 GPU 拷贝回 CPU。
    - 为了保证拷贝的数据为计算完毕的结果，Pytorch 调用 `cudaStreamSynchronize` 来强制阻塞 CPU 直到 GPU 完成工作队列中的所有任务。
    - 打印结果。

