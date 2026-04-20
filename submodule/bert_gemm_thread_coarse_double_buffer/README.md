# Double Buffering (异步加载) 实现说明

## 核心优化：像 cuBLAS 一样的数据异步加载

### 1. 双缓冲 (Double Buffering)

```cuda
// 原始版本（同步）:
for (k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
    load_tile();        // 加载数据
    __syncthreads();    // 等待加载完成
    compute();          // 计算
    __syncthreads();    // 等待计算完成
}

// 双缓冲版本（异步）:
load_tile(buf_0);     // 加载第一个 tile
__syncthreads();

for (k_tile_idx = 0; k_tile_idx < num_k_tiles; k_tile_idx++) {
    load_tile(buf_next);           // 异步加载下一个 tile
    compute(buf_curr);               // 计算当前 tile
    __syncthreads();                 // 等待下一个 tile 加载完成
    swap(buf_curr, buf_next);       // 交换缓冲区
}
```

### 2. 时间线对比

```
原始版本（同步）:
Time:  0-------10ms------20ms------30ms------40ms------
       |  Load   | Compute |  Load   | Compute |

双缓冲版本（异步）:
Time:  0-------10ms------20ms------30ms------40ms------
       |Load+Cmp|Load+Cmp|Load+Cmp|Load+Cmp|

Load:   |-- next tile while computing current --|
Compute: |-- current tile while loading next --|
```

### 3. 关键代码差异

| 方面 | 原始版本 | 双缓冲版本 |
|------|----------|------------|
| **共享内存** | `tileA[64][32]` | `tileA_buf[2][64][32]` |
| **加载模式** | 串行：先加载再计算 | 并行：边计算边加载 |
| **同步次数** | 每个 tile 2 次 sync | 减少 ~50% |
| **内存延迟** | 完全暴露 | 部分隐藏 |

### 4. 性能提升预期

| 指标 | 原始版本 | 双缓冲版本 | 提升 |
|------|----------|------------|------|
| **内存延迟** | 完全阻塞 | 50% 隐藏 | +20-30% |
| **GPU 利用** | 有间隙 | 持续工作 | +10-20% |
| **总性能** | 基线 | - | **+15-30%** |

### 5. 编译和安装

```bash
# 编译
cd /bert/submodule/bert_gemm_thread_coarse_double_buffer
python setup.py install

# 或使用 pip 以开发模式安装
pip install -e .
```

### 6. 使用方式

```python
import torch
import bert_gemm_thread_coarse_double_buffer

# 输入: FP32 [M, K]
input = torch.randn(512, 768, device='cuda')
# 权重: FP32 [K, N] (已转置)
weight = torch.randn(768, 3072, device='cuda')
# 偏置: FP32 [N]
bias = torch.randn(3072, device='cuda')

# 异步版本
output = bert_gemm_thread_coarse_double_buffer.bert_gemm_thread_coarse_async_forward(
    input, weight, bias,
    use_gelu=True,
    output_fp32=True
)
```

### 7. 进一步优化方向

1. **cp.async** (Ampere+): 使用 `cp.async.cg.shared` 指令
   - 更底层的异步拷贝
   - 需要 Ampere 架构 (sm_80+)

2. **Wmma级别流水线**: Tensor Core 的多级流水线
   - 同时处理多个 WMMA 操作

3. **软件预取**: 手动管理缓存
   - L2 缓存预取
   - 寄存器级别的预取

4. **Batched GEMM**: 专门的多矩阵处理
   - 真正的 batched kernel
   - 共享 kernel launch 开销

### 8. 与 cuBLAS 的差距

即使有了双缓冲，cuBLAS 仍有额外优势：

| 优化技术 | 你的实现 | cuBLAS |
|----------|----------|---------|
| 双缓冲 | ✅ 已实现 | ✅ 已实现 |
| Tensor Core | ❌ FP32 | ✅ FP16/TF32 |
| 汇编优化 | ❌ CUDA C++ | ✅ SASS |
| 自动调优 | ❌ 固定配置 | ✅ 运行时选择 |
| Batched GEMM | ❌ 循环调用 | ✅ 原生支持 |
