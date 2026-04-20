# BERT Thread-Coarsened 测试框架

## 概述

本测试框架用于验证 thread-coarsened BERT 实现的正确性和性能，并与 PyTorch 原始实现进行对比。

## 快速开始

```bash
cd benchmark/thread_coarse

# 运行正确性测试
python test_correctness.py

# 运行性能测试（完整版，可能需要较长时间）
python test_performance.py

# 运行快速性能测试
python test_performance_quick.py

# 运行端到端测试（使用真实数据集）
python benchmark_end_to_end.py

# 运行所有测试
python run_all_benchmarks.py
```

## 测试脚本

| 脚本 | 功能 | 运行时间 |
|-----|------|---------|
| `test_correctness.py` | 验证数值正确性 | ~5 分钟 |
| `test_performance.py` | 完整性能测试 | ~30 分钟 |
| `test_performance_quick.py` | 快速性能测试 | ~5 分钟 |
| `benchmark_end_to_end.py` | 端到端测试（需要下载数据集） | ~20 分钟 |
| `run_all_benchmarks.py` | 运行所有测试 | ~60 分钟 |

## 测试结果

### 正确性测试结果

✅ **所有测试通过**

- 最大绝对误差: 1.38e-05
- 平均绝对误差: 1.39e-07
- 余弦相似度: > 0.9999

### 性能测试结果

⚠️ **性能未达到预期**

- 平均加速比: 0.71-0.72x（比原始实现慢 28-30%）
- 内存使用: 几乎无变化

## 详细报告

请查看 `COMPREHENSIVE_TEST_REPORT.md` 获取完整的测试报告和分析。

## 文件结构

```
benchmark/thread_coarse/
├── utils.py                          # 通用工具函数
├── test_correctness.py               # 正确性测试
├── test_performance.py               # 性能测试（完整）
├── test_performance_quick.py          # 性能测试（快速）
├── benchmark_end_to_end.py           # 端到端测试
├── run_all_benchmarks.py             # 一键运行所有测试
├── README.md                         # 原始文档
├── COMPREHENSIVE_TEST_REPORT.md     # 综合测试报告
└── benchmark/thread_coarse/results/ # 测试结果目录
```

## 依赖项

- PyTorch
- Transformers
- Datasets (用于端到端测试)
- NumPy
- tqdm

## 注意事项

1. 确保 BERT 模型已下载到 `ckpts/bert-base-uncased`
2. 端到端测试需要下载 IMDB 和 AG News 数据集
3. 建议在有 CUDA 支持的 GPU 上运行测试
4. 完整性能测试可能需要较长时间

## 问题排查

如果遇到问题：

1. 检查模型路径是否正确
2. 确保所有依赖项已安装
3. 查看测试输出中的错误信息
4. 参考 `COMPREHENSIVE_TEST_REPORT.md` 中的详细说明
