# 开发计划

## 背景

在 batch size 为 32，给定数据集和 A100 硬件平台的情况下，使用自定义 CUDA 算子取代原始实现。

+ 输入规模为 tensor core 处理尺寸的整数倍
+ 将 CUDA 算子加载到 pytorch 算子

## 项目文件结构

+ ckpts/ 本地 Bert 权重，加载方式参考 scripts/demo_inference.py
+ datasets/ 推理时所用数据集
+ examples/ 助教提供的两类加载自定义 CUDA 算子的方法
    + 预编译
    + JIT
+ scripts/ 一些基础功能的示例脚本，主要由 AI 生成，建议使用 AI 阅读
+ src/ 自定义算子的主要实现，分为两个主要步骤
    + 编写自定义 CUDA 算子，并包装为 python 接口
    + 替换 Bert 的线性层、激活层和层归一化

## 逐步替换

### 流程验证

1. 实现基本的矩阵乘法，主要验证如何替换，以及替换后的正确性
2. 尝试迁移到 tensor core
3. 使用性能分析工具 ncu 查找可能优化的地方

## 保留问题

+ 半精度够用吗？

