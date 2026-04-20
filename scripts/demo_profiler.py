import torch
import pandas as pd
import os
import time
from transformers import BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader
import torch.profiler as profiler

class BERTProfiler:
    """BERT 性能分析类"""
    def __init__(self, model_path="ckpts/bert-base-uncased"):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model()
    
    def load_model(self):
        """加载模型和分词器"""
        print(f"加载模型从: {self.model_path}")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
        self.model = BertModel.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        print(f"模型加载完成，使用设备: {self.device}")
    
    def load_dataset(self, data_path="datasets/ag_news", sample_size=100):
        """加载数据集样本"""
        print(f"加载数据集从: {data_path}")
        try:
            test_df = pd.read_parquet(os.path.join(data_path, "test.parquet"))
            test_df = test_df.head(sample_size)
            print(f"使用 {len(test_df)} 个样本进行性能分析")
            return test_df['text'].tolist()
        except Exception as e:
            print(f"加载数据集失败: {e}")
            return []
    
    def prepare_batches(self, texts, batch_size=16):
        """准备批次数据"""
        batches = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encoded_batch = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=128
            )
            batches.append(encoded_batch)
        return batches
    
    def run_profiling(self, data_path="datasets/ag_news", batch_size=16, sample_size=100):
        """运行性能分析"""
        print("=" * 60)
        print("PyTorch Profiler - BERT CUDA 算子分析")
        print("=" * 60)
        
        # 加载数据
        texts = self.load_dataset(data_path, sample_size)
        if not texts:
            print("无法加载数据，退出分析")
            return
        
        batches = self.prepare_batches(texts, batch_size)
        print(f"总批次数: {len(batches)}")
        
        # 配置 Profiler
        profiler_schedule = profiler.schedule(
            wait=1,  # 前1个step不记录
            warmup=1,  # 接下来1个step预热
            active=3,  # 记录3个step
            repeat=1   # 只重复1次
        )
        
        trace_handler = profiler.tensorboard_trace_handler('./logs/bert_profiler')
        
        # 运行分析
        with profiler.profile(
            activities=[
                profiler.ProfilerActivity.CPU,
                profiler.ProfilerActivity.CUDA
            ],
            schedule=profiler_schedule,
            on_trace_ready=trace_handler,
            record_shapes=True,
            profile_memory=True,
            with_stack=True,  # 记录调用栈
            with_flops=True,   # 记录浮点运算
            with_modules=True  # 记录模块信息
        ) as p:
            
            print("\n开始性能分析...")
            with torch.no_grad():
                for i, batch in enumerate(batches):
                    if i >= 5:  # 只运行5个批次进行分析
                        break
                    
                    print(f"处理批次 {i+1}")
                    
                    # 将数据移到设备
                    inputs = {k: v.to(self.device) for k, v in batch.items()}
                    
                    # 模型推理 - 这会触发 profiler 记录
                    outputs = self.model(**inputs)
                    
                    # 手动触发 profiler 步骤
                    p.step()
                    
                    # 清理
                    del outputs
                    del inputs
            
            print("性能分析完成!")
        
        return p
    
    def analyze_profiler_results(self, profiler_instance):
        """分析 Profiler 结果"""
        print("\n" + "=" * 60)
        print("Profiler 结果分析")
        print("=" * 60)
        
        # 关键性能指标
        print("\n关键性能指标:")
        print(profiler_instance.key_averages().table(
            sort_by="cuda_time_total", 
            row_limit=20
        ))
        
        # CUDA 算子统计
        print("\nCUDA 算子统计 (按总时间排序):")
        cuda_events = profiler_instance.key_averages(group_by_input_shape=True)
        cuda_table = cuda_events.table(
            sort_by="self_cuda_time_total",
            row_limit=15
        )
        print(cuda_table)
        
        # 内存使用统计
        print("\n内存使用统计:")
        memory_events = profiler_instance.key_averages()
        memory_table = memory_events.table(
            sort_by="self_cuda_memory_usage",
            row_limit=10
        )
        print(memory_table)
        
        # 保存详细结果到文件
        self.save_detailed_analysis(profiler_instance)
    
    def save_detailed_analysis(self, profiler_instance):
        """保存详细分析结果到文件"""
        # 保存关键算子信息
        cuda_events = profiler_instance.key_averages(group_by_input_shape=True)
        
        # 提取 CUDA 算子信息
        cuda_data = []
        for event in cuda_events:
            if event.self_cuda_time_total > 0:  # 只关注 CUDA 操作
                cuda_data.append({
                    'name': event.key,
                    'cuda_time_total': event.self_cuda_time_total,
                    'cpu_time_total': event.self_cpu_time_total,
                    'cuda_memory': getattr(event, 'self_cuda_memory_usage', 0),
                    'input_shape': str(event.input_shapes) if hasattr(event, 'input_shapes') else 'N/A',
                    'count': event.count
                })
        
        # 转换为 DataFrame 并保存
        if cuda_data:
            df = pd.DataFrame(cuda_data)
            df = df.sort_values('cuda_time_total', ascending=False)
            df.to_csv('bert_cuda_analysis.csv', index=False)
            print(f"\n详细分析结果已保存到: bert_cuda_analysis.csv")
            
            # 打印前10个最耗时的算子
            print("\n前10个最耗时的 CUDA 算子:")
            print(df.head(10)[['name', 'cuda_time_total', 'count', 'input_shape']])
    
    def run_memory_profiling(self, data_path="datasets/ag_news", batch_size=8):
        """运行内存使用分析"""
        print("\n" + "=" * 60)
        print("内存使用分析")
        print("=" * 60)
        
        texts = self.load_dataset(data_path, 50)  # 使用50个样本
        if not texts:
            return
        
        batches = self.prepare_batches(texts, batch_size)
        
        # 记录初始内存状态
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            initial_memory = torch.cuda.memory_allocated()
        
        memory_snapshots = []
        
        with torch.no_grad():
            for i, batch in enumerate(batches):
                if i >= 3:  # 只分析3个批次
                    break
                
                # 记录推理前内存
                if torch.cuda.is_available():
                    before_memory = torch.cuda.memory_allocated()
                
                # 推理
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**inputs)
                
                # 记录推理后内存
                if torch.cuda.is_available():
                    after_memory = torch.cuda.memory_allocated()
                    peak_memory = torch.cuda.max_memory_allocated()
                    
                    memory_snapshots.append({
                        'batch': i + 1,
                        'before_memory_mb': before_memory / 1024 / 1024,
                        'after_memory_mb': after_memory / 1024 / 1024,
                        'memory_increase_mb': (after_memory - before_memory) / 1024 / 1024,
                        'peak_memory_mb': peak_memory / 1024 / 1024
                    })
                
                # 清理
                del outputs
                del inputs
        
        # 打印内存分析结果
        if memory_snapshots:
            print("\n内存使用分析结果:")
            for snapshot in memory_snapshots:
                print(f"批次 {snapshot['batch']}:")
                print(f"  推理前: {snapshot['before_memory_mb']:.2f} MB")
                print(f"  推理后: {snapshot['after_memory_mb']:.2f} MB")
                print(f"  内存增长: {snapshot['memory_increase_mb']:.2f} MB")
                print(f"  峰值内存: {snapshot['peak_memory_mb']:.2f} MB")
    
    def run_comprehensive_analysis(self):
        """运行综合分析"""
        print("开始 BERT 模型综合分析...")
        
        # 1. 运行性能分析
        prof = self.run_profiling(
            data_path="datasets/ag_news",
            batch_size=16,
            sample_size=100
        )
        
        # 2. 分析结果
        if prof:
            self.analyze_profiler_results(prof)
        
        # 3. 内存分析
        self.run_memory_profiling()
        
        print("\n分析完成!")
        print("使用以下命令查看 TensorBoard 分析结果:")
        print("tensorboard --logdir=./logs/bert_profiler")


def analyze_operator_patterns():
    """分析常见的 BERT 算子模式"""
    print("\n" + "=" * 60)
    print("BERT 常见算子模式分析")
    print("=" * 60)
    
    patterns = {
        "矩阵乘法": ["matmul", "bmm", "mm"],
        "卷积操作": ["conv", "cudnn_conv"],
        "注意力机制": ["softmax", "baddbmm", "transpose"],
        "激活函数": ["relu", "gelu", "tanh"],
        "层归一化": ["layer_norm", "batch_norm"],
        "Dropout": ["dropout"],
        "Embedding": ["embedding"],
        "张量操作": ["view", "reshape", "cat", "stack"]
    }
    
    print("BERT 模型中常见的算子类型:")
    for category, operators in patterns.items():
        print(f"  {category}: {', '.join(operators)}")
    
    print("\n性能优化建议:")
    print("1. 关注 matmul、bmm 等矩阵运算的性能")
    print("2. 检查 softmax 和注意力机制的计算开销")
    print("3. 监控内存密集型操作如 embedding 和 layer_norm")
    print("4. 注意张量 reshape/view 操作的性能影响")


if __name__ == "__main__":
    # 创建分析器
    analyzer = BERTProfiler("ckpts/bert-base-uncased")
    
    # 运行综合分析
    analyzer.run_comprehensive_analysis()
    
    # 分析常见算子模式
    analyze_operator_patterns()
    
    print("\n下一步:")
    print("1. 查看生成的 bert_cuda_analysis.csv 文件")
    print("2. 运行: tensorboard --logdir=./logs/bert_profiler")
    print("3. 在 TensorBoard 中查看详细的时间线分析")