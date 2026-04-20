import torch
import pandas as pd
import time
import psutil
import os
from transformers import BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader
import gc

class PerformanceTester:
    """BERT 性能测试类"""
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
    
    def load_dataset(self, data_path="datasets/ag_news", sample_size=1000):
        """加载数据集样本"""
        print(f"加载数据集从: {data_path}")
        try:
            test_df = pd.read_parquet(os.path.join(data_path, "test.parquet"))
            # 取前N个样本进行测试
            test_df = test_df.head(sample_size)
            print(f"使用 {len(test_df)} 个样本进行测试")
            return test_df['text'].tolist()
        except Exception as e:
            print(f"加载数据集失败: {e}")
            return []
    
    def get_memory_usage(self):
        """获取内存使用情况"""
        process = psutil.Process()
        memory_usage = process.memory_info().rss / 1024 / 1024  # MB
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
            return memory_usage, gpu_memory
        return memory_usage, 0
    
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
    
    def run_performance_test(self, data_path="datasets/ag_news", 
                           batch_sizes=[1, 4, 8, 16, 32], 
                           sample_size=500):
        """运行性能测试"""
        print("=" * 60)
        print("BERT 推理性能测试")
        print("=" * 60)
        
        # 加载数据
        texts = self.load_dataset(data_path, sample_size)
        if not texts:
            print("无法加载数据，退出测试")
            return
        
        print(f"\n初始内存使用: {self.get_memory_usage()[0]:.2f} MB")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        results = []
        
        for batch_size in batch_sizes:
            print(f"\n{'='*40}")
            print(f"测试批次大小: {batch_size}")
            print(f"{'='*40}")
            
            # 准备批次数据
            batches = self.prepare_batches(texts, batch_size)
            print(f"总批次数: {len(batches)}")
            
            # 预热（运行一次避免冷启动影响）
            if batches:
                with torch.no_grad():
                    warmup_batch = {k: v.to(self.device) for k, v in batches[0].items()}
                    _ = self.model(**warmup_batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            
            # 清空缓存
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 开始性能测试
            start_time = time.time()
            start_memory, start_gpu_memory = self.get_memory_usage()
            
            processed_batches = 0
            total_tokens = 0
            
            with torch.no_grad():
                for batch in batches:
                    # 将数据移到设备
                    inputs = {k: v.to(self.device) for k, v in batch.items()}
                    
                    # 推理
                    outputs = self.model(**inputs)
                    
                    processed_batches += 1
                    total_tokens += inputs['input_ids'].numel()
                    
                    # 不保存输出，立即释放
                    del outputs
                    del inputs
            
            # 同步GPU操作
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            end_memory, end_gpu_memory = self.get_memory_usage()
            
            # 计算统计信息
            total_time = end_time - start_time
            avg_batch_time = total_time / len(batches) if batches else 0
            tokens_per_second = total_tokens / total_time if total_time > 0 else 0
            
            memory_used = end_memory - start_memory
            gpu_memory_used = end_gpu_memory - start_gpu_memory
            
            if torch.cuda.is_available():
                peak_gpu_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
            else:
                peak_gpu_memory = 0
            
            # 记录结果
            result = {
                'batch_size': batch_size,
                'total_batches': len(batches),
                'total_time': total_time,
                'avg_batch_time': avg_batch_time,
                'tokens_per_second': tokens_per_second,
                'memory_used_mb': memory_used,
                'gpu_memory_used_mb': gpu_memory_used,
                'peak_gpu_memory_mb': peak_gpu_memory
            }
            results.append(result)
            
            # 打印当前批次结果
            print(f"总时间: {total_time:.4f} 秒")
            print(f"平均批次时间: {avg_batch_time:.4f} 秒")
            print(f"Tokens/秒: {tokens_per_second:.2f}")
            print(f"内存使用: {memory_used:.2f} MB")
            if torch.cuda.is_available():
                print(f"GPU内存使用: {gpu_memory_used:.2f} MB")
                print(f"峰值GPU内存: {peak_gpu_memory:.2f} MB")
        
        # 打印总结
        self.print_summary(results)
        
        return results
    
    def print_summary(self, results):
        """打印性能测试总结"""
        print("\n" + "=" * 60)
        print("性能测试总结")
        print("=" * 60)
        
        print(f"{'批次大小':<10} {'总时间(s)':<12} {'平均批次时间(s)':<18} {'Tokens/秒':<15} {'内存使用(MB)':<15} {'GPU内存(MB)':<15}")
        print("-" * 85)
        
        for result in results:
            gpu_mem = result['gpu_memory_used_mb'] if 'gpu_memory_used_mb' in result else 0
            print(f"{result['batch_size']:<10} {result['total_time']:<12.4f} {result['avg_batch_time']:<18.4f} "
                  f"{result['tokens_per_second']:<15.2f} {result['memory_used_mb']:<15.2f} {gpu_mem:<15.2f}")
    
    def test_single_inference_latency(self, text="This is a test sentence for latency measurement."):
        """测试单次推理延迟"""
        print(f"\n单次推理延迟测试: '{text}'")
        
        # 编码文本
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # 预热
        with torch.no_grad():
            _ = self.model(**inputs)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # 测试多次取平均
        num_runs = 100
        latencies = []
        
        for i in range(num_runs):
            start_time = time.time()
            
            with torch.no_grad():
                _ = self.model(**inputs)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            latencies.append((end_time - start_time) * 1000)  # 转换为毫秒
        
        avg_latency = sum(latencies) / len(latencies)
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        print(f"单次推理延迟 (基于{num_runs}次运行):")
        print(f"  平均: {avg_latency:.2f} ms")
        print(f"  最小: {min_latency:.2f} ms")
        print(f"  最大: {max_latency:.2f} ms")
        
        return avg_latency, min_latency, max_latency


def main():
    """主函数"""
    # 初始化测试器
    tester = PerformanceTester("ckpts/bert-base-uncased")
    
    # 运行批量性能测试
    print("开始批量性能测试...")
    results = tester.run_performance_test(
        data_path="datasets/ag_news",
        batch_sizes=[1, 4, 8, 16, 32],
        sample_size=1000  # 使用1000个样本进行测试
    )
    
    # 测试单次推理延迟
    print("\n开始单次推理延迟测试...")
    tester.test_single_inference_latency()
    
    print("\n测试完成!")


if __name__ == "__main__":
    main()