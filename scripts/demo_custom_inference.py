import torch
import pandas as pd
import time
import psutil
import os
import sys
import gc

# 添加 src 目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from transformers import BertTokenizer, BertModel
from custom_bert.custom_model import CustomBertModel

class CustomPerformanceTester:
    """自定义 BERT 性能测试类"""
    
    def __init__(self, model_path="ckpts/bert-base-uncased"):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.tokenizer = None
        self.load_models()
    
    def load_models(self):
        """加载模型和分词器"""
        print(f"加载分词器从: {self.model_path}")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
        
        print("加载原始 BERT 模型...")
        self.models['original'] = BertModel.from_pretrained(self.model_path)
        self.models['original'].to(self.device)
        self.models['original'].eval()
        
        print("加载自定义 BERT 模型...")
        self.models['custom'] = CustomBertModel(model_path=self.model_path, use_custom_layers=True)
        self.models['custom'].to(self.device)
        self.models['custom'].eval()
        
        print(f"模型加载完成，使用设备: {self.device}")
    
    def load_dataset(self, data_path="datasets/ag_news", sample_size=100):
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
            # 创建模拟数据
            print("创建模拟数据进行测试...")
            return [f"This is a test sentence number {i} for testing BERT performance." for i in range(sample_size)]
    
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
    
    def test_model_performance(self, model_name, batches):
        """测试单个模型的性能"""
        model = self.models[model_name]
        
        # 预热
        if batches:
            with torch.no_grad():
                warmup_batch = {k: v.to(self.device) for k, v in batches[0].items()}
                _ = model(**warmup_batch)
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
                outputs = model(**inputs)
                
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
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_gpu_memory = 0
        
        return {
            'model_name': model_name,
            'total_time': total_time,
            'avg_batch_time': avg_batch_time,
            'tokens_per_second': tokens_per_second,
            'memory_used_mb': memory_used,
            'gpu_memory_used_mb': gpu_memory_used,
            'peak_gpu_memory_mb': peak_gpu_memory
        }
    
    def run_performance_comparison(self, data_path="datasets/ag_news", 
                                 batch_sizes=[1, 4, 8, 16, 32], 
                                 sample_size=200):
        """运行性能对比测试"""
        print("=" * 80)
        print("自定义 BERT vs 原始 BERT 性能对比测试")
        print("=" * 80)
        
        # 加载数据
        texts = self.load_dataset(data_path, sample_size)
        if not texts:
            print("无法加载数据，退出测试")
            return
        
        all_results = []
        
        for batch_size in batch_sizes:
            print(f"\n{'='*60}")
            print(f"测试批次大小: {batch_size}")
            print(f"{'='*60}")
            
            # 准备批次数据
            batches = self.prepare_batches(texts, batch_size)
            print(f"总批次数: {len(batches)}")
            
            # 测试原始 BERT
            print("\n测试原始 BERT...")
            original_results = self.test_model_performance('original', batches)
            
            # 测试自定义 BERT
            print("测试自定义 BERT...")
            custom_results = self.test_model_performance('custom', batches)
            
            # 保存结果
            original_results['batch_size'] = batch_size
            custom_results['batch_size'] = batch_size
            all_results.extend([original_results, custom_results])
            
            # 打印对比结果
            self.print_comparison(original_results, custom_results)
        
        # 打印总结
        self.print_summary(all_results)
        
        return all_results
    
    def print_comparison(self, original_results, custom_results):
        """打印两个模型的对比结果"""
        print(f"\n批次大小: {custom_results['batch_size']}")
        print("-" * 50)
        print(f"{'指标':<20} {'原始 BERT':<15} {'自定义 BERT':<15} {'加速比':<10}")
        print("-" * 60)
        
        # 计算加速比
        speedup = original_results['total_time'] / custom_results['total_time'] if custom_results['total_time'] > 0 else 0
        
        print(f"{'总时间(s)':<20} {original_results['total_time']:<15.4f} {custom_results['total_time']:<15.4f} {speedup:<10.2f}x")
        
        throughput_speedup = custom_results['tokens_per_second'] / original_results['tokens_per_second'] if original_results['tokens_per_second'] > 0 else 0
        print(f"{'Tokens/秒':<20} {original_results['tokens_per_second']:<15.2f} {custom_results['tokens_per_second']:<15.2f} {throughput_speedup:<10.2f}x")
        
        print(f"{'平均批次时间(s)':<20} {original_results['avg_batch_time']:<15.4f} {custom_results['avg_batch_time']:<15.4f} {original_results['avg_batch_time']/custom_results['avg_batch_time']:<10.2f}x")
        
        if torch.cuda.is_available():
            print(f"{'峰值GPU内存(MB)':<20} {original_results['peak_gpu_memory_mb']:<15.2f} {custom_results['peak_gpu_memory_mb']:<15.2f} {original_results['peak_gpu_memory_mb']/custom_results['peak_gpu_memory_mb']:<10.2f}x")
    
    def print_summary(self, results):
        """打印性能测试总结"""
        print("\n" + "=" * 80)
        print("性能对比总结")
        print("=" * 80)
        
        # 按模型分组结果
        original_results = [r for r in results if r['model_name'] == 'original']
        custom_results = [r for r in results if r['model_name'] == 'custom']
        
        print(f"{'批次大小':<10} {'原始时间(s)':<12} {'自定义时间(s)':<12} {'原始TPS':<12} {'自定义TPS':<12} {'加速比':<8}")
        print("-" * 80)
        
        for orig, cust in zip(original_results, custom_results):
            speedup = orig['total_time'] / cust['total_time'] if cust['total_time'] > 0 else 0
            print(f"{orig['batch_size']:<10} {orig['total_time']:<12.4f} {cust['total_time']:<12.4f} "
                  f"{orig['tokens_per_second']:<12.2f} {cust['tokens_per_second']:<12.2f} {speedup:<8.2f}x")
    
    def test_correctness(self):
        """测试自定义 BERT 的正确性"""
        print("\n" + "=" * 80)
        print("正确性验证测试")
        print("=" * 80)
        
        # 创建测试输入
        batch_size = 4
        seq_len = 128
        input_ids = torch.randint(0, 30000, (batch_size, seq_len), device=self.device)
        attention_mask = torch.ones(batch_size, seq_len, device=self.device)
        
        print(f"测试输入形状: {input_ids.shape}")
        
        with torch.no_grad():
            # 原始 BERT 输出
            print("运行原始 BERT...")
            original_output = self.models['original'](
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # 自定义 BERT 输出
            print("运行自定义 BERT...")
            custom_output = self.models['custom'](
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # 比较结果
            max_diff = torch.max(torch.abs(original_output.last_hidden_state - custom_output.last_hidden_state)).item()
            mean_diff = torch.mean(torch.abs(original_output.last_hidden_state - custom_output.last_hidden_state)).item()
            
            print(f"\n结果比较:")
            print(f"最大差异: {max_diff:.8f}")
            print(f"平均差异: {mean_diff:.8f}")
            
            if max_diff < 1e-4:
                print("✓ 正确性验证通过！自定义 BERT 输出与原始 BERT 一致。")
                return True
            else:
                print("✗ 正确性验证失败！自定义 BERT 输出与原始 BERT 存在差异。")
                return False


def main():
    """主函数"""
    print("自定义 BERT 矩阵乘法算子性能测试")
    print("=" * 80)
    
    # 检查 CUDA 可用性
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，测试将使用 CPU")
    
    # 初始化测试器
    tester = CustomPerformanceTester("ckpts/bert-base-uncased")
    
    # 正确性验证
    print("\n1. 正确性验证...")
    correctness_passed = tester.test_correctness()
    
    # 性能对比测试
    print("\n2. 性能对比测试...")
    if correctness_passed:
        results = tester.run_performance_comparison(
            data_path="datasets/ag_news",
            batch_sizes=[1, 4, 8, 16],
            sample_size=100  # 使用较小的样本数进行快速测试
        )
    else:
        print("跳过性能测试，因为正确性验证失败")
        results = []
    
    print("\n测试完成!")
    
    if correctness_passed and results:
        print("\n🎉 所有测试通过！自定义矩阵乘法算子实现成功。")
        # 计算平均加速比
        custom_results = [r for r in results if r['model_name'] == 'custom']
        if custom_results:
            avg_speedup = sum(r['tokens_per_second'] for r in custom_results) / len(custom_results)
            print(f"平均吞吐量: {avg_speedup:.2f} tokens/秒")
    else:
        print("\n❌ 测试未完全通过，请检查实现。")


if __name__ == "__main__":
    main()
