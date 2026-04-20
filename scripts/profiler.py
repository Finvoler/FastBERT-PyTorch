import torch
import pandas as pd
from transformers import BertModel, BertTokenizer
from torch.utils.data import Dataset, DataLoader
from torch.profiler import profile, record_function, ProfilerActivity

MODEL_PATH = "./ckpts/bert-base-uncased"
DATA_PATH = "./datasets/ag_news/test.parquet"
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 准备模型和数据
# 使用默认配置 (BERT-Base: 12层, 768 hidden, 12 heads)
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertModel.from_pretrained(MODEL_PATH).to(device)

batch_df = pd.read_parquet(DATA_PATH).head(BATCH_SIZE)
batch_text = batch_df['text'].tolist()
inputs = tokenizer(
    batch_text,
    return_tensors='pt',
    padding=True,
    truncation=True,
    max_length=128
)

inputs = {key: val.to(device) for key, val in inputs.items()}

print(f"Profiling BERT-Base with Batch={BATCH_SIZE}...")

# 2. 预热 (Warmup)
# CUDA kernel 首次启动会有 overhead，必须先跑几次
print("Warming up...")
for _ in range(10):
    _ = model(**inputs)

# 3. 正式 Profiling
print("Starting profiler...")
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], # 同时也记录 CPU，看 launch 开销
    record_shapes=True,  # 记录输入维度，用于确认你的特化参数
    profile_memory=True, # 记录显存占用
    with_stack=True      # 记录调用栈，方便定位代码位置
) as prof:
    with record_function("model_inference"):
        # 跑多次取平均，减少波动
        for i in range(20):
            output = model(**inputs)
            # 如果你是测训练，这里需要加 backward()
            # loss = output.last_hidden_state.sum()
            # loss.backward()

# # 4. 打印统计结果
# print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))

# # 5. 导出 Trace 文件 (重要！)
# # 这个文件可以在 Chrome 浏览器中打开 chrome://tracing 查看可视化图表
# prof.export_chrome_trace("bert_profile_trace.json")
# print("Trace exported to 'bert_profile_trace.json'")

def analyze_profiler_results(prof, sort_by="cuda_time_total_ratio"):
    """
    将 PyTorch Profiler 的结果转换为 Pandas DataFrame 进行分析
    """
    # 1. 获取统计数据 (按照总时长排序)
    # group_by_input_shape=True 会把相同算子但不同 Shape 的分开统计
    # 如果觉得太乱，可以设为 False
    events = prof.key_averages(group_by_input_shape=True)
    
    # 2. 提取关键信息
    data = []
    total_cuda_time = 0
    
    for e in events:
        # 只关心有 CUDA 执行时间的算子
        if e.cuda_time_total > 0:
            total_cuda_time += e.cuda_time_total
            
            # 获取输入形状 (如果有的话)
            shapes = str(e.input_shapes) if e.input_shapes else "N/A"
            
            row = {
                "Name": e.key,
                "Calls": e.count,
                "CUDA Total (ms)": e.cuda_time_total / 1000.0, # 转换为毫秒
                "CUDA Avg (us)": e.cuda_time_total / e.count,  # 微秒更适合看单次
                "CPU Total (ms)": e.cpu_time_total / 1000.0,
                "CPU/CUDA Ratio": e.cpu_time_total / (e.cuda_time_total + 1e-9), # 避免除0
                "Input Shapes": shapes
            }
            data.append(row)

    # 3. 创建 DataFrame
    df = pd.DataFrame(data)
    df = df[df["Name"].str.startswith("aten::")]
    
    if df.empty:
        print("没有检测到 CUDA 算子，请检查是否使用了 .cuda() 以及 Profiler 设置。")
        return None

    # 4. 计算占比
    # 注意：由于 Profiler 会统计父算子和子算子，直接求和可能会超过 100%，
    # 所以这里的分母用的是所有统计到的算子之和，或者你可以手动指定总时间。
    # 这里我们用当前列表的总和来归一化。
    df["Ratio (%)"] = (df["CUDA Total (ms)"] / (total_cuda_time / 1000.0)) * 100

    # 5. 整理列顺序和排序
    cols = ["Name", "Ratio (%)", "CUDA Total (ms)", "CUDA Avg (us)", "Calls", "CPU/CUDA Ratio", "Input Shapes"]
    # cols = ["Name", "Ratio (%)", "CUDA Total (ms)", "CUDA Avg (us)", "Calls", "CPU/CUDA Ratio"]
    df = df[cols]
    
    # 根据传入的字段排序
    if sort_by == "cuda_time_total_ratio":
        df = df.sort_values(by="Ratio (%)", ascending=False)
    elif sort_by == "avg_time":
        df = df.sort_values(by="CUDA Avg (us)", ascending=False)
    elif sort_by == "calls":
        df = df.sort_values(by="Calls", ascending=False)
        
    return df

# --- 使用示例 ---
# 假设 'prof' 是你上一段代码 with profile(...) as prof 跑出来的对象
df_results = analyze_profiler_results(prof)

# 1. 打印前 15 个最耗时的算子
# print(df_results.head(15).to_markdown()) # 如果安装了 tabulate 库，看起来更漂亮
print(df_results.head(15))

# 2. 导出为 CSV 供 Excel 分析或放进报告
df_results.to_csv("bert_profiling_analysis.csv", index=False, float_format="%.2f")