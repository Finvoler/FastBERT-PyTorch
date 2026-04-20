import pandas as pd
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import torch

# 读取 parquet 文件
train_df = pd.read_parquet("datasets/ag_news/train.parquet")
test_df = pd.read_parquet("datasets/ag_news/test.parquet")  

print("训练集信息:")
print(train_df.info())
print("\n训练集前几行:")
print(train_df.head())

print("\n标签分布:")
print(train_df['label'].value_counts())