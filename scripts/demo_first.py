import torch
from transformers import BertTokenizer, BertModel

MODEL_PATH = "ckpts/bert-base-uncased"

try:
    # 2. 加载分词器 (Tokenizer)
    #    分词器负责将文本切分成token，并转换为对应的ID。
    print(f"正在从本地路径加载分词器: {MODEL_PATH}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)

    # 3. 加载预训练模型
    #    这将加载 config.json 和 pytorch_model.bin 文件来构建并加载模型权重。
    print(f"正在从本地路径加载BERT模型: {MODEL_PATH}")
    model = BertModel.from_pretrained(MODEL_PATH)

    # 将模型设置为评估模式
    # 这会关闭 Dropout 等只在训练中使用的层。
    model.eval()

    # 4. 准备输入文本
    #    你可以准备单个句子或者一个句子列表。
    input_text = "hi, what is in your mind?"
    print(f"\n准备对以下文本进行编码: '{input_text}'")

    # 5. 使用分词器对文本进行编码
    #    - text: 输入的文本
    #    - return_tensors='pt': 返回PyTorch tensors
    #    - add_special_tokens=True: 自动添加 [CLS] 和 [SEP] 标记
    #    - padding=True: 将句子填充到批次中最长的长度
    #    - truncation=True: 如果句子超过模型最大长度，则进行截断
    encoded_input = tokenizer(input_text, return_tensors='pt', add_special_tokens=True, padding=True, truncation=True)
    
    # encoded_input 是一个字典，包含:
    # - input_ids: 词汇表中每个token的ID
    # - token_type_ids: 用于区分不同句子的ID (在单句任务中通常为全0)
    # - attention_mask: 指定哪些token应该被模型关注 (1代表真实token，0代表padding)
    print("\n分词和编码后的输入:")
    for key, value in encoded_input.items():
        print(f"{key}: {value}")

    # 6. 模型推理
    #    使用 with torch.no_grad() 来关闭梯度计算，这可以节省计算资源并加速推理。
    print("\n将编码后的输入送入模型进行推理...")
    with torch.no_grad():
        outputs = model(**encoded_input)

    # 7. 解析和使用模型输出
    #    `outputs` 是一个包含多个元素的元组，具体内容取决于模型的配置。
    #    对于 BertModel, 主要的输出包括：
    #    - last_hidden_state: 最后一层transformer的输出。维度是 (batch_size, sequence_length, hidden_size)
    #    - pooler_output: [CLS] token 对应的输出，经过线性层和Tanh激活函数处理。维度是 (batch_size, hidden_size)
    last_hidden_state = outputs.last_hidden_state
    pooler_output = outputs.pooler_output

    print("\n模型推理完成!")
    print(f"最后一层隐藏状态 (last_hidden_state) 的形状: {last_hidden_state.shape}")
    print(f"池化层输出 (pooler_output) 的形状: {pooler_output.shape}")

    # last_hidden_state 包含了序列中每一个token的向量表示，可以用于词级别的任务（如命名实体识别）。
    # pooler_output 通常被用作整个句子序列的表示，可以用于句子级别的任务（如文本分类）。
    
    # 示例：获取 [CLS] 标记的向量表示 (与 pooler_output 功能类似)
    cls_embedding = last_hidden_state[:, 0, :]
    print(f"[CLS] 标记的嵌入向量形状: {cls_embedding.shape}")


except OSError as e:
    print(f"错误: 无法在路径 '{MODEL_PATH}' 找到模型文件。")
    print("请确认该路径下包含 'pytorch_model.bin', 'config.json', 和 'vocab.txt' 文件。")
    print(f"详细错误信息: {e}")
except Exception as e:
    print(f"发生了一个未知错误: {e}")
