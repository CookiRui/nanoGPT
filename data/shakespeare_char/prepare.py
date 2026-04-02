"""
准备莎士比亚数据集用于字符级语言建模。
不使用 GPT-2 BPE token 编码，而是简单地将字符映射为整数。
会保存包含 token id 的 train.bin 和 val.bin，
以及包含编码器、解码器和其他相关信息的 meta.pkl。
"""
import os
import pickle
import requests
import numpy as np

# 下载 tiny shakespeare 数据集
input_file_path = os.path.join(os.path.dirname(__file__), 'input.txt')
if not os.path.exists(input_file_path):
    data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    with open(input_file_path, 'w') as f:
        f.write(requests.get(data_url).text)

with open(input_file_path, 'r') as f:
    data = f.read()
print(f"数据集字符数: {len(data):,}")

# 获取文本中出现的所有唯一字符
chars = sorted(list(set(data)))
vocab_size = len(chars)
print("所有唯一字符:", ''.join(chars))
print(f"词表大小: {vocab_size:,}")

# 创建字符到整数的映射
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
def encode(s):
    return [stoi[c] for c in s] # 编码器: 输入字符串，输出整数列表
def decode(l):
    return ''.join([itos[i] for i in l]) # 解码器: 输入整数列表，输出字符串

# 创建训练集和测试集的划分
n = len(data)
train_data = data[:int(n*0.9)]
val_data = data[int(n*0.9):]

# 将两者编码为整数
train_ids = encode(train_data)
val_ids = encode(val_data)
print(f"训练集有 {len(train_ids):,} 个 token")
print(f"验证集有 {len(val_ids):,} 个 token")

# 导出为 bin 文件
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# 同时保存元信息，帮助后续编码/解码
meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

# 数据集字符数:  1115394
# 所有唯一字符:
#  !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
# 词表大小: 65
# 训练集有 1003854 个 token
# 验证集有 111540 个 token
