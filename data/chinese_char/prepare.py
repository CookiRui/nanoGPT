"""
准备中文数据集用于字符级语言建模。
下载中文小说（西游记）并将字符映射为整数。
会保存包含 token id 的 train.bin 和 val.bin，
以及包含编码器、解码器和其他相关信息的 meta.pkl。
"""
import os
import pickle
import requests
import numpy as np

input_file_path = os.path.join(os.path.dirname(__file__), 'input.txt')

if not os.path.exists(input_file_path):
    # 从 Gutenberg 下载西游记
    data_url = 'https://www.gutenberg.org/cache/epub/23962/pg23962.txt'
    print("正在下载中文文本...")
    resp = requests.get(data_url)
    resp.encoding = 'utf-8'
    text = resp.text

    # 移除 Gutenberg 的页头/页尾
    start_marker = '*** START OF'
    end_marker = '*** END OF'
    start_idx = text.find(start_marker)
    if start_idx != -1:
        start_idx = text.find('\n', start_idx) + 1
    else:
        start_idx = 0
    end_idx = text.find(end_marker)
    if end_idx == -1:
        end_idx = len(text)
    text = text[start_idx:end_idx].strip()

    with open(input_file_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"已保存到 {input_file_path}")

with open(input_file_path, 'r', encoding='utf-8') as f:
    data = f.read()
print(f"数据集字符数: {len(data):,}")

# 获取文本中出现的所有唯一字符
chars = sorted(list(set(data)))
vocab_size = len(chars)
print(f"词表大小: {vocab_size:,}")
# 展示部分字符样本
print("字符样本:", ''.join(chars[:50]), "...")

# 创建字符到整数的映射
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return ''.join([itos[i] for i in l])

# 创建训练集和测试集的划分
n = len(data)
train_data = data[:int(n * 0.9)]
val_data = data[int(n * 0.9):]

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

print("完成！")
