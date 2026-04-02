"""
这个训练脚本可以在单个 GPU 上以调试模式运行，
也可以在更大规模的分布式数据并行（DDP）训练中运行。

在单个 GPU 上运行，示例：
$ python train.py --batch_size=32 --compile=False

使用 DDP 在 1 个节点的 4 个 GPU 上运行，示例：
$ torchrun --standalone --nproc_per_node=4 train.py

使用 DDP 在 2 个节点的 4 个 GPU 上运行，示例：
- 在第一个（主）节点上运行，示例 IP 为 123.456.123.456：
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- 在工作节点上运行：
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
（如果你的集群没有 Infiniband 互连，请在前面加上 NCCL_IB_DISABLE=1）
"""

import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# 默认配置值，用于在 OpenWebText 上训练 GPT-2 (124M)
# 输入/输出
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # 如果为 True，脚本在第一次评估后立即退出
always_save_checkpoint = True # 如果为 True，每次评估后都保存检查点
init_from = 'scratch' # 'scratch' 或 'resume' 或 'gpt2*'
# wandb 日志
wandb_log = False # 默认禁用
wandb_project = 'owt'
wandb_run_name = 'gpt2' # 'run' + str(time.time())
# 数据
dataset = 'openwebtext'
gradient_accumulation_steps = 5 * 8 # 用于模拟更大的批大小
batch_size = 12 # 如果 gradient_accumulation_steps > 1，这是微批大小
block_size = 1024
# 模型
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # 预训练时 0 比较好，微调时可以试 0.1+
bias = False # 是否在 LayerNorm 和 Linear 层中使用偏置？
# AdamW 优化器
learning_rate = 6e-4 # 最大学习率
max_iters = 600000 # 总训练迭代次数
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # 在此值处裁剪梯度，设为 0.0 则禁用
# 学习率衰减设置
decay_lr = True # 是否衰减学习率
warmup_iters = 2000 # 预热步数
lr_decay_iters = 600000 # 应约等于 max_iters，参考 Chinchilla
min_lr = 6e-5 # 最小学习率，应约等于 learning_rate/10，参考 Chinchilla
# DDP 设置
backend = 'nccl' # 'nccl', 'gloo' 等
# 系统
device = 'cuda' # 示例: 'cpu', 'cuda', 'cuda:0', 'cuda:1' 等，MacBook 上可以试 'mps'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', 或 'float16'，后者会自动使用 GradScaler
compile = True # 使用 PyTorch 2.0 编译模型以加速
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py', encoding='utf-8').read()) # 从命令行或配置文件覆盖
config = {k: globals()[k] for k in config_keys} # 用于日志记录
# -----------------------------------------------------------------------------

# 各种初始化、派生属性、I/O 设置
ddp = int(os.environ.get('RANK', -1)) != -1 # 是否为 DDP 运行？
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # 这个进程负责日志记录、保存检查点等
    seed_offset = ddp_rank # 每个进程使用不同的随机种子
    # world_size 个进程将同时训练，因此可以按比例
    # 减少每个进程的梯度累积迭代次数
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # 如果不是 DDP，则在单个 GPU 上运行，只有一个进程
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"每次迭代的 token 数: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # 允许在矩阵乘法中使用 tf32
torch.backends.cudnn.allow_tf32 = True # 允许在 cuDNN 中使用 tf32
device_type = 'cuda' if 'cuda' in device else 'cpu' # 后续用于 torch.autocast
# 注意: float16 数据类型会自动使用 GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# 简易数据加载器
data_dir = os.path.join('data', dataset)
def get_batch(split):
    # 每批次重新创建 np.memmap 以避免内存泄漏，参见
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # 将数组 x, y 固定在内存中，这样可以异步传输到 GPU（non_blocking=True）
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# 在这里初始化这些变量，如果 init_from='resume'（即从检查点恢复）可以被覆盖
iter_num = 0
best_val_loss = 1e9

# 尝试从数据集中获取词表大小
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"找到 vocab_size = {meta_vocab_size}（在 {meta_path} 中）")

# 模型初始化
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout) # 从命令行参数开始
if init_from == 'scratch':
    # 从零初始化新模型
    print("从零初始化新模型")
    # 确定从零训练时使用的词表大小
    if meta_vocab_size is None:
        print("默认使用 GPT-2 的 vocab_size 50304（50257 向上取整以提高效率）")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == 'resume':
    print(f"从 {out_dir} 恢复训练")
    # 从检查点恢复训练
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # 强制这些配置属性相等，否则无法恢复训练
    # 其余属性（如 dropout）可以保持命令行中设置的值
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # 创建模型
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # 修复状态字典的键 :(
    # 老实说不知道检查点为什么有时会有这个前缀，需要进一步调试
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
elif init_from.startswith('gpt2'):
    print(f"从 OpenAI GPT-2 权重初始化: {init_from}")
    # 从 OpenAI GPT-2 权重初始化
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    # 读取创建的配置参数，以便正确存储到检查点中
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
# 如果需要，通过模型手术缩小块大小
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size # 确保检查点中保存正确的值
model.to(device)

# 初始化 GradScaler。如果 enabled=False，scaler 不起作用
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# 优化器
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None # 释放内存

# 编译模型
if compile:
    print("正在编译模型...（大约需要一分钟）")
    unoptimized_model = model
    model = torch.compile(model) # 需要 PyTorch 2.0

# 将模型包装到 DDP 容器中
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# 使用多个批次在训练集/验证集上估算任意精度的损失
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# 学习率衰减调度器（带预热的余弦衰减）
def get_lr(it):
    # 1) 在 warmup_iters 步内线性预热
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) 如果超过 lr_decay_iters，返回最小学习率
    if it > lr_decay_iters:
        return min_lr
    # 3) 在两者之间，使用余弦衰减到最小学习率
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff 范围 0..1
    return min_lr + coeff * (learning_rate - min_lr)

# 日志记录
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# 训练循环
X, Y = get_batch('train') # 获取第一个批次
t0 = time.time()
local_iter_num = 0 # 此进程生命周期内的迭代次数
raw_model = model.module if ddp else model # 如果需要，解包 DDP 容器
running_mfu = -1.0
while True:

    # 确定并设置当前迭代的学习率
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # 在训练集/验证集上评估损失并保存检查点
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"步骤 {iter_num}: 训练损失 {losses['train']:.4f}, 验证损失 {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100, # 转换为百分比
            })
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"正在保存检查点到 {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break

    # 前向-反向更新，可选梯度累积以模拟更大批大小
    # 如果数据类型为 float16 则使用 GradScaler
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # 在 DDP 训练中，只需在最后一个微步骤同步梯度。
            # 官方做法是使用 model.no_sync() 上下文管理器，但
            # 我真的不喜欢它让代码变得臃肿且要求重复代码
            # 查看该上下文管理器的源码，它只是切换这个变量
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # 缩放损失以考虑梯度累积
        # 在 GPU 执行前向传播时立即异步预取下一批数据
        X, Y = get_batch('train')
        # 反向传播，如果使用 fp16 训练则进行梯度缩放
        scaler.scale(loss).backward()
    # 裁剪梯度
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # 更新优化器，如果使用 fp16 训练则更新 scaler
    scaler.step(optimizer)
    scaler.update()
    # 尽快清空梯度，不再需要这些内存
    optimizer.zero_grad(set_to_none=True)

    # 计时和日志记录
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # 获取 float 类型的损失。注意：这是一个 CPU-GPU 同步点
        # 将损失放大以撤销上面的除法，近似真实总损失（精确值应该是求和）
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5: # 让训练循环稳定一下
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"迭代 {iter_num}: 损失 {lossf:.4f}, 耗时 {dt*1000:.2f}ms, MFU {running_mfu*100:.2f}%")
    iter_num += 1
    local_iter_num += 1

    # 终止条件
    if iter_num > max_iters:
        break

if ddp:
    destroy_process_group()
