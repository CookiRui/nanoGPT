# 训练一个迷你字符级莎士比亚模型
# 适合在 MacBook 等设备上调试和玩耍

out_dir = 'out-shakespeare-char'
eval_interval = 250 # 保持频繁评估，因为我们会过拟合
eval_iters = 200
log_interval = 10 # 不要打印太频繁

# 我们预期会在这个小数据集上过拟合，所以只在验证损失改善时保存
always_save_checkpoint = False

wandb_log = False # 如果需要可以通过命令行开启
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # 上下文长度为 256 个字符

# 小型 GPT 模型 :)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3 # 小网络可以用稍大的学习率
max_iters = 5000
lr_decay_iters = 5000 # 通常设为与 max_iters 相等
min_lr = 1e-4 # 通常为 learning_rate / 10
beta2 = 0.99 # 因为每次迭代的 token 数较少，所以设大一些

warmup_iters = 100 # 可能不是特别必要

# 在 MacBook 上还需要添加
# device = 'cpu'  # 仅在 CPU 上运行
# compile = False # 不要使用 torch compile 编译模型
