import time

out_dir = 'out-shakespeare'
eval_interval = 5
eval_iters = 40
wandb_log = False # 如果需要可以开启
wandb_project = 'shakespeare'
wandb_run_name = 'ft-' + str(time.time())

dataset = 'shakespeare'
init_from = 'gpt2-xl' # 这是最大的 GPT-2 模型

# 只在验证损失改善时保存检查点
always_save_checkpoint = False

# 每次迭代的样本数:
# 1 batch_size * 32 grad_accum * 1024 tokens = 32,768 tokens/迭代
# 莎士比亚数据集有 301,966 个 token，所以 1 个 epoch 约等于 9.2 次迭代
batch_size = 1
gradient_accumulation_steps = 32
max_iters = 20

# 以恒定学习率进行微调
learning_rate = 3e-5
decay_lr = False
