# 在 1 个 8×A100 40GB 节点上训练 GPT-2 (124M) 至约 2.85 的优秀损失值的配置
# 按如下方式启动（例如在 screen 会话中）并等待约 5 天：
# $ torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py

wandb_log = True
wandb_project = 'owt'
wandb_run_name='gpt2-124M'

# 这些设置使得总批大小约为 0.5M
# 12 批大小 * 1024 块大小 * 5 梯度累积 * 8 GPU = 491,520
batch_size = 12
block_size = 1024
gradient_accumulation_steps = 5 * 8

# 这使得总 token 数为 300B
max_iters = 600000
lr_decay_iters = 600000

# 评估相关
eval_interval = 1000
eval_iters = 200
log_interval = 10

# 权重衰减
weight_decay = 1e-1
