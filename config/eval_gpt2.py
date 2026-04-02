# 评估基础 GPT-2
# n_layer=12, n_head=12, n_embd=768
# 124M 参数
batch_size = 8
eval_iters = 500 # 使用更多迭代次数以获得更准确的估计
eval_only = True
wandb_log = False
init_from = 'gpt2'
