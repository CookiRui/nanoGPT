# 评估 GPT-2 XL
# n_layer=48, n_head=25, n_embd=1600
# 1558M 参数
batch_size = 8
eval_iters = 500 # 使用更多迭代次数以获得更准确的估计
eval_only = True
wandb_log = False
init_from = 'gpt2-xl'
