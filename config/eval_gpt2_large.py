# 评估 GPT-2 Large
# n_layer=36, n_head=20, n_embd=1280
# 774M 参数
batch_size = 8
eval_iters = 500 # 使用更多迭代次数以获得更准确的估计
eval_only = True
wandb_log = False
init_from = 'gpt2-large'
