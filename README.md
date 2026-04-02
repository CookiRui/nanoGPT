
# nanoGPT

![nanoGPT](assets/nanogpt.jpg)


---

**2025年11月更新** nanoGPT 有了一个更新更好的兄弟项目 [nanochat](https://github.com/karpathy/nanochat)。你很可能想找的是 nanochat。nanoGPT（本仓库）已经比较老旧并已弃用，但会保留作为参考。

---

最简洁、最快速的中等规模 GPT 训练/微调仓库。它是 [minGPT](https://github.com/karpathy/minGPT) 的重写版本，更注重实用性而非教学性。目前仍在积极开发中，当前 `train.py` 可以在单个 8×A100 40GB 节点上用约 4 天时间在 OpenWebText 上复现 GPT-2 (124M)。代码本身简洁易读：`train.py` 是约 300 行的标准训练循环，`model.py` 是约 300 行的 GPT 模型定义，可以选择性地加载 OpenAI 的 GPT-2 权重。就这些。

![repro124m](assets/gpt2_124M_loss.png)

因为代码非常简单，所以你可以轻松地按需修改、从零训练新模型、或者微调预训练的检查点（例如，目前可用的最大起点是 OpenAI 的 GPT-2 1.3B 模型）。

## 安装

```
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

依赖项：

- [pytorch](https://pytorch.org) <3
- [numpy](https://numpy.org/install/) <3
-  `transformers` 用于 huggingface transformers <3（加载 GPT-2 检查点）
-  `datasets` 用于 huggingface datasets <3（如果你想下载和预处理 OpenWebText）
-  `tiktoken` 用于 OpenAI 的快速 BPE 编码 <3
-  `wandb` 用于可选的日志记录 <3
-  `tqdm` 用于进度条 <3

## 快速开始

如果你不是深度学习专业人士，只是想感受一下魔力、初步体验，最快的入门方式是在莎士比亚作品上训练一个字符级 GPT。首先，下载数据集（1MB 的单个文件），并将原始文本转换为一长串整数：

```sh
python data/shakespeare_char/prepare.py
```

这会在数据目录中创建 `train.bin` 和 `val.bin`。现在可以开始训练你的 GPT 了。模型大小很大程度上取决于你的计算资源：

**我有 GPU**。很好，我们可以用 [config/train_shakespeare_char.py](config/train_shakespeare_char.py) 配置文件中的设置快速训练一个小型 GPT：

```sh
python train.py config/train_shakespeare_char.py
```

如果你查看配置文件，会发现我们训练的 GPT 上下文长度为 256 个字符，384 个特征通道，是一个 6 层 Transformer，每层 6 个注意力头。在一块 A100 GPU 上，训练大约需要 3 分钟，最佳验证损失为 1.4697。根据配置，模型检查点会写入 `--out_dir` 目录 `out-shakespeare-char`。训练完成后，我们可以通过将采样脚本指向该目录来生成文本：

```sh
python sample.py --out_dir=out-shakespeare-char
```

生成的样本示例：

```
ANGELO:
And cowards it be strawn to my bed,
And thrust the gates of my threats,
Because he that ale away, and hang'd
An one with him.

DUKE VINCENTIO:
I thank your eyes against it.

DUKE VINCENTIO:
Then will answer him to save the malm:
And what have you tyrannous shall do this?

DUKE VINCENTIO:
If you have done evils of all disposition
To end his power, the day of thrust for a common men
That I leave, to fight with over-liking
Hasting in a roseman.
```

哈哈 `¯\_(ツ)_/¯`。对于一个在 GPU 上训练 3 分钟的字符级模型来说还不错。通过微调预训练的 GPT-2 模型可能会获得更好的效果（见后面的微调部分）。

**我只有 MacBook**（或其他普通电脑）。没关系，我们仍然可以训练 GPT，只是需要缩小规模。建议安装最新的 PyTorch nightly 版本（[在这里选择](https://pytorch.org/get-started/locally/)），它很可能会让代码运行更高效。即使没有 nightly 版本，简单的训练也可以这样运行：

```sh
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

这里，因为我们在 CPU 而不是 GPU 上运行，必须设置 `--device=cpu` 并关闭 PyTorch 2.0 编译 `--compile=False`。然后评估时使用更少的迭代次数以获得更快但噪声更大的估计（`--eval_iters=20`，从 200 降低），上下文长度只有 64 个字符而不是 256，批大小也只有 12 而不是 64。我们还使用更小的 Transformer（4 层、4 个头、128 维嵌入），并将迭代次数减少到 2000（相应地用 `--lr_decay_iters` 将学习率衰减到 max_iters 附近）。因为网络很小，我们也放宽了正则化（`--dropout=0.0`）。这仍然只需约 3 分钟，但损失只降到 1.88，因此生成的样本质量也较差，不过仍然很有趣：

```sh
python sample.py --out_dir=out-shakespeare-char --device=cpu
```
生成的样本示例：

```
GLEORKEN VINGHARD III:
Whell's the couse, the came light gacks,
And the for mought you in Aut fries the not high shee
bot thou the sought bechive in that to doth groan you,
No relving thee post mose the wear
```

对于在 CPU 上运行约 3 分钟来说还不错，已经有了正确的字符风格。如果你愿意等更长时间，可以随意调整超参数、增大网络规模、上下文长度（`--block_size`）、训练时长等。

最后，在 Apple Silicon MacBook 上，使用较新版本的 PyTorch 时记得添加 `--device=mps`（即"Metal Performance Shaders"）；PyTorch 会使用芯片内置的 GPU，可以*显著*加速训练（2-3倍），并允许使用更大的网络。更多信息见 [Issue 28](https://github.com/karpathy/nanoGPT/issues/28)。

## 中文训练

本仓库新增了中文字符级训练支持，使用《西游记》作为训练数据。

首先准备中文数据集：

```sh
python data/chinese_char/prepare.py
```

这会从 Gutenberg 下载西游记全文，并创建 `train.bin` 和 `val.bin`。词表大小约 4500+（中文字符远多于英文的 65 个字符）。

**有 GPU** 的情况下训练：

```sh
python train.py config/train_chinese_char.py
```

**仅有 CPU** 或 **Windows 上没有 Triton 支持** 时，需要关闭编译：

```sh
python train.py config/train_chinese_char.py --compile=False
```

如果想进一步加速 CPU 训练，可以缩小模型：

```sh
python train.py config/train_chinese_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

训练完成后生成中文文本：

```sh
python sample.py --out_dir=out-chinese-char
```

> **注意：** 由于中文词表比英文大得多，字符级中文模型需要更多训练轮次才能获得好的效果。

## 复现 GPT-2

更有经验的深度学习从业者可能更感兴趣的是复现 GPT-2 的结果。那我们开始 - 首先对数据集进行分词处理，本例中使用 [OpenWebText](https://openwebtext2.readthedocs.io/en/latest/)，这是 OpenAI（私有）WebText 的开源复现版本：

```sh
python data/openwebtext/prepare.py
```

这会下载并分词 [OpenWebText](https://huggingface.co/datasets/openwebtext) 数据集。它会创建 `train.bin` 和 `val.bin`，其中包含以原始 uint16 字节存储的连续 GPT-2 BPE token id。然后我们就可以开始训练了。要复现 GPT-2 (124M)，你至少需要一个 8×A100 40GB 节点，运行：

```sh
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py
```

使用 PyTorch 分布式数据并行（DDP）训练约 4 天，损失会降到约 2.85。GPT-2 模型直接在 OWT 上评估的验证损失约为 3.11，但如果微调一段时间，损失会降到约 2.85 附近（由于明显的领域差异），使两个模型大致匹配。

如果你在集群环境中，有多个 GPU 节点，可以让 GPU 全速运行，例如跨 2 个节点：

```sh
# 在第一个（主）节点上运行，示例 IP 为 123.456.123.456：
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
# 在工作节点上运行：
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
```

建议先测试一下网络带宽（例如用 iperf3）。特别是，如果没有 Infiniband，还需要在上面的命令前加上 `NCCL_IB_DISABLE=1`。多节点训练可以运行，但很可能会*非常慢*。默认情况下检查点会定期写入 `--out_dir`。我们可以简单地用 `python sample.py` 从模型中采样。

最后，要在单个 GPU 上训练，直接运行 `python train.py` 脚本即可。查看它的所有参数，脚本力求可读、可修改且透明。你很可能需要根据自己的需求调整其中一些变量。

## 基准测试

OpenAI GPT-2 检查点可以让我们在 OpenWebText 上建立一些基准。我们可以通过以下方式获取数据：

```sh
$ python train.py config/eval_gpt2.py
$ python train.py config/eval_gpt2_medium.py
$ python train.py config/eval_gpt2_large.py
$ python train.py config/eval_gpt2_xl.py
```

观察到的训练和验证损失如下：

| 模型 | 参数量 | 训练损失 | 验证损失 |
| ------| ------ | ---------- | -------- |
| gpt2 | 124M         | 3.11  | 3.12     |
| gpt2-medium | 350M  | 2.85  | 2.84     |
| gpt2-large | 774M   | 2.66  | 2.67     |
| gpt2-xl | 1558M     | 2.56  | 2.54     |

但需要注意，GPT-2 是在（未公开的）WebText 上训练的，而 OpenWebText 只是这个数据集的开源近似复现。这意味着存在数据集领域差异。实际上，拿 GPT-2 (124M) 检查点直接在 OWT 上微调一段时间，损失会降到约 2.85。这才是更合适的复现基准。

## 微调

微调与训练没有区别，只是确保从预训练模型初始化并使用更小的学习率。要了解如何在新文本上微调 GPT 的示例，请进入 `data/shakespeare` 目录并运行 `prepare.py` 来下载 tiny shakespeare 数据集，使用 GPT-2 的 OpenAI BPE 分词器将其转换为 `train.bin` 和 `val.bin`。与 OpenWebText 不同，这个过程只需几秒钟。微调耗时很短，例如在单个 GPU 上只需几分钟。运行微调示例：

```sh
python train.py config/finetune_shakespeare.py
```

这会加载 `config/finetune_shakespeare.py` 中的配置参数覆盖（我没怎么调过这些参数）。基本上，我们用 `init_from` 从 GPT-2 检查点初始化，然后正常训练，只是时间更短、学习率更小。如果内存不够，尝试减小模型大小（可选 `{'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}`）或减小 `block_size`（上下文长度）。最佳检查点（最低验证损失）会保存在 `out_dir` 目录中，根据配置文件默认为 `out-shakespeare`。然后你可以运行 `sample.py --out_dir=out-shakespeare`：

```
THEODORE:
Thou shalt sell me to the highest bidder: if I die,
I sell thee to the first; if I go mad,
I sell thee to the second; if I
lie, I sell thee to the third; if I slay,
I sell thee to the fourth: so buy or sell,
I tell thee again, thou shalt not sell my
possession.

JULIET:
And if thou steal, thou shalt not sell thyself.

THEODORE:
I do not steal; I sell the stolen goods.

THEODORE:
Thou know'st not what thou sell'st; thou, a woman,
Thou art ever a victim, a thing of no worth:
Thou hast no right, no right, but to be sold.
```

哇，GPT 走向了一些黑暗的方向。我没有太多调整配置中的超参数，请随意尝试！

## 采样 / 推理

使用 `sample.py` 脚本可以从 OpenAI 发布的预训练 GPT-2 模型或你自己训练的模型中采样。例如，以下是从最大的 `gpt2-xl` 模型采样的方法：

```sh
python sample.py \
    --init_from=gpt2-xl \
    --start="What is the answer to life, the universe, and everything?" \
    --num_samples=5 --max_new_tokens=100
```

如果你想从自己训练的模型采样，使用 `--out_dir` 指向相应目录。你也可以用文件中的文本作为提示词，例如 ```python sample.py --start=FILE:prompt.txt```。

## 性能说明

对于简单的模型基准测试和性能分析，`bench.py` 可能有用。它与 `train.py` 训练循环的核心部分相同，但省略了许多其他复杂性。

注意代码默认使用 [PyTorch 2.0](https://pytorch.org/get-started/pytorch-2.0/)。在撰写时（2022年12月29日），这使得 `torch.compile()` 在 nightly 版本中可用。这一行代码带来的性能提升是明显的，例如将每次迭代时间从约 250ms 降到 135ms。PyTorch 团队干得漂亮！

## 待办事项

- 研究并添加 FSDP 替代 DDP
- 在标准评估集上进行零样本困惑度评估（例如 LAMBADA？HELM？等）
- 优化微调脚本，我觉得当前超参数不太好
- 训练过程中线性增加批大小的调度
- 整合其他位置编码（旋转编码 rotary、ALiBi 等）
- 将优化器缓冲区与模型参数在检查点中分离
- 添加更多关于网络健康状态的日志（例如梯度裁剪事件、梯度幅度等）
- 更多关于更好初始化的研究

## 问题排查

注意本仓库默认使用 PyTorch 2.0（即 `torch.compile`）。这个功能比较新且处于实验阶段，并非所有平台都支持（例如 Windows）。如果遇到相关错误信息，尝试添加 `--compile=False` 标志来禁用。这会降低代码速度，但至少能正常运行。

**Windows 用户注意：** Windows 上 Triton 不可用，`torch.compile` 会报错。请始终添加 `--compile=False` 参数。

**CUDA 相关：** 如果你有 NVIDIA 显卡但遇到 `Torch not compiled with CUDA enabled` 错误，说明安装了 CPU 版的 PyTorch。需要重新安装 CUDA 版：

```sh
pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu121
```

安装后用 `python -c "import torch; print(torch.cuda.is_available())"` 验证，输出 `True` 即可。

关于本仓库、GPT 和语言模型的背景知识，可以观看我的 [Zero To Hero 系列](https://karpathy.ai/zero-to-hero.html)。特别是 [GPT 视频](https://www.youtube.com/watch?v=kCc8FmEb1nY) 很受欢迎，如果你有一些语言模型的基础知识。

更多问题和讨论欢迎加入 Discord 的 **#nanoGPT** 频道：

[![](https://dcbadge.vercel.app/api/server/3zy8kqD9Cp?compact=true&style=flat)](https://discord.gg/3zy8kqD9Cp)

## 致谢

所有 nanoGPT 实验都由 [Lambda labs](https://lambdalabs.com) 的 GPU 支持，这是我最喜欢的云 GPU 提供商。感谢 Lambda labs 赞助 nanoGPT！
