"""
简易配置器。可能不是个好主意。使用示例：
$ python train.py config/override_file.py --batch_size=32
这会先运行 config/override_file.py，然后将 batch_size 覆盖为 32

本文件中的代码将如下方式被运行（例如从 train.py）：
>>> exec(open('configurator.py').read())

所以它不是一个 Python 模块，只是把这段代码从 train.py 中分离出来
本脚本中的代码会覆盖 globals()

我知道大家可能不太喜欢这种方式，但我真的不喜欢复杂的配置系统，
也不喜欢每个变量前面都要加 config. 前缀。如果有人想到更好的
简单 Python 解决方案，我洗耳恭听。
"""

import sys
from ast import literal_eval

for arg in sys.argv[1:]:
    if '=' not in arg:
        # 假设它是配置文件的名称
        assert not arg.startswith('--')
        config_file = arg
        print(f"使用配置文件覆盖: {config_file}:")
        with open(config_file, encoding='utf-8') as f:
            print(f.read())
        exec(open(config_file, encoding='utf-8').read())
    else:
        # 假设它是 --key=value 参数
        assert arg.startswith('--')
        key, val = arg.split('=')
        key = key[2:]
        if key in globals():
            try:
                # 尝试解析它（例如布尔值、数字等）
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                # 如果解析失败，直接使用字符串
                attempt = val
            # 确保类型匹配
            assert type(attempt) == type(globals()[key])
            # 祈祷一切顺利
            print(f"覆盖: {key} = {attempt}")
            globals()[key] = attempt
        else:
            raise ValueError(f"未知的配置键: {key}")
