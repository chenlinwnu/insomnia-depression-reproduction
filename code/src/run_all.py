# -*- coding: utf-8 -*-
"""一键复现：build → analysis → crossval → ml → supp → figures。"""
import time
import importlib

STEPS = [
    ('数据构建', 'src.build'),
    ('描述与净增量', 'src.analysis'),
    ('跨量表验证', 'src.crossval'),
    ('机器学习', 'src.ml'),
    ('补充分析', 'src.supp'),
    ('绘图', 'src.figures'),
]


def main():
    t0 = time.time()
    for name, mod in STEPS:
        t = time.time()
        print(f'\n===== {name} ({mod}) =====')
        m = importlib.import_module(mod)
        m.main()
        print(f'-- {name} 用时 {time.time()-t:.1f}s')
    print(f'\n全部完成，总用时 {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
