#!/usr/bin/env python3
"""把蓝方参数并入随机种子。

蓝方的实际行为由 (seed, performance_min, performance_max, attack_bias,
stairs_probability) 共同决定。这里把参数集合确定性地折叠成一个等价的
非负 seed，交给 BlueTeam 使用，于是“拖动蓝方参数”等价于“换一个种子”。

约束：折叠只发生在启动层（控制台单局、批量测试），BlueTeam 本身仍按
原始 seed 推导随机数。这样历史记录用“记录里的 seed + 原始参数”回放，
结果与当时完全一致，不会被二次折叠。
"""

import hashlib

MASK = (1 << 30) - 1


def normalize(performance_min, performance_max, attack_bias,
              stairs_probability):
    """与控制台/批量脚本一致的参数归一化；返回参与折叠的元组。"""
    lo = max(0.1, min(5.0, float(performance_min)))
    hi = max(0.1, min(5.0, float(performance_max)))
    if lo > hi:
        lo, hi = hi, lo
    bias = float(attack_bias)
    # 99 是“从 -1..1 均匀采样”的哨兵值，>1 的其他值按强倾向处理。
    if abs(bias - 99.0) < 1e-6:
        bias = 99.0
    elif bias > 1.0:
        bias = 1.0
    bias = max(-1.0, min(1.0, bias)) if bias != 99.0 else 99.0
    stairs = max(0.0, min(1.0, float(stairs_probability)))
    return lo, hi, bias, stairs


def compose_seed(seed, performance_min, performance_max, attack_bias,
                 stairs_probability, profile_key=""):
    """返回由种子与蓝方参数共同决定的等价 seed（非负）。"""
    lo, hi, bias, stairs = normalize(
        performance_min, performance_max, attack_bias, stairs_probability)
    key = "|".join([
        str(int(seed)),
        "%.6f" % lo,
        "%.6f" % hi,
        "%.6f" % bias,
        "%.6f" % stairs,
        str(profile_key),
    ])
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & MASK
