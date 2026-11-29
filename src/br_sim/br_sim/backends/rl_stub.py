#!/usr/bin/env python3
"""RL 决策后端的占位实现（明确标注，避免假装已经训练过）。

接口与 LAYA 完全相同，后续训练好策略后只需替换 `_score()`：
    · 状态特征：obs 里的 robot/law/towers/transfer/stone 数字量
    · 动作：候选 id
当前没有权重文件时直接退回规则基线，保证仿真能跑。
"""

import json
import os

from .base import DecisionBackend
from .heuristic import HeuristicBackend


class RLBackend(DecisionBackend):
    name = "rl"

    def __init__(self, weights=None, **_kwargs):
        self.weights = weights or os.environ.get(
            "NUWA_RL_WEIGHTS", "")

    def _score(self, obs, cand):
        # TODO: 换成训练好的 Q(s,a) / policy logits
        return cand["utility"]

    def choose(self, obs, candidates):
        if not self.weights or not os.path.exists(self.weights):
            r = HeuristicBackend().choose(obs, candidates)
            r["reason"] = "rl weights missing, fallback heuristic"
            return r
        with open(self.weights, encoding="utf-8") as f:
            json.load(f)                  # 预留：读取策略参数
        best = max(candidates, key=lambda c: self._score(obs, c))
        return {"id": best["id"], "confidence": 0.5,
                "reason": "rl placeholder scoring"}
