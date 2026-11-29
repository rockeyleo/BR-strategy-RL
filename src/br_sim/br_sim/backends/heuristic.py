#!/usr/bin/env python3
"""规则基线决策：直接取决策层算好的 utility 最高的候选。

它存在的意义不是“更聪明”，而是给 LAYA/RL 提供一个**可对照的基线**：
同一条决策路径、同一批候选，只换打分方式。
"""

from .base import DecisionBackend


class HeuristicBackend(DecisionBackend):
    name = "heuristic"

    def __init__(self, **_kwargs):
        pass

    def choose(self, obs, candidates):
        best = max(candidates, key=lambda c: c["utility"])
        return {
            "id": best["id"],
            "confidence": 0.99,
            "reason": "heuristic: utility %.1f" % best["utility"],
        }
