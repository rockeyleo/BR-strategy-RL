#!/usr/bin/env python3
"""决策模型接口。

决策层（br_decision）只依赖这个接口，不依赖任何具体模型。
换 LLM / RL / 规则，只要实现 `choose()` 即可，上层任务逻辑、安全约束、
动作执行都不需要改。

`lessons_path` 是“提示词积累”文件：每次练习（practice.py）把失败/卡死
的惩罚事件换成一条约束写进去，模型下次决策时带上，类似 RL 的经验回放，
但作用在提示词上而不是参数上。
"""


class DecisionBackend:
    name = "base"

    def choose(self, obs, candidates):
        """在候选动作里选一个。

        obs: dict，`br.obs/v3` 语义观测（无坐标）
        candidates: list[dict]，每项含 id / op / args / description / utility
        返回: dict(id, confidence, reason)
        """
        raise NotImplementedError


def build_decision_backend(name, **kwargs):
    name = (name or "heuristic").lower()
    if name in ("laya", "layamodel", "llm"):
        from .laya_backend import LayaBackend
        return LayaBackend(**kwargs)
    if name in ("value", "policy", "rl"):
        from .value_backend import ValueBackend
        return ValueBackend(**kwargs)
    if name in ("rl-stub", "rl_stub", "rlstub"):
        from .rl_stub import RLBackend
        return RLBackend(**kwargs)
    from .heuristic import HeuristicBackend
    return HeuristicBackend(**kwargs)
