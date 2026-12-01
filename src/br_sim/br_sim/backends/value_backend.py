#!/usr/bin/env python3
"""训练好的价值函数后端：对决策层候选做 Q(s,a) 重排序。

模型来自 `python -m br_sim.rl.export`（纯 numpy 权重），因此运行时不需要
torch。任何缺字段、权重损坏或数值异常都会退回规则基线，保证比赛流程不
会因模型问题中断。

排序时保留规则基线 utility 作为主干，只叠加模型给出的**相对偏好**：
    final = utility + alpha * (q - mean(q)) * (std(utility) / std(q))
这样硬优先/安全约束仍在 decision.py，模型只改变同一候选池内的次序。
"""

import os

import numpy as np

from ..rl.bridge import RosBelief, candidate_to_action
from ..rl.features import CAND_DIM, STATE_DIM, encode_candidates, encode_state
from .base import DecisionBackend
from .heuristic import HeuristicBackend


def _relu(x):
    return np.maximum(x, 0.0)


class _NumpyPolicy:
    def __init__(self, path):
        data = np.load(path)
        self.w = {key.replace("__", "."): data[key] for key in data.files}
        self.state_dim = int(self.w["state_encoder.0.weight"].shape[1])
        self.cand_dim = int(self.w["cand_encoder.0.weight"].shape[1])
        if self.state_dim != STATE_DIM or self.cand_dim != CAND_DIM:
            raise ValueError("模型维度不匹配: %d/%d"
                             % (self.state_dim, self.cand_dim))

    def _linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def state_hidden(self, state):
        h = _relu(self._linear(state, "state_encoder.0"))
        return _relu(self._linear(h, "state_encoder.2"))

    def cand_hidden(self, cands):
        c = _relu(self._linear(cands, "cand_encoder.0"))
        return _relu(self._linear(c, "cand_encoder.2"))

    def q_values(self, state, cands):
        h = self.state_hidden(state)
        c = self.cand_hidden(cands)
        hh = np.broadcast_to(h, (c.shape[0], h.shape[0]))
        q = _relu(self._linear(np.concatenate([hh, c], axis=1), "q_head.0"))
        return self._linear(q, "q_head.2")[:, 0]


class ValueBackend(DecisionBackend):
    name = "value"

    def __init__(self, weights=None, alpha=0.5, **_kwargs):
        self.path = weights or os.environ.get("NUWA_VALUE_WEIGHTS", "")
        self.alpha = float(alpha)
        self.policy = None
        self.load_error = ""
        if self.path and os.path.exists(self.path):
            try:
                self.policy = _NumpyPolicy(self.path)
            except Exception as exc:  # 权重坏了也要能跑
                self.load_error = "%s: %s" % (type(exc).__name__, exc)
        else:
            self.load_error = "weights missing: %s" % (self.path or "<unset>")
        self._fallback = HeuristicBackend()

    # ------------------------------------------------------------ 打分
    def _scores(self, obs, candidates):
        belief = RosBelief(obs, candidates)
        rows = []
        etas = []
        indices = []
        for i, cand in enumerate(candidates):
            action = candidate_to_action(cand)
            if action is None:
                continue
            rows.append(action)
            etas.append(float(cand.get("eta_sec") or 8.0))
            indices.append(i)
        if not rows:
            return None, None
        state = encode_state(belief, belief.horizon).astype(np.float64)
        cands = encode_candidates(
            belief, rows, belief.horizon, etas=etas).astype(np.float64)
        q = self.policy.q_values(state, cands)
        return q, indices

    def choose(self, obs, candidates):
        if not candidates:
            return self._fallback.choose(obs, candidates)
        if self.policy is None:
            picked = self._fallback.choose(obs, candidates)
            picked["reason"] = "%s | %s" % (picked["reason"], self.load_error)
            return picked
        try:
            q, indices = self._scores(obs, candidates)
        except Exception as exc:
            picked = self._fallback.choose(obs, candidates)
            picked["reason"] = "%s | value error: %s" % (
                picked["reason"], type(exc).__name__)
            return picked
        if q is None or not len(q):
            picked = self._fallback.choose(obs, candidates)
            picked["reason"] = picked["reason"] + " | no mappable candidates"
            return picked

        utility = np.array([float(c.get("utility") or 0.0)
                            for c in candidates], dtype=np.float64)
        final = utility.copy()
        q = np.asarray(q, dtype=np.float64)
        spread = float(np.std(q))
        util_spread = float(np.std(utility))
        if spread > 1e-6 and util_spread > 1e-6:
            shift = self.alpha * (q - q.mean()) * (util_spread / spread)
            limit = 2.0 * util_spread
            shift = np.clip(shift, -limit, limit)
            final[np.asarray(indices)] += shift

        best = int(np.argmax(final))
        scale = max(1e-6, util_spread)
        logits = (final - final.max()) / scale
        prob = np.exp(np.clip(logits, -60.0, 0.0))
        prob = prob / prob.sum()
        q_best = float(q[list(indices).index(best)]) if best in indices else 0.0
        return {
            "id": candidates[best]["id"],
            "confidence": float(prob[best]),
            "reason": "value: utility %.1f + alpha %.2f * q(%.2f)"
                      % (utility[best], self.alpha, q_best),
        }
