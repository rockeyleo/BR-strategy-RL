"""蓝方对手的快速近似。

脚本蓝方按 profile 出招，但不再“瞬时全图生效”：每次决策先选目标，再按
“行走 + 作业”耗时排一个完成事件，`_advance_world` 到点才落地。这样红方
才有真实的抢跑/拦截窗口，蓝方的移动距离也会影响它拿下目标的时延。

BluePlanner（Gazebo 版）另有独立的 Gazebo 适配层，接口同样是 step(env)；
在快速环境里用这里的近似即可，上层训练代码不感知差异。
"""

import math

from ..layout import TOWER_BY_ID
from ..scoring import POINTS, STONE_POINTS
from .fast_env_const import (
    BLUE_PRIVATE, PUBLIC_L1, RED_PRIVATE, TOWER_IDS,
)

# 蓝方 BR 从本方交接区出发；速度取 1.2 m/s（LLC 上限 1.6，但实际是
# 走走停停的定位/避障节奏，平均速度约打七折）。
BLUE_STAGE = (2.60, -1.15)
BLUE_SPEED = 1.2
STONE_PEDESTAL_XY = (0.0, 4.10)

# 各动作的纯作业时间（不含行走）：放置塔基/中段、放塔顶、翻顶、送石。
WORK_SEC = {
    "base": 3.5,
    "mid": 3.5,
    "top": 4.5,
    "flip": 5.0,
    "stone": 8.0,
}


# 间隔按 Gazebo 实测（BluePlanner 约 8~9s 完成一次放置，含 TR 供料等待）
# 调成略小于“行走+作业”耗时：真正限制节奏的是作业本身，profile 只微调。
BLUE_STYLES = {
    "balanced": {"interval": 5.5, "flip": 0.20, "prefer_l2": 0.20},
    "fast": {"interval": 4.5, "flip": 0.15, "prefer_l2": 0.15},
    "law": {"interval": 5.2, "flip": 0.10, "prefer_l2": 0.10},
    "flip": {"interval": 6.0, "flip": 0.65, "prefer_l2": 0.30},
    "fortress": {"interval": 6.0, "flip": 0.25, "prefer_l2": 0.55},
}


class ScriptedBlue:
    def __init__(self, rng, style="balanced"):
        self.rng = rng
        self.style = style if style in BLUE_STYLES else "balanced"
        self.cfg = dict(BLUE_STYLES[self.style])
        self.next_t = 4.0
        self.pos = BLUE_STAGE
        self.job = None
        self.stone_done = False
        self.law_since = None

    def reset(self, style=None):
        if style is not None:
            self.style = style if style in BLUE_STYLES else "balanced"
            self.cfg = dict(BLUE_STYLES[self.style])
        self.next_t = 4.0
        self.pos = BLUE_STAGE
        self.job = None
        self.stone_done = False
        self.law_since = None

    # ------------------------------------------------------------ 调度
    def due(self, t):
        # 忙时只等到点；空闲时才看下一次决策时钟，避免空转。
        if self.job is not None:
            return t >= self.job["done"]
        return t >= self.next_t

    def step(self, env):
        # 先结算到点的动作；动作没完成前不作新决策。
        if self.job is not None:
            if env.t < self.job["done"]:
                return
            self._apply(env, self.job)
            self.job = None
            return
        if env.t < self.next_t:
            return
        self.next_t = env.t + float(self.cfg["interval"]) * self.rng.uniform(
            0.86, 1.14)
        self._decide(env)

    def law_satisfied(self, env):
        return all(
            env.towers[tid].top == "blue" for tid in PUBLIC_L1
        )

    def _travel(self, xy):
        return math.hypot(self.pos[0] - xy[0], self.pos[1] - xy[1]) / BLUE_SPEED

    def _schedule(self, env, kind, tid=None, item=None, xy=None, work=None):
        target = xy if xy is not None else self.pos
        delay = self._travel(target) + float(
            work if work is not None else WORK_SEC.get(kind, 3.5))
        self.pos = target
        if delay <= 0.1:
            self._apply(env, {"kind": kind, "tid": tid, "item": item})
            return
        self.job = {"done": env.t + delay, "kind": kind,
                    "tid": tid, "item": item}

    # ------------------------------------------------------------ 决策
    def _decide(self, env):
        law = self.law_satisfied(env)
        if law and self.law_since is None:
            self.law_since = env.t
        if (law and not self.stone_done
                and not (self.job and self.job["kind"] == "stone")):
            self._schedule(env, "stone", xy=STONE_PEDESTAL_XY)
            return

        if self.rng.random() < float(self.cfg["flip"]):
            targets = [
                tid for tid in TOWER_IDS
                if env.towers[tid].top == "red" and tid not in RED_PRIVATE
            ]
            if targets:
                tid = str(self.rng.choice(targets))
                meta = TOWER_BY_ID[tid]
                self._schedule(env, "flip", tid=tid,
                               xy=(meta["x"], meta["y"]))
                return

        # 建塔目标：优先公共 L1（做保护法），再本方 L1，最后 L2。
        candidates = []
        for tid in TOWER_IDS:
            if tid in RED_PRIVATE:
                continue
            if tid in BLUE_PRIVATE or tid in PUBLIC_L1:
                weight = 3.0 if tid in PUBLIC_L1 else 2.0
            else:
                weight = 1.0 + float(self.cfg["prefer_l2"])
            tower = env.towers[tid]
            need = env.next_tier(tower)
            if need is not None:
                candidates.append((weight, tid, need))
        if not candidates:
            return
        total = sum(w for w, _, _ in candidates)
        pick = self.rng.random() * total
        chosen = candidates[-1]
        for item in candidates:
            pick -= item[0]
            if pick <= 0:
                chosen = item
                break
        _w, tid, need = chosen
        meta = TOWER_BY_ID[tid]
        work = WORK_SEC[need] + (2.0 if meta["level"] == "L2" else 0.0)
        self._schedule(env, "build", tid=tid, item=need,
                       xy=(meta["x"], meta["y"]), work=work)

    # ------------------------------------------------------------ 结算
    def _apply(self, env, job):
        kind = job["kind"]
        if kind == "stone":
            if self.law_satisfied(env) and not self.stone_done:
                env.blue_score += STONE_POINTS
                env.blue_stone_score += STONE_POINTS
                self.stone_done = True
            return

        tid = job["tid"]
        tower = env.towers[tid]
        if kind == "flip":
            if tower.top == "red" and tid not in RED_PRIVATE:
                tower.top = "blue"
                # 只改真实塔顶；红方的“已观测”信念必须靠它自己再看一次
                # 才会更新，否则蓝方动作会免费刷新红方视野。
                pts = POINTS[tower.level]["top"]
                env.blue_score += pts
                env.blue_top_score += pts
            return

        need = job["item"]
        if env.next_tier(tower) != need:
            return
        if need == "top":
            tower.top = "blue"
        else:
            tower.stack.append(need)
        pts = POINTS[tower.level][need]
        env.blue_score += pts
        if need == "top":
            env.blue_top_score += pts
