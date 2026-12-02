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
# 实测 seed 410001 蓝方放置时刻 22.5/37.3/52.4/78.7/101.6/109.6/122.3/
# 140.2/158.7/172.1s，中位间隔约 15s（含取石与走位），因此 balanced 的
# 空闲决策间隔取 8.5s，配合 3~7s 行走作业刚好落到 ~13~16s 一趟。
# stone_delay: 保护法达成后多久才开始抢五色石（BluePlanner 的
#   stone.delay_min/max）；max_open: 同时在手的未完成塔数；
# claim_empty: 对空公共 L1 塔的抢占权重；endgame_top: 终局封顶加权。
BLUE_STYLES = {
    "balanced": {"interval": 8.5, "flip": 0.20, "prefer_l2": 0.20,
                 "stone_delay": (4.0, 12.0), "max_open": 3,
                 "claim_empty": 0.10, "endgame_top": 0.15},
    "fast": {"interval": 7.5, "flip": 0.15, "prefer_l2": 0.15,
             "stone_delay": (2.0, 8.0), "max_open": 3,
             "claim_empty": 0.0, "endgame_top": 0.10},
    "law": {"interval": 8.2, "flip": 0.10, "prefer_l2": 0.10,
            "stone_delay": (2.0, 6.0), "max_open": 2,
            "claim_empty": 0.05, "endgame_top": 0.10},
    "flip": {"interval": 9.0, "flip": 0.65, "prefer_l2": 0.30,
             "stone_delay": (10.0, 25.0), "max_open": 4,
             "claim_empty": 0.0, "endgame_top": 0.25},
    "fortress": {"interval": 9.0, "flip": 0.25, "prefer_l2": 0.55,
                 "stone_delay": (15.0, 35.0), "max_open": 4,
                 "claim_empty": 0.25, "endgame_top": 0.35},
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
        self.stone_at = None
        self.open_towers = set()

    def reset(self, style=None):
        if style is not None:
            self.style = style if style in BLUE_STYLES else "balanced"
            self.cfg = dict(BLUE_STYLES[self.style])
        self.next_t = 4.0
        self.pos = BLUE_STAGE
        self.job = None
        self.stone_done = False
        self.law_since = None
        self.stone_at = None
        self.open_towers = set()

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
            dmin, dmax = self.cfg.get("stone_delay", (4.0, 12.0))
            self.stone_at = env.t + self.rng.uniform(float(dmin), float(dmax))
        if (law and not self.stone_done and self.stone_at is not None
                and env.t >= self.stone_at
                and not (self.job and self.job["kind"] == "stone")):
            self._schedule(env, "stone", xy=STONE_PEDESTAL_XY)
            return

        # 越接近终局越愿意翻顶（BluePlanner 的 lambda_end 时间压力）。
        urgency = 1.0 + 1.2 * max(0.0, 1.0 - env.t / max(1.0, env.horizon))
        if self.rng.random() < min(0.9, float(self.cfg["flip"]) * urgency):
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
        self.open_towers = {
            tid for tid in self.open_towers
            if tid in env.towers
            and env.next_tier(env.towers[tid]) is not None}
        max_open = int(self.cfg.get("max_open", 3))
        finishing = set(self.open_towers) if len(
            self.open_towers) >= max_open else set()
        for tid in TOWER_IDS:
            if tid in RED_PRIVATE:
                continue
            if finishing and tid not in finishing:
                continue
            tower = env.towers[tid]
            need = env.next_tier(tower)
            if need is None:
                continue
            if tid in BLUE_PRIVATE or tid in PUBLIC_L1:
                weight = 3.0 if tid in PUBLIC_L1 else 2.0
            else:
                weight = 1.0 + float(self.cfg["prefer_l2"])
            # 抢占空的公共 L1 塔，压缩红方达成保护法的时间。
            if (tid in PUBLIC_L1 and not tower.stack and tower.top is None
                    and not law):
                weight *= 1.0 + 4.0 * float(self.cfg.get("claim_empty", 0.0))
            # 终局优先封顶，而不是继续开新塔。
            if need == "top" and env.t >= env.horizon - 40.0:
                weight *= 1.0 + 2.0 * float(self.cfg.get("endgame_top", 0.0))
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
        self.open_towers.add(tid)
        self._schedule(env, "build", tid=tid, item=need,
                       xy=(meta["x"], meta["y"]), work=work)

    # ------------------------------------------------------------ 结算
    def _apply(self, env, job):
        kind = job["kind"]
        if kind == "stone":
            if (self.law_satisfied(env) and not self.stone_done
                    and not env.stone_gone):
                env.blue_score += STONE_POINTS
                env.blue_stone_score += STONE_POINTS
                self.stone_done = True
                env.stone_gone = True
            return

        tid = job["tid"]
        tower = env.towers[tid]
        if kind == "flip":
            if tower.top == "red" and tid not in RED_PRIVATE:
                tower.top = "blue"
                # Gazebo 实测：翻顶不计分（blue_team.attack_flip 只改塔顶
                # 颜色、不加 self.score），blue_top_score 只累计放置得分。
            return

        need = job["item"]
        if env.next_tier(tower) != need:
            return
        if need == "top":
            tower.top = "blue"
            self.open_towers.discard(tid)
        else:
            tower.stack.append(need)
            self.open_towers.add(tid)
        pts = POINTS[tower.level][need]
        env.blue_score += pts
        if need == "top":
            env.blue_top_score += pts
