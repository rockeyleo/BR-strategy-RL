"""ROS 观测 -> RL 特征 的桥接层。

训练环境 `FastEnv` 和真实决策层 `br.obs/v3` 的字段名不同。这里用一个
轻量的“信念视图”把真实观测映射成 `features.py` 需要的属性，从而保证
推理时使用的状态/候选编码与训练**完全同一套代码**。

设计原则：
    · 只读 obs，不产生任何副作用；
    · 缺失字段用保守默认值，绝不抛异常给决策主循环；
    · 只做特征映射，合法性/硬优先仍由 decision.py 负责。
"""

import math

from . import actions as A
from .fast_env_const import (
    BLUE_PRIVATE, PUBLIC_L1, TOWER_IDS, TOWER_META, TRANSFER_XY, VANTAGE_XY,
)

# 决策层 op -> RL 动作类型。SCAN 在训练里等价于逐塔观察，取第一座塔。
_OP_TO_ACTION = {
    "PLACE_TOWER": A.PLACE_TOWER,
    "PICK": A.PICK,
    "DELIVER_STONE": A.DELIVER_STONE,
    "FLIP_TOP": A.FLIP_TOP,
    "RETURN_TOP": A.RETURN_TOP,
    "HOLD": A.HOLD,
    "OBSERVE_TOP": A.OBSERVE_TOP,
    "LOOK_AT_TOP": A.LOOK_TOP,
}


def _num(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def candidate_to_action(cand):
    """把决策层候选映射成 RL 动作；无法映射时返回 None。"""
    op = str(cand.get("op") or "")
    args = cand.get("args") or {}
    if op == "GOTO_ZONE":
        zone = str(args.get("zone") or "").upper()
        return {"TRANSFER": A.Action(A.GOTO_TRANSFER),
                "VANTAGE": A.Action(A.GOTO_VANTAGE)}.get(zone)
    kind = _OP_TO_ACTION.get(op)
    if kind is None:
        return None
    tower = str(args.get("tower") or "")
    if kind in (A.PLACE_TOWER,):
        return A.Action(kind, tower, str(args.get("item") or ""))
    if kind in (A.FLIP_TOP, A.OBSERVE_TOP, A.LOOK_TOP):
        return A.Action(kind, tower) if tower else None
    if kind == A.PICK:
        return A.Action(kind, item=str(args.get("item") or ""))
    return A.Action(kind)


class _TowerView:
    """`features.encode_state` 需要的塔字段。"""

    __slots__ = ("id", "level", "owner", "stack", "known_stack", "top",
                 "body_known", "top_known", "seen_top", "seen_color",
                 "top_age", "color_age", "flip_cd", "hostile", "raw")

    def __init__(self, raw):
        self.raw = raw
        self.id = str(raw.get("id") or "")
        self.level = str(raw.get("level") or "L1")
        self.owner = str(raw.get("owner") or "public")
        self.hostile = bool(raw.get("hostile"))

        stack = raw.get("known_stack")
        if stack is None:
            stack = raw.get("stack") or []
        self.stack = list(stack)
        self.known_stack = self.stack

        known = bool(raw.get("top_presence_known"))
        present = bool(raw.get("top_present"))
        color = raw.get("top_color")
        self.top_known = known
        self.seen_top = bool(known and present)
        self.seen_color = color if color in ("red", "blue") else None
        if not known:
            self.top = None
        elif not present:
            self.top = None
        else:
            # 存在塔顶但颜色未知时用非 None 占位，避免被判成“可放顶层”。
            self.top = self.seen_color or "unknown"

        self.body_known = bool(raw.get("observed_before")
                               or raw.get("visible"))
        self.top_age = (_num(raw.get("top_checked_age_sec"), 1e9)
                        if raw.get("top_checked_age_sec") is not None else 1e9)
        self.color_age = (1e9 if raw.get("top_color_age_sec") is None
                          else float(raw.get("top_color_age_sec")))
        self.flip_cd = _num(raw.get("flip_cooldown_sec"))


class RosBelief:
    """把 br.obs/v3 映射成 FastEnv 的只读视图。"""

    def __init__(self, obs, candidates=None):
        self.obs = obs
        robot = obs.get("robot") or {}
        match = obs.get("match") or {}
        zones = obs.get("zones") or {}
        timing = obs.get("timing") or {}
        law = obs.get("law") or {}
        stone = obs.get("stone") or {}

        self.t = _num(match.get("elapsed_sec"))
        self.horizon = max(1.0, self.t + _num(obs.get("time_left"), 180.0))
        self.time_left = max(0.0, _num(obs.get("time_left"), 180.0))
        self.red_score = _num(match.get("score"))
        # 真实观测不提供蓝方比分；encode_state 只用已观测蓝顶估计，不再读它。
        self.law = bool(law.get("satisfied"))
        self.carried = robot.get("carried") or None
        if self.carried in ("", "none"):
            self.carried = None
        pose = robot.get("pose") or [0.0, 0.0]
        self.pos = (_num(pose[0]), _num(pose[1]))
        self.level = str(robot.get("level") or "L1")
        self.stone_delivered = str(stone.get("location")) == "center"
        self.invalid = int(_num((obs.get("penalty") or {}).get("total"), 0))

        self.towers = {}
        self.by_id = {}
        for raw in obs.get("towers") or []:
            view = _TowerView(raw)
            if view.id in TOWER_META:
                self.towers[view.id] = view
                self.by_id[view.id] = raw
        for tid in TOWER_IDS:
            if tid not in self.towers:
                self.towers[tid] = _TowerView({"id": tid, **TOWER_META[tid]})

        transfer = zones.get("TRANSFER") or {}
        items = transfer.get("last_items")
        if items is None:
            items = transfer.get("items") or []
        self.known = {
            "base": sum(1 for x in items if x == "base"),
            "top": sum(1 for x in items if x == "top"),
            "stone": sum(1 for x in items if x == "stone"),
        }
        age = timing.get("transfer_last_scan_age_sec")
        self._transfer_age = None if age is None else max(0.0, float(age))
        self.transfer_last_seen = (self.t - self._transfer_age
                                   if self._transfer_age is not None
                                   else -1e9)
        self._transfer_visible = bool(transfer.get("visible"))
        self._at_transfer = bool(transfer.get("at_stand"))
        vantage = zones.get("VANTAGE") or {}
        self._at_vantage = bool(vantage.get("at_stand"))


    # ---------------------------------------------------------- 属性/查询
    @property
    def at_transfer(self):
        return self._at_transfer

    @property
    def at_vantage(self):
        return self._at_vantage

    @property
    def transfer_visible(self):
        return self._transfer_visible or self._at_transfer or self._at_vantage

    def transfer_confidence(self):
        if self._transfer_age is None:
            return 0.0
        return math.exp(-self._transfer_age / 12.0)

    def law_progress(self):
        return sum(1 for tid in PUBLIC_L1
                   if self.towers[tid].top == "red")

    def next_tier(self, tower):
        if tower.top is not None:
            return None
        n = len(tower.stack)
        if n == 0:
            return "base"
        if n == 1:
            return "mid"
        if n == 2:
            return "top"
        return None

    def known_next_tier(self, tower):
        return self.next_tier(tower)

    def red_can_use(self, tid):
        raw = self.by_id.get(tid) or {}
        if raw.get("hostile"):
            return False
        return tid not in BLUE_PRIVATE

    def color_confidence(self, tower):
        return math.exp(-max(0.0, tower.color_age) / 15.0)

    def presence_confidence(self, tower):
        return math.exp(-max(0.0, tower.top_age) / 20.0)

    def dist_tower(self, tid):
        meta = TOWER_META.get(tid)
        if meta is None:
            return 5.0
        return math.hypot(self.pos[0] - meta["x"], self.pos[1] - meta["y"])

    def dist_transfer(self):
        return math.hypot(self.pos[0] - TRANSFER_XY[0],
                          self.pos[1] - TRANSFER_XY[1])

    def dist_vantage(self):
        return math.hypot(self.pos[0] - VANTAGE_XY[0],
                          self.pos[1] - VANTAGE_XY[1])

    def duration(self, action):
        # 与 FastEnv.duration 完全一致：训练/推理必须用同一套耗时模型，
        # 否则候选的 eta 特征在两边分布不同，Q 值无法直接比较。
        # 距离一律用几何坐标（obs 里有机器人位姿与固定塔位），
        # 不再依赖 LLC 的 eta_sec（其速度基准与训练不同）。
        if action.kind == A.GOTO_TRANSFER:
            base = 6.5 if self.level == "ground" else 0.75
            return min(30.0, base + self.dist_transfer() / 1.6)
        if action.kind == A.GOTO_VANTAGE:
            return min(30.0, 1.0 + self.dist_vantage() / 1.6)
        if action.kind == A.PICK:
            base = 1.25 + self.dist_transfer() / 1.6
            return min(30.0, base + (0.25 if action.item == "stone" else 0.0))
        if action.kind == A.PLACE_TOWER:
            base = 2.5 + self.dist_tower(action.tower) / 1.6
            return min(30.0, base + (2.0 if TOWER_META[action.tower]["level"]
                                    == "L2" else 0.0))
        if action.kind == A.OBSERVE_TOP:
            return min(30.0, 3.5 + self.dist_tower(action.tower) / 1.6)
        if action.kind == A.LOOK_TOP:
            return 2.0
        if action.kind == A.FLIP_TOP:
            base = 3.5 + self.dist_tower(action.tower) / 1.6
            return min(35.0, base + (1.0 if self.carried == "top" else 0.0))
        if action.kind == A.RETURN_TOP:
            return min(60.0, 1.0 + self.dist_transfer() / 1.6 + 12.0)
        if action.kind == A.DELIVER_STONE:
            return 4.0
        return 2.0
