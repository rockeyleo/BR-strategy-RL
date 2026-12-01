"""BR 快速仿真环境（骨架版）。

目标是给 RL 提供高频、无 Gazebo 的决策环境：
- 宏动作按 ETA 推进时间；
- 塔体/塔顶/交接区都带“已知/未知/置信度”；
- TR 按时间表供料，蓝方用可调 profile 的脚本对手；
- 规则与分值复用 layout.py / scoring.py。

它不是物理仿真，抓放接触、路径碰撞由成功率/耗时近似。后续用 Gazebo
日志校准，并把 ScriptedBlue 替换成 BluePlanner 适配器。
"""

import math
from dataclasses import dataclass, field

from ..scoring import POINTS, STONE_POINTS
from . import actions as A
from .blue_adapter import ScriptedBlue
from .fast_env_const import (
    BLUE_PRIVATE, BR_START, DEFAULT_HORIZON, PUBLIC_L1, TOWER_IDS,
    TOWER_META, TRANSFER_XY, VANTAGE_XY,
)
from .tr_model import TRSchedule

# 观察奖励：把“主动看见新信息”变成可学习信号。
INFO_REWARD_PRESENCE = 0.02      # 塔顶存在性 未知 -> 已知
INFO_REWARD_COLOR_NEW = 0.02     # 颜色 未知 -> 已知，或塔顶出现/消失
INFO_REWARD_COLOR_CHANGE = 0.03  # 已确认颜色被观测到发生变化（含蓝方翻顶）
INFO_REWARD_CAP = 0.06           # 单个观察动作的奖励上限

# 信念置信度低于阈值时，按步累计小额惩罚，封顶 CONF_PENALTY_CAP。
CONF_THRESHOLD = 0.2
CONF_PENALTY_PER = 0.001         # 每个低置信目标每步
CONF_PENALTY_CAP = 0.3           # 单局累计上限（负向）


def _info_gain_reward(prev, tower):
    """返回一次观察带来的信息增益奖励；prev=(top_known, seen_top, seen_color)。"""
    was_known, had_top, was_color = prev
    if not was_known and tower.top_known:
        return INFO_REWARD_PRESENCE
    if was_known and had_top and not tower.seen_top:
        return INFO_REWARD_COLOR_NEW       # 发现塔顶已经没了
    if was_known and not had_top and tower.seen_top:
        return INFO_REWARD_COLOR_NEW       # 发现新出现的塔顶
    if was_color is None and tower.seen_color in ("red", "blue"):
        return INFO_REWARD_COLOR_NEW
    if (was_color in ("red", "blue")
            and tower.seen_color in ("red", "blue")
            and was_color != tower.seen_color):
        return INFO_REWARD_COLOR_CHANGE
    return 0.0


@dataclass
class TowerState:
    id: str
    level: str
    owner: str
    stack: list = field(default_factory=list)   # 实际塔体：base/mid
    top: str = None                              # 实际塔顶颜色：red/blue
    known_stack: list = field(default_factory=list)  # 红方已观测到的塔体
    known_top: str = None                        # 红方已知塔顶（None=无/未知）
    body_known: bool = False
    top_known: bool = False                      # 是否存在塔顶已知
    seen_top: bool = False
    seen_color: str = None
    top_age: float = 1e9                         # 存在性观测年龄
    color_age: float = 1e9                       # 颜色观测年龄
    flip_cd: float = 0.0


class FastEnv:
    def __init__(self, horizon=DEFAULT_HORIZON, seed=0, style="balanced"):
        self.horizon = float(horizon)
        self._seed = int(seed)
        self._style = style
        self.reset(seed=seed, style=style)

    # ------------------------------------------------------------ 重置
    def reset(self, seed=None, style=None):
        if seed is not None:
            self._seed = int(seed)
        if style is not None:
            self._style = style
        import numpy as np

        self.rng = np.random.default_rng(self._seed)
        self.t = 0.0
        self.done = False
        self.red_score = 0
        self.blue_score = 0
        # 蓝方得分拆开记账：塔基/中段红方无法干预，不计入奖励；
        # 只有蓝方塔顶分和送石分进入终局惩罚。
        self.blue_top_score = 0
        self.blue_stone_score = 0
        self.law = False
        self.law_since = None
        self.stone_delivered = False
        self.stone_spawned = False
        self.invalid = 0
        self.steps = 0
        self.conf_penalty_total = 0.0

        self.carried = None          # None/base/mid/top/stone
        self.pos = BR_START
        self.level = "L1"

        self.transfer = {"base": 0, "top": 0, "stone": 0}
        self.known = {"base": 0, "top": 0, "stone": 0}
        self.transfer_last_seen = -1e9
        self.transfer_visible = False

        self.towers = {
            tid: TowerState(tid, TOWER_META[tid]["level"],
                            TOWER_META[tid]["owner"])
            for tid in TOWER_IDS
        }
        self.tr = TRSchedule(self.rng)
        self.blue = ScriptedBlue(self.rng, style or self._style)
        self._observe_transfer()
        return self.state()

    # ------------------------------------------------------------ 基础查询
    @property
    def time_left(self):
        return max(0.0, self.horizon - self.t)

    def next_tier(self, tower):
        """真实下一层（蓝方 AI 用）。"""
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
        """红方按自己观测到的结构判断下一层（决策/特征用）。"""
        if tower.known_top is not None:
            return None
        n = len(tower.known_stack)
        if n == 0:
            return "base"
        if n == 1:
            return "mid"
        if n == 2:
            return "top"
        return None

    def red_can_use(self, tid):
        return tid not in BLUE_PRIVATE

    def dist_transfer(self):
        return math.hypot(self.pos[0] - TRANSFER_XY[0],
                          self.pos[1] - TRANSFER_XY[1])

    def dist_vantage(self):
        return math.hypot(self.pos[0] - VANTAGE_XY[0],
                          self.pos[1] - VANTAGE_XY[1])

    def dist_tower(self, tid):
        return math.hypot(self.pos[0] - TOWER_META[tid]["x"],
                          self.pos[1] - TOWER_META[tid]["y"])

    @property
    def at_transfer(self):
        return self.dist_transfer() < 1.6

    @property
    def at_vantage(self):
        return self.dist_vantage() < 1.5

    def transfer_confidence(self):
        return math.exp(-max(0.0, self.t - self.transfer_last_seen) / 12.0)

    def color_confidence(self, tower):
        return math.exp(-max(0.0, tower.color_age) / 15.0)

    def presence_confidence(self, tower):
        return math.exp(-max(0.0, tower.top_age) / 20.0)

    def low_confidence_count(self):
        """统计“曾经看过、但信念已经过期”的目标数。

        从未看过的目标不计入，否则前期所有塔都是 0 置信，惩罚会变成
        与行为无关的常数；这里惩罚的是“知道该看却没去刷新”。
        """
        count = 0
        if self.transfer_last_seen > -1e8 \
                and self.transfer_confidence() < CONF_THRESHOLD:
            count += 1
        for tower in self.towers.values():
            if not tower.body_known:
                continue
            if tower.top_known and self.presence_confidence(tower) < CONF_THRESHOLD:
                count += 1
            if tower.seen_top and self.color_confidence(tower) < CONF_THRESHOLD:
                count += 1
        return count

    def law_progress(self):
        return sum(1 for tid in PUBLIC_L1 if self.towers[tid].top == "red")

    def state(self):
        return {
            "t": self.t,
            "red_score": self.red_score,
            "blue_score": self.blue_score,
            "law": self.law,
            "carried": self.carried,
            "pos": self.pos,
            "level": self.level,
            "transfer": dict(self.transfer),
            "known": dict(self.known),
            "towers": self.towers,
            "done": self.done,
        }

    # ------------------------------------------------------------ 观测
    def _observe_transfer(self):
        self.known = dict(self.transfer)
        self.transfer_last_seen = self.t
        self.transfer_visible = True

    def _observe_tower(self, tid, presence_only=False):
        tower = self.towers[tid]
        tower.body_known = True
        # 170° 存在性传感器能看到塔体层数；颜色仍需转台相机。
        tower.known_stack = list(tower.stack)
        tower.known_top = tower.top
        tower.top_known = True
        tower.seen_top = tower.top is not None
        tower.top_age = 0.0
        if presence_only:
            return
        if tower.top is None:
            tower.seen_color = None
        else:
            roll = self.rng.random()
            if roll < 0.02:
                tower.seen_color = None
            elif roll < 0.04:
                tower.seen_color = "blue" if tower.top == "red" else "red"
            else:
                tower.seen_color = tower.top
        tower.color_age = 0.0

    def _observe_vantage(self):
        for tid in TOWER_IDS:
            self._observe_tower(tid, presence_only=True)

    # ------------------------------------------------------------ 时间推进
    def _update_law(self):
        if self.law:
            return
        if all(self.towers[tid].top == "red" for tid in PUBLIC_L1):
            self.law = True
            self.law_since = self.t
            self.tr.schedule_stone(self.t)

    def _advance_world(self, dt):
        self.t += dt
        for tower in self.towers.values():
            tower.top_age += dt
            tower.color_age += dt
            tower.flip_cd = max(0.0, tower.flip_cd - dt)

        for event_t, item, count in self.tr.due(self.t):
            space = 4 - self.transfer["base"] if item == "base" \
                else 2 - self.transfer["top"]
            if space <= 0:
                self.tr.events.insert(0, [self.t + 2.0, item, count])
                continue
            add = min(int(count), int(space))
            self.transfer[item] += add

        if self.law:
            if self.tr.stone_at is None:
                self.tr.schedule_stone(self.t)
            if (not self.stone_spawned and not self.stone_delivered
                    and self.tr.stone_due(self.t)):
                if self.transfer["stone"] < 1:
                    self.transfer["stone"] = 1
                    self.stone_spawned = True

        guard = 0
        while self.blue.due(self.t) and guard < 24:
            self.blue.step(self)
            guard += 1

        self._update_law()
        self.transfer_visible = self.at_transfer or self.at_vantage
        if self.at_transfer:
            self._observe_transfer()
        if self.t >= self.horizon:
            self.t = self.horizon
            self.done = True

    # ------------------------------------------------------------ 动作耗时
    # 常数按 Gazebo headless 对局（heuristic backend）的实测耗时校准：
    # 相邻指令间隔中位数 GOTO 3.6s / PICK 1.5s / PLACE 5.0s / OBSERVE 4.9s。
    # 移动按 1.4 m/s 的平均速度折算（LLC 上限 1.6，起步/对位会损失一点）。
    def duration(self, action):
        if action.kind == A.GOTO_TRANSFER:
            return min(30.0, 1.0 + self.dist_transfer() / 1.4)
        if action.kind == A.GOTO_VANTAGE:
            return min(30.0, 1.0 + self.dist_vantage() / 1.4)
        if action.kind == A.PICK:
            base = 1.2 + self.dist_transfer() / 1.4
            return min(30.0, base + (1.0 if action.item == "stone" else 0.0))
        if action.kind == A.PLACE_TOWER:
            base = 2.0 + self.dist_tower(action.tower) / 1.4
            return min(30.0, base + (2.0 if TOWER_META[action.tower]["level"]
                                    == "L2" else 0.0))
        if action.kind == A.OBSERVE_TOP:
            return min(30.0, 2.5 + self.dist_tower(action.tower) / 1.4)
        if action.kind == A.LOOK_TOP:
            return 1.8
        if action.kind == A.OBSERVE_TRANSFER:
            return min(30.0, 2.0 + self.dist_transfer() / 1.4)
        if action.kind == A.LOOK_TRANSFER:
            return 1.5
        if action.kind == A.FLIP_TOP:
            return min(30.0, 4.0 + self.dist_tower(action.tower) / 1.4)
        if action.kind == A.RETURN_TOP:
            return 7.0
        if action.kind == A.DELIVER_STONE:
            return 8.0
        return 2.0

    # ------------------------------------------------------------ 合法性
    def legal_actions(self):
        out = [A.Action(A.GOTO_TRANSFER), A.Action(A.GOTO_VANTAGE),
               A.Action(A.HOLD)]
        if self.carried == "stone":
            return [A.Action(A.DELIVER_STONE)]
        if self.carried in ("base", "mid"):
            # 0.35 m 方块既能当塔基也能当中段：手里拿的是“一块方块”，
            # 放到哪一层由目标塔当前结构决定。
            for tid in TOWER_IDS:
                tower = self.towers[tid]
                need = self.known_next_tier(tower)
                if (self.red_can_use(tid) and tower.body_known
                        and need in ("base", "mid")):
                    out.append(A.Action(A.PLACE_TOWER, tid, need))
            return self._dedup(out)
        if self.carried == "top":
            places = []
            for tid in TOWER_IDS:
                tower = self.towers[tid]
                if (self.red_can_use(tid) and tower.body_known
                        and tower.top_known and not tower.seen_top
                        and tower.top_age <= 10.0
                        and self.known_next_tier(tower) == "top"):
                    places.append(A.Action(A.PLACE_TOWER, tid, "top"))
            out.extend(places)
            for tid in TOWER_IDS:
                tower = self.towers[tid]
                if (self.red_can_use(tid) and tower.top_known
                        and tower.seen_top and tower.seen_color == "blue"
                        and tower.color_age <= 18.0
                        and tower.flip_cd <= 0.0):
                    out.append(A.Action(A.FLIP_TOP, tid))
            if not places:
                out.append(A.Action(A.RETURN_TOP))
            return self._dedup(out)

        # 空手：取料 / 观察
        conf = self.transfer_confidence()
        visible = self.at_transfer or self.at_vantage
        if self.known["base"] > 0 and (visible or conf > 0.25):
            out.append(A.Action(A.PICK, item="base"))
        if self.known["top"] > 0 and (visible or conf > 0.25):
            out.append(A.Action(A.PICK, item="top"))
        if (self.law and self.known["stone"] > 0
                and (visible or conf > 0.25)):
            out.append(A.Action(A.PICK, item="stone"))

        for tid in TOWER_IDS:
            tower = self.towers[tid]
            need_look = (not tower.body_known or not tower.top_known
                         or (tower.seen_top and
                             (tower.seen_color is None or tower.color_age > 18.0)))
            if not need_look:
                continue
            out.append(A.Action(A.OBSERVE_TOP, tid))
            if self.dist_tower(tid) <= 5.5:
                out.append(A.Action(A.LOOK_TOP, tid))
        if self.dist_transfer() <= 3.0:
            out.append(A.Action(A.LOOK_TRANSFER))
        else:
            out.append(A.Action(A.OBSERVE_TRANSFER))
        return self._dedup(out)

    @staticmethod
    def _dedup(actions):
        seen = set()
        out = []
        for action in actions:
            key = (action.kind, action.tower, action.item)
            if key in seen:
                continue
            seen.add(key)
            out.append(action)
        return out

    # ------------------------------------------------------------ 执行
    def step(self, action):
        prev_red = self.red_score
        prev_law = self.law
        prev_stone = self.stone_delivered
        watched = None
        if action.kind in (A.OBSERVE_TOP, A.LOOK_TOP, A.GOTO_VANTAGE):
            watched = {tid: (t.top_known, t.seen_top, t.seen_color)
                       for tid, t in self.towers.items()}
        invalid = False
        dt = self.duration(action)

        if action.kind == A.GOTO_TRANSFER:
            self.pos = TRANSFER_XY
            self.level = "L1"
            self._observe_transfer()
        elif action.kind == A.GOTO_VANTAGE:
            self.pos = VANTAGE_XY
            self.level = "L1"
            self._observe_vantage()
        elif action.kind == A.PICK:
            self.pos = TRANSFER_XY
            self.level = "L1"
            self._observe_transfer()
            item = action.item
            if self.carried is None and self.transfer.get(item, 0) > 0 \
                    and (item != "stone" or self.law):
                self.transfer[item] -= 1
                self.carried = item
                self._observe_transfer()
            else:
                invalid = True
        elif action.kind == A.PLACE_TOWER:
            tid = action.tower
            tower = self.towers.get(tid)
            self.pos = (TOWER_META[tid]["x"], TOWER_META[tid]["y"])
            self.level = TOWER_META[tid]["level"]
            block_ok = (self.carried in ("base", "mid")
                        and action.item in ("base", "mid"))
            top_ok = (self.carried == "top" and action.item == "top")
            if (tower is not None and (block_ok or top_ok)
                    and self.red_can_use(tid) and tower.body_known
                    and self.known_next_tier(tower) == action.item):
                if action.item in ("base", "mid"):
                    tower.stack.append(action.item)
                    tower.known_stack.append(action.item)
                    # 刚放完块，红方在塔边，知道当前没有塔顶。
                    tower.known_top = None
                    tower.top_known = True
                    tower.seen_top = False
                    tower.seen_color = None
                    tower.top_age = 0.0
                    tower.color_age = 0.0
                elif action.item == "top" and len(tower.stack) == 2 \
                        and tower.top is None:
                    tower.top = "red"
                    tower.known_top = "red"
                    tower.top_known = True
                    tower.seen_top = True
                    tower.seen_color = "red"
                    tower.top_age = 0.0
                    tower.color_age = 0.0
                else:
                    invalid = True
                if not invalid:
                    self.red_score += POINTS[tower.level][action.item]
                    self.carried = None
            else:
                invalid = True
        elif action.kind == A.OBSERVE_TOP:
            tid = action.tower
            self.pos = (TOWER_META[tid]["x"], TOWER_META[tid]["y"])
            self.level = TOWER_META[tid]["level"]
            self._observe_tower(tid)
        elif action.kind == A.LOOK_TOP:
            tid = action.tower
            if self.dist_tower(tid) <= 5.5:
                self._observe_tower(tid)
            else:
                invalid = True
        elif action.kind == A.OBSERVE_TRANSFER:
            self.pos = TRANSFER_XY
            self.level = "L1"
            self._observe_transfer()
        elif action.kind == A.LOOK_TRANSFER:
            if self.dist_transfer() <= 3.0:
                self._observe_transfer()
            else:
                invalid = True
        elif action.kind == A.FLIP_TOP:
            tid = action.tower
            tower = self.towers.get(tid)
            self.pos = (TOWER_META[tid]["x"], TOWER_META[tid]["y"])
            self.level = TOWER_META[tid]["level"]
            if (tower is not None and self.red_can_use(tid)
                    and tower.top == "blue" and tower.flip_cd <= 0.0):
                tower.top = "red"
                tower.known_top = "red"
                tower.top_known = True
                tower.seen_top = True
                tower.seen_color = "red"
                tower.top_age = 0.0
                tower.color_age = 0.0
                tower.flip_cd = 10.0
                self.red_score += POINTS[tower.level]["top"]
            else:
                invalid = True
        elif action.kind == A.RETURN_TOP:
            if self.carried == "top":
                self.carried = None
                self.pos = TRANSFER_XY
                self.level = "L1"
                self._observe_transfer()
            else:
                invalid = True
        elif action.kind == A.DELIVER_STONE:
            if self.carried == "stone":
                self.red_score += STONE_POINTS
                self.carried = None
                self.stone_delivered = True
            else:
                invalid = True
        elif action.kind == A.HOLD:
            pass

        self._advance_world(dt)
        self.steps += 1
        if invalid:
            self.invalid += 1

        info_gain = 0.0
        if watched is not None:
            for tid, prev in watched.items():
                info_gain += _info_gain_reward(prev, self.towers[tid])
            info_gain = min(INFO_REWARD_CAP, info_gain)

        # 低置信信念按步累计小额罚款，单局封顶。
        conf_penalty = 0.0
        low = self.low_confidence_count()
        if low:
            room = max(0.0, CONF_PENALTY_CAP + self.conf_penalty_total)
            conf_penalty = min(CONF_PENALTY_PER * low, room)
            self.conf_penalty_total -= conf_penalty

        reward = (
            0.01 * (self.red_score - prev_red)
            + 0.20 * (int(self.law) - int(prev_law))
            + 0.10 * (int(self.stone_delivered) - int(prev_stone))
            - 0.004
            + info_gain
            - conf_penalty
        )
        if invalid:
            reward -= 0.5
        if self.done:
            # 蓝方塔基/中段 BR 无法干预，不罚；只结算塔顶分和送石分。
            reward += 0.01 * (self.red_score
                              - self.blue_top_score
                              - self.blue_stone_score)
        return self.state(), float(reward), self.done, {
            "invalid": invalid,
            "action": action.describe(),
        }
