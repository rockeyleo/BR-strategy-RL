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
from ..layout import BLOCK, LEVEL_Z, TOP
from . import actions as A
from .blue_adapter import ScriptedBlue
from .fast_env_const import (
    BLUE_PRIVATE, BR_START, BR_START_LEVEL, DEFAULT_HORIZON,
    PUBLIC_L1, TOWER_IDS,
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

# 记分表（附录 2）拆项：建塔分按 8.1.3 计入 red_score，
# 塔基/中段另有 5 分搬运分，五色石 255 = 250 放置 + 5 搬运。
REWARD_SCALE = 0.01
TRANSPORT_POINTS = 5             # 每个塔基/中段运到建塔处
STONE_TRANSPORT_POINTS = 5       # 五色石的搬运分

# “做正确的事情”的过程奖励（只塑形，不改变 red_score）。
PICK_REWARD = 0.02               # 从交接区成功取到塔基/塔顶
PICK_STONE_REWARD = 0.05         # 成功取到五色石
FIRST_L1_BONUS = 0.10            # 第一次进入 L1

# 非法动作惩罚：连续非法时逐次加重，成功动作后清零。
INVALID_PENALTY_BASE = 0.2
INVALID_PENALTY_STEP = 0.2

# 动作成功率（与 decision.py utility 里的 success_probability 对齐）。
PLACE_SUCCESS_L1 = 0.92
PLACE_SUCCESS_L2 = 0.78
FLIP_SUCCESS = 0.82
OBSERVE_SUCCESS = 0.86
PICK_SUCCESS = 0.96
PICK_STONE_SUCCESS = 0.92
DELIVER_SUCCESS = 0.96
INVALID_PENALTY_CAP = 1.0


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
        self.stone_gone = False        # 五色石已被任意一方取走/送出
        self.invalid = 0
        self.invalid_streak = 0
        self.steps = 0
        self.conf_penalty_total = 0.0
        self.red_transport_score = 0   # 记分表里的搬运分（只进奖励，不进 red_score）
        self.ever_l1 = False

        self.carried = None          # None/base/mid/top/stone
        self.pos = BR_START
        self.level = BR_START_LEVEL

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
        # 与 Gazebo 一样：开局还没有看过交接区，known 保持 0。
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

    def look_blocked(self, tid):
        """近似 Gazebo 的彩色相机视线遮挡：更近的塔体挡住目标塔顶。

        从当前相机高度到目标塔顶做 3D 线段，任何位于连线附近、且顶部
        高于该线段的其他塔体都视为遮挡。与 llc._color_occluders 的
        几何判断保持一致，但不建 FOV/朝向（云台会转向目标）。
        """
        target = self.towers.get(tid)
        meta = TOWER_META.get(tid)
        if target is None or meta is None:
            return True
        px, py = self.pos
        tx, ty = meta["x"], meta["y"]
        dx, dy = tx - px, ty - py
        span = dx * dx + dy * dy
        if span < 1e-9:
            return False
        cam_z = LEVEL_Z.get(self.level, 0.0) + 0.55
        tz = LEVEL_Z[meta["level"]] + BLOCK * len(target.stack)
        if target.top is not None:
            tz += TOP
        for other_id, other in self.towers.items():
            if other_id == tid:
                continue
            ometa = TOWER_META[other_id]
            ox, oy = ometa["x"], ometa["y"]
            u = ((ox - px) * dx + (oy - py) * dy) / span
            if not (0.05 < u < 0.95):
                continue
            cx, cy = px + u * dx, py + u * dy
            if math.hypot(ox - cx, oy - cy) > 0.32:
                continue
            other_top = LEVEL_Z[ometa["level"]] + BLOCK * len(other.stack)
            if other.top is not None:
                other_top += TOP
            sight_z = cam_z + (tz - cam_z) * u
            if other_top > sight_z + 0.02:
                return True
        return False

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

        occupied = self.transfer["base"] + self.transfer["top"]
        # 与 tr_actor 一致：有“两层、缺顶”的塔先补 top 封顶；否则还缺
        # 塔基/中段就补 blocks；都不缺才补 top。
        need_top = any(
            self.red_can_use(tid) and len(t.stack) == 2 and t.top is None
            for tid, t in self.towers.items())
        need_blocks = any(
            self.red_can_use(tid) and len(t.stack) < 2
            for tid, t in self.towers.items())
        supply = "top" if need_top else ("base" if need_blocks else "top")
        for event_t, item, count in self.tr.due(self.t, supply):
            # 与 Gazebo 的 TR.free_slot 一致：已有一件物料、且 BR 不在
            # 交接区附近时，TR 不再占用第二个摞位。
            if occupied >= 1 and self.dist_transfer() > 1.3:
                self.tr.events.insert(0, [self.t + 2.0, item, count])
                continue
            space = 4 - self.transfer["base"] if item == "base" \
                else 2 - self.transfer["top"]
            if space <= 0:
                self.tr.events.insert(0, [self.t + 2.0, item, count])
                continue
            add = min(int(count), int(space))
            self.transfer[item] += add
            occupied += add

        if self.law:
            if self.tr.stone_at is None:
                self.tr.schedule_stone(self.t)
            if (not self.stone_gone and not self.stone_spawned
                    and not self.stone_delivered
                    and self.tr.stone_due(self.t)):
                if self.transfer["stone"] < 1:
                    self.transfer["stone"] = 1
                    self.stone_spawned = True
                    # 石球一旦被红方 TR 送到交接区，蓝方就抢不到了。
                    self.stone_gone = True

        guard = 0
        while self.blue.due(self.t) and guard < 24:
            self.blue.step(self)
            guard += 1

        self._update_law()
        self.transfer_visible = self.at_transfer or self.at_vantage
        # 170° 存在性传感器：5.5 m 内的塔体层数与塔顶存在性被动刷新，
        # 颜色仍必须靠 LOOK_AT_TOP/OBSERVE_TOP 的彩色相机。没有这一层，
        # 智能体拿块后永远看不到可放的空塔，会退化成一直 HOLD。
        for tid in TOWER_IDS:
            if self.dist_tower(tid) <= 5.5:
                self._observe_tower(tid, presence_only=True)
        # 与 Gazebo 的“到站强制扫描”一致：在交接站位、或 L1 上落在
        # 存在性视野（5.5 m）内时，每步被动刷新库存。
        if self.level == "L1" and self.dist_transfer() <= 5.5:
            self._observe_transfer()
        if self.t >= self.horizon:
            self.t = self.horizon
            self.done = True

    # ------------------------------------------------------------ 动作耗时
    # 常数按 Gazebo headless 对局（heuristic backend，seed 410001）实测：
    # 首趟上 L1 ≈9.5s，PICK ≈1.25s，PLACE L1 3.0~5.3s，LOOK_AT_TOP 2.0s，
    # FLIP 4.5~6.5s，DELIVER_STONE 4.0s，HOLD 2~5s。
    # 移动按 1.6 m/s 折算（LLC 上限），起步/对位损耗已计入各动作的固定项。
    def duration(self, action):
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
        if action.kind == A.OBSERVE_TRANSFER:
            return min(30.0, 2.5 + self.dist_transfer() / 1.6)
        if action.kind == A.LOOK_TRANSFER:
            return 2.5
        if action.kind == A.FLIP_TOP:
            base = 3.5 + self.dist_tower(action.tower) / 1.6
            return min(35.0, base + (1.0 if self.carried == "top" else 0.0))
        if action.kind == A.RETURN_TOP:
            return min(60.0, 1.0 + self.dist_transfer() / 1.6 + 12.0)
        if action.kind == A.DELIVER_STONE:
            return 4.0
        return 2.0

    # ------------------------------------------------------------ 合法性
    def legal_actions(self):
        # 与 decision.py 的硬规则一致：还没上过 L1 时只允许沿坡道上 L1。
        if not self.ever_l1:
            return [A.Action(A.GOTO_TRANSFER)]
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

        # 空手：取料 / 翻顶 / 观察
        # 与 decision.py 一致：只有交接区当前可见（到站或 L1 视野内）才发 PICK，
        # 不能凭过期置信度从远处“隔空取料”。
        visible = self.level == "L1" and self.dist_transfer() <= 5.5
        if self.known["base"] > 0 and visible:
            out.append(A.Action(A.PICK, item="base"))
        if self.known["top"] > 0 and visible:
            out.append(A.Action(A.PICK, item="top"))
        if self.law and self.known["stone"] > 0 and visible:
            out.append(A.Action(A.PICK, item="stone"))

        # 空手也可以翻顶（decision.py 就是这么生成的）；不建模会让 value
        # 后端在真实对局里对没训练过的“空手翻顶”候选给出随机 Q 值。
        for tid in TOWER_IDS:
            tower = self.towers[tid]
            if (self.red_can_use(tid) and tower.top_known
                    and tower.seen_top and tower.seen_color == "blue"
                    and tower.color_age <= 18.0 and tower.flip_cd <= 0.0):
                out.append(A.Action(A.FLIP_TOP, tid))

        for tid in TOWER_IDS:
            tower = self.towers[tid]
            need_look = (not tower.body_known or not tower.top_known
                         or (tower.seen_top and
                             (tower.seen_color is None or tower.color_age > 18.0)))
            if not need_look:
                continue
            # 与决策层一致：只对“可见 / 相机可达 / 终局敌方塔”生成观察。
            scannable = (tower.body_known
                         or (self.dist_tower(tid) <= 5.0
                             and not self.look_blocked(tid))
                         or (self.horizon - self.t < 20
                             and tower.top == "blue"))
            if scannable:
                out.append(A.Action(A.OBSERVE_TOP, tid))
            if self.dist_tower(tid) <= 5.0 and not self.look_blocked(tid):
                out.append(A.Action(A.LOOK_TOP, tid))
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
        prev_law = self.law
        prev_stone = self.stone_delivered
        score_gain = 0.0             # 本步按记分表累计的得分项（含搬运分）
        score_events = []            # 逐项记录，便于日志核查
        pick_bonus = 0.0             # 成功取料的塑形奖励
        first_l1 = False             # 本步是否第一次进入 L1
        watched = None
        if action.kind in (A.OBSERVE_TOP, A.LOOK_TOP, A.GOTO_VANTAGE):
            watched = {tid: (t.top_known, t.seen_top, t.seen_color)
                       for tid, t in self.towers.items()}
        invalid = False
        failed = False
        dt = self.duration(action)

        if action.kind == A.GOTO_TRANSFER:
            self.pos = TRANSFER_XY
            self.level = "L1"
            # 库存由 _advance_world 在交接区视野内被动刷新（同 Gazebo）。
        elif action.kind == A.GOTO_VANTAGE:
            self.pos = VANTAGE_XY
            self.level = "L1"
            # 与 Gazebo 对齐：到观察点只是移动，塔况必须另行 SCAN/OBSERVE。
        elif action.kind == A.PICK:
            self.pos = TRANSFER_XY
            self.level = "L1"
            self._observe_transfer()
            item = action.item
            if self.carried is None and self.transfer.get(item, 0) > 0 \
                    and (item != "stone" or self.law):
                p = PICK_STONE_SUCCESS if item == "stone" else PICK_SUCCESS
                if self.rng.random() > p:
                    failed = True
                else:
                    self.transfer[item] -= 1
                    self.carried = item
                    pick_bonus = (PICK_STONE_REWARD if item == "stone"
                                  else PICK_REWARD)
                    score_events.append((f"pick_{item}", 0.0))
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
                # 候选按红方信念生成，执行按真实结构裁决：蓝方在决策后
                # 补了这一层时，Gazebo 的 _place 会拒绝（place_occupied），
                # 块仍留在夹爪里。
                if self.next_tier(tower) != action.item:
                    failed = True
                    success = 1.0
                    skip = True
                else:
                    success = (PLACE_SUCCESS_L1 if tower.level == "L1"
                               else PLACE_SUCCESS_L2)
                    skip = False
                if not skip and self.rng.random() > success:
                    failed = True
                elif not skip and action.item in ("base", "mid"):
                    tower.stack.append(action.item)
                    tower.known_stack.append(action.item)
                    # 刚放完块，红方在塔边，知道当前没有塔顶。
                    tower.known_top = None
                    tower.top_known = True
                    tower.seen_top = False
                    tower.seen_color = None
                    tower.top_age = 0.0
                    tower.color_age = 0.0
                elif not skip and action.item == "top" and len(tower.stack) == 2 \
                        and tower.top is None:
                    tower.top = "red"
                    tower.known_top = "red"
                    tower.top_known = True
                    tower.seen_top = True
                    tower.seen_color = "red"
                    tower.top_age = 0.0
                    tower.color_age = 0.0
                elif not skip:
                    invalid = True
                if not invalid and not failed:
                    build = POINTS[tower.level][action.item]
                    self.red_score += build
                    score_gain += build
                    score_events.append(
                        (f"build_{action.item}_{tower.level}", build))
                    if action.item in ("base", "mid"):
                        # 记分表把塔基/中段的搬运分单列（+5/个）。
                        score_gain += TRANSPORT_POINTS
                        self.red_transport_score += TRANSPORT_POINTS
                        score_events.append((f"transport_{action.item}",
                                             TRANSPORT_POINTS))
                    self.carried = None
            else:
                invalid = True
        elif action.kind == A.OBSERVE_TOP:
            tid = action.tower
            self.pos = (TOWER_META[tid]["x"], TOWER_META[tid]["y"])
            self.level = TOWER_META[tid]["level"]
            if self.rng.random() <= OBSERVE_SUCCESS:
                self._observe_tower(tid)
            else:
                failed = True
        elif action.kind == A.LOOK_TOP:
            tid = action.tower
            if self.dist_tower(tid) > 5.0:
                invalid = True
            elif self.look_blocked(tid):
                failed = True
            elif self.rng.random() <= OBSERVE_SUCCESS:
                self._observe_tower(tid)
            else:
                failed = True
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
            if tower is not None and self.red_can_use(tid):
                if tower.top == "red":
                    # 信念过期：实际已经是红面。llc._flip_top 直接返回
                    # 成功、不动塔顶也不计分，只损失移动时间。
                    pass
                elif tower.top == "blue" and tower.flip_cd <= 0.0:
                    if self.rng.random() > FLIP_SUCCESS:
                        failed = True
                        tower.flip_cd = 6.0
                    else:
                        tower.top = "red"
                        tower.known_top = "red"
                        tower.top_known = True
                        tower.seen_top = True
                        tower.seen_color = "red"
                        tower.top_age = 0.0
                        tower.color_age = 0.0
                        tower.flip_cd = 10.0
                        # Gazebo 实测：翻顶不计分（llc._place(award_points=False)，
                        # 蓝方 attack_flip 也不加 self.score）。翻顶的价值只在于
                        # 抢回塔顶归属/保护法，而不是即时得分。
                        score_events.append(("flip_top_no_points", 0.0))
                else:
                    # 塔上没有可翻的顶（flip_no_top）。
                    failed = True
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
                if self.rng.random() > DELIVER_SUCCESS:
                    failed = True
                else:
                    self.red_score += STONE_POINTS
                    stone_pts = STONE_POINTS + STONE_TRANSPORT_POINTS
                    score_gain += stone_pts
                    self.red_transport_score += STONE_TRANSPORT_POINTS
                    score_events.append(("deliver_stone", STONE_POINTS))
                    score_events.append(
                        ("transport_stone", STONE_TRANSPORT_POINTS))
                    self.carried = None
                    self.stone_delivered = True
                    self.stone_gone = True
                    # llc._deliver_stone 会把车开到中央基座西侧（-0.80, 0）
                    # 的 L2 位置递交；不更新位置的话，训练里“送完石还在
                    # 交接区”，实机却要从 L2 中央跑回交接区，会学出送石后
                    # 原地 HOLD 的坏策略。
                    self.pos = (-0.80, 0.0)
                    self.level = "L2"
            else:
                invalid = True
        elif action.kind == A.HOLD:
            pass

        if (not self.ever_l1
                and action.kind in (A.GOTO_TRANSFER, A.GOTO_VANTAGE, A.PICK)):
            self.ever_l1 = True
            first_l1 = True

        self._advance_world(dt)
        self.steps += 1
        if invalid:
            self.invalid += 1
            self.invalid_streak += 1
            invalid_penalty = min(
                INVALID_PENALTY_CAP,
                INVALID_PENALTY_BASE
                + INVALID_PENALTY_STEP * (self.invalid_streak - 1))
        else:
            self.invalid_streak = 0
            invalid_penalty = 0.0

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
            REWARD_SCALE * score_gain
            + 0.20 * (int(self.law) - int(prev_law))
            + 0.10 * (int(self.stone_delivered) - int(prev_stone))
            # 时间成本按**实际耗时**计费，而不是每步固定。否则 HOLD 5 s
            # 与 GOTO 10 s 代价相同，策略会学成“原地等料最划算”，在
            # Gazebo 里整局多次 5 s HOLD（实测 VALUE 35 次）拖垮节奏。
            - 0.004 * dt
            + info_gain
            - conf_penalty
            + pick_bonus
            + (FIRST_L1_BONUS if first_l1 else 0.0)
            - invalid_penalty
        )
        if self.done:
            # 终局按记分表结算红方总分（含搬运分），再扣蓝方可干预失分。
            reward += REWARD_SCALE * (self.red_score + self.red_transport_score
                                      - self.blue_top_score
                                      - self.blue_stone_score)
        return self.state(), float(reward), self.done, {
            "invalid": invalid,
            "failed": failed,
            "invalid_penalty": invalid_penalty,
            "score_events": score_events,
            "first_l1": first_l1,
            "action": action.describe(),
        }
