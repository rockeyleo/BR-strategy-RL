#!/usr/bin/env python3
"""Seed-driven blue opponent for adversarial BR/TR evaluation.

蓝方与红方遵守同一套规则：
  · 地面 <-> L1 只走坡道，不使用阶梯；
  · 塔基/中段成对拿、成对放；塔顶单独取放，且蓝面朝上；
  · 物料只能由 TR 经传递区交给 BR，再由 BR 放到塔上；
  · 已经放到塔上的方块不再搬动。

运动学仿真里所有物料都由 set_pose 驱动，所以“正常传递”指的是：
TR 开到释放位 -> 夹爪把料降到暂存位并松手 -> BR 开到接料位 ->
BR 伸爪取走。每一步都按 0.05 s 的位姿插值，回放里能看到完整轨迹，
不会出现物料在两个机器人之间瞬移。
"""

import json
import math
import random
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from . import layout as L
from .blue_planner import BluePlanner
from .blue_profile import load_profile, load_profile_file, profile_summary
from .gzutil import GzBridge
from .motion import actor_path_conflict, plan_route, set_dynamic_props
from .scoring import POINTS

# 载物中心相对车体中心的高度（第一块），同车第二块再抬高一个塔块。
TR_CARRY_BASE = 0.58
BR_CARRY_BASE = 0.55
# 传递暂存位：TR 从释放点把料放下，TR 退回地面后 BR 再到接料位取走。
# 两台车不会同时进入传递区，物料不是瞬移。
BLUE_STAGE = (3.55, -1.35)
# 蓝方 BR 的临时放料位：只在“天空块暂时无处可放”时使用。位置在 BR
# 车头右侧，不在 TR→BR 的传递线上，也不挡 A*。
BLUE_PARK = (2.95, -0.95)
STAGE_Z0 = L.LEVEL_Z["L1"] + L.BLOCK_HALF
# TR 在暂存位北侧的释放点：车头朝南，夹爪正对暂存位。
TR_RELEASE = (3.50, -0.85)
TR_RELEASE_YAW = -math.pi / 2.0
# TR 卸料后的等待点：回到坡道北端地面，既让开传递区，也顺路去仓库取下一趟。
TR_HOLD = (3.50, 3.10)
TR_HOLD_YAW = math.pi / 2.0
# BR 从坡道/东侧进入接料位前先绕到平台西北角，避免从传递区料堆上压过去。
BR_APPROACH = (2.62, -0.80)
# BR 接料位（沿用原布局）与接球位（与 TR 夹爪重合，直接交接）。
BR_STAGE_STAND = L.BLUE_BR_TRANSFER_STAND
BR_STONE_STAND = (2.98, -1.37)
BR_STONE_STAND_YAW = 0.0
# 放置前的合法层高容差
LAYER_TOL = 0.11


def _yaw_from_pose(p):
    return math.atan2(
        2.0 * (p[6] * p[5] + p[3] * p[4]),
        1.0 - 2.0 * (p[4] * p[4] + p[5] * p[5]))


def _r33(p):
    return 1.0 - 2.0 * (p[3] * p[3] + p[4] * p[4])


def _roll_from_pose(p):
    """从四元数还原“绕车头 x 轴的滚转角”，用于取料时的起始朝向。"""
    yaw = _yaw_from_pose(p)
    s = math.hypot(p[3], p[4])
    if s < 1e-6:
        return 0.0
    sign = 1.0 if (p[3] * math.cos(yaw / 2.0)
                   + p[4] * math.sin(yaw / 2.0)) >= 0.0 else -1.0
    return sign * 2.0 * math.asin(min(1.0, s))


class BlueTeam(Node):
    def __init__(self):
        super().__init__("blue_team")
        self.declare_parameter("world", "br_arena")
        self.declare_parameter("seed", -1)
        self.declare_parameter("attack_bias", 99.0)
        self.declare_parameter("performance_min", 0.60)
        self.declare_parameter("performance_max", 1.50)
        # 规则规定地面到 L1 只能走坡道；默认关闭阶梯，仅保留参数做对照实验。
        self.declare_parameter("stairs_probability", 0.0)
        # profile 只描述战略偏好/能力/调度旋钮；时间线由 BluePlanner 在线生成。
        self.declare_parameter("profile", "")
        self.declare_parameter("profile_file", "")
        self.declare_parameter("horizon", 180.0)

        seed = int(self.get_parameter("seed").value)
        if seed < 0:
            seed = random.SystemRandom().randrange(1 << 30)
        self.seed = seed
        self.rng = random.Random(seed)
        self.world = self.get_parameter("world").value
        self.gz = GzBridge(self.world)
        self._wall_t0 = time.time()

        lo = float(self.get_parameter("performance_min").value)
        hi = float(self.get_parameter("performance_max").value)
        # 一支队伍的整体强度：三项性能共享同一个 strength（带少量抖动），
        # 这样每局是“弱队 / 中游队 / 强队”，而不是三项互相抵消成均值。
        strength = self.rng.uniform(lo, hi)
        self.tr_perf = strength * self.rng.uniform(0.94, 1.06)
        self.br_perf = strength * self.rng.uniform(0.94, 1.06)
        self.place_perf = strength * self.rng.uniform(0.94, 1.06)
        bias = float(self.get_parameter("attack_bias").value)
        self.attack_bias = (self.rng.uniform(-1.0, 1.0)
                            if bias > 1.0 else max(-1.0, min(1.0, bias)))
        # 弱队失误更多：强度 0.45 约 9%，1.75 约 2%。
        self.execution_error = max(0.01, min(0.20,
            0.115 - 0.055 * strength + self.rng.uniform(-0.01, 0.01)))
        stairs_probability = max(0.0, min(
            1.0, float(self.get_parameter("stairs_probability").value)))
        self.stairs_enabled = self.rng.random() < stairs_probability

        profile_raw = str(self.get_parameter("profile").value or "")
        profile_file = str(self.get_parameter("profile_file").value or "")
        try:
            if profile_file:
                self.profile, self.profile_key = load_profile_file(
                    profile_file)
            else:
                self.profile, self.profile_key = load_profile(profile_raw)
        except (OSError, ValueError) as exc:
            self.get_logger().warn(
                "BLUE profile 无效，回退 balanced_L2：%s" % exc)
            self.profile, self.profile_key = load_profile("balanced_L2")
        # 旧参数 attack_bias 仍然按种子决定“执行攻击的果断程度”，
        # profile 只给基础倾向，两者相乘后作为翻顶/抢顶的有效权重。
        self.attack_skill = max(
            0.0, min(1.0, (self.attack_bias + 1.0) / 2.0))
        self.horizon = max(20.0, float(self.get_parameter("horizon").value))
        self.phase = "SUPPLY"
        self.protection_ever = False
        self.stone_lost = False
        self.staged = []
        self.plan_seq = 0
        # 一局内的调度/超时全部使用仿真时间（见 _now），与对局按仿真
        # 时间 180 s 截断保持一致；起点记为 0。
        self.t0 = 0.0

        self.lock = threading.Lock()
        self.tr_pos = [L.BLUE_TR_SPAWN["x"], L.BLUE_TR_SPAWN["y"], 0.18]
        self.br_pos = [L.BLUE_BR_SPAWN["x"], L.BLUE_BR_SPAWN["y"], 0.02]
        self.tr_yaw = L.BLUE_TR_SPAWN["yaw"]
        self.br_yaw = L.BLUE_BR_SPAWN["yaw"]
        # 载物：[(模型名, roll)]，列表的第 0 项在最下面，可叠两块。
        self.tr_carry = []
        self.br_carry = []
        self.tr_target = None
        self.br_target = None
        # 过渡中的物料用显式世界位姿表示（取放/传递插值）。
        self.tr_anim = []
        self.br_anim = []
        self.tr_held = []
        self.br_held = []
        self.used = set()
        self.score = 0
        self.stone_due = None
        self.stone_done = False
        self.protection_since = None
        self.unreachable_until = {}
        self.place_fail = {}
        self.pub_pose = self.create_publisher(String, "/sim/desired_pose", 50)
        self.pub_progress = self.create_publisher(String, "/blue/progress", 10)

        self.get_logger().info("BLUE_CONFIG " + json.dumps({
            "seed": self.seed,
            "tr_performance": round(self.tr_perf, 4),
            "br_performance": round(self.br_perf, 4),
            "place_performance": round(self.place_perf, 4),
            "attack_bias": round(self.attack_bias, 4),
            "attack_skill": round(self.attack_skill, 4),
            "execution_error": round(self.execution_error, 4),
            "stairs_probability": round(stairs_probability, 4),
            "stairs_enabled": self.stairs_enabled,
            "profile_key": self.profile_key,
            "profile": profile_summary(self.profile),
        }, ensure_ascii=False))
        self.planner = BluePlanner(self)
        threading.Thread(target=self._pose_loop, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------------------------------------------------------------- pose
    def _now(self):
        """统一的计时基准：优先仿真时间，未就绪时退回本进程墙钟。"""
        st = self.gz.sim_time()
        if st is not None:
            return st
        return time.time() - self._wall_t0

    def _items(self):
        with self.lock:
            tr = list(self.tr_pos)
            br = list(self.br_pos)
            tr_yaw = self.tr_yaw
            br_yaw = self.br_yaw
            tr_carry = list(self.tr_carry)
            br_carry = list(self.br_carry)
            tr_anim = [list(v) for v in self.tr_anim]
            br_anim = [list(v) for v in self.br_anim]
            tr_held = [list(v) for v in self.tr_held]
            br_held = [list(v) for v in self.br_held]
            staged = [list(v) for v in self.staged]
        items = [
            ["blue_tr", round(tr[0], 4), round(tr[1], 4), round(tr[2], 4),
             round(tr_yaw, 4), 0.0],
            ["blue_br", round(br[0], 4), round(br[1], 4), round(br[2], 4),
             round(br_yaw, 4), 0.0],
        ]
        for k, (name, roll) in enumerate(tr_carry):
            items.append([
                name,
                round(tr[0] + math.cos(tr_yaw) * L.TR_FRONT_REACH, 4),
                round(tr[1] + math.sin(tr_yaw) * L.TR_FRONT_REACH, 4),
                round(tr[2] + TR_CARRY_BASE + k * L.BLOCK, 4),
                round(tr_yaw, 4), roll])
        for k, (name, roll) in enumerate(br_carry):
            items.append([
                name,
                round(br[0] + math.cos(br_yaw) * L.BR_FRONT_REACH, 4),
                round(br[1] + math.sin(br_yaw) * L.BR_FRONT_REACH, 4),
                round(br[2] + BR_CARRY_BASE + k * L.BLOCK, 4),
                round(br_yaw, 4), roll])
        items.extend(tr_anim)
        items.extend(br_anim)
        items.extend(tr_held)
        items.extend(br_held)
        items.extend(staged)
        return items

    def _pose_loop(self):
        while rclpy.ok():
            try:
                self.pub_pose.publish(String(data=json.dumps({
                    "robot": "blue_team", "seq": int(time.time() * 1000),
                    "items": self._items()}, ensure_ascii=False)))
            except Exception:
                if not rclpy.ok():
                    break
            time.sleep(0.04)

    def _event(self, kind, **data):
        payload = {"seed": self.seed, "kind": kind,
                   "sim_t": round(self._now() - self.t0, 2),
                   "score": self.score, **data}
        self.get_logger().info("BLUE_EVENT " + json.dumps(
            payload, ensure_ascii=False))
        self.pub_progress.publish(String(data=json.dumps(
            payload, ensure_ascii=False)))

    # ------------------------------------------------------------- motion
    @staticmethod
    def _root_z(level):
        return {"ground": 0.18, "L1": 0.78, "L2": 1.08}[level]

    @staticmethod
    def _br_root_z(level):
        return {"ground": 0.02, "L1": 0.62, "L2": 0.92}[level]

    def _refresh_blue_props(self, which):
        poses = self.gz.poses()
        claimed = self._claimed()
        boxes = {"ground": [], "L1": [], "L2": []}
        for name, p in poses.items():
            if name in claimed:
                continue
            # 机器人是移动实体，不能作为整条 A* 路线的硬障碍。双方在
            # 每一步使用 motion.actor_path_conflict 按固定优先级让行。
            if name in ("br_bot", "tr_actor", "blue_br", "blue_tr"):
                continue
            if not (L.is_game_block(name) or name == "stone_ball"):
                continue
            if (L.STORAGE_BLUE[0] - 0.15 <= p[0] <= L.STORAGE_BLUE[2] + 0.15
                    and L.STORAGE_BLUE[1] - 0.15 <= p[1]
                    <= L.STORAGE_BLUE[3] + 0.15):
                continue
            if (math.hypot(p[0] - BLUE_PARK[0], p[1] - BLUE_PARK[1]) < 0.45
                    or math.hypot(p[0] - BLUE_STAGE[0],
                                  p[1] - BLUE_STAGE[1]) < 0.45):
                continue
            lvl = L.level_from_z(p[2])
            half = (L.TOP_HALF if L.is_top_block(name)
                    else L.STONE_R if name == "stone_ball"
                    else L.BLOCK_HALF) + L.ROBOT_RADIUS + 0.03
            boxes[lvl].append((p[0] - half, p[1] - half,
                               p[0] + half, p[1] + half))
        if which == "tr":
            # 蓝方 TR 只能在地面/坡道，始终限制在本方半场。
            for lvl in boxes:
                boxes[lvl].append((-5.5, -5.5, 0.36, 5.5))
        else:
            # 蓝方 BR 在地面和 L1 只能在专属半场或公共区；L2 全公共，
            # 允许越过中线去翻红方 L2 塔顶。红方 L1 专属角的塔不能打。
            for lvl in ("ground", "L1"):
                boxes[lvl].append((-5.5, -5.5, 0.36, 5.5))
        set_dynamic_props(boxes)

    def _wait_for_actor_clear(self, which, proposed, level, timeout=8.0):
        started = None
        while rclpy.ok():
            # BlueTeam 的动作线程是串行的，蓝 TR/BR 不会同时运动；交接时
            # 的近距离接触是显式设计动作，不应被当成动态碰撞而死等。
            # 这里只需对并发运行的红方机器人让行。
            poses = {
                name: p for name, p in self.gz.poses().items()
                if name in ("br_bot", "tr_actor")}
            conflict = actor_path_conflict(
                poses, proposed, level,
                "blue_tr" if which == "tr" else "blue_br")
            if conflict is None:
                if started is not None:
                    self._event("collision_clear", robot=which,
                                waited=round(self._now() - started, 2))
                return True
            if started is None:
                started = self._now()
                self._event("collision_yield", robot=which,
                            other=conflict)
            if self._now() - started >= timeout:
                return False
            time.sleep(0.08)
        return False

    def _set_yaw(self, which, yaw):
        with self.lock:
            if which == "tr":
                self.tr_yaw = yaw
            else:
                self.br_yaw = yaw

    def _route_exists(self, which, x, y, level):
        with self.lock:
            sx, sy, sz = getattr(self, "%s_pos" % which)
        self._refresh_blue_props(which)
        return plan_route(
            (sx, sy, L.level_from_z(sz)), (x, y, level), team="blue",
            stairs=bool(which == "tr" and self.stairs_enabled)) is not None

    def _move_actor(self, which, x, y, level, yaw, perf):
        with self.lock:
            sx, sy, _sz = getattr(self, "%s_pos" % which)
        start_level = L.level_from_z(_sz)
        self._refresh_blue_props(which)
        route = plan_route(
            (sx, sy, start_level), (x, y, level), team="blue",
            stairs=bool(which == "tr" and self.stairs_enabled))
        if route is None:
            self.get_logger().warn(
                "BLUE no path %s: %.2f,%.2f,%s -> %.2f,%.2f,%s"
                % (which, sx, sy, start_level, x, y, level))
            return False
        if bool(which == "tr" and self.stairs_enabled) and any(
                abs(p[0] - L.STAIRS_BLUE["x"]) < 0.12
                and (abs(p[1] - L.STAIRS_BLUE["foot_y"]) < 0.20
                     or abs(p[1] - L.STAIRS_BLUE["top_y"]) < 0.20)
                for p in route):
            self._event("stairs_use", robot="blue_tr")
        reference_speed = 3.2 if which == "tr" else 1.33
        y0 = self.tr_yaw if which == "tr" else self.br_yaw
        dy = math.atan2(math.sin(yaw - y0), math.cos(yaw - y0))
        cur = [sx, sy, _sz]
        total_dist = max(0.05, sum(
            math.dist(cur, [wp[0], wp[1], wp[2]]) for wp in route))
        travelled = 0.0
        for wp in route:
            seg_dist = math.dist(cur, [wp[0], wp[1], wp[2]])
            duration = max(0.08, seg_dist
                           / max(0.5, reference_speed * perf))
            steps = max(2, int(math.ceil(duration / 0.05)))
            on_blue_lift = bool(
                abs(cur[1] - L.BLUE_L2_LIFT["y"]) < 0.06
                and abs(wp[1] - L.BLUE_L2_LIFT["y"]) < 0.06
                and abs(cur[0] - L.BLUE_L2_LIFT["x_lo"]) < 0.08
                and abs(wp[0] - L.BLUE_L2_LIFT["x_hi"]) < 0.08)
            on_blue_stairs = bool(
                abs(cur[0] - L.STAIRS_BLUE["x"]) < 0.08
                and abs(wp[0] - L.STAIRS_BLUE["x"]) < 0.08
                and abs(cur[1] - wp[1]) > 0.25
                and abs(wp[2] - cur[2]) >= 0.01)
            if on_blue_lift:
                # Blue BR's L2 mechanism only works nose-first westbound.
                self._set_yaw(which, math.pi)
                y0 = math.pi
                dy = 0.0
            elif on_blue_stairs:
                # The stair climb is a front-facing mechanism operation.
                stair_yaw = math.pi / 2.0 if wp[1] > cur[1] else -math.pi / 2.0
                self._set_yaw(which, stair_yaw)
                y0 = stair_yaw
                dy = 0.0
            for i in range(1, steps + 1):
                a = i / steps
                travelled += seg_dist / steps
                progress = min(1.0, travelled / total_dist)
                proposed = [
                    cur[0] + (wp[0] - cur[0]) * a,
                    cur[1] + (wp[1] - cur[1]) * a,
                    cur[2] + (wp[2] - cur[2]) * a,
                ]
                if not self._wait_for_actor_clear(
                        which, proposed, L.level_from_z(proposed[2])):
                    self._event("collision_blocked", robot=which)
                    return False
                with self.lock:
                    getattr(self, "%s_pos" % which)[:] = proposed
                    if which == "tr":
                        self.tr_yaw = y0 + dy * progress
                    else:
                        self.br_yaw = y0 + dy * progress
                time.sleep(duration / steps)
            cur = [wp[0], wp[1], wp[2]]
        with self.lock:
            if which == "tr":
                self.tr_yaw = yaw
            else:
                self.br_yaw = yaw
        return True

    # ------------------------------------------------------------- 物料位姿
    def _claimed(self):
        """当前正被机器人持有/正在插值的物料名。

        注意：不能把“曾经取过”的 used 也算进来，否则本队放上塔的方块
        会被观测层当成不存在，导致一直往同一座塔上继续叠放。
        """
        with self.lock:
            out = set()
            for lst in (self.tr_carry, self.br_carry):
                out.update(name for name, _roll in lst)
            for lst in (self.tr_anim, self.br_anim,
                        self.tr_held, self.br_held):
                out.update(v[0] for v in lst)
            out.update(v[0] for v in self.staged)
        return out

    def _unavailable(self):
        return set(self.used) | self._claimed()

    def _carry_pose(self, which, k, name, roll):
        with self.lock:
            p = list(self.tr_pos if which == "tr" else self.br_pos)
            yaw = self.tr_yaw if which == "tr" else self.br_yaw
        reach = L.TR_FRONT_REACH if which == "tr" else L.BR_FRONT_REACH
        base = TR_CARRY_BASE if which == "tr" else BR_CARRY_BASE
        return [name,
                p[0] + math.cos(yaw) * reach,
                p[1] + math.sin(yaw) * reach,
                p[2] + base + k * L.BLOCK,
                yaw, roll]

    def _animate(self, which, start, end, duration=0.45):
        """把一组方块从 start 位姿线性插值到 end（显式世界位姿）。"""
        steps = max(3, int(math.ceil(duration / 0.05)))
        for i in range(1, steps + 1):
            a = i / steps
            poses = []
            for s, e in zip(start, end):
                dyaw = math.atan2(math.sin(e[4] - s[4]),
                                  math.cos(e[4] - s[4]))
                droll = math.atan2(math.sin(e[5] - s[5]),
                                   math.cos(e[5] - s[5]))
                poses.append([
                    s[0],
                    round(s[1] + (e[1] - s[1]) * a, 4),
                    round(s[2] + (e[2] - s[2]) * a, 4),
                    round(s[3] + (e[3] - s[3]) * a, 4),
                    round(s[4] + dyaw * a, 4),
                    round(s[5] + droll * a, 4)])
            with self.lock:
                if which == "tr":
                    self.tr_anim = poses
                else:
                    self.br_anim = poses
            time.sleep(duration / steps)

    # ------------------------------------------------------------- helpers
    def _blue_tower_legal(self, t):
        return bool(t["level"] == "L2" or t["owner"] == "public"
                    or t["x"] > 0.0)

    def _tower_layers(self, t, poses=None):
        """按高度把塔位附近的方块归层，返回 (合法连续层数, 三层内容)。

        层 0/1 必须是塔基类方块（塔基、中段），层 2 必须是天空块。
        任何高度对不上、类型不对或同层重复的方块都不计入合法前缀，
        这样蓝方不会把塔基放到已满的塔上，也不会把天空块塞进中段。
        """
        poses = poses or self.gz.poses()
        mine = self._claimed()
        level = t["level"]
        bands = (L.BLOCK_HALF,
                 L.BLOCK + L.BLOCK_HALF,
                 2.0 * L.BLOCK + L.TOP_HALF)
        slots = [None, None, None]
        for name, p in poses.items():
            if name in mine or not L.is_game_block(name):
                continue
            if math.hypot(p[0] - t["x"], p[1] - t["y"]) > 0.32:
                continue
            dz = p[2] - L.LEVEL_Z[level]
            idx = None
            for i, off in enumerate(bands):
                if abs(dz - off) <= LAYER_TOL:
                    idx = i
                    break
            if idx is None:
                continue
            if slots[idx] is None:
                slots[idx] = (name,
                              "top" if L.is_top_block(name) else "base",
                              _r33(p))
        height = 0
        while height < 3 and slots[height] is not None:
            expect = "base" if height < 2 else "top"
            if slots[height][1] != expect:
                break
            height += 1
        return height, slots

    def _free_boxes(self, poses=None, count=2):
        """从本方储存区取最多 count 个塔基/中段，优先整摞减少取料时间。"""
        poses = poses or self.gz.poses()
        claimed = self._unavailable()
        stacks = {}
        for name, p in poses.items():
            if not name.startswith("base_blue_"):
                continue
            if name in claimed or p[2] > 0.75:
                continue
            prefix = name.rsplit("_", 1)[0]
            stacks.setdefault(prefix, []).append((p[2], name))
        groups = [sorted(v) for v in stacks.values() if len(v) == 2]
        singles = [v[0] for v in stacks.values() if len(v) == 1]
        self.rng.shuffle(groups)
        self.rng.shuffle(singles)
        names = []
        for group in groups:
            for _z, name in group:
                if len(names) >= count:
                    break
                names.append(name)
            if len(names) >= count:
                break
        for _z, name in singles:
            if len(names) >= count:
                break
            names.append(name)
        return names

    def _free_pair(self, poses=None):
        names = self._free_boxes(poses, 2)
        return names if len(names) == 2 else None

    def _free_tops(self, poses=None, count=1):
        """从地面第一公共区取最多 count 个天空块。"""
        poses = poses or self.gz.poses()
        claimed = self._unavailable()
        area = L.GROUND_FIRST_PUBLIC
        names = [
            name for name, p in poses.items()
            if L.is_top_block(name) and name not in claimed
            and p[2] < 0.45 and p[0] >= 0.20
            and abs(p[0] - area["x"]) <= area["size"] / 2.0 + 0.20
            and abs(p[1] - area["y"]) <= area["size"] / 2.0 + 0.20]
        self.rng.shuffle(names)
        return names[:max(0, int(count))]

    def _free_top(self, poses=None):
        names = self._free_tops(poses, 1)
        return names[0] if names else None

    def _move_tr_near_top(self, p):
        """把 TR 开到天空块旁边，车头正对料块（最近可达点优先）。"""
        candidates = []
        for distance in (0.52, 0.58, 0.66, 0.76, 0.86, 0.94):
            candidates.extend([
                (p[0] + distance, p[1], math.pi, distance),
                (p[0], p[1] - distance, math.pi / 2.0, distance),
                (p[0], p[1] + distance, -math.pi / 2.0, distance),
            ])
        with self.lock:
            sx, sy, _sz = self.tr_pos
        candidates = [
            c for c in candidates
            if L.ROBOT_RADIUS <= c[0] <= 5.15 and -5.15 <= c[1] <= 5.15]
        candidates.sort(key=lambda c: (
            abs(c[3] - L.TR_FRONT_REACH),
            math.hypot(c[0] - sx, c[1] - sy)))
        for cx, cy, face_yaw, _d in candidates:
            if self._move_actor("tr", cx, cy, "ground", face_yaw,
                                self.tr_perf):
                return True
        return False

    # ------------------------------------------------------------- 取料
    def _pick_items(self, target, boxes=0, tops=0):
        """按需取 boxes 个塔基/中段 + tops 个天空块；支持混合 trip。

        返回实际取到的物料名。即使中途失败，已取到的物料仍由 TR 持有，
        调度器会在下一步把它们送出去，不会凭空丢失。
        """
        if target is not None and self.unreachable_until.get(
                target["id"], 0.0) > self._now():
            return None
        poses = self.gz.poses()
        boxes = max(0, min(3, int(boxes)))
        tops = max(0, min(3, int(tops)))
        if boxes + tops <= 0 or boxes + tops > 3:
            return None
        box_names = self._free_boxes(poses, boxes) if boxes else []
        top_names = self._free_tops(poses, tops) if tops else []
        if len(box_names) < boxes or len(top_names) < tops:
            return None
        picked = []
        # 先取塔基/中段：储存区整摞抓取。
        if box_names:
            p = poses[box_names[0]]
            if not self._move_actor("tr", p[0] - 0.70, p[1], "ground",
                                    0.0, self.tr_perf):
                self._event("pick_unreachable", item=box_names[0],
                            target=(target["id"] if target else None))
                return None
            start = [[n, poses[n][0], poses[n][1], poses[n][2], 0.0, 0.0]
                     for n in box_names]
            end = [self._carry_pose("tr", k, n, 0.0)
                   for k, n in enumerate(box_names)]
            with self.lock:
                self.tr_anim = start
            self._animate("tr", start, end, 0.45)
            with self.lock:
                self.tr_anim = []
                self.tr_carry = [(n, 0.0) for n in box_names]
            picked.extend(box_names)
        # 再取天空块：每块单独靠近，保持蓝面朝上。
        for name in top_names:
            p = poses[name]
            if not self._move_tr_near_top(p):
                break
            start = [[name, p[0], p[1], p[2],
                      _yaw_from_pose(p), _roll_from_pose(p)]]
            with self.lock:
                idx = len(self.tr_carry)
                self.tr_anim = start
            end = [self._carry_pose("tr", idx, name, math.pi)]
            self._animate("tr", start, end, 0.45)
            with self.lock:
                self.tr_anim = []
                self.tr_carry.append((name, math.pi))
            picked.append(name)
        if not picked:
            return None
        with self.lock:
            if target is not None:
                self.tr_target = target["id"]
        for name in picked:
            self.used.add(name)
        self._event("tr_pick", item=picked[0],
                    target=(target["id"] if target else None),
                    need="mixed", boxes=len(box_names),
                    tops=len(top_names), count=len(picked))
        return picked

    def _pick_for(self, target, need):
        """兼容旧调用：pair=2 个塔基/中段，top=1 个天空块。"""
        return self._pick_items(
            target, boxes=2 if need == "pair" else 0,
            tops=0 if need == "pair" else 1)

    # ------------------------------------------------------------- 传递
    def _move_br_to_stage_stand(self):
        """BR 到接料位；从坡道/东侧来时先绕平台西北角，避开传递区料堆。"""
        with self.lock:
            bx, by, _ = self.br_pos
        if math.hypot(bx - BR_STAGE_STAND["x"],
                      by - BR_STAGE_STAND["y"]) < 0.20:
            return True
        if bx >= L.BLUE_TRANSFER_RECT[0] - 0.05:
            if not self._move_actor("br", BR_APPROACH[0], BR_APPROACH[1],
                                    "L1", math.pi, self.br_perf):
                return False
        return self._move_actor(
            "br", BR_STAGE_STAND["x"], BR_STAGE_STAND["y"], "L1",
            BR_STAGE_STAND["yaw"], self.br_perf)

    def _deliver_to_br(self, take=2):
        """BR 先就位，TR 再上料；TR 卸完先退回地面，BR 最后取料。

        take 由调度器按“目标缺哪一层”决定：PAIR/MID_TOP 取 2，TOP 取 1。
        TR 带 3 件而 BR 只能取 2 件时，第 3 件进入 staged 缓冲。
        """
        with self.lock:
            items = list(self.tr_carry)
            busy = bool(self.br_carry or self.br_anim or self.br_held)
            free_slots = max(0, 3 - len(self.staged))
            tx, ty, _ = self.tr_pos
        if not items or busy:
            return False
        take = max(0, min(int(take), 2, len(items)))
        if len(items) - take > free_slots:
            return False
        # 0) 上次中断可能把 TR 留在释放位：先退到地面等待点。
        if math.hypot(tx - TR_RELEASE[0], ty - TR_RELEASE[1]) < 0.45:
            if not self._move_actor("tr", TR_HOLD[0], TR_HOLD[1], "ground",
                                    TR_HOLD_YAW, self.tr_perf):
                return False
        # 1) BR 先到接料位：此时传递区还没有新料，不会压到物块。
        if take and not self._move_br_to_stage_stand():
            return False
        # 2) TR 再从坡道上到释放位。
        if not self._move_actor("tr", TR_RELEASE[0], TR_RELEASE[1], "L1",
                                TR_RELEASE_YAW, self.tr_perf):
            return False
        # 3) TR 卸料：BR 要取的放上层，缓冲的放下层，取走后不会悬空。
        with self.lock:
            base_idx = len(self.staged)
        total = len(items)

        def stage_z(k):
            if k < take:
                return STAGE_Z0 + (base_idx + (total - take) + k) * L.BLOCK
            return STAGE_Z0 + (base_idx + (k - take)) * L.BLOCK

        start = [self._carry_pose("tr", k, n, r)
                 for k, (n, r) in enumerate(items)]
        end = [[n, BLUE_STAGE[0], BLUE_STAGE[1], stage_z(k), 0.0, r]
               for k, (n, r) in enumerate(items)]
        with self.lock:
            self.tr_carry = []
            self.tr_anim = start
        self._animate("tr", start, end, 0.55)
        with self.lock:
            self.tr_anim = []
            self.tr_held = end
        time.sleep(0.15)
        with self.lock:
            self.tr_held = []
        # 4) TR 先离开平台，BR 再取料：两台车不会同时在传递区。
        self._move_actor("tr", TR_HOLD[0], TR_HOLD[1], "ground",
                         TR_HOLD_YAW, self.tr_perf)
        # 5) BR 只取这一趟需要的数量。
        if take:
            bend = [self._carry_pose("br", k, n, r)
                    for k, (n, r) in enumerate(items[:take])]
            with self.lock:
                self.br_anim = [list(e) for e in end[:take]]
            self._animate("br", end[:take], bend, 0.45)
            with self.lock:
                self.br_anim = []
                self.br_carry = list(items[:take])
                self.br_target = self.tr_target
                self.tr_target = None
        else:
            with self.lock:
                self.br_target = self.tr_target
                self.tr_target = None
        leftovers = [list(e) for e in end[take:]]
        with self.lock:
            self.staged.extend(leftovers)
        self._event("handover", item=items[0][0], count=take,
                    staged=len(leftovers))
        return True

    def _take_staged(self, names):
        """从传递区缓冲取指定物料（按名字），支持任意 ≤2 件组合。"""
        with self.lock:
            staged = [list(e) for e in self.staged]
            if self.br_carry or self.br_anim or self.br_held:
                return False
        wanted = list(names)
        by_name = {e[0]: e for e in staged}
        picked = [by_name[name] for name in wanted if name in by_name]
        if not picked or len(picked) > 2:
            return False
        if not self._move_br_to_stage_stand():
            return False
        bend = [self._carry_pose("br", k, e[0], e[5])
                for k, e in enumerate(picked)]
        with self.lock:
            self.br_anim = [list(e) for e in picked]
        self._animate("br", picked, bend, 0.45)
        with self.lock:
            self.br_anim = []
            self.br_carry = [(e[0], e[5]) for e in picked]
            self.staged = [e for e in self.staged
                           if e[0] not in set(wanted)]
        self._event("take_stage", count=len(picked),
                    item=picked[0][0])
        return True

    def _stage_carried(self):
        """BR 暂时无合法塔位时，把物料放回传递区缓冲，而不是场地表面。"""
        with self.lock:
            items = list(self.br_carry)
            free_slots = max(0, 3 - len(self.staged))
            base_idx = len(self.staged)
            if not items or self.br_anim or self.br_held:
                return False
            if len(items) > free_slots:
                return False
        if not self._move_br_to_stage_stand():
            return False
        start = [self._carry_pose("br", k, n, r)
                 for k, (n, r) in enumerate(items)]
        end = [[n, BLUE_STAGE[0], BLUE_STAGE[1],
                STAGE_Z0 + (base_idx + k) * L.BLOCK, 0.0, r]
               for k, (n, r) in enumerate(items)]
        with self.lock:
            self.br_carry = []
            self.br_anim = start
        self._animate("br", start, end, 0.45)
        with self.lock:
            self.br_anim = []
            self.staged.extend(end)
        self._event("stage_carried", count=len(items))
        return True

    def _handoff_stone(self):
        """五色石直接递到 BR 夹爪，不落地。"""
        with self.lock:
            items = list(self.tr_carry)
            busy = bool(self.br_carry or self.br_anim or self.br_held)
        if len(items) != 1 or busy:
            return False
        # BR 先到接球位，夹爪与 TR 夹爪重合。
        if not self._move_actor("br", BR_STONE_STAND[0], BR_STONE_STAND[1],
                                "L1", BR_STONE_STAND_YAW, self.br_perf):
            return False
        if not self._move_actor("tr", TR_RELEASE[0], TR_RELEASE[1], "L1",
                                TR_RELEASE_YAW, self.tr_perf):
            return False
        start = [self._carry_pose("tr", 0, *items[0])]
        end = [self._carry_pose("br", 0, *items[0])]
        with self.lock:
            self.tr_carry = []
            self.tr_anim = start
        self._animate("tr", start, end, 0.35)
        with self.lock:
            self.tr_anim = []
            self.br_carry = list(items)
            self.br_target = None
        self._event("handover", item=items[0][0], count=1)
        return True

    # ------------------------------------------------------------- 放塔
    def _roles_for(self, height, slots, items):
        """把携带的物料翻译成 (kind, layer_index) 序列；非法返回 None。"""
        roles = []
        h = height
        for name, _roll in items:
            if L.is_top_block(name):
                if h != 2 or slots[2] is not None:
                    return None
                roles.append(("top", 2))
                h = 3
            else:
                if h >= 2 or slots[h] is not None:
                    return None
                roles.append(("base" if h == 0 else "mid", h))
                h += 1
        if not roles:
            return None
        # 对方已经放了 base/mid 的塔：补顶是合法狙击；往上补自己的
        # base/mid 属于 §3.5.5 的灰区，默认不做。
        for i in range(min(height, 2)):
            if (slots[i] is not None
                    and not slots[i][0].startswith("base_blue_")):
                if any(not L.is_top_block(n) for n, _r in items):
                    return None
                break
        return roles

    def _stand_for(self, target, roles):
        if (target["level"] == "L2"
                and self.profile["perf"].get("reach_l2_from_l1")
                and target["x"] > 0.0
                and all(kind != "top" for kind, _idx in roles)):
            # 规则 3.5.4 注：站 L1 可以把 base/mid 放进 L2 建塔处；
            # 只有 L2 的 top 必须完全在 L2。西侧 L2 位在红方半场，
            # 蓝方 BR 不能站 L1 过去，只能正常爬 L2。
            return (1.98, target["y"], "L1", math.pi)
        return L.tower_stand_pose(target, team="blue")

    def _place_at_tower(self, target, items):
        level = target["level"]
        height, slots = self._tower_layers(target)
        roles = self._roles_for(height, slots, items)
        if not roles:
            self._event("place_abort", target=target["id"], height=height,
                        reason="illegal_target")
            self.place_fail[target["id"]] = \
                self.place_fail.get(target["id"], 0) + 1
            return False
        wx, wy, stand_level, yaw = self._stand_for(target, roles)
        if not self._move_actor("br", wx, wy, stand_level, yaw,
                                self.br_perf):
            self.unreachable_until[target["id"]] = self._now() + 8.0
            self._event("place_unreachable", target=target["id"],
                        item=items[0][0])
            return False
        # 到位后再确认一次，避免途中被红方/蓝方自己改变塔况。
        height2, _slots = self._tower_layers(target)
        if height2 != height:
            self._event("place_abort", target=target["id"], height=height2,
                        reason="target_changed")
            return False
        if self.rng.random() < self.execution_error:
            failures = self.place_fail.get(target["id"], 0) + 1
            self.place_fail[target["id"]] = failures
            self._event("place_miss", target=target["id"],
                        item=items[0][0])
            time.sleep(self.rng.uniform(0.4, 1.2))
            if failures >= 2:
                self.unreachable_until[target["id"]] = self._now() + 6.0
            return False
        place_yaw = round(yaw / (math.pi / 2.0)) * (math.pi / 2.0)
        start = [self._carry_pose("br", k, n, r)
                 for k, (n, r) in enumerate(items)]
        end = [[n, target["x"], target["y"],
                L.stack_z(level, idx) + 0.015, place_yaw, r]
               for (n, r), (_kind, idx) in zip(items, roles)]
        with self.lock:
            self.br_carry = []
            self.br_anim = start
        self._animate("br", start, end, 0.55)
        time.sleep(0.20)
        for j in range(1, 5):
            drop = [[e[0], e[1], e[2], e[3] - 0.006 * j, e[4], e[5]]
                    for e in end]
            with self.lock:
                self.br_anim = drop
            time.sleep(0.05)
        with self.lock:
            self.br_anim = []
            self.br_target = None
        time.sleep(0.25)
        for k, (kind, _idx) in enumerate(roles):
            self.score += POINTS[level][kind]
            self._event("place", target=target["id"], level=level,
                        item=kind, name=items[k][0],
                        points=POINTS[level][kind])
        self.place_fail.pop(target["id"], None)
        return True

    def _legal_targets_for(self, items):
        poses = self.gz.poses()
        out = []
        for t in L.TOWERS:
            if not self._blue_tower_legal(t):
                continue
            if self.unreachable_until.get(t["id"], 0.0) > self._now():
                continue
            height, slots = self._tower_layers(t, poses)
            roles = self._roles_for(height, slots, items)
            if not roles:
                continue
            wx, wy, level, _yaw = self._stand_for(t, roles)
            if self._route_exists("br", wx, wy, level):
                out.append(t)
        return out

    # ------------------------------------------------------------- 其他
    def _law_ok(self):
        poses = self.gz.poses()
        full = 0
        public = 0
        for t in L.TOWERS:
            if not self._blue_tower_legal(t):
                continue
            height, slots = self._tower_layers(t, poses)
            if height != 3:
                continue
            name, kind, r33 = slots[2]
            if kind != "top" or L.top_red_face_up(name, r33):
                continue
            # §3.5.7：与塔顶同色的队伍被视为建成全塔，即使 base/mid
            # 是对方放的。所以这里只看到顶色，不再要求 base/mid 都是蓝方。
            full += 1
            if t["owner"] == "public":
                public += 1
        return full >= 2 and public >= 1

    def _attack_once(self, elapsed):
        with self.lock:
            if self.br_carry or self.br_anim or self.br_held:
                return False
        poses = self.gz.poses()
        prefer = self.profile["attack"]["prefer"]
        choices = []
        for t in L.TOWERS:
            # 只能翻公共区：L1 公共 + 全 L2。红方 L1 专属角属于
            # 对方专属领地，蓝方 BR 越界即区域犯规（§6.2.2）。
            if t["owner"] != "public" or not self._blue_tower_legal(t):
                continue
            height, slots = self._tower_layers(t, poses)
            if height != 3:
                continue
            name, kind, r33 = slots[2]
            if kind != "top" or not L.top_red_face_up(name, r33):
                continue
            wx, wy, level, _yaw = L.tower_stand_pose(t, team="blue")
            if not self._route_exists("br", wx, wy, level):
                continue
            zone = "L2" if t["level"] == "L2" else "L1_PUB"
            rank = prefer.index(zone) if zone in prefer else len(prefer)
            choices.append((rank, t, name, poses[name]))
        if not choices:
            return False
        choices.sort(key=lambda item: (item[0], item[1]["id"]))
        _rank, target, name, p = choices[0]
        wx, wy, level, yaw = L.tower_stand_pose(target, team="blue")
        if not self._move_actor("br", wx, wy, level, yaw, self.br_perf):
            self._event("attack_unreachable", target=target["id"])
            return False
        # 先夹住对方塔顶，再原地翻成蓝面朝上（两步插值，不瞬移）。
        roll0 = _roll_from_pose(p)
        start = [[name, p[0], p[1], p[2], _yaw_from_pose(p), roll0]]
        end = [self._carry_pose("br", 0, name, roll0)]
        with self.lock:
            self.br_anim = start
        self._animate("br", start, end, 0.45)
        with self.lock:
            self.br_anim = []
            self.br_carry = [(name, math.pi)]
        start = [self._carry_pose("br", 0, name, math.pi)]
        end = [[name, target["x"], target["y"],
                L.stack_z(level, 2) + 0.01,
                round(yaw / (math.pi / 2.0)) * (math.pi / 2.0), math.pi]]
        with self.lock:
            self.br_carry = []
            self.br_anim = start
        self._animate("br", start, end, 0.55)
        time.sleep(0.20)
        with self.lock:
            self.br_anim = []
        self._event("attack_flip", target=target["id"], top=name,
                    level=target["level"],
                    points=POINTS[target["level"]]["top"],
                    elapsed=round(elapsed, 1))
        return True

    def _log_plan(self, kind, **data):
        self.plan_seq += 1
        payload = {
            "seed": self.seed,
            "seq": self.plan_seq,
            "t": round(self._now() - self.t0, 2),
            "phase": self.phase,
            "kind": kind,
            "law": self.protection_ever,
            "stone": self.stone_done,
            "stone_lost": self.stone_lost,
            "profile": self.profile["name"],
        }
        payload.update(data)
        self.get_logger().info("BLUE_PLAN " + json.dumps(
            payload, ensure_ascii=False))

    def _try_stone(self):
        with self.lock:
            carrying_stone = any(n == "stone_ball" for n, _r in self.br_carry)
            if ((self.br_carry and not carrying_stone)
                    or self.br_anim or self.br_held or self.tr_anim
                    or self.tr_held):
                return False
        if not carrying_stone:
            if self.tr_carry:
                if not self._handoff_stone():
                    return False
            else:
                poses = self.gz.poses()
                p = poses.get("stone_ball")
                if p is None or p[2] > 0.8:
                    return False
                if (abs(p[0]) > 0.35
                        or abs(p[1] - L.STONE_PEDESTAL["y"]) > 0.35):
                    return False
                if not self._move_actor(
                        "tr", p[0] + 0.70, p[1], "ground", math.pi,
                        self.tr_perf):
                    self._event("stone_unreachable", stage="pick")
                    return False
                start = [["stone_ball", p[0], p[1], p[2], math.pi, 0.0]]
                end = [self._carry_pose("tr", 0, "stone_ball", 0.0)]
                with self.lock:
                    self.tr_anim = start
                self._animate("tr", start, end, 0.40)
                with self.lock:
                    self.tr_anim = []
                    self.tr_carry = [("stone_ball", 0.0)]
                self._event("stone_pick")
                if not self._handoff_stone():
                    self._event("stone_unreachable", stage="handover")
                    return False
        if not self._move_actor(
                "br", 0.80, 0.0, "L2", math.pi, self.br_perf):
            self._event("stone_unreachable", stage="center")
            return False
        start = [self._carry_pose("br", 0, "stone_ball", 0.0)]
        end = [["stone_ball", 0.0, 0.0,
                L.LEVEL_Z["L2"] + L.CENTER_PEDESTAL["h"] + L.STONE_R,
                0.0, 0.0]]
        with self.lock:
            self.br_carry = []
            self.br_anim = start
        self._animate("br", start, end, 0.45)
        time.sleep(max(0.15, 0.35 / self.place_perf))
        with self.lock:
            self.br_anim = []
        self.score += 250
        self.stone_done = True
        self._event("stone_deliver", points=250)
        return True

    def _loop(self):
        while rclpy.ok() and not self.gz.poses():
            time.sleep(0.2)
        self.t0 = self._now()
        while rclpy.ok() and self._now() - self.t0 < self.horizon:
            try:
                now = self._now()
                elapsed = now - self.t0
                self.planner.step(now, elapsed)
                time.sleep(self.profile["scheduler"]["replan_period"])
            except Exception as exc:
                self._event("execution_error", error=str(exc)[:240])
                time.sleep(0.5)
        self._event("final")


def main():
    rclpy.init()
    node = BlueTeam()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
