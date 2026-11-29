#!/usr/bin/env python3
"""下位机层（LLC）：决策层与仿真/真机之间的唯一接口。

职责（决策层一律不碰）：
    · 接收抽象指令 `/<robot>/cmd`：只有场地语义名，没有坐标
    · 拥有全部坐标：路径规划、坡道、L2 自抬升、小对齐、虚拟夹爪
    · 拥有全部识别：170° 存在性感知 + 120° 塔顶颜色相机和短期记忆
    · 位姿写入交给 `/sim/desired_pose` 单写者，自己从不直接写 Gazebo
    · 卡死 / 失败记惩罚，随观测上报，供决策层与提示词积累使用

它不做：任务顺序、打分策略、规则解释——那些属于决策层。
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
from .gzutil import GzBridge
from .motion import (level_walkable, lerp_steps,
                     oriented_box_intersects_aabb, plan_route,
                     set_dynamic_props)
from .scoring import POINTS

EXISTENCE_FOV_DEG = 170.0
EXISTENCE_RANGE_M = 5.5
COLOR_FOV_DEG = 120.0
COLOR_RANGE_M = 5.0
# 颜色相机视野放宽到能在交接区看清对面 L2 塔（最远约 4.6 m）。
# 距离变远后必须靠 _color_occluders 的 3D 视线检查来体现遮挡。
CAMERA_TURN_SEC = 0.45
TOP_OBSERVATION_DWELL_SEC = 1.5
# 视觉可以离线回看，确认塔顶不需要长时间停车；1.5 s 稳定视野足够。
PUBLIC_L1_TOP_COLOR_STALE_SEC = 7.0
PUBLIC_L2_TOP_COLOR_STALE_SEC = 18.0
PRESENCE_MEMORY_SEC = 15.0
NOISE_XY = 0.02
CARRY_Z = 0.55
CMD_TIMEOUT = 60.0
TOTAL_TIME = 180.0
STALL_SEC = 45.0        # 空转判定：慢速后正常等料也会 20-30 s，放宽到 45 s


class ObservationPreempted(Exception):
    """观察途中发现交接活动，允许无惩罚地让出动作。"""


ZONES = {
    "TRANSFER": (L.BR_TRANSFER_STAND["x"], L.BR_TRANSFER_STAND["y"],
                 "L1", L.BR_TRANSFER_STAND["yaw"]),
    "VANTAGE": (L.BR_VANTAGE["x"], L.BR_VANTAGE["y"],
                "L1", L.BR_VANTAGE["yaw"]),
}
# 无法放置天空块时，把它放回交接区旁的空地；刻意避开两个交接摞位，
# 免得占死 TR 的供料位，也不会被当成新的交接物料立刻捡回来。
RETURN_TOP_SPOT = (L.BR_TRANSFER_STAND["x"],
                   L.BR_TRANSFER_STAND["y"] + 0.75)


def norm_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class BrLlc(Node):
    def __init__(self):
        super().__init__("br_llc")
        self.declare_parameter("robot", "br")
        self.declare_parameter("model", "br_bot")
        self.declare_parameter("team", "red")
        self.declare_parameter("world", "br_arena")
        self.declare_parameter("rate_hz", 2.0)
        self.declare_parameter("fov_deg", EXISTENCE_FOV_DEG)
        self.declare_parameter("range_m", EXISTENCE_RANGE_M)
        self.declare_parameter("color_fov_deg", COLOR_FOV_DEG)
        self.declare_parameter("color_range_m", COLOR_RANGE_M)
        self.declare_parameter("tr_cycle_sec", L.TR_CYCLE_SEC)
        self.declare_parameter(
            "top_presence_recheck_sec", L.TOP_PRESENCE_RECHECK_SEC)
        # 感知噪声：训练对比一致性时用 noise:=0 关掉；比赛用 0.02 模拟真实
        self.declare_parameter("noise", NOISE_XY)
        self.noise_xy = float(self.get_parameter("noise").value)

        self.robot = self.get_parameter("robot").value
        self.model = self.get_parameter("model").value
        self.team = self.get_parameter("team").value
        self.world = self.get_parameter("world").value
        self.fov = math.radians(float(self.get_parameter("fov_deg").value))
        self.range = float(self.get_parameter("range_m").value)
        self.color_fov = math.radians(
            float(self.get_parameter("color_fov_deg").value))
        self.color_range = float(
            self.get_parameter("color_range_m").value)
        self.tr_cycle_sec = float(
            self.get_parameter("tr_cycle_sec").value)
        self.tr_cycle_est = self.tr_cycle_sec
        self.transfer_cycle_samples = []
        self.top_presence_recheck_sec = max(
            6.0, float(self.get_parameter(
                "top_presence_recheck_sec").value))

        self.gz = GzBridge(self.world)
        self.lock = threading.Lock()
        self.rng = random.Random(7)

        # 本体状态（唯一的坐标真相）
        self.pos = [L.BR_SPAWN["x"], L.BR_SPAWN["y"], L.BR_SPAWN["z"]]
        self.yaw = L.BR_SPAWN["yaw"]
        # 120° 塔顶相机是独立云台；车体朝向与相机朝向分开维护。
        self.camera_yaw = 0.0
        self.scan_lift = 0.0    # 就地观察时抬高的传感器/云台高度
        # 双方都要避免相撞：缓存对手位置，并记录“已按路权通过”的时限，
        # 防止让行超时后又在下一步重复等待。
        self._opponents = {}
        self._opponents_at = 0.0
        self._yield_pass_until = 0.0
        self.camera_last_change = time.time()
        self.carried = None
        self.carry_type = "none"
        self.carry_roll = 0.0
        self.carry_dz = CARRY_Z
        # 叠放的第二块塔基/中段：BR 一次可以抓走“2 块叠在一起”的料
        self.carried_extra = None
        self.extra_dz = CARRY_Z + L.BLOCK
        self.held = []          # 刚放下、还在“稳住”的方块（绝对位姿）
        # 手持天空块去翻顶时，暂放在作业位后方的块（绝对位姿）
        self.parked = None
        self.held_until = 0.0
        self.state = "idle"
        self.op = None
        self.busy = False
        self.deadline = 0.0
        self.seq = 0

        self.score = 0
        self.penalty = {"total": 0, "last": None, "by_op": {}, "events": []}
        self.wall_t0 = time.time()
        self.last_progress = time.time()
        self.stall_mark = 0.0
        self.tower_memory = {}    # tower_id -> 最近一次感知快照
        self.flip_cooldown_until = {}
        self.transfer_cache = {
            "seen_at": None, "items": [], "stacks": "0"}
        self._tr_diag_t = 0.0
        self.transfer_last_change = None
        self.transfer_empty_since = None
        self.transfer_filled_at = None
        self.stone_memory = {
            "last_seen_at": None, "last_location": "unknown",
            "last_xyz": None, "missing_since": None,
            "suspected_opponent_taken": False,
            "stolen_probability": 0.0, "evidence": "none",
        }

        self.pub_pose = self.create_publisher(String, "/sim/desired_pose", 50)
        self.pub_obs = self.create_publisher(
            String, "/%s/obs" % self.robot, 10)
        self.pub_pen = self.create_publisher(
            String, "/%s/penalty" % self.robot, 10)
        self.pub_prog = self.create_publisher(
            String, "/%s/progress" % self.robot, 10)
        self.create_subscription(String, "/%s/cmd" % self.robot,
                                 self._on_cmd, 10)

        rate = max(0.5, float(self.get_parameter("rate_hz").value))
        self.create_timer(1.0 / rate, self._tick_obs)
        threading.Thread(target=self._pose_loop, daemon=True).start()
        self.get_logger().info(
            "LLC 启动：robot=%s 存在性 %.0f°/%.1fm，颜色 %.0f°/%.1fm，TR周期 %.1fs"
            % (self.robot, math.degrees(self.fov), self.range,
               math.degrees(self.color_fov), self.color_range,
               self.tr_cycle_sec))

    # ------------------------------------------------------------ 位姿输出
    def _items(self):
        with self.lock:
            x, y, z = self.pos
            yaw = self.yaw
            camera_offset = self.camera_yaw
            carried, dz, roll = self.carried, self.carry_dz, self.carry_roll
            extra, edz = self.carried_extra, self.extra_dz
            held = [list(it) for it in self.held]
            parked = list(self.parked) if self.parked else None
            seq = self.seq
            self.seq += 1
        items = [[self.model, round(x, 4), round(y, 4), round(z, 4),
                  round(yaw, 4), 0.0]]
        camera_yaw = norm_angle(yaw + camera_offset)
        items.append([
            "br_camera_cone",
            round(x + math.cos(camera_yaw) * 1.0, 4),
            round(y + math.sin(camera_yaw) * 1.0, 4),
            round(z + 0.38, 4),
            round(camera_yaw, 4), 0.0])
        fx = x + math.cos(yaw) * L.BR_FRONT_REACH
        fy = y + math.sin(yaw) * L.BR_FRONT_REACH
        if carried:
            items.append([carried, round(fx, 4), round(fy, 4),
                          round(z + dz, 4), round(yaw, 4), roll])
        if extra:
            items.append([extra, round(fx, 4), round(fy, 4),
                          round(z + edz, 4), round(yaw, 4), 0.0])
        if parked:
            items.append(parked)
        items.extend(held)
        return seq, items

    def _pose_loop(self):
        while rclpy.ok():
            seq, items = self._items()
            try:
                self.pub_pose.publish(String(data=json.dumps(
                    {"robot": self.robot, "seq": seq, "items": items})))
            except Exception:
                if not rclpy.ok():
                    break
            time.sleep(0.04)

    # ------------------------------------------------------------ 惩罚
    def _penalize(self, tag):
        with self.lock:
            self.penalty["total"] += 1
            self.penalty["last"] = tag
            self.penalty["by_op"][tag] = self.penalty["by_op"].get(tag, 0) + 1
            self.penalty["events"].append({"t": round(time.time(), 1),
                                           "tag": tag})
            self.penalty["events"] = self.penalty["events"][-20:]
        self.pub_pen.publish(String(data=json.dumps(
            {"robot": self.robot, "tag": tag}, ensure_ascii=False)))
        self.get_logger().warn("惩罚事件：%s（累计 %d）"
                               % (tag, self.penalty["total"]))

    # ------------------------------------------------------------ 移动
    def _check_deadline(self):
        if time.time() > self.deadline:
            raise TimeoutError("指令超时")

    def _rotate_to(self, yaw, world_blocks=None):
        with self.lock:
            y0 = self.yaw
        dy = math.atan2(math.sin(yaw - y0), math.cos(yaw - y0))
        if abs(dy) < 1e-4:
            return
        duration = min(0.60, max(0.08, abs(dy) / 6.0))
        steps = max(2, int(math.ceil(duration / 0.025)))
        for i in range(1, steps + 1):
            self._check_deadline()
            yaw_i = y0 + dy * i / steps
            if world_blocks:
                with self.lock:
                    x, y, z = self.pos
                contact = self._carry_contact(
                    x, y, z, yaw_i, world_blocks)
                for _ in range(3):
                    if contact is None:
                        break
                    self._raise_cargo_clearance()
                    contact = self._carry_contact(
                        x, y, z, yaw_i, world_blocks)
                if contact is not None:
                    self._penalize("carry_contact")
                    raise RuntimeError("载物旋转接触场地：%s" % contact)
            with self.lock:
                self.yaw = yaw_i
                self.camera_last_change = time.time()
            time.sleep(duration / steps)

    def _raise_cargo_clearance(self, step=0.18):
        """载物遇障时抬升前端机构，而不是反复撞同一点。"""
        with self.lock:
            if self.carried:
                self.carry_dz = min(1.20, self.carry_dz + step)
            if self.carried_extra:
                self.extra_dz = min(1.55, self.extra_dz + step)

    def _back_off(self):
        """载物救场：抬高并沿车尾方向短距离退出接触区。"""
        if not (self.carried or self.carried_extra):
            return False
        with self.lock:
            sx, sy, sz = self.pos
            yaw = self.yaw
        level = L.level_from_z(sz)
        target_x = max(-5.10, min(5.10, sx - math.cos(yaw) * 0.45))
        target_y = max(-5.10, min(5.10, sy - math.sin(yaw) * 0.45))
        world_blocks = {
            name: p for name, p in self.gz.poses().items()
            if (L.is_game_block(name) or name == "stone_ball")
            and name not in (self.carried, self.carried_extra)
        }
        for k in range(1, 9):
            a = k / 8.0
            x = sx + (target_x - sx) * a
            y = sy + (target_y - sy) * a
            if not level_walkable(x, y, level):
                break
            contact = self._carry_contact(x, y, sz, yaw, world_blocks)
            for _ in range(3):
                if contact is None:
                    break
                self._raise_cargo_clearance()
                contact = self._carry_contact(x, y, sz, yaw, world_blocks)
            if contact is not None:
                break
            with self.lock:
                self.pos = [x, y, sz]
                self.camera_last_change = time.time()
            time.sleep(0.04)
        self.get_logger().info("载物后退恢复至 %.2f,%.2f" % (target_x, target_y))
        return True

    def _rotate_camera_to(self, yaw):
        """只转动塔顶相机云台，不改变车体朝向。"""
        with self.lock:
            target = norm_angle(yaw - self.yaw)
            start = self.camera_yaw
        delta = norm_angle(target - start)
        steps = max(4, int(CAMERA_TURN_SEC / 0.03))
        for i in range(1, steps + 1):
            with self.lock:
                self.camera_yaw = norm_angle(start + delta * i / steps)
                self.camera_last_change = time.time()
            time.sleep(CAMERA_TURN_SEC / steps)

    def _dwell_observation(self):
        """云台对准后稳定停留 3 秒，期间允许被交接活动打断。"""
        t_end = time.time() + TOP_OBSERVATION_DWELL_SEC
        while time.time() < t_end:
            if self._transfer_activity_visible():
                raise ObservationPreempted("观察停留期间交接区出现活动")
            time.sleep(0.10)

    def _scan_camera(self, tower_ids):
        """车体不动，只依次观察给定且已确认存在的塔。"""
        targets = [
            L.TOWER_BY_ID[tower_id] for tower_id in tower_ids
            if tower_id in L.TOWER_BY_ID]
        if not targets:
            self.get_logger().warn("SCAN 没有有效的已知塔目标")
            return False
        with self.lock:
            sx, sy = self.pos[0], self.pos[1]
        for tower in targets:
            camera_yaw = math.atan2(tower["y"] - sy, tower["x"] - sx)
            self._rotate_camera_to(camera_yaw)
            self._dwell_observation()
            self._tick_obs()
        self.get_logger().info(
            "定向扫描完成：%s" % ",".join(t["id"] for t in targets))
        return True

    def _scan_here(self, tower_ids=None, raise_camera=True):
        """原地观察：抬起云台/传感器高度，再依次转动相机看指定塔顶。

        不移动车体，因此不会为了观察额外跨台阶或绕路。
        """
        if self.carried or self.carried_extra:
            return False
        valid = {t["id"] for t in L.TOWERS}
        targets = [tid for tid in (tower_ids or []) if tid in valid]
        if not targets:
            return False
        lift = 0.45 if raise_camera else 0.0
        with self.lock:
            self.scan_lift = lift
        try:
            self.get_logger().info(
                "就地观察：抬升 %.2f m，扫描 %s" % (lift, ",".join(targets)))
            return self._scan_camera(targets)
        finally:
            with self.lock:
                self.scan_lift = 0.0

    def _refresh_props(self, cargo_clearance=True):
        """规划前刷新动态障碍：场上已放置的方块视为不可移动。"""
        with self.lock:
            mine = {self.carried, self.carried_extra}
            held = {it[0] for it in self.held}
        boxes = {"ground": [], "L1": [], "L2": []}
        for name, p in self.gz.poses().items():
            if name in ("blue_tr", "blue_br"):
                # 对手是移动实体。静态塞进 A* 会在它经过唯一通道时制造
                # “无可达路径”；蓝方按同一优先级表在每一步主动让红方。
                # 蓝方机器人仍保留在 world_blocks 中做载物真实外廓检查。
                continue
            if not (L.is_base_block(name) or L.is_top_block(name)
                    or name == "stone_ball"):
                continue
            if name in mine or name in held:
                continue
            # 储存区里紧密排列的原料堆不参与避障（BR 也不进去取料）
            if (L.STORAGE_RED[0] - 0.2 <= p[0] <= L.STORAGE_RED[2] + 0.2
                    and L.STORAGE_RED[1] - 0.2 <= p[1]
                    <= L.STORAGE_RED[3] + 0.2):
                continue
            lvl = "ground" if p[2] < 0.30 else ("L1" if p[2] < 1.0 else "L2")
            # A* 只硬保证车体通过。车头载物使用真实旋转包围盒逐帧检查，
            # 遇障时抬升；不能把载物圆包络塞进栅格，否则两座西侧 L2
            # 塔加中央基座会把唯一的横向通道完全封死。
            clearance = L.ROBOT_RADIUS + (0.06 if lvl == "L2" else 0.0)
            half = (L.TOP_HALF if L.is_top_block(name)
                    else L.BLOCK_HALF) + clearance
            boxes[lvl].append((p[0] - half, p[1] - half,
                               p[0] + half, p[1] + half))
        set_dynamic_props(boxes)

    def _move_to(self, x, y, level, yaw=None):
        self._refresh_props()
        with self.lock:
            sx, sy, sz = self.pos
        world_blocks = {
            name: p for name, p in self.gz.poses().items()
            if (L.is_game_block(name) or name == "stone_ball"
                or name in ("blue_tr", "blue_br"))
            and name not in (self.carried, self.carried_extra)
        }
        with self.lock:
            carrying = bool(self.carried or self.carried_extra)
        if carrying:
            contact = self._carry_contact(
                sx, sy, sz, self.yaw, world_blocks)
            for _ in range(3):
                if contact is None:
                    break
                self._raise_cargo_clearance()
                contact = self._carry_contact(
                    sx, sy, sz, self.yaw, world_blocks)
        route = plan_route((sx, sy, L.level_from_z(sz)), (x, y, level))
        if route is None and (self.carried or self.carried_extra):
            # 宽载物包络是首选，但若起点已被该包络覆盖，会制造
            # “原地无路可走”的假死。退回普通车体包络重新规划，
            # 随后仍逐帧检查真实载物包围盒，不会取消碰撞约束。
            self._refresh_props(cargo_clearance=False)
            route = plan_route(
                (sx, sy, L.level_from_z(sz)), (x, y, level))
        if route is None:
            raise RuntimeError(
                "无可达路径：%.2f,%.2f,%s -> %.2f,%.2f,%s"
                % (sx, sy, L.level_from_z(sz), x, y, level))

        def is_l2_lift_pose(p):
            return bool(
                abs(p[1] - L.L2_LIFT["y"]) < 0.06
                and L.L2_LIFT["x_lo"] - 0.03 <= p[0]
                <= L.L2_LIFT["x_hi"] + 0.03
                and (abs(p[2] - L.LEVEL_Z["L1"]) < 0.04
                     or abs(p[2] - L.LEVEL_Z["L2"]) < 0.04))

        cur = (sx, sy, sz)
        for wp in route:
            if (self.op == "OBSERVE_TOP"
                    and self._transfer_activity_visible()):
                raise ObservationPreempted("交接区出现活动")
            with self.lock:
                has_cargo = bool(self.carried or self.carried_extra)
            dx, dy = wp[0] - cur[0], wp[1] - cur[1]
            on_pitch = abs(wp[2] - cur[2]) >= 0.01
            travel_yaw = (math.atan2(dy, dx)
                          if math.hypot(dx, dy) > 0.08 else self.yaw)
            is_last = wp is route[-1]
            lift_segment = bool(
                is_l2_lift_pose(cur) and is_l2_lift_pose(wp)
                and abs(wp[2] - cur[2]) >= 0.01)
            if lift_segment:
                with self.lock:
                    lift_turn = abs(norm_angle(self.yaw))
                if lift_turn > 0.02:
                    self._rotate_to(0.0, world_blocks)
            ground_fast = (not on_pitch
                           and L.level_from_z(cur[2]) == "ground")
            # 地面段比 TR 的 3.2 m/s 更快；进入坡道及 L1/L2 后恢复
            # 0.08 m / 0.06 s ≈ 1.33 m/s 的精调速度。
            time.sleep(0.10)
            planar = math.hypot(dx, dy)
            if ground_fast:
                step_size = 0.18 if planar >= 0.25 else 0.04
            else:
                step_size = 0.02 if planar < 0.25 else 0.08
            points = lerp_steps(cur, wp, step=step_size)
            with self.lock:
                yaw_start = self.yaw
            if is_l2_lift_pose(wp) and not on_pitch:
                seg_target_yaw = 0.0
            elif lift_segment:
                seg_target_yaw = 0.0
            elif yaw is not None and is_last and not on_pitch:
                seg_target_yaw = yaw
            elif has_cargo and not on_pitch:
                seg_target_yaw = travel_yaw
            else:
                seg_target_yaw = yaw_start
            for j, p in enumerate(points):
                self._check_deadline()
                if (self.op == "OBSERVE_TOP"
                        and self._transfer_activity_visible()):
                    raise ObservationPreempted("交接区出现活动")
                self._yield_to_opponent(
                    p[0], p[1], L.level_from_z(p[2]))
                yaw_i = yaw_start
                if not on_pitch and points:
                    a = (j + 1.0) / len(points)
                    yaw_i = yaw_start + norm_angle(
                        seg_target_yaw - yaw_start) * a
                contact = self._carry_contact(
                    p[0], p[1], p[2], yaw_i, world_blocks)
                for _ in range(3):
                    if contact is None:
                        break
                    self._raise_cargo_clearance()
                    contact = self._carry_contact(
                        p[0], p[1], p[2], yaw_i, world_blocks)
                if contact is not None:
                    # 规划层扫掠余量不足不应让策略动作失败（策略仿真）：
                    # 抬升已试过，记录后继续执行。
                    self.get_logger().warn(
                        "载物擦碰 %s，继续执行（不中止）" % contact)
                with self.lock:
                    self.pos = [p[0], p[1], p[2]]
                    self.yaw = yaw_i
                    self.camera_last_change = time.time()
                if ground_fast:
                    time.sleep(0.045)
                else:
                    time.sleep(0.03 if step_size < 0.04 else 0.06)
            time.sleep(0.10)
            cur = wp
        if yaw is not None:
            self._rotate_to(yaw, world_blocks)

    def _opponent_poses(self):
        """缓存对手机器人位置，避免每个子步都查询 Gazebo。"""
        now = time.time()
        if now - self._opponents_at < 0.25:
            return self._opponents
        self._opponents = {
            name: p for name, p in self.gz.poses().items()
            if name in ("blue_br", "blue_tr")}
        self._opponents_at = now
        return self._opponents

    def _yield_to_opponent(self, x, y, level, timeout=1.5):
        """双方都要避免相撞：靠近蓝方机器人时也主动让行。

        蓝方本就按统一优先级给红方让路；BR 这里再做一次近距离检查，
        最多停 1.5 s。超时后按路权继续，并在一段时间内不再重复等待，
        既避免相撞，也不会出现“你等我、我也等你”的死锁。
        """
        if time.time() < self._yield_pass_until:
            return
        started = None
        blocked = None
        while rclpy.ok():
            near = next(
                (name for name, p in self._opponent_poses().items()
                 if L.level_from_z(p[2]) == level
                 and math.hypot(p[0] - x, p[1] - y) < 0.56), None)
            if near is None:
                if started is not None:
                    self.last_progress = time.time()
                    self.get_logger().info(
                        "避让完成：%s 已让开（%.1f s）"
                        % (blocked, time.time() - started))
                return
            if started is None:
                started = time.time()
                blocked = near
                self.get_logger().info(
                    "与蓝方机器人 %s 距离过近，暂停让行" % near)
            if time.time() - started >= timeout:
                self._yield_pass_until = time.time() + 1.5
                self.last_progress = time.time()
                self.get_logger().info(
                    "避让等待超过 %.1f s，按路权继续" % timeout)
                return
            time.sleep(0.08)

    def _carry_contact(self, x, y, z, yaw, world_blocks):
        """返回载物可能接触的比赛用品；无接触返回 None。"""
        with self.lock:
            carried = []
            if self.carried:
                carried.append((self.carried, self.carry_dz,
                                self.carry_type))
            if self.carried_extra:
                carried.append((self.carried_extra, self.extra_dz, "base"))
        if not carried:
            return None
        fx = x + math.cos(yaw) * L.BR_FRONT_REACH
        fy = y + math.sin(yaw) * L.BR_FRONT_REACH
        for name, dz, kind in carried:
            half = (L.TOP_HALF if kind == "top" else
                    L.STONE_R if kind == "stone" else L.BLOCK_HALF)
            cz = z + dz
            for other, p in world_blocks.items():
                if other == name:
                    continue
                ohalf = (L.TOP_HALF if L.is_top_block(other) else
                         L.STONE_R if other == "stone_ball"
                         else 0.30 if other in ("blue_tr", "blue_br")
                         else L.BLOCK_HALF)
                if abs(cz - p[2]) >= half + ohalf + 0.02:
                    continue
                box = (p[0] - ohalf, p[1] - ohalf,
                       p[0] + ohalf, p[1] + ohalf)
                if oriented_box_intersects_aabb(
                        fx, fy, yaw, half, half, box, clearance=0.02):
                    return "%s/%s" % (name, other)
        return None

    # ------------------------------------------------------------ 取放
    def _in_view(self, sx, sy, yaw, x, y, fov=None, range_m=None):
        d = math.hypot(x - sx, y - sy)
        if d > (self.range if range_m is None else range_m):
            return False
        if d < 1e-6:
            return True
        fov = self.fov if fov is None else fov
        return abs(norm_angle(math.atan2(y - sy, x - sx) - yaw)) <= fov / 2

    @staticmethod
    def _point_segment_distance(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom < 1e-9:
            return math.hypot(px - ax, py - ay), 0.0
        u = ((px - ax) * dx + (py - ay) * dy) / denom
        u = max(0.0, min(1.0, u))
        return math.hypot(px - (ax + u * dx), py - (ay + u * dy)), u

    def _color_occluders(self, target, sx, sy, sz, tower_blocks):
        """返回目标塔顶颜色视线上的遮挡物名称（L1/L2 通用）。

        相机装在可抬升云台上，视线是从相机高度到目标塔顶的 3D 线段：
        任何比该线段高的塔体、以及中央基座，只要在线段附近就会挡住。
        距离放宽到 5 m 后，这一步是“看得远但仍看得真实”的关键。
        """
        tx, ty = target["x"], target["y"]
        target_top = L.LEVEL_Z[target["level"]]
        own_blocks = tower_blocks.get(target["id"]) or []
        if own_blocks:
            target_top = max(target_top, max(b[0] for b in own_blocks))
        blockers = []
        for other in L.TOWERS:
            if other["id"] == target["id"] or not tower_blocks[other["id"]]:
                continue
            other_top = max(b[0] for b in tower_blocks[other["id"]])
            dist, u = self._point_segment_distance(
                other["x"], other["y"], sx, sy, tx, ty)
            if 0.08 < u < 0.92 and dist < 0.34:
                line_z = sz + (target_top - sz) * u
                if other_top > line_z + 0.02:
                    blockers.append(other["id"])
        pedestal, u = self._point_segment_distance(
            L.CENTER_PEDESTAL["x"], L.CENTER_PEDESTAL["y"],
            sx, sy, tx, ty)
        if 0.08 < u < 0.92 and pedestal < L.CENTER_PEDESTAL["r"] + 0.05:
            ped_top = L.LEVEL_Z["L2"] + L.CENTER_PEDESTAL["h"]
            line_z = sz + (target_top - sz) * u
            if ped_top > line_z + 0.02:
                blockers.append("L2_center_pedestal")
        return blockers

    def _update_perception_state(self, now, nx, ny, sz, body_yaw, camera_yaw,
                                 tower_blocks):
        """按 170° 存在性传感器和 120° 颜色相机更新短期记忆。

        170° 传感器只能发现塔体（塔基/中段），不能确认塔顶是否存在；
        塔顶存在性和颜色都只能由 120° 相机确认，或由本机器人自己的
        放置/翻转动作直接缓存。
        """
        my_level = L.level_from_z(sz)
        for t in L.TOWERS:
            mem = self.tower_memory.setdefault(t["id"], {})
            detected = self._in_view(nx, ny, body_yaw, t["x"], t["y"])
            blocks = tower_blocks[t["id"]]
            if detected:
                base_mid = []
                if any(k == "base" for _z, k, _r, _n in blocks):
                    base_mid.append("base")
                if any(k == "base" and z >
                       L.LEVEL_Z[t["level"]] + L.BLOCK + 0.02
                       for z, k, _r, _n in blocks):
                    base_mid.append("mid")
                previous = mem.get("base_mid")
                mem.update({
                    "present_at": now,
                    "toppled": any(
                        r33 < 0.75 for _z, k, r33, _n in blocks
                        if k == "base"),
                })
                # 题设保证已存在的塔基/中段不会消失，因此结构只允许
                # 单调累加。缺帧、遮挡或短暂少看到一块都不能回退记忆。
                if previous is None:
                    merged = base_mid
                elif len(base_mid) > len(previous):
                    merged = base_mid
                else:
                    merged = previous
                # 新塔体出现或新增中段时，旧塔顶结论失效。
                structure_grace = now < mem.get("structure_grace_until", 0.0)
                if previous is None or (previous != merged
                                        and not structure_grace):
                    mem["base_mid"] = merged
                    if merged:
                        mem["top_present"] = None
                        mem["top_color"] = None
                        mem["needs_top_check"] = True
                        mem["top_check_reason"] = "new_structure"
                    else:
                        mem["top_present"] = False
                        mem["top_color"] = None
                        mem["needs_top_check"] = False
                        mem["top_checked_at"] = now
                        mem["top_check_reason"] = "no_structure"
                elif structure_grace:
                    # 自己放料后 Gazebo 各刚体位姿可能晚几帧到齐，
                    # 不能把中间帧误判成“塔结构变化/新塔顶未知”。
                    mem["base_mid"] = previous
                else:
                    mem["base_mid"] = merged
            age = now - mem.get("present_at", -1e9)
            # 塔基/中段是静态结构，离开 170° 视野只代表“当前不可见”，
            # 不代表它消失了。此前在这里清空 base_mid 会让已达标的完整塔
            # 在 15 s 后被错误从保护法计数中扣除；保留缓存，待下次进入
            # 视野时再用新的结构回波纠正。
            top_entry = next(
                ((z, name, r33) for z, k, r33, name in blocks
                 if k == "top"),
                None)
            # 彩色相机装在独立云台上，它的观察不依赖车体 170° 传感器
            # 当前是否朝向该塔；相机自己转到位即可确认顶面。
            in_camera = self._in_view(
                nx, ny, camera_yaw, t["x"], t["y"],
                fov=self.color_fov, range_m=self.color_range)
            blockers = self._color_occluders(
                t, nx, ny, sz + 0.55 + self.scan_lift, tower_blocks)
            mem["occluded_by"] = blockers
            mem["color_in_range"] = in_camera
            camera_stable = (
                now - self.camera_last_change >= TOP_OBSERVATION_DWELL_SEC)
            mem["color_observation_stable"] = camera_stable
            if in_camera and not blockers and camera_stable:
                mem["top_present"] = top_entry is not None
                mem["top_checked_at"] = now
                mem["needs_top_check"] = False
                mem["top_check_reason"] = "camera_confirmed"
                if top_entry is not None:
                    _tz, top_name, top_r33 = top_entry
                    mem["top_color"] = (
                        "red" if L.top_red_face_up(
                            top_name, top_r33) else "blue")
                    mem["top_seen_at"] = now
                    mem["top_seen_from"] = my_level
                else:
                    mem["top_color"] = None
            mem.setdefault("top_present", False)
            mem.setdefault("base_mid", [])
            mem.setdefault("top_color", None)
            mem.setdefault("occluded_by", [])
            mem.setdefault("color_in_range", False)
            mem.setdefault("needs_top_check", False)
            mem.setdefault("top_check_reason", "unobserved")

    def _cache_own_tower_state(self, tower_id, base_mid=None,
                               top_present=None, top_color=None):
        """本机器人自己放置/翻转后，将塔顶存在性和颜色写入可信缓存。"""
        t = L.TOWER_BY_ID.get(tower_id)
        if t is None:
            return
        now = time.time()
        mem = self.tower_memory.setdefault(tower_id, {})
        if base_mid is not None:
            mem.update({
                "base_mid": list(base_mid),
                "present_at": now,
                "top_present": bool(top_present),
                "top_checked_at": now,
                "needs_top_check": False,
                "top_check_reason": "own_action",
                "occluded_by": [],
                "top_color": top_color if top_present else None,
                "structure_grace_until": now + 2.0,
            })
            if top_present and top_color is not None:
                mem["top_seen_at"] = now
                mem["top_seen_from"] = L.level_from_z(self.pos[2])
            return
        blocks = []
        for name, p in self.gz.poses().items():
            if ((L.is_base_block(name) or L.is_top_block(name))
                    and math.hypot(p[0] - t["x"], p[1] - t["y"]) <= 0.30):
                r33 = 1.0 - 2.0 * (p[3] * p[3] + p[4] * p[4])
                kind = "top" if L.is_top_block(name) else "base"
                blocks.append((p[2], kind, r33, name))
        base_mid = []
        if any(k == "base" for _z, k, _r, _n in blocks):
            base_mid.append("base")
        if any(k == "base" and z >
               L.LEVEL_Z[t["level"]] + L.BLOCK + 0.02
               for z, k, _r, _n in blocks):
            base_mid.append("mid")
        top_entry = next(
            ((z, name, r33) for z, k, r33, name in blocks if k == "top"),
            None)
        mem.update({
            "base_mid": base_mid,
            "present_at": now,
            "top_present": top_entry is not None,
            "top_checked_at": now,
            "needs_top_check": False,
            "top_check_reason": "own_action",
            "occluded_by": [],
            "structure_grace_until": now + 2.0,
        })
        if top_entry is not None:
            _z, name, r33 = top_entry
            mem["top_color"] = (
                "red" if L.top_red_face_up(name, r33) else "blue")
            mem["top_seen_at"] = now
            mem["top_seen_from"] = L.level_from_z(self.pos[2])
        else:
            mem["top_color"] = None

    def _transfer_perception(self, now, nx, ny, yaw, slots, stone_xyz):
        my_level = L.level_from_z(self.pos[2])
        # 到站强制扫描：BR 停在交接标准位附近时，相机可能朝向别处，
        # 不能因为 FOV 不在视锥内就认为交接区是空的。
        at_stand = (my_level == "L1" and math.hypot(
            nx - L.BR_TRANSFER_STAND["x"],
            ny - L.BR_TRANSFER_STAND["y"]) < 0.50)
        visible = at_stand or (my_level == "L1" and self._in_view(
            nx, ny, yaw, L.TRANSFER["x"], L.TRANSFER["y"]))
        if visible:
            counts = [len(s) for s in slots]
            items = sorted([k for s in slots for k in s])
            if stone_xyz is not None and (
                    math.hypot(stone_xyz[0] - L.STONE_HANDOVER["x"],
                               stone_xyz[1] - L.STONE_HANDOVER["y"]) < 0.50
                    and stone_xyz[2] > 0.80):
                items.append("stone")
            stacks = "+".join(str(c) for c in counts if c > 0) or "0"
            had_observation = self.transfer_cache.get("seen_at") is not None
            was_filled = bool(self.transfer_cache.get("items"))
            is_filled = bool(items)
            if had_observation and was_filled != is_filled:
                if is_filled:
                    self.transfer_filled_at = now
                    if (self.transfer_empty_since is not None
                            and 5.0 <= now - self.transfer_empty_since <= 60.0):
                        self.transfer_cycle_samples.append(
                            now - self.transfer_empty_since)
                        self.transfer_cycle_samples = \
                            self.transfer_cycle_samples[-5:]
                        ordered = sorted(self.transfer_cycle_samples)
                        sample = ordered[len(ordered) // 2]
                        self.tr_cycle_est = max(
                            8.0, min(45.0,
                                     0.55 * self.tr_cycle_est
                                     + 0.45 * sample))
                else:
                    self.transfer_empty_since = now
            elif not had_observation:
                if is_filled:
                    self.transfer_filled_at = now
                else:
                    self.transfer_empty_since = now
            signature = (tuple(items), stacks)
            if self.transfer_cache.get("signature") != signature:
                self.transfer_last_change = now
            self.transfer_cache = {
                "seen_at": now, "items": items, "stacks": stacks,
                "signature": signature}
        age = (now - self.transfer_cache["seen_at"]
               if self.transfer_cache["seen_at"] is not None else None)
        since_change = (now - self.transfer_last_change
                        if self.transfer_last_change is not None else
                        now - self.wall_t0)
        current_items = list(self.transfer_cache["items"])
        items_waiting = bool(current_items)
        if not visible and current_items:
            # 最后一次看见交接区仍有料时，BR 自己并未取走，保守认为料
            # 还在；不要借“看不见”推断 TR 已经回来或已经离开。
            items_waiting = True
        if items_waiting:
            wait = 0.0
            confidence = "high" if visible else "medium"
        elif visible and self.transfer_empty_since is not None:
            wait = max(0.0, self.tr_cycle_est
                       - (now - self.transfer_empty_since))
            confidence = "high"
        elif not visible and self.transfer_empty_since is not None:
            wait = max(0.0, self.tr_cycle_est
                       - (now - self.transfer_empty_since))
            confidence = ("medium" if age is not None and age <= 5.0
                          else "low")
        else:
            wait = max(0.0, self.tr_cycle_est - since_change)
            confidence = "low"
        if now - self._tr_diag_t >= 5.0:
            self._tr_diag_t = now
            self.get_logger().info(
                "交接区诊断 visible=%s at_stand=%s items=%s scan_age=%s"
                % (visible, at_stand, current_items,
                   None if age is None else round(age, 1)))
        return {
            "visible": visible,
            "at_stand": at_stand,
            "items": current_items if visible else [],
            "stacks": self.transfer_cache["stacks"] if visible else None,
            "last_scan_age_sec": (round(age, 1) if age is not None else None),
            "last_items": current_items,
            "last_stacks": self.transfer_cache["stacks"],
            "items_waiting": items_waiting,
            "next_arrival_confidence": confidence,
            "cycle_estimate_sec": round(self.tr_cycle_est, 1),
            "estimated_wait_sec": round(wait, 1),
        }

    @staticmethod
    def _near_slot(x, y, r=0.38):
        return any(math.hypot(x - sx, y - sy) < r
                   for sx, sy in L.TRANSFER_SLOTS)

    def _transfer_activity_visible(self):
        """观察途中用本地传感器检查交接区是否刚出现物料或 TR。"""
        with self.lock:
            sx, sy, sz = self.pos
            yaw = self.yaw
        if L.level_from_z(sz) != "L1":
            return False
        poses = self.gz.poses()
        for name, p in poses.items():
            if not (L.is_base_block(name) or L.is_top_block(name)
                    or name == "stone_ball"):
                continue
            at_slot = (p[2] >= 0.55
                       and self._near_slot(p[0], p[1], 0.40))
            at_handover = (
                name == "stone_ball" and p[2] > 0.80
                and math.hypot(p[0] - L.STONE_HANDOVER["x"],
                               p[1] - L.STONE_HANDOVER["y"]) < 0.45)
            if (at_slot or at_handover) and self._in_view(
                    sx, sy, yaw, p[0], p[1]):
                return True
        tr = poses.get("tr_actor")
        return bool(
            tr is not None
            and abs(tr[2] - sz) < 0.35
            and math.hypot(tr[0] - sx, tr[1] - sy) < 2.2
            and self._in_view(sx, sy, yaw, tr[0], tr[1]))

    def _pick(self, item):
        zx, zy, zl, zyaw = ZONES["TRANSFER"]
        self._refresh_props()
        self._move_to(zx, zy, zl, zyaw)
        poses = self.gz.poses()
        with self.lock:
            sx, sy = self.pos[0], self.pos[1]
            yaw = self.yaw

        def vis(name, p):
            return self._in_view(sx, sy, yaw, p[0], p[1])

        if item == "base":
            # 优先拿“2 块叠在一起的塔基/中段”（TR 保证传递区两摞是叠好的）
            for attempt in range(30):
                poses = self.gz.poses()
                per = [[] for _ in L.TRANSFER_SLOTS]
                for name, p in poses.items():
                    if not L.is_base_block(name) or p[2] < 0.55:
                        continue
                    if not vis(name, p):
                        continue
                    for si, (cx, cy) in enumerate(L.TRANSFER_SLOTS):
                        if math.hypot(p[0] - cx, p[1] - cy) < 0.30:
                            per[si].append((p[2], name))
                for si, lst in enumerate(per):
                    if len(lst) < 2:
                        continue
                    lst.sort()
                    if lst[1][0] - lst[0][0] < 0.25:
                        continue
                    sx, sy = L.TRANSFER_SLOTS[si]
                    self._move_to(sx + L.BR_PICK_STANDOFF, sy, "L1",
                                  math.pi)
                    with self.lock:
                        self.carried = lst[0][1]        # 下面的块先放（塔基）
                        self.carried_extra = lst[1][1]  # 上面的块后放（中段）
                        self.carry_type = "base"
                        self.carry_roll = 0.0
                        self.carry_dz = CARRY_Z
                        self.extra_dz = CARRY_Z + L.BLOCK
                    self.get_logger().info(
                        "抓起 2 块叠放的塔基/中段：%s + %s"
                        % (self.carried, self.carried_extra))
                    self._tick_obs()
                    self.last_progress = time.time()
                    return True
                time.sleep(0.10)
            # 塔基/中段按规则成对供应；单块可能只是 TR 正在移动车头载物。
            # 此时宁可等待下一帧，也不能先把其中一块抢走。
            self.get_logger().info("等待同一摞的两块塔基/中段到齐")
            return False

        poses = self.gz.poses()
        best, best_z, best_d = None, -1.0, 1e9
        for name, p in poses.items():
            x, y, z = p[0], p[1], p[2]
            if z < 0.55:
                continue
            if item == "stone":
                if name != "stone_ball":
                    continue
                # 规则：球必须由 TR 直接递到 BR，不得落地。TR 会把球送到
                # BR 车体正前方，所以判据是“球在夹爪前 0.75 m、高度合适”。
                if not (0.60 <= z <= 1.25):
                    continue
                if (math.hypot(x - L.STONE_HANDOVER["x"],
                               y - L.STONE_HANDOVER["y"]) > 0.45
                        and math.hypot(x - sx, y - sy) > 0.85):
                    continue
            elif item == "top":
                if not L.is_top_block(name) or not self._near_slot(x, y):
                    continue
            else:
                if not L.is_base_block(name) or not self._near_slot(x, y):
                    continue
            if not vis(name, p):
                continue
            d = math.hypot(x - sx, y - sy)
            if z > best_z + 0.05 or (abs(z - best_z) <= 0.05 and d < best_d):
                best, best_z, best_d = name, z, d
        if best is None:
            self.get_logger().warn(
                "传递区没有 %s（车 %.2f,%.2f 朝向 %.2f）"
                % (item, sx, sy, yaw))
            self._penalize("pick_empty")
            return False
        p = poses[best]
        r33 = 1.0 - 2.0 * (p[3] * p[3] + p[4] * p[4])
        if item != "stone":
            self._move_to(p[0] + L.BR_PICK_STANDOFF, p[1], "L1",
                          math.pi)
        with self.lock:
            self.carried = best
            self.carried_extra = None
            self.carry_type = "stone" if best == "stone_ball" else item
            if item == "top":
                self.carry_roll = (0.0 if L.top_red_face_up(best, r33)
                                   else math.pi)
            else:
                self.carry_roll = 0.0
            self.carry_dz = CARRY_Z
        self.get_logger().info("抓起 %s（%s）" % (best, self.carry_type))
        if item != "stone":
            self._tick_obs()
        self.last_progress = time.time()
        return True

    def _return_top(self):
        """把无法放置的天空块放回交接区旁的空地，腾出夹爪。

        这是“补救动作”：耗时明显更长（开回交接区 + 缓慢下放），而且
        成功率低；失败时块仍留在夹爪里，可以再试。
        """
        with self.lock:
            model = self.carried
            roll = self.carry_roll
        if not model or self.carry_type != "top" or self.carried_extra:
            return False
        zx, zy, zl, zyaw = ZONES["TRANSFER"]
        self._move_to(zx, zy, zl, zyaw)
        spot_x, spot_y = RETURN_TOP_SPOT
        self._move_to(zx, zy, zl, math.pi / 2.0)
        with self.lock:
            sx = self.pos[0] + math.cos(self.yaw) * L.BR_FRONT_REACH
            sy = self.pos[1] + math.sin(self.yaw) * L.BR_FRONT_REACH
            sz = self.pos[2] + self.carry_dz
        pz = L.LEVEL_Z["L1"] + L.TOP_HALF
        if self.rng.random() < 0.30:
            time.sleep(1.2)
            self._penalize("return_top_fail")
            self.get_logger().warn(
                "放回天空块失败：块仍留在夹爪里，需要重试")
            return False
        for k in range(1, 15):
            a = k / 14.0
            with self.lock:
                self.held = [[model, sx + (spot_x - sx) * a,
                              sy + (spot_y - sy) * a,
                              sz + (pz - sz) * a, self.yaw, roll]]
            time.sleep(0.16)
        time.sleep(0.40)
        with self.lock:
            self.held = []
            self.carried = None
            self.carry_type = "none"
            self.carry_roll = 0.0
        self.get_logger().info(
            "无法放置天空块：已把 %s 放回交接区旁 (%.2f,%.2f)"
            % (model, spot_x, spot_y))
        self._tick_obs()
        return True

    def _place(self, tower_id, item, allow_blue=False, award_points=True):
        t = L.TOWER_BY_ID.get(tower_id)
        if t is None:
            return False
        wx, wy, _, yaw = L.tower_stand_pose(t)
        self._move_to(wx, wy, t["level"], yaw)
        with self.lock:
            model = self.carried
            extra = self.carried_extra
            roll = self.carry_roll
        if not model:
            self._penalize("place_empty")
            return False
        # 必须站到充分近、且在同一层，才允许释放方块（不能隔空放）
        with self.lock:
            dx = self.pos[0] - t["x"]
            dy = self.pos[1] - t["y"]
            dz = self.pos[2] - L.LEVEL_Z[t["level"]]
        reach = 1.15
        dist = math.hypot(dx, dy)
        if dist > reach or abs(dz) > 0.20:
            self._penalize("place_far")
            self.get_logger().warn(
                "离塔 %s 太远（%.2f m > %.2f m，dz=%.2f），先靠近再放"
                % (tower_id, dist, reach, dz))
            return False
        idx = L.stack_index_for(item)
        z = L.stack_z(t["level"], idx)
        if (item == "top" and not allow_blue
                and not L.top_red_face_up(model, math.cos(roll))):
            self._penalize("top_wrong_color")
            return False
        near = [p[2] for n, p in self.gz.poses().items()
                if n != model and n != extra and L.is_game_block(n)
                and math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32]
        # 塔基 + 中段成对：空塔一次性把两层叠上去（一起拿、一起放）
        pair = (item == "base" and extra and len(near) == 0
                and t["level"] in ("L1", "L2"))
        self.get_logger().info("塔 %s 现有 %d 块 %s -> 目标 z=%.3f%s"
                               % (tower_id, len(near),
                                  [round(v, 3) for v in near], z,
                                  "（成对放 base+mid）" if pair else ""))
        for name, p in self.gz.poses().items():
            if name in (model, extra):
                continue
            if not L.is_game_block(name):
                continue
            if (math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.30
                    and abs(p[2] - z) < 0.22):
                self._penalize("place_occupied")
                # 该层已被占用说明塔记忆过期（例如对手刚放上去一块）。
                # 立即用物理观测纠正缓存，否则决策层会一直看到“缺一块”，
                # 每 1.25 s 对同一座塔重发 PLACE，直到终场。
                lvl = t["level"]
                base_z = L.LEVEL_Z[lvl] + L.BLOCK_HALF
                mid_z = L.LEVEL_Z[lvl] + L.BLOCK + L.BLOCK_HALF
                top_z = L.stack_z(lvl, 2)
                base_mid = []
                if any(abs(v - base_z) < 0.10 for v in near):
                    base_mid.append("base")
                if any(abs(v - mid_z) < 0.10 for v in near):
                    base_mid.append("mid")
                top_present = any(abs(v - top_z) < 0.12 for v in near)
                top_color = None
                if top_present and L.is_top_block(name):
                    r33 = 1.0 - 2.0 * (p[3] * p[3] + p[4] * p[4])
                    top_color = ("red" if L.top_red_face_up(name, r33)
                                 else "blue")
                self._cache_own_tower_state(
                    tower_id, base_mid=base_mid,
                    top_present=top_present, top_color=top_color)
                return False
        placed = [(model, idx, roll)]
        if pair:
            placed.append((extra, idx + 1, 0.0))
        with self.lock:
            # 塔块最终只允许落在四个轴对齐方向之一，取与当前车头
            # 最接近的方向，避免松手瞬间扭块，也减少旋转包络碰撞。
            quarter = math.pi / 2.0
            place_yaw = round(self.yaw / quarter) * quarter
            start_x = self.pos[0] + math.cos(self.yaw) * L.BR_FRONT_REACH
            start_y = self.pos[1] + math.sin(self.yaw) * L.BR_FRONT_REACH
            start_z = self.pos[2] + self.carry_dz
            extra_z = self.pos[2] + self.extra_dz
            start = []
            for k, (nm, i, rl) in enumerate(placed):
                start.append((nm, start_x, start_y,
                              start_z if k == 0 else extra_z,
                              self.yaw, rl))
            self.carried = None
            self.carried_extra = None
            self.carry_roll = 0.0
            # 夹爪先从车头伸出到塔位，再下降释放。
            self.held = [list(it) for it in start]
        for k in range(1, 9):
            a = k / 8.0
            with self.lock:
                held = []
                for j, (nm, i, rl) in enumerate(placed):
                    sx, sy, sz = start[j][1:4]
                    yaw = self.yaw + norm_angle(place_yaw - self.yaw) * a
                    held.append([
                        nm,
                        sx + (t["x"] - sx) * a,
                        sy + (t["y"] - sy) * a,
                        sz + (L.stack_z(t["level"], i) + 0.02 - sz) * a,
                        yaw, rl])
                self.held = held
            time.sleep(0.06)
        time.sleep(0.25)
        for k in range(1, 6):
            with self.lock:
                self.held = [[nm, t["x"], t["y"],
                              L.stack_z(t["level"], i) + 0.02 - 0.004 * k,
                              place_yaw, rl] for nm, i, rl in placed]
            time.sleep(0.06)
        time.sleep(0.3)
        with self.lock:
            self.held = []
            if self.carried is None and self.carried_extra is None:
                self.carry_type = "none"
        time.sleep(0.35)
        placed_layers = set()
        base_z = L.LEVEL_Z[t["level"]] + L.BLOCK_HALF
        mid_z = L.LEVEL_Z[t["level"]] + L.BLOCK + L.BLOCK_HALF
        top_z = L.stack_z(t["level"], 2)
        for z in near + [L.stack_z(t["level"], i) for _n, i, _r in placed]:
            if abs(z - base_z) < 0.08:
                placed_layers.add("base")
            if abs(z - mid_z) < 0.08:
                placed_layers.add("mid")
            if abs(z - top_z) < 0.08:
                placed_layers.add("top")
        base_mid = [x for x in ("base", "mid") if x in placed_layers]
        top_present = "top" in placed_layers
        top_color = None
        if top_present and placed and placed[-1][1] == 2:
            top_color = ("red" if math.cos(placed[-1][2]) >= 0.0
                         else "blue")
        self._cache_own_tower_state(
            tower_id, base_mid=base_mid,
            top_present=top_present, top_color=top_color)
        # 刚放完的塔在几秒内不接受任何翻转/重放：决策可能用的是放置前
        # 的快照，这条冷却把这类竞态挡在执行层。
        self.flip_cooldown_until[tower_id] = time.time() + 3.0
        lost = False
        for nm, i, _rl in placed:
            q = self.gz.pose(nm)
            if q is not None and (
                    math.hypot(q[0] - t["x"], q[1] - t["y"]) > 0.40
                    or abs(q[2] - L.stack_z(t["level"], i)) > 0.35):
                lost = True
                self._penalize("place_lost")
                self.get_logger().warn("方块 %s 放下后滑出塔位（%.2f, %.2f, %.2f）"
                                       % (nm, q[0], q[1], q[2]))
        for nm, i, _rl in placed:
            kind = "base" if i == 0 else ("mid" if i == 1 else "top")
            pts = POINTS[t["level"]][kind] if award_points else 0
            self.score += pts
            self.get_logger().info("放置 %s -> %s（%s，+%d 分，总分 %d）"
                                   % (kind, tower_id, t["level"], pts,
                                      self.score))
            self.pub_prog.publish(String(data=json.dumps({
                "robot": self.robot, "tower": tower_id, "level": t["level"],
                "item": kind, "points": pts, "score": self.score},
                ensure_ascii=False)))
        return not lost

    def _deliver_stone(self):
        # 从中央基座西侧朝东递交，这是 BR 自 L2 西沿上来后的最短路线。
        self._move_to(-0.80, 0.0, "L2", 0.0)
        with self.lock:
            model = self.carried
        if not model:
            self._penalize("stone_empty")
            return False
        z = L.LEVEL_Z["L2"] + L.CENTER_PEDESTAL["h"] + L.STONE_R
        with self.lock:
            x, y = self.pos[0], self.pos[1]
            start = [x + math.cos(self.yaw) * L.BR_FRONT_REACH,
                     y + math.sin(self.yaw) * L.BR_FRONT_REACH,
                     self.pos[2] + CARRY_Z]
            self.carried = None
            self.carry_type = "none"
            self.carry_roll = 0.0
            self.held = [[model, start[0], start[1], start[2], 0.0, 0.0]]
        # 先在基座西侧把球抬高，越过基座边缘后再向东伸出。
        x_start, y_start, z_start = start
        for k in range(1, 7):
            a = k / 6.0
            with self.lock:
                self.held = [[model,
                              x_start, y_start,
                              z_start + (z - z_start) * a,
                              0.0, 0.0]]
            time.sleep(0.045)
        for k in range(1, 7):
            a = k / 6.0
            with self.lock:
                self.held = [[model,
                              x_start * (1.0 - a),
                              y_start,
                              z,
                              0.0, 0.0]]
            time.sleep(0.045)
        time.sleep(0.25)
        with self.lock:
            self.held = []
        self.score += 250
        self.last_progress = time.time()
        self.get_logger().info("★ 五色石已安放到中央基座，+250 分（总分 %d）"
                               % self.score)
        self.pub_prog.publish(String(data=json.dumps({
            "robot": self.robot, "stone": True, "score": self.score})))
        return True

    def _observe_top(self, tower_id):
        """移动到指定塔的可观察作业位，用 120° 彩色相机确认顶面。"""
        t = L.TOWER_BY_ID.get(tower_id)
        if t is None or self.carried or self.carried_extra:
            return False
        wx, wy, _ = L.tower_work_point(t)
        self._move_to(wx, wy, t["level"])
        camera_yaw = math.atan2(t["y"] - wy, t["x"] - wx)
        self._rotate_camera_to(camera_yaw)
        self._dwell_observation()
        self._tick_obs()
        mem = self.tower_memory.get(tower_id, {})
        if (mem.get("top_present") is None
                or not mem.get("color_in_range")
                or mem.get("occluded_by")):
            self.get_logger().warn(
                "观察 %s 时仍无法判断塔顶存在性（距离内=%s，遮挡=%s）"
                % (tower_id, mem.get("color_in_range", False),
                   mem.get("occluded_by", [])))
            return False
        if mem.get("top_present") is False:
            self.get_logger().info(
                "观察 %s：确认当前没有塔顶" % tower_id)
            return True
        if mem.get("top_color") is None:
            self.get_logger().warn(
                "观察 %s 时塔顶颜色仍不可见（遮挡=%s）"
                % (tower_id, mem.get("occluded_by", [])))
            return False
        self.get_logger().info(
            "观察 %s 塔顶：%s（来源层 %s）"
            % (tower_id, mem["top_color"], mem.get("top_seen_from")))
        return True

    def _look_at_top(self, tower_id):
        """车体不动，仅转动云台观察相机距离内的塔顶。"""
        t = L.TOWER_BY_ID.get(tower_id)
        if t is None:
            return False
        with self.lock:
            sx, sy = self.pos[0], self.pos[1]
        camera_yaw = math.atan2(t["y"] - sy, t["x"] - sx)
        self._rotate_camera_to(camera_yaw)
        self._dwell_observation()
        self._tick_obs()
        mem = self.tower_memory.get(tower_id, {})
        ok = bool(
            mem.get("color_in_range")
            and not mem.get("occluded_by")
            and mem.get("top_present") is not None)
        self.get_logger().info(
            "云台观察 %s：%s" %
            (tower_id, "成功" if ok else "目标仍不可见"))
        return ok

    def _park_carried_top(self, tower, wx, wy, yaw):
        """把手里天空块放到作业位后方的平地，返回其绝对位姿。"""
        with self.lock:
            model = self.carried
            roll = self.carry_roll
            sx = self.pos[0] + math.cos(self.yaw) * L.BR_FRONT_REACH
            sy = self.pos[1] + math.sin(self.yaw) * L.BR_FRONT_REACH
            sz = self.pos[2] + self.carry_dz
        if not model:
            return None
        level = tower["level"]
        px = wx - 0.85 * math.cos(yaw)
        py = wy - 0.85 * math.sin(yaw)
        pz = L.LEVEL_Z[level] + L.TOP_HALF
        with self.lock:
            self.carried = None
            self.carry_type = "none"
            self.carry_roll = 0.0
        for k in range(1, 13):
            a = k / 12.0
            # 抬高走弧线，避免方块从车体内部穿过去。
            bump = 1.15 * math.sin(math.pi * a)
            with self.lock:
                self.held = [[model, sx + (px - sx) * a,
                              sy + (py - sy) * a,
                              sz + (pz - sz) * a + bump, yaw, roll]]
            time.sleep(0.08)
        time.sleep(0.30)
        with self.lock:
            self.held = []
            self.carried = None
            self.carry_type = "none"
            self.carry_roll = 0.0
            self.parked = [model, px, py, pz, yaw, roll]
        self.get_logger().info(
            "手持天空块翻顶：先把 %s 暂放到 %.2f,%.2f" % (model, px, py))
        time.sleep(0.60)
        self._tick_obs()
        return [model, px, py, pz, yaw, roll]

    def _retrieve_parked_top(self, parked):
        """翻顶结束后把暂放的天空块捡回夹爪。"""
        model, px, py, pz, _pyaw, roll = parked
        with self.lock:
            sx = self.pos[0] + math.cos(self.yaw) * L.BR_FRONT_REACH
            sy = self.pos[1] + math.sin(self.yaw) * L.BR_FRONT_REACH
            sz = self.pos[2] + self.carry_dz
            self.parked = None
            # 翻顶过程中被抬起的塔顶若没能放回，不能继续冒充手里的块。
            self.carried = None
            self.carried_extra = None
        time.sleep(0.35)
        for k in range(1, 11):
            a = k / 10.0
            bump = 1.15 * math.sin(math.pi * a)
            with self.lock:
                self.held = [[model, px + (sx - px) * a,
                              py + (sy - py) * a,
                              pz + (sz - pz) * a + bump, self.yaw, roll]]
            time.sleep(0.08)
        time.sleep(0.25)
        with self.lock:
            self.held = []
            self.carried = model
            self.carry_type = "top"
            self.carry_roll = roll
            self.carry_dz = CARRY_Z
        self.get_logger().info("翻顶完成，重新取回天空块 %s" % model)
        self._tick_obs()
        return True

    def _flip_top(self, tower_id, target_color="red"):
        """抬起指定塔顶，翻到指定颜色后放回同一塔。

        手里拿着天空块时也允许翻顶：先把块暂放到作业位后方，翻完再取回，
        因此比空手翻顶多花数秒，并有约 12% 的失败概率。
        """
        t = L.TOWER_BY_ID.get(tower_id)
        if t is None or self.carried_extra:
            return False
        carrying = bool(self.carried)
        if carrying and self.carry_type != "top":
            return False
        wx, wy, _, yaw = L.tower_stand_pose(t)
        self._move_to(wx, wy, t["level"], yaw)
        tops = []
        for name, p in self.gz.poses().items():
            if (L.is_top_block(name)
                    and math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32):
                tops.append((p[2], name, p))
        if not tops:
            self._penalize("flip_no_top")
            return False
        _z, top_name, top_pose = max(tops, key=lambda v: v[0])
        r33 = 1.0 - 2.0 * (
            top_pose[3] * top_pose[3] + top_pose[4] * top_pose[4])
        is_red = L.top_red_face_up(top_name, r33)
        desired_red = target_color == "red"
        if is_red == desired_red:
            self.get_logger().info(
                "%s 塔顶已经是%s面朝上" %
                (tower_id, "红" if desired_red else "蓝"))
            return True
        if carrying and self.rng.random() < 0.12:
            self._penalize("flip_carry_fail")
            self.get_logger().warn(
                "手持天空块翻顶失败：夹爪被占，放弃 %s 的翻顶" % tower_id)
            return False
        parked = None
        if carrying:
            parked = self._park_carried_top(t, wx, wy, yaw)
            if parked is None:
                return False
        ok = False
        try:
            with self.lock:
                self.carried = top_name
                self.carried_extra = None
                self.carry_type = "top"
                self.carry_roll = 0.0 if desired_red else math.pi
                self.carry_dz = CARRY_Z
            self.get_logger().info(
                "抬起 %s 的塔顶 %s，翻转为%s面朝上后放回" %
                (tower_id, top_name, "红" if desired_red else "蓝"))
            ok = self._place(
                tower_id, "top", allow_blue=not desired_red,
                award_points=False)
        finally:
            if parked is not None:
                ok = self._retrieve_parked_top(parked) and ok
        if ok:
            self.flip_cooldown_until[tower_id] = time.time() + 15.0
        return ok

    # ------------------------------------------------------------ 指令
    def _on_cmd(self, msg):
        if self.busy:
            return
        try:
            cmd = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if cmd.get("op") is None:
            return
        # HOLD 不算“有进展”：连续 HOLD 才会被判定为空转卡死
        if cmd.get("op") != "HOLD":
            self.last_progress = time.time()
        self.busy = True
        threading.Thread(target=self._run, args=(cmd,), daemon=True).start()

    def _run(self, cmd):
        op = cmd.get("op")
        self.deadline = time.time() + CMD_TIMEOUT
        self.state = "busy"
        self.op = op
        self.get_logger().info("执行 %s %s" % (
            op, json.dumps(cmd.get("args", {}), ensure_ascii=False)))
        try:
            ok = self._dispatch(cmd)
            if not ok:
                self._penalize("fail:" + op)
        except ObservationPreempted as exc:
            self.get_logger().info("%s 提前让行：%s" % (op, exc))
            ok = True
        except TimeoutError:
            self._penalize("timeout:" + op)
        except Exception as exc:
            self.get_logger().error("指令失败 %s：%s" % (op, exc))
            self._penalize("error:" + op)
        finally:
            self.state = "idle"
            self.op = None
            self.busy = False
            self._tick_obs()

    def _dispatch(self, cmd):
        op = cmd.get("op")
        args = cmd.get("args") or {}
        if op == "GOTO_ZONE":
            z = ZONES.get(str(args.get("zone", "")).upper())
            if z is None:
                return False
            with self.lock:
                d = math.hypot(self.pos[0] - z[0], self.pos[1] - z[1])
            if d > 0.20 or L.level_from_z(self.pos[2]) != z[2]:
                self._move_to(z[0], z[1], z[2], z[3])
            return True
        if op == "PICK":
            return self._pick(args.get("item", "base"))
        if op == "PLACE_TOWER":
            return self._place(args.get("tower"), args.get("item", "base"))
        if op == "DELIVER_STONE":
            return self._deliver_stone()
        if op == "OBSERVE_TOP":
            return self._observe_top(str(args.get("tower", "")))
        if op == "LOOK_AT_TOP":
            return self._look_at_top(str(args.get("tower", "")))
        if op == "FLIP_TOP":
            return self._flip_top(
                str(args.get("tower", "")),
                str(args.get("target_color", "red")))
        if op == "BACK_OFF":
            return self._back_off()
        if op == "SCAN":
            return self._scan_camera(args.get("towers") or [])
        if op == "SCAN_HERE":
            return self._scan_here(
                args.get("towers") or [], args.get("raise", True))
        if op == "RETURN_TOP":
            return self._return_top()
        if op == "HOLD":
            seconds = min(15.0, max(0.5, float(args.get("seconds", 1.0))))
            with self.lock:
                sx, sy = self.pos[0], self.pos[1]
            self._rotate_camera_to(math.atan2(
                L.TRANSFER["y"] - sy, L.TRANSFER["x"] - sx))
            self.get_logger().info("原地等待 %.1f s" % seconds)
            t_end = time.time() + seconds
            while time.time() < t_end:
                if self._transfer_activity_visible():
                    self.get_logger().info(
                        "交接区出现物料或 TR，提前结束原地等待")
                    break
                time.sleep(0.10)
            return True
        self.get_logger().warn("不支持的指令：%s" % op)
        return False

    # ------------------------------------------------------------ 观测
    def _tick_obs(self):
        now = time.time()
        if (self.state == "idle" and now - self.last_progress > STALL_SEC
                and now - self.stall_mark > STALL_SEC
                and now - self.wall_t0 < TOTAL_TIME):
            self.stall_mark = now
            self._penalize("br_stall")
        try:
            obs = self._build_obs()
        except Exception as exc:
            self.get_logger().warn("观测生成失败：%s" % exc)
            return
        self.pub_obs.publish(String(data=json.dumps(obs, ensure_ascii=False)))

    def _tower_legal(self, t):
        """红队：L2 全部公共；L1 的专属塔只在本方半场，公共塔共用。"""
        if t["level"] == "L2" or t["owner"] == "public":
            return True
        side = -1.0 if self.team == "red" else 1.0
        return t["x"] * side > 0

    def _tower_passage_cost(self, target, sx, sy):
        """估计前往目标工位时擦过已计分塔块的代价。"""
        tx, ty, target_level, _target_yaw = L.tower_stand_pose(target)
        scored_cost = 0.0
        blockers = []
        for other in L.TOWERS:
            if other["id"] == target["id"] or other["level"] != target_level:
                continue
            mem = self.tower_memory.get(other["id"], {})
            stack = list(mem.get("base_mid", []))
            if mem.get("top_present"):
                stack.append("top")
            if not stack:
                continue
            dist, along = self._point_segment_distance(
                other["x"], other["y"], sx, sy, tx, ty)
            corridor_radius = 1.05 if target_level == "L2" else 0.75
            obstacle_points = sum(
                POINTS[target_level].get(kind, 0) for kind in stack)
            near_route = (0.06 < along < 0.96 and dist < corridor_radius)
            crosses_west_east = bool(
                target_level == "L2" and sx * tx < 0.0
                and sx * other["x"] > 0.0)
            if near_route:
                proximity = 1.0 - dist / corridor_radius
                scored_cost += obstacle_points * 0.10 * proximity
                blockers.append(other["id"])
            elif crosses_west_east:
                # 从 L2 一侧横穿到另一侧时，入口侧两座已建塔即使不在
                # 直线最短距离内，也会压缩实际通道。
                scored_cost += obstacle_points * 0.05
                blockers.append(other["id"])
        fixed_cost = 0.0
        if target_level == "L2":
            # L2 的中央石座和两座西侧塔共同压缩了东西向通道。
            dist, along = self._point_segment_distance(
                L.CENTER_PEDESTAL["x"], L.CENTER_PEDESTAL["y"],
                sx, sy, tx, ty)
            if 0.08 < along < 0.92 and dist < 0.72:
                fixed_cost = 5.0 * (1.0 - dist / 0.72)
        return {
            "passage_cost": round(scored_cost + fixed_cost, 2),
            "scored_block_passage_cost": round(scored_cost, 2),
            "fixed_passage_cost": round(fixed_cost, 2),
            "blocking_scored_towers": blockers,
        }

    def _build_obs(self):
        poses = self.gz.poses()
        with self.lock:
            sx, sy, sz = self.pos
            yaw = self.yaw
            camera_yaw = norm_angle(yaw + self.camera_yaw)
            carried = self.carry_type
            state = self.state
            op = self.op
            mine = {self.carried, self.carried_extra}
            if self.parked:
                mine.add(self.parked[0])
            mine.update(it[0] for it in self.held)
            pen = json.loads(json.dumps(self.penalty))
        nx = sx + self.rng.gauss(0.0, self.noise_xy)
        ny = sy + self.rng.gauss(0.0, self.noise_xy)
        my_level = L.level_from_z(sz)

        tower_blocks = {t["id"]: [] for t in L.TOWERS}
        slots = [[], []]
        stone_xyz = None
        for name, p in poses.items():
            if name in mine:
                continue
            x, y, z = p[0], p[1], p[2]
            if name == "stone_ball":
                stone_xyz = (x, y, z)
                continue
            if L.is_base_block(name):
                kind = "base"
            elif L.is_top_block(name):
                kind = "top"
            else:
                continue
            hit = False
            for i, (tx, ty) in enumerate(L.TRANSFER_SLOTS):
                if math.hypot(x - tx, y - ty) < 0.38 and z > 0.55:
                    slots[i].append(kind)
                    hit = True
                    break
            if hit:
                continue
            for t in L.TOWERS:
                if math.hypot(x - t["x"], y - t["y"]) <= 0.30:
                    r33 = 1.0 - 2.0 * (p[3] * p[3] + p[4] * p[4])
                    tower_blocks[t["id"]].append((z, kind, r33, name))
                    break

        now = time.time()
        self._update_perception_state(
            now, nx, ny, sz, yaw, camera_yaw, tower_blocks)
        towers = []
        local_scan_targets = []
        full = 0
        full_public = 0
        full_private = 0
        for t in L.TOWERS:
            # 规则：L2 全部公共；L1 只能在自己半场建（红=西半场）。
            # 场上塔况可以“看见”，但不能把对面半场的私用塔当成候选。
            legal = self._tower_legal(t)
            detected_now = self._in_view(
                nx, ny, yaw, t["x"], t["y"])
            mem = self.tower_memory.setdefault(t["id"], {})
            presence_age = now - mem.get("present_at", -1e9)
            vis = bool(detected_now or
                       (mem.get("present_at") is not None
                        and presence_age <= PRESENCE_MEMORY_SEC))
            blocks = tower_blocks[t["id"]]
            # 塔基/中段是谁放的：抢对手的 base/mid 再补顶是合法攻击手段，
            # 但这种塔不能算进保护法（只有三层都是本方放的才算）。
            if blocks:
                own_bm = True
                for _bz, bkind, _br33, bname in blocks:
                    if (bkind in ("base", "mid")
                            and not bname.startswith("base_red_")):
                        own_bm = False
                        break
                mem["own_base_mid"] = own_bm
            base_mid = list(mem.get("base_mid", []))
            top_present = mem.get("top_present")
            top_presence_known = top_present is not None
            top_color = mem.get("top_color")
            top_red_up = top_color == "red"
            toppled = bool(mem.get("toppled", False))
            stack = list(base_mid)
            if top_present:
                stack.append("top")
            # 塔基/中段按不可消失的静态结构处理，不再从少一块推断损坏。
            if toppled:
                tower_state = "toppled"
            elif not top_presence_known:
                tower_state = "top_unknown"
            elif top_present and top_color is None:
                tower_state = "top_color_unknown"
            elif len(stack) == 3 and top_red_up:
                tower_state = "complete"
            elif len(stack) == 3:
                tower_state = "top_wrong_color"
            elif stack:
                tower_state = "building"
            else:
                tower_state = "empty"
            if (legal and tier_complete(stack, top_red_up)
                    and mem.get("own_base_mid", False)):
                full += 1
                if t["owner"] == "public":
                    full_public += 1
                else:
                    full_private += 1
            d = math.hypot(t["x"] - nx, t["y"] - ny)
            passage = self._tower_passage_cost(t, nx, ny)
            top_checked_age = (
                now - mem["top_checked_at"]
                if mem.get("top_checked_at") is not None else None)
            top_color_age = (
                now - mem["top_seen_at"]
                if mem.get("top_seen_at") is not None else None)
            team_side = -1.0 if self.team == "red" else 1.0
            home_private = (t["owner"] != "public"
                            and t["x"] * team_side > 0.0)
            if home_private:
                color_recheck_sec = None
                color_recheck_policy = "immutable_home_private"
            elif t["owner"] != "public":
                color_recheck_sec = 9.0
                color_recheck_policy = "opponent_private_variable"
            elif t["level"] == "L1":
                color_recheck_sec = PUBLIC_L1_TOP_COLOR_STALE_SEC
                color_recheck_policy = "public_l1_fast"
            else:
                color_recheck_sec = PUBLIC_L2_TOP_COLOR_STALE_SEC
                color_recheck_policy = "public_l2_slow"
            top_color_stale = bool(
                top_color is not None and color_recheck_sec is not None
                and top_color_age is not None
                and top_color_age > color_recheck_sec)
            color_recheck_needed = bool(
                top_present and (
                    top_color is None
                    or top_color_stale
                    or (bool(mem.get("occluded_by"))
                        and color_recheck_sec is not None)))
            # 两层塔被相机确认“暂时没有塔顶”后，塔体在中远距离的
            # 170° 回波不会再变化。若只在结构变化时复检，就会永远漏掉
            # 对方后来补上的天空块，因此对仍在施工的已知塔体定期复检。
            periodic_top_check = bool(
                base_mid
                and top_presence_known and not top_present
                and (top_checked_age is None
                     or top_checked_age >= self.top_presence_recheck_sec))
            if periodic_top_check:
                mem["needs_top_check"] = True
                mem["top_check_reason"] = "periodic_recheck"
            needs_top_check = bool(
                base_mid and (
                    not top_presence_known
                    or mem.get("needs_top_check", False)))
            scan_needed = bool(
                not top_presence_known or needs_top_check
                or color_recheck_needed)
            camera_reachable = bool(
                d <= self.color_range and not mem.get("occluded_by"))
            if not top_presence_known:
                inspection_age_pressure = 1.0
            elif color_recheck_needed:
                interval = color_recheck_sec or self.top_presence_recheck_sec
                inspection_age_pressure = min(
                    1.0, max(0.0, float(top_color_age or 0.0)) / interval)
            elif needs_top_check:
                inspection_age_pressure = min(
                    1.0, max(0.0, float(top_checked_age or 0.0))
                    / self.top_presence_recheck_sec)
            else:
                inspection_age_pressure = 0.0
            distance_pressure = max(
                0.0, 1.0 - d / max(0.1, self.color_range))
            inspection_priority = (
                0.68 * inspection_age_pressure
                + 0.32 * distance_pressure if scan_needed else 0.0)
            if (scan_needed and camera_reachable
                    and mem.get("present_at") is not None):
                local_scan_targets.append(
                    (inspection_priority, t["id"]))
            # 下位机知道真实路线与耗时：给决策层一个可直接用的 ETA
            cross = 0.0
            if t["level"] != my_level:
                cross = 9.0 + (3.0 if t["level"] == "L2" else 0.0)
            if t["level"] == "L2" and t["x"] > 0.0:
                zone = "opponent_half"
                risk = "high"
                risk_penalty = 14.0
            elif t["level"] == "L2":
                zone = "home_half_public"
                risk = "medium"
                risk_penalty = 7.0
            elif t["owner"] == "public":
                zone = "center_public"
                risk = "medium"
                risk_penalty = 8.0
            elif not legal:
                zone = "opponent_private"
                risk = "high"
                risk_penalty = 16.0
            else:
                zone = "home_private"
                risk = "low"
                risk_penalty = 1.0
            hostile = bool(t["owner"] != "public" and not legal)
            enemy_controlled = bool(hostile or zone == "opponent_half")
            towers.append({
                "id": t["id"], "level": t["level"], "owner": t["owner"],
                "visible": bool(vis),
                "stack": stack if vis else [],
                # 不可见时不能作为放置目标，但此前由 170° 传感器确认的
                # 塔体结构仍可支持“是否该从交接区取天空块”这类决策。
                "known_stack": list(stack),
                "known_stack_size": len(stack),
                "observed_before": mem.get("present_at") is not None,
                "placeable": bool(legal),
                "hostile": hostile,
                "enemy_controlled": enemy_controlled,
                "state": tower_state if vis else "unknown",
                "top_red": bool(top_red_up),
                "top_present": bool(top_present),
                "top_presence_known": bool(top_presence_known),
                "top_presence": ("present" if top_present else "absent"
                                 if top_presence_known else "unknown"),
                "top_color": top_color or "unknown",
                "needs_top_check": needs_top_check,
                "top_check_reason": mem.get("top_check_reason", "unobserved"),
                "top_checked_age_sec": (
                    round(top_checked_age, 1)
                    if top_checked_age is not None else None),
                "top_color_age_sec": (
                    round(top_color_age, 1)
                    if top_color_age is not None else None),
                "top_color_stale": top_color_stale,
                "top_color_recheck_sec": color_recheck_sec,
                "top_color_recheck_policy": color_recheck_policy,
                "color_recheck_needed": color_recheck_needed,
                "flip_cooldown_sec": round(max(
                    0.0, self.flip_cooldown_until.get(t["id"], 0.0) - now), 1),
                "camera_reachable": camera_reachable,
                "inspection_priority": round(inspection_priority, 3),
                "top_observed_from": mem.get("top_seen_from"),
                "can_see_top_color_now": bool(
                    top_present and mem.get("color_in_range")
                    and not mem.get("occluded_by")),
                "color_observation_stable": bool(
                    mem.get("color_observation_stable", False)),
                "color_occluded_by": list(mem.get("occluded_by", [])),
                "detected_now": bool(detected_now),
                "presence_age_sec": (
                    round(presence_age, 1)
                    if mem.get("present_at") is not None else None),
                "zone": zone,
                "risk": risk,
                "risk_penalty": risk_penalty,
                "range": "near" if d < 2.0 else "far",
                "eta_sec": round(2.2 + d / 1.9 + cross, 1),
                **passage,
            })

        public_requirement_satisfied = full_public >= 1
        public_towers = [
            t for t in towers
            if t["owner"] == "public" and t["visible"]
            and t["state"] != "toppled"
        ]
        public_started = any(t["stack"] for t in public_towers)

        def accepts_current(t):
            if carried == "stone":
                return False
            if carried == "top":
                return (len(t["stack"]) == 2
                        and t.get("top_presence_known")
                        and not t.get("top_present"))
            if carried in ("base", "mid"):
                return len(t["stack"]) < 2
            return True

        anchor = None
        if public_towers:
            if public_requirement_satisfied:
                pool = [t for t in public_towers
                        if t["state"] == "complete"]
            elif public_started:
                # 锚塔一经开工便锁定，不因当前手持层级的兼容性而更换。
                pool = [t for t in public_towers if t["stack"]]
            else:
                pool = [t for t in public_towers if accepts_current(t)]
            if pool:
                anchor = min(
                    pool,
                    key=lambda t: (-len(t["stack"]), t["eta_sec"]))
        anchor_id = anchor["id"] if anchor else None
        if anchor is None:
            anchor_state = "none"
        elif anchor["state"] == "complete":
            anchor_state = "complete"
        elif anchor["stack"]:
            anchor_state = "building"
        else:
            anchor_state = "not_started"

        for t in towers:
            if public_requirement_satisfied:
                role = ("public_quota_complete" if t["id"] == anchor_id
                        else "public_quota_satisfied"
                        if t["owner"] == "public" else "second_full_candidate")
                marginal = 0.0
            elif t["id"] == anchor_id:
                role = "public_anchor"
                marginal = 12.0
            elif t["owner"] == "public":
                role = "public_not_selected"
                marginal = 0.0
            else:
                role = "second_full_candidate"
                marginal = 0.0
            t["law_role"] = role
            t["law_marginal_value"] = marginal

        transfer = self._transfer_perception(
            now, nx, ny, yaw, slots, stone_xyz)
        transfer_vis = transfer["visible"]
        items = transfer["items"]
        stacks = transfer["stacks"]

        now = time.time()
        smem = self.stone_memory
        stone_visible = bool(
            carried == "stone"
            or (stone_xyz is not None
                and self._in_view(nx, ny, yaw, stone_xyz[0], stone_xyz[1])))
        stone_loc = smem["last_location"]
        if carried == "stone":
            stone_loc = "carried"
            smem.update({
                "last_seen_at": now, "last_location": stone_loc,
                "last_xyz": tuple(self.pos), "missing_since": None,
                "suspected_opponent_taken": False,
                "stolen_probability": 0.0, "evidence": "none"})
        elif stone_xyz is not None and stone_visible:
            x, y, z = stone_xyz
            tr_pose = poses.get("tr_actor")
            carried_by_tr = bool(
                tr_pose is not None and z > 0.80
                and math.hypot(x - tr_pose[0], y - tr_pose[1]) < 0.75)
            if carried_by_tr:
                stone_loc = "carried_by_tr"
            elif z > 1.5:
                stone_loc = "center"
            elif math.hypot(x - L.STONE_HANDOVER["x"],
                            y - L.STONE_HANDOVER["y"]) < 0.45 and z > 0.80:
                stone_loc = "transfer"
            elif L.in_transfer(x, y):
                stone_loc = "transfer"
            elif abs(z - (L.STONE_PEDESTAL["h"] + L.STONE_R)) < 0.15:
                stone_loc = "stone_base"
            else:
                stone_loc = "loose"
            smem.update({
                "last_seen_at": now, "last_location": stone_loc,
                "last_xyz": (x, y, z), "missing_since": None,
                "suspected_opponent_taken": False,
                "stolen_probability": 0.0, "evidence": "none"})
        elif stone_xyz is not None:
            # 球还在场上但不在当前视野中：保留最后一次观测位置。
            stone_loc = ("last_seen_" + smem["last_location"]
                         if smem["last_location"] != "unknown" else "unknown")
        else:
            # 球从场上完全消失，而 BR 没有持有或送达。TR 的交接协议
            # 不会主动丢球，因此在交接点消失的置信度最高；若最后在石座
            # 上，则给对方留出完整搬运周期后再提高“被抢”概率。
            if smem["missing_since"] is None:
                smem["missing_since"] = now
            missing_age = now - smem["missing_since"]
            last_loc = smem["last_location"]
            if last_loc in ("transfer", "last_seen_transfer") and missing_age > 1.5:
                smem["suspected_opponent_taken"] = True
                smem["stolen_probability"] = 0.85
                smem["evidence"] = "handover_object_disappeared_without_pickup"
            elif last_loc == "stone_base" and missing_age > 25.0:
                smem["suspected_opponent_taken"] = True
                smem["stolen_probability"] = 0.55
                smem["evidence"] = "stone_base_empty_after_expected_trip"
            elif last_loc == "carried_by_tr" and missing_age > 5.0:
                smem["suspected_opponent_taken"] = True
                smem["stolen_probability"] = 0.45
                smem["evidence"] = "lost_while_visible_on_tr"
            else:
                smem["suspected_opponent_taken"] = False
                smem["stolen_probability"] = 0.15
                smem["evidence"] = "object_not_currently_visible"
            stone_loc = "missing"
        stone_age = (round(now - smem["last_seen_at"], 1)
                     if smem["last_seen_at"] is not None else None)
        local_scan_targets.sort(reverse=True)
        near_tower_id = None
        nearest_tower_dist = 1e9
        for tower in L.TOWERS:
            tx, ty, tower_level, _tower_yaw = L.tower_stand_pose(tower)
            if tower_level != my_level:
                continue
            tower_dist = math.hypot(sx - tx, sy - ty)
            if tower_dist < nearest_tower_dist:
                near_tower_id = tower["id"]
                nearest_tower_dist = tower_dist
        at_tower_stand = bool(near_tower_id and nearest_tower_dist < 1.35)

        return {
            "schema": "br.obs/v3",
            "stamp": round(time.time(), 3),
            "time_left": round(max(0.0, TOTAL_TIME - (time.time()
                                                      - self.wall_t0)), 1),
            "match": {
                "score": self.score,
                "elapsed_sec": round(min(TOTAL_TIME, time.time()
                                         - self.wall_t0), 1),
                "wta_urgency": round(min(1.0, max(
                    0.0, (time.time() - self.wall_t0) / TOTAL_TIME
                    - 0.35) / 0.65), 3),
            },
            "robot": {"id": self.robot, "team": self.team,
                      "level": my_level, "carried": carried,
                      "carried_count": 2 if self.carried_extra else
                      (1 if self.carried else 0),
                      "state": state, "op": op,
                      "pose": [round(nx, 3), round(ny, 3)],
                      "near_tower": near_tower_id if at_tower_stand else None,
                      "local_scan_targets": [
                          tower_id for _priority, tower_id
                          in local_scan_targets[:3]],
                      "camera_yaw_offset_deg": round(
                          math.degrees(self.camera_yaw), 1)},
            "zones": {"TRANSFER": {
                **transfer,
                "visible": bool(transfer_vis),
                "items": items,
                "stacks": stacks,
                "eta_sec": round(
                    3.0 + math.hypot(
                        nx - L.TRANSFER["x"], ny - L.TRANSFER["y"])
                    + (9.0 if my_level != "L1" else 0.0), 1),
            }, "VANTAGE": {
                # 观察点：站在这里 170° 视野能同时看到 L2 四塔和
                # L1 公共/本方塔。手里有块但“已知塔都满了”时，
                # BR 需要换个位置重新看清结构，而不是原地干等。
                "visible": True,
                "at_stand": bool(
                    my_level == "L1"
                    and math.hypot(nx - L.BR_VANTAGE["x"],
                                   ny - L.BR_VANTAGE["y"]) < 0.50),
                "eta_sec": round(
                    3.0 + math.hypot(
                        nx - L.BR_VANTAGE["x"], ny - L.BR_VANTAGE["y"])
                    + (9.0 if my_level != "L1" else 0.0), 1),
            }},
            "towers": towers,
            "stone": {
                "location": stone_loc,
                "visible": stone_visible,
                "last_seen_age_sec": stone_age,
                "suspected_opponent_taken":
                    bool(smem["suspected_opponent_taken"]),
                "stolen_probability": smem["stolen_probability"],
                "evidence": smem["evidence"],
            },
            "timing": {
                "tr_cycle_estimate_sec": round(self.tr_cycle_est, 1),
                "tr_cycle_prior_sec": round(self.tr_cycle_sec, 1),
                "transfer_last_scan_age_sec":
                    transfer["last_scan_age_sec"],
                "estimated_wait_sec": transfer["estimated_wait_sec"],
                "next_arrival_confidence":
                    transfer["next_arrival_confidence"],
                "items_waiting_at_transfer": transfer["items_waiting"],
                "observation_window_sec": round(max(
                    0.0, transfer["estimated_wait_sec"] - 8.0), 1),
            },
            "perception": {
                "existence_fov_deg": round(math.degrees(self.fov), 1),
                "existence_range_m": round(self.range, 1),
                "color_fov_deg": round(math.degrees(self.color_fov), 1),
                "color_range_m": round(self.color_range, 1),
                "top_color_stale_sec": {
                    "home_private": None,
                    "opponent_private": 9.0,
                    "public_L1": PUBLIC_L1_TOP_COLOR_STALE_SEC,
                    "public_L2": PUBLIC_L2_TOP_COLOR_STALE_SEC,
                },
                "home_private_top_color_immutable": True,
                "top_presence_recheck_sec":
                    round(self.top_presence_recheck_sec, 1),
            },
            "law": {
                "satisfied": full >= 2 and public_requirement_satisfied,
                "full_towers": full,
                "full_public": full_public,
                "full_private": full_private,
                "remaining_full_towers": max(0, 2 - full),
                "public_requirement_satisfied":
                    public_requirement_satisfied,
                "public_started": public_started,
                "public_anchor_id": anchor_id,
                "public_anchor_state": anchor_state,
            },
            "penalty": pen,
        }


def tier_complete(stack, top_red_up=False):
    return len(stack) == 3 and top_red_up


def main():
    rclpy.init()
    node = BrLlc()
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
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
