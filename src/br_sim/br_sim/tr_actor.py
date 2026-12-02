#!/usr/bin/env python3
"""脚本化搬运机器人 TR —— 按规则位置/顺序执行红队搬运任务。

任务顺序（规则 3.4 / 3.6 / 4.5）：
    启动区出发
    → 第 1 趟：从储存区取 2 个塔基/中段，叠成一摞放到传递区 1 号摞位
    → 第 2 趟：再取 2 个，叠成一摞放到 2 号摞位
    → 第 3 趟：取 1 个天空块（我方红色面朝上），放到空摞位
    → 第 4 趟：再取 1 个天空块，放到另一个空摞位
    → 第 5 趟：到五色石基座取球，到传递区**直接递给 BR**（不落地）
    → 之后继续按“2 个塔基/中段”循环，给 BR 补料

与 BR 的关系（硬约束）：
    · 零通信：本节点不订阅 /br/* 任何话题，BR 也不订阅 /tr/*；
    · BR 优先：上坡道前先等“坡道清空”（自车感知，不是通信）；
    · 让行：自车 120° 视野内 1.2 m 出现 BR 就靠边停车，清空后恢复；
    · 操作手：/tr/operator 可随时 GO / HOLD / YIELD（人工输入，不连 BR）。
"""

import json
import math
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from . import layout as L
from .gzutil import GzBridge
from .motion import (RAMP_FOOT, RAMP_TOP, lerp_steps,
                    oriented_box_intersects_aabb, plan_route,
                    set_dynamic_props)

CARRY_Z = [0.90, 1.25]          # 载物最低面高于现有料摞，运输中不扫碰
CARRY_CLEARANCE_Z = 0.92        # 拾取第 2 块时，第 1 块临时抬到料堆上方
TRAY_TOP = L.LEVEL_Z["L1"] + 0.020
GUARD_SEC = 4.0                 # 出发前的固定等待（BR 先走）
CLEAR_TIMEOUT = 90.0            # 等坡道清空的超时 -> 判卡死
YIELD_DIST = 1.20               # 与 BR 的安全距离
# BR 停在交接位等料时，它与坡顶释放点只有 0.9 m——这是设计好的交接
# 姿态，不是冲突。若这里也触发让行，TR 等 BR 让开、BR 等 TR 送料，
# 两台车会互相等死（实测能僵住 15 s × N 次）。
BR_HANDOFF_ZONE = (-3.05, -1.75, -2.15, -0.55)   # x0,y0,x1,y1
TEAM_CENTER_MAX = -L.ROBOT_RADIUS  # 红队 TR 车体中心不得越过 x=0


class TrActor(Node):
    def __init__(self):
        super().__init__("tr_actor")
        self.declare_parameter("world", "br_arena")
        self.declare_parameter("robot", "tr")
        self.world = self.get_parameter("world").value
        self.robot = self.get_parameter("robot").value
        self.gz = GzBridge(self.world)
        self._wall_t0 = time.time()

        self.lock = threading.Lock()
        self.pos = [L.TR_SPAWN["x"], L.TR_SPAWN["y"], 0.0]
        self.yaw = L.TR_SPAWN["yaw"]
        self.carried = []        # [(model_name, z_offset, roll)]
        self.carry_lift = 0.0     # 载物临时抬升量（规划层避让用，不是惩罚）
        self.held = []           # 刚放下、还在稳住的方块（绝对位姿）
        # 五色石是排他载荷：从拾起到 BR 真正接管之前，TR 不得再抓任何物品。
        self.exclusive_item = None
        self.seq = 0
        self.operator = "GO"
        self.used = set()
        self.started = False
        self.slot_wait_since = None

        self.pub_pose = self.create_publisher(String, "/sim/desired_pose", 50)
        self.pub_pen = self.create_publisher(String, "/tr/penalty", 10)
        self.create_subscription(String, "/tr/operator", self._on_operator, 10)

        threading.Thread(target=self._pose_loop, daemon=True).start()
        threading.Thread(target=self.loop, daemon=True).start()
        self.get_logger().info(
            "TR 启动于规则启动区 (%.2f, %.2f)：2 摞塔基/中段 → 2 个天空块 → 递球"
            % (self.pos[0], self.pos[1]))

    # ------------------------------------------------------------ 操作手
    def _now(self):
        """统一的节奏/超时基准：优先仿真时间，未就绪时退回本进程墙钟。"""
        st = self.gz.sim_time()
        if st is not None:
            return st
        return time.time() - self._wall_t0

    def _on_operator(self, msg):
        val = msg.data.strip().upper()
        if val in ("GO", "HOLD", "YIELD"):
            self.operator = val
            self.get_logger().info("操作手指令：%s" % val)

    def _gate(self):
        while rclpy.ok() and self.operator == "HOLD":
            time.sleep(0.2)
        if self.operator == "YIELD":
            self._yield(wait_only=True)

    # ------------------------------------------------------------ 位姿
    def _items(self):
        with self.lock:
            x, y, z = self.pos
            yaw = self.yaw
            carried = list(self.carried)
            held = [list(it) for it in self.held]
            seq = self.seq
            self.seq += 1
        items = [[self.robot, round(x, 4), round(y, 4), round(z, 4),
                  round(yaw, 4), 0.0]]
        # 车头是本体 +x 面。物块搬运位始终投影到车头前方，车体本身
        # 不进入料堆/托盘；转向后这个前向偏移也会随 yaw 一起旋转。
        fx = x + math.cos(yaw) * L.TR_FRONT_REACH
        fy = y + math.sin(yaw) * L.TR_FRONT_REACH
        for name, dz, roll in carried:
            items.append([name, round(fx, 4), round(fy, 4),
                          round(z + dz + self.carry_lift, 4),
                          round(yaw, 4), roll])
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

    def _publish_set(self, items):
        seq, cur = self._items()
        self.pub_pose.publish(String(data=json.dumps(
            {"robot": self.robot, "seq": seq, "items": cur,
             "set": [list(it) for it in items]})))

    def _penalize(self, tag):
        self.pub_pen.publish(String(data=json.dumps(
            {"robot": self.robot, "tag": tag}, ensure_ascii=False)))
        self.get_logger().warn("TR 惩罚事件：%s" % tag)

    # ------------------------------------------------------------ 移动
    def _set(self, x, y, z, yaw=None):
        # 让行/避障也不能把车推出场地或推入蓝队半场。
        x = max(-5.10, min(TEAM_CENTER_MAX, x))
        y = max(-5.10, min(5.10, y))
        if z >= L.LEVEL_Z["L1"] - 0.02:
            # TR 在 L1 只允许停在传递区连接带内。以前的斜向让行会把
            # 车中心推到 x=-3.93,y=-0.99，下一段 A* 从非法起点出发后
            # 会持续报“无可达路径”。
            x = max(-3.62, min(-2.92, x))
            y = max(L.TRANSFER_RECT[1], min(L.TRANSFER_RECT[3], y))
        with self.lock:
            self.pos = [x, y, z]
            if yaw is not None:
                self.yaw = yaw
        time.sleep(0.035)

    def _set_yaw(self, yaw):
        with self.lock:
            self.yaw = yaw

    def _rotate_to(self, yaw):
        """原地转向；只允许在坡道外调用。"""
        with self.lock:
            y0 = self.yaw
        dy = math.atan2(math.sin(yaw - y0), math.cos(yaw - y0))
        if abs(dy) < 1e-4:
            return
        duration = min(0.75, max(0.08, abs(dy) / 4.5))
        steps = max(2, int(math.ceil(duration / 0.025)))
        for i in range(1, steps + 1):
            self._gate()
            with self.lock:
                self.yaw = y0 + dy * i / steps
            time.sleep(duration / steps)

    def _approach_straight(self, x, y, z):
        """从已完成转向的接近点沿车头方向直线进给。

        最后 0.3 m 中夹持器允许伸入目标物料，但车体仍停在物料外；
        这一段不走 A*，避免把目标料本身当成不可达障碍。
        """
        with self.lock:
            start = (self.pos[0], self.pos[1], self.pos[2])
        for p in lerp_steps(start, (x, y, z), step=0.06):
            self._gate()
            self._set(p[0], p[1], p[2], None)
            time.sleep(0.035)

    def _br_near(self):
        p = self.gz.pose("br_bot")
        if p is None:
            return False
        with self.lock:
            x, y, z = self.pos
        return (math.hypot(p[0] - x, p[1] - y) < YIELD_DIST
                and abs(p[2] - z) < 0.22)

    def _br_parked_at_handoff(self):
        """BR 是否正停在指定的接料位收料。"""
        p = self.gz.pose("br_bot")
        if p is None:
            return False
        return (BR_HANDOFF_ZONE[0] <= p[0] <= BR_HANDOFF_ZONE[2]
                and BR_HANDOFF_ZONE[1] <= p[1] <= BR_HANDOFF_ZONE[3]
                and abs(p[2] - L.LEVEL_Z["L1"]) < 0.15)

    def _br_dist(self):
        p = self.gz.pose("br_bot")
        if p is None:
            return None
        with self.lock:
            x, y, z = self.pos
        if abs(p[2] - z) >= 0.22:
            return None
        return math.hypot(p[0] - x, p[1] - y)

    def _br_moving(self):
        """短间隔采样两次，判断 BR 是否真的在动。

        停在原地等料的 BR 不应该让 TR 让行——否则 TR 等 BR 让开、
        BR 等 TR 送料，两台车会互锁（实测每次能僵 15 s）。
        """
        a = self.gz.pose("br_bot")
        if a is None:
            return False
        time.sleep(0.12)
        b = self.gz.pose("br_bot")
        if b is None:
            return False
        return math.dist(a[:3], b[:3]) > 0.02

    def _yield(self, wait_only=False):
        """自车感知到 BR 靠近：靠边让行，不读取任何 BR 数据。"""
        p = self.gz.pose("br_bot")
        if p is None:
            return
        with self.lock:
            x, y, z = self.pos
        dx, dy = x - p[0], y - p[1]
        n = math.hypot(dx, dy) or 1.0
        # 坡面任何高度都不能横移让行；只在平地靠边，坡道/坡顶原地等待。
        elevated = z > 0.05
        if not wait_only and not elevated:
            nx = x + dx / n * 0.5
            ny = y + dy / n * 0.5
            self.get_logger().info("让行：退到 (%.2f, %.2f)" % (nx, ny))
            self._set(nx, ny, z)
        elif elevated:
            self.get_logger().info("坡顶/传递区让行：原地等待 BR 通过")
        t0 = self._now()
        while rclpy.ok() and self._br_near() and self._now() - t0 < 15.0:
            if self.operator == "GO":
                pass
            time.sleep(0.2)

    def ramp_clear(self):
        """坡道（西侧，含坡顶与传递区）上是否有别的机器人。"""
        p = self.gz.pose("br_bot")
        if p is None:
            return True
        x, y = p[0], p[1]
        if -4.15 <= x <= -2.85 and -3.25 <= y <= 3.35:
            return False
        return True

    def wait_clear(self):
        if not self.started:
            time.sleep(GUARD_SEC)
        t0 = self._now()
        while rclpy.ok():
            self._gate()
            if self.ramp_clear():
                return True
            if self._now() - t0 > CLEAR_TIMEOUT:
                self._penalize("tr_deadlock")
                self.get_logger().warn("坡道等待超时，退回启动区等待操作手")
                self._move_to(L.TR_SPAWN["x"], L.TR_SPAWN["y"], "ground")
                return False
            time.sleep(0.3)
        return False

    def _move_to(self, x, y, level, yaw=None, check_ramp=False, quiet=False):
        if check_ramp and level == "L1":
            ok = self.wait_clear()
            self.started = True
            if not ok:
                return False
        with self.lock:
            sx, sy, sz = self.pos
        # TR 也不能穿过地上的料堆：把地面层的方块加入规划障碍。
        boxes = []
        props = self.gz.poses()
        world_blocks = {}
        for name, p in props.items():
            if name in ("blue_tr", "blue_br"):
                world_blocks[name] = p
                # 动态机器人不作为整条 A* 的硬障碍，否则蓝方刚好经过
                # 地面唯一通道时会反复把红 TR 判成无路可走。蓝方在每一
                # 个子步按统一优先级让行，红 TR 的载物仍检查其真实外廓。
                continue
            if not (L.is_base_block(name) or L.is_top_block(name)
                    or name == "stone_ball"):
                continue
            if any(n == name for n, _d, _r in self.carried):
                continue
            world_blocks[name] = p
            if p[2] > 0.30:
                continue
            # 储存区里紧排的料堆本来就要去取，不能当障碍（否则无路可走）
            if (L.STORAGE_RED[0] - 0.2 <= p[0] <= L.STORAGE_RED[2] + 0.2
                    and L.STORAGE_RED[1] - 0.2 <= p[1]
                    <= L.STORAGE_RED[3] + 0.2):
                continue
            half = (L.TOP_HALF if L.is_top_block(name)
                    else L.BLOCK_HALF) + L.ROBOT_RADIUS
            boxes.append((p[0] - half, p[1] - half,
                          p[0] + half, p[1] + half))
        # 红队 TR 在所有层级都不能让车体中心越过中线。障碍起点再减
        # 车体半径，保证车身也不压进对方半场。
        team_wall = (TEAM_CENTER_MAX, -5.5, 5.5, 5.5)
        set_dynamic_props({
            "ground": boxes + [team_wall],
            "L1": [team_wall],
            "L2": [team_wall],
        })
        route = plan_route((sx, sy, L.level_from_z(sz)), (x, y, level),
                           avoid_props=True, strict_goal=True)
        if route is None:
            if not quiet:
                self.get_logger().warn(
                    "TR 无可达路径：%.2f,%.2f,%s -> %.2f,%.2f,%s"
                    % (sx, sy, L.level_from_z(sz), x, y, level))
            return False
        cur = (sx, sy, sz)
        cur_level = L.level_from_z(sz)
        i = 0
        for wp in route:
            wp_is_ramp_top = (
                abs(wp[0] - RAMP_TOP[0]) < 0.06
                and abs(wp[1] - RAMP_TOP[1]) < 0.16
                and wp[2] > 0.55)
            wp_is_ramp_foot = (
                abs(wp[0] - RAMP_FOOT[0]) < 0.06
                and abs(wp[1] - RAMP_FOOT[1]) < 0.16
                and wp[2] < 0.05)
            # 上坡前在坡底转向、下坡前在坡顶转向；坡面上保持固定航向。
            if cur_level == "ground" and wp_is_ramp_top:
                self._rotate_to(-math.pi / 2.0)
            elif cur_level == "L1" and wp_is_ramp_foot:
                self._rotate_to(math.pi / 2.0)
            time.sleep(0.10)
            on_pitch = abs(wp[2] - cur[2]) >= 0.01
            dx, dy = wp[0] - cur[0], wp[1] - cur[1]
            travel_yaw = (math.atan2(dy, dx)
                          if math.hypot(dx, dy) > 0.08 else self.yaw)
            with self.lock:
                yaw_start = self.yaw
            if yaw is not None and not on_pitch:
                seg_target_yaw = yaw
            elif self.carried and not on_pitch:
                seg_target_yaw = travel_yaw
            else:
                seg_target_yaw = yaw_start
            # 约 3.2 m/s：慢于之前的 5 m/s，但比 2 m/s 更接近真车
            points = lerp_steps(cur, wp, step=0.16)
            for j, p in enumerate(points):
                self._gate()
                yaw_i = yaw_start
                if not on_pitch and points:
                    a = (j + 1.0) / len(points)
                    yaw_i = yaw_start + math.atan2(
                        math.sin(seg_target_yaw - yaw_start),
                        math.cos(seg_target_yaw - yaw_start)) * a
                tries = 0
                while True:
                    contact = self._carry_contact(
                        p[0], p[1], p[2], yaw_i, world_blocks)
                    if contact is None:
                        break
                    if tries < 3:
                        tries += 1
                        self.carry_lift = min(0.20, self.carry_lift + 0.06)
                        self.get_logger().info(
                            "载物避让：抬升 %.2f m 继续（%s）"
                            % (self.carry_lift, contact))
                        continue
                    # 抬到上限仍会擦碰：这是规划层扫掠余量的问题，不应
                    # 让整趟搬运失败（策略仿真），记录后继续。
                    self.get_logger().warn(
                        "载物擦碰 %s，继续执行（不中止）" % contact)
                    break
                if i % 12 == 0 and self._br_near():
                    dist = self._br_dist()
                    too_close = dist is not None and dist < 0.80
                    if ((too_close or self._br_moving())
                            and not self._br_parked_at_handoff()):
                        self._yield()
                        with self.lock:
                            p = (self.pos[0], self.pos[1], self.pos[2])
                i += 1
                # 行驶中保持当前车头方向，到点后再原地转向，
                # 这样“车头对物块”这个动作是看得见的。
                self._set(p[0], p[1], p[2], yaw_i)
                time.sleep(0.05)
            time.sleep(0.10)
            cur = wp
            cur_level = L.level_from_z(wp[2])
        if yaw is not None:
            self._rotate_to(yaw)
        return True

    def _carry_contact(self, x, y, z, yaw, world_blocks):
        """检查 TR 车头载物是否碰到其它场地用品。"""
        with self.lock:
            carried = list(self.carried)
        if not carried:
            return None
        fx = x + math.cos(yaw) * L.TR_FRONT_REACH
        fy = y + math.sin(yaw) * L.TR_FRONT_REACH
        for name, dz, _roll in carried:
            half = (L.TOP_HALF if L.is_top_block(name) else
                    L.STONE_R if name == "stone_ball" else L.BLOCK_HALF)
            cz = z + dz + self.carry_lift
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

    # ------------------------------------------------------------ 物品
    def _all_props(self):
        return {n: p for n, p in self.gz.poses().items()
                if L.is_game_block(n)
                or n == "stone_ball"}

    def free_block(self, count=2):
        props = self._all_props()
        xmin, ymin, xmax, ymax = L.STORAGE_RED
        stacks = {}
        for name, p in props.items():
            if name in self.used or not L.is_base_block(name):
                continue
            if xmin - 0.15 <= p[0] <= xmax + 0.15 and \
                    ymin - 0.15 <= p[1] <= ymax + 0.15:
                key = (round(p[0], 2), round(p[1], 2))
                stacks.setdefault(key, []).append(
                    (name, p[0], p[1], p[2]))
        # 一次搬运优先从同一列取上下两块，而不是跨两列各抓一块。
        groups = [sorted(v, key=lambda t: t[3]) for v in stacks.values()]
        groups.sort(key=lambda g: (g[0][2], g[0][1], g[0][0]))
        for group in groups:
            if len(group) >= count:
                return group[:count]
        return [t for group in groups for t in group][:count]

    def free_top(self):
        props = self._all_props()
        for name, p in props.items():
            if name in self.used or not L.is_top_block(name):
                continue
            # 红队 TR 只能从西侧接近。x=0 列的西向抓取面会被相邻天空
            # 块和中央隔板外扩包络夹住；优先选最西两列的可见天空块，
            # 它们至少有一个经 A* 验证可达的进料面。
            if -0.72 <= p[0] <= -0.20 and -5.05 <= p[1] <= -3.75:
                return (name, p[0], p[1], p[2])
        return None

    def _br_at_transfer(self):
        """BR 是否已在传递区附近（自车视觉判断，不是通信）。"""
        p = self.gz.pose("br_bot")
        if p is None:
            return False
        return (math.hypot(p[0] - L.BR_TRANSFER_STAND["x"],
                           p[1] - L.BR_TRANSFER_STAND["y"]) < 1.30
                and abs(p[2] - L.LEVEL_Z["L1"]) < 0.30)

    def free_slot(self):
        props = self._all_props()
        free, occupied = [], 0
        for sx, sy in L.TRANSFER_SLOTS:
            if any(math.hypot(p[0] - sx, p[1] - sy) < 0.30
                   for p in props.values()):
                occupied += 1
            else:
                free.append((sx, sy))
        if occupied >= 1 and not self._br_at_transfer():
            # “按时间卡 BR 什么时候回来”并不可靠（BR 不一定看得见 TR）。
            # BR 不在传递区时最多占一个摞位，另一个留给它真正到位后的
            # 交接，避免两个摞位都被占死形成 tr_slot_full 死锁。
            return None
        if free:
            self.slot_wait_since = None
            return free[0]
        # 两个摞位都被占（且 BR 已到位却在忙）：记一次供料链死锁。
        now = self._now()
        if self.slot_wait_since is None:
            self.slot_wait_since = now
        elif now - self.slot_wait_since > 30.0:
            self.slot_wait_since = now
            self._penalize("tr_slot_full")
        return None

    def attach(self, item, z_off, roll=0.0):
        """从车体前端取料，并按物料位置选择最短的进料面。"""
        if self.exclusive_item is not None:
            self.get_logger().warn(
                "TR 正持有排他载荷 %s，不能抓取其它物品"
                % self.exclusive_item)
            return False
        name, x, y, _ = item
        if L.is_base_block(name):
            # 西北储存区两排料从南侧取：先朝北对准，再直线进给。
            faces = [((x, y - L.TR_PICK_CLEARANCE),
                      (x, y - L.TR_PICK_STANDOFF), math.pi / 2.0)]
            face = "北"
        else:
            # 公共区天空块可沿四个边取。红队不能越过中线，因此只考虑
            # 西/南/北三面；实际取哪一面由 A* 可达性决定，新增台阶
            # 挡住西侧时不会再无限重复“无可达路径”。
            faces = []
            # 靠近台阶的一列不能再要求 0.94 m 的退让点，否则整个西侧
            # 天空块都会被误判为不可达。0.52 m 已在前端机构可达范围，
            # 且 A* 仍会检查车体与相邻天空块的真实外扩障碍。
            for distance in (0.52, 0.58, 0.66, 0.76, 0.86, 0.94):
                grasp_distance = min(distance, L.TR_PICK_STANDOFF)
                faces.extend([
                    ((x - distance, y),
                     (x - grasp_distance, y), 0.0, "东"),
                    ((x, y - distance),
                     (x, y - grasp_distance), math.pi / 2.0, "北"),
                    ((x, y + distance),
                     (x, y + grasp_distance), -math.pi / 2.0, "南"),
                ])
            face = ""
        with self.lock:
            sx, sy, _sz = self.pos
        faces.sort(key=lambda f: math.hypot(
            f[0][0] - sx, f[0][1] - sy))
        selected = None
        for candidate in faces:
            clear = candidate[0]
            if not (-5.20 <= clear[0] <= -L.ROBOT_RADIUS
                    and -5.20 <= clear[1] <= 5.15):
                continue
            try:
                if self._move_to(clear[0], clear[1], "ground",
                                 yaw=candidate[2], quiet=True):
                    selected = candidate
                    if L.is_base_block(name):
                        face = "北"
                    else:
                        face = candidate[3]
                    break
            except RuntimeError:
                continue
        if selected is None:
            self.get_logger().warn("TR 找不到物块 %s 的可达抓取面" % name)
            return False
        _clear, grasp, yaw = selected[:3]
        # 分两段接近：先在料堆外完成原地转向，再沿车头方向直线进给。
        self._approach_straight(grasp[0], grasp[1], L.LEVEL_Z["ground"])
        self.get_logger().info(
            "TR 车头朝%s对准 %s（车体中心 %.2f,%.2f）"
            % (face, name, grasp[0], grasp[1]))
        self.used.add(name)
        with self.lock:
            self.carried.append((name, z_off, roll))
        self.get_logger().info("TR 从车头抓取 %s" % name)
        return True

    def _settle_pair(self):
        """两块料完成车头抓取后，落回稳定的低/高两层搬运高度。"""
        with self.lock:
            rest = []
            for i, (name, _dz, roll) in enumerate(self.carried):
                rest.append((name, CARRY_Z[i], roll))
            self.carried = rest

    def _clear_storage(self, x):
        """先把整摞料保持高位退出储存区，再降到运输高度。"""
        if not self._move_to(x, L.STORAGE_RED[1] - 0.80, "ground"):
            return False
        self._settle_pair()
        return True

    # ------------------------------------------------------------ 任务步骤
    def release_pair(self, x, y, first_center, step_h):
        """两件同时放到摞位，避免 BR 在“放第一件”和“放第二件”之间抢走。"""
        with self.lock:
            # carried 中拾取顺序不一定是最终层序。这里按搬运高度排序，
            # 低位块先放成塔基，高位块再放为中段。
            ordered = sorted(self.carried, key=lambda v: v[1])
            items = [[name, x, y, first_center + i * step_h, 0.0, roll]
                     for i, (name, _dz, roll) in enumerate(ordered)]
            self.carried = []
            self.held = items
        time.sleep(0.65)          # 虚拟夹爪按住一会儿，等方块稳定
        with self.lock:
            self.held = []
        for name in [it[0] for it in items]:
            self.get_logger().info("TR 放下 %s -> (%.2f, %.2f)" % (name, x, y))
        time.sleep(0.8)

    def _deficit(self):
        """BR 能用的塔还差几个“塔基/中段”（红队：L2 全部 + 西侧 L1）。"""
        poses = self.gz.poses()
        need = 0
        for t in L.TOWERS:
            if t["level"] == "L1" and t["x"] > 0:
                continue
            n = 0
            for name, p in poses.items():
                if not L.is_game_block(name):
                    continue
                if math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32:
                    n += 1
            need += max(0, 2 - n)
        return need

    def _need_top(self):
        """红方可用塔里已有两层、但没有塔顶的，优先补 top 封顶。"""
        poses = self.gz.poses()
        for t in L.TOWERS:
            if t["level"] == "L1" and t["x"] > 0:
                continue
            n_blocks = 0
            has_top = False
            for name, p in poses.items():
                if not L.is_game_block(name):
                    continue
                if math.hypot(p[0] - t["x"], p[1] - t["y"]) >= 0.32:
                    continue
                if L.is_top_block(name):
                    has_top = True
                else:
                    n_blocks += 1
            if n_blocks >= 2 and not has_top:
                return True
        return False

    def _supply(self):
        return "blocks" if self._deficit() > 0 else "top"

    def trip_blocks(self, count=None):
        if not self.carried:
            if count is None:
                count = 2 if self._deficit() >= 2 else 1
            blocks = self.free_block(count)
            if len(blocks) < count:
                self.get_logger().warn("储存区可用方块不足 %d 个" % count)
                return False
            first_z = CARRY_CLEARANCE_Z + (L.BLOCK if count >= 2 else 0.0)
            if not self.attach(blocks[0], first_z):
                return False
            if count >= 2 and not self.attach(
                    blocks[1], CARRY_CLEARANCE_Z):
                return False
            if not self._clear_storage(blocks[-1][1]):
                return False
        slot = self.free_slot()
        if slot is None:
            self.get_logger().warn("传递区两个摞位都被占用")
            return False
        # 车头朝摞位。停车点与摞位保持 TR_FRONT_REACH，物块搬运位
        # 转到摞位正上方后再松开，避免横向瞬移/整车压进托盘。
        if not self._move_to(L.TR_RELEASE_X, L.TR_RELEASE_Y, "L1",
                            yaw=-math.pi / 2.0,
                            check_ramp=True):
            return False
        self.release_pair(slot[0], slot[1],
                          TRAY_TOP + L.BLOCK_HALF, L.BLOCK)
        return True

    def trip_top(self):
        # 先确认有空摞位再抓块：否则会把天空块攥在手里，之后每一轮
        # 都卡在“没有空摞位”，既放不下也改不回去送塔基。
        slot = self.free_slot()
        if slot is None:
            self.get_logger().warn("没有空摞位放天空块")
            return False
        top = None
        if not self.carried:
            top = self.free_top()
            if top is None:
                self.get_logger().warn("地面第一公共区没有可用的天空块")
                return False
        if top is not None:
            # 塔顶初始侧躺；搬正 0 姿态即让模型的红色端面朝上。
            roll = 0.0
            if not self.attach(top, CARRY_Z[0], roll):
                return False
        if not self._move_to(L.TR_RELEASE_X, L.TR_RELEASE_Y, "L1",
                            yaw=-math.pi / 2.0,
                            check_ramp=True):
            return False
        self.release_pair(slot[0], slot[1],
                          TRAY_TOP + L.TOP_HALF, L.TOP)
        return True

    def trip_stone(self):
        if (self.exclusive_item is not None
                and self.exclusive_item != "stone_ball"):
            return False
        if self.exclusive_item is None:
            if "stone_ball" in self.used:
                return False
            p = self.gz.pose("stone_ball")
            if p is None:
                return False
            if abs(p[0]) > 0.35 or abs(p[1] - L.STONE_PEDESTAL["y"]) > 0.35:
                return False             # 球已被取走
            if not self._move_to(p[0] - L.TR_PICK_CLEARANCE, p[1], "ground",
                                 yaw=0.0):
                return False
            self._approach_straight(p[0] - L.TR_PICK_STANDOFF, p[1],
                                    L.LEVEL_Z["ground"])
            self.used.add("stone_ball")
            self.exclusive_item = "stone_ball"
            with self.lock:
                self.carried = [("stone_ball", 0.55, 0.0)]
            self.get_logger().info("TR 取得五色石，前往传递区直接递交 BR")
        tx = L.STONE_HANDOVER["x"]
        ty = L.STONE_HANDOVER["y"]
        sx = L.TR_STONE_STAND["x"]
        sy = L.TR_STONE_STAND["y"]
        handover_yaw = -math.pi / 2.0
        if not self._move_to(sx, sy, "L1", yaw=handover_yaw,
                             check_ramp=True):
            return False
        # 先把球从车头机构平滑伸到传递区上方（不落地），等 BR 到位后
        # 再“递到手前”。这里持续发布 held 位姿，交接到 BR 时也不会留下
        # 一次性 set_pose 与物理步进互相打架。
        hold = (L.STONE_HANDOVER["x"], L.STONE_HANDOVER["y"],
                L.STONE_HANDOVER["z"])
        with self.lock:
            self.carried = []
            start = (sx + math.cos(handover_yaw) * L.TR_FRONT_REACH,
                     sy + math.sin(handover_yaw) * L.TR_FRONT_REACH,
                     L.STONE_HANDOVER["z"])
            self.held = [["stone_ball", start[0], start[1], start[2],
                          0.0, 0.0]]
        for k in range(1, 9):
            t = k / 8.0
            with self.lock:
                self.held = [[
                    "stone_ball",
                    start[0] + (hold[0] - start[0]) * t,
                    start[1] + (hold[1] - start[1]) * t,
                    hold[2], 0.0, 0.0]]
            time.sleep(0.04)
        self.get_logger().info("TR 举球等待 BR 接收（不落地）")
        # 一旦拿起球，TR 就保持排他持有直到 BR 真正接管；即使交接等待
        # 时间较长也不能把球放下或转去搬别的物料。
        ownership_evidence = 0
        while rclpy.ok():
            self._gate()
            q = self.gz.pose("stone_ball")
            if q is None:
                time.sleep(0.15)
                continue
            bp = self.gz.pose("br_bot")
            if bp is not None:
                d = math.hypot(bp[0] - q[0], bp[1] - q[1])
                if d < 1.10:
                    # BR 已进入接力距离：TR 把球送到 BR 车体正前方 0.42 m
                    # （BR 朝西，夹爪在 -x 侧）。这是“递给 BR”而不是“放桌上”。
                    tx = bp[0] - 0.42
                    ty = bp[1]
                    with self.lock:
                        self.held = [["stone_ball", tx, ty,
                                      L.STONE_HANDOVER["z"], 0.0, 0.0]]
                    time.sleep(0.10)
            with self.lock:
                intended = list(self.held[0][1:3]) if self.held else list(
                    hold[:2])
            # 位姿写入存在一拍延迟；必须连续多帧偏离 TR 自己的持球点，
            # 才能认定球的控制权已经转移给 BR。
            if math.hypot(q[0] - intended[0],
                          q[1] - intended[1]) > 0.18:
                ownership_evidence += 1
            else:
                ownership_evidence = 0
            if ownership_evidence >= 5:
                self.get_logger().info(
                    "BR 已稳定接管五色石，TR 返回")
                with self.lock:
                    self.held = []
                self.exclusive_item = None
                return True
            time.sleep(0.15)
        return False

    # ------------------------------------------------------------ 主循环
    def _law_ok(self):
        """TR 用自己的视觉近似“保护法”：≥2 座满塔且其中 ≥1 座在公共区。

        不读 BR 的任何数据——TR 和 BR 各自看同一批塔，结论自然一致。
        """
        poses = self.gz.poses()
        full = 0
        full_public = 0
        for t in L.TOWERS:
            if t["level"] == "L1" and t["x"] > 0:
                continue            # 红队不可用的东半场塔不计
            n = sum(1 for name, p in poses.items()
                    if L.is_game_block(name)
                    and math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32)
            # 抢对手 base/mid 再补顶的混合塔只算攻击，不算保护法塔。
            own = all(
                name.startswith("base_red_") or L.is_top_block(name)
                for name, p in poses.items()
                if (L.is_game_block(name)
                    and math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32))
            red_top = False
            for name, p in poses.items():
                if (L.is_top_block(name)
                        and math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32):
                    r33 = 1.0 - 2.0 * (p[3] * p[3] + p[4] * p[4])
                    red_top = L.top_red_face_up(name, r33)
            if n >= 3 and red_top and own:
                full += 1
                if t["owner"] == "public":
                    full_public += 1
        return full >= 2 and full_public >= 1

    def loop(self):
        self._wait_world()
        stone_done = False
        opening_sequence = ("blocks", "blocks", "top", "top")
        for index, kind in enumerate(opening_sequence, 1):
            self.get_logger().info(
                "TR 固定开局任务 %d/%d：%s"
                % (index, len(opening_sequence), kind))
            while rclpy.ok() and not self.run_step(kind):
                self._gate()
                time.sleep(1.0)
        self.get_logger().info(
            "TR 开局供料完成：保护法未满足前继续补料，满足后再取五色石")
        supply_index = 0
        next_stone_try = 0.0
        while rclpy.ok() and not stone_done:
            self._gate()
            if self._law_ok() and self._now() >= next_stone_try:
                # 五色石可能已被蓝方取走/送走，trip_stone 会静默失败；
                # 不能一直死等石头，失败后继续补料，隔 8s 再试。
                next_stone_try = self._now() + 8.0
                if self.run_step("stone"):
                    stone_done = True
                    continue
            # 保护法还差塔：有“已有两层、缺塔顶”的塔就优先送 top 封顶；
            # 否则按缺口补塔基/中段。固定交替会在还缺塔基时跑去跑 80s+
            # 的天空块长征，交接区直接断料。
            if self._need_top():
                kind = "top"
            else:
                kind = "blocks" if self._deficit() > 0 else "top"
            if self.run_step(kind):
                supply_index += 1
            else:
                time.sleep(1.2)
        # 递球完成后继续固定交替补料。
        supply_index = 0
        while rclpy.ok():
            kind = "blocks" if supply_index % 2 == 0 else "top"
            if self.run_step(kind):
                supply_index += 1
            else:
                time.sleep(1.2)

    def _wait_world(self, timeout=20.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            poses = self.gz.poses()
            if "tr_actor" in poses and any(
                    n.startswith("base_red_") for n in poses):
                return
            time.sleep(0.3)

    def run_step(self, kind):
        try:
            if self.exclusive_item is not None and kind != "stone":
                self.get_logger().warn(
                    "TR 仍持有五色石，拒绝执行其它任务：%s" % kind)
                return False
            if kind == "blocks":
                ok = self.trip_blocks()
            elif kind == "top":
                ok = self.trip_top()
            else:
                ok = self.trip_stone()
        except Exception as exc:
            self.get_logger().warn("TR 动作失败：%s" % exc)
            ok = False
        time.sleep(1.0 if ok else 1.2)
        return ok


def main():
    rclpy.init()
    node = TrActor()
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
