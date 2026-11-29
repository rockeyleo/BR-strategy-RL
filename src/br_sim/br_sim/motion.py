#!/usr/bin/env python3
"""分层路径规划：平台内部用栅格 A*，平台之间用坡道 / 自抬升连接。

全部是纯几何，不依赖 ROS / Gazebo。真机上把这一层换成导航栈即可，
决策层完全感知不到（它只发场地语义名，不发坐标）。

规则相关：
  · 地面 <-> L1 只走坡道（不走阶梯）；
  · L1 <-> L2 没有台阶，靠 BR 自身机构在各自的 L2 西沿自举；
  · 障碍按机器人半径外扩；传递区的两摞料单独外扩，避免车体把料撞散。
"""

import heapq
import math

from . import layout as L

STEP = 0.10
LO, HI = -5.2, 5.2
SQRT2 = 1.41421356
LEVEL_LIMITS = {
    "ground": (-5.2, 5.2, -5.2, 5.2),
    "L1": (-3.0, 3.0, -3.0, 3.0),
    "L2": (-1.5, 1.5, -1.5, 1.5),
}

# 硬障碍（平台/结构）。世界几何与规划几何使用同一组原始矩形，
# 再统一按车体外接半径 + 4 cm 安全余量外扩。
_SAFETY = 0.04
_FOOT_RADIUS = L.ROBOT_RADIUS + _SAFETY


def _expand_box(box, radius=None):
    r = _FOOT_RADIUS if radius is None else radius
    x0, y0, x1, y1 = box
    return (x0 - r, y0 - r, x1 + r, y1 + r)


_HARD_RAW = {
    "ground": [(-3.0, -3.0, 3.0, 3.0),          # L1 平台
               (-4.0, -0.706, -3.0, 2.794),     # 红方坡道本体
               (3.0, -0.706, 4.0, 2.794),       # 蓝方坡道本体
               (-4.0, -2.55, -3.0, -0.65),      # 红方阶梯+交接平台
               (3.0, -2.55, 4.0, -0.65),        # 蓝方阶梯+交接平台
               (-0.015, -5.5, 0.015, -3.0),     # 南段中线隔板
               (-0.015, 3.0, 0.015, 5.5)],      # 北段中线隔板
    "L1": [(-1.5, -1.5, 1.5, 1.5),              # L2 平台
           (-0.015, -2.25, 0.015, 2.25),        # L1 中线隔板
           (-3.0, 2.975, 3.0, 3.025),           # 北防护栏
           (2.975, -0.65, 3.025, 3.0),          # 东防护栏北段
           (2.975, -3.0, 3.025, -1.65),         # 东防护栏南段
           (-3.025, -0.65, -2.975, 3.0),        # 西防护栏北段
           (-3.025, -3.0, -2.975, -1.65),       # 西防护栏南段
           (-3.025, -3.025, 3.025, -2.975)],    # 南防护栏
    "L2": [(-0.135, -0.135, 0.135, 0.135)],     # 中央基座
}
_HARD = {level: [_expand_box(box) for box in boxes]
         for level, boxes in _HARD_RAW.items()}
# 软障碍（可挪动的比赛用品）：只对 BR 生效。
# 西侧传递区只有 1x1 m，BR 的坡顶入口就贴着料摞，再外扩就会把入口堵死，
# 所以这里不再加软障碍，靠站位（从东侧取料）避让。
_PROPS = {"L1": []}

# 运动学仿真里所有机器人都会用 set_pose 移动。把对手直接作为 A* 硬障碍
# 会在对方暂时停在唯一走廊时制造大量“无可达路径”，所以路径只规划固定
# 结构/比赛用品；机器人之间用固定优先级做局部让行。编号越小优先级越高。
ACTOR_NAMES = ("br_bot", "tr_actor", "blue_br", "blue_tr")
ACTOR_PRIORITY = {
    "br_bot": 0, "tr_actor": 1, "blue_br": 2, "blue_tr": 3}

# 坡道与 L2 自举点（世界坐标）
# 坡道脚放在坡道北端之外 0.4 m：地面路径只能从北端正面上坡，不能贴侧面切上去
RAMP_FOOT = (L.RAMP["x"], L.RAMP["y0"] + 0.50, L.LEVEL_Z["ground"])
RAMP_TOP = (L.TRANSFER["x"], L.TRANSFER["y"], L.LEVEL_Z["L1"])
BLUE_RAMP_FOOT = (L.BLUE_RAMP["x"], L.BLUE_RAMP["y0"] + 0.50,
                  L.LEVEL_Z["ground"])
BLUE_RAMP_TOP = (L.BLUE_TRANSFER["x"], L.BLUE_TRANSFER["y"],
                 L.LEVEL_Z["L1"])
# 自举点在 L2 西沿：先站到 L1 上的 LIFT_LO，抬到 0.9 后东进到 LIFT_HI
LIFT_LO = (L.L2_LIFT["x_lo"], L.L2_LIFT["y"], L.LEVEL_Z["L1"])
LIFT_HI = (L.L2_LIFT["x_hi"], L.L2_LIFT["y"], L.LEVEL_Z["L2"])
BLUE_LIFT_LO = (L.BLUE_L2_LIFT["x_lo"], L.BLUE_L2_LIFT["y"],
                L.LEVEL_Z["L1"])
BLUE_LIFT_HI = (L.BLUE_L2_LIFT["x_hi"], L.BLUE_L2_LIFT["y"],
                L.LEVEL_Z["L2"])
STAIR_FOOT_RED = (L.STAIRS_RED["x"], L.STAIRS_RED["foot_y"],
                  L.LEVEL_Z["ground"])
STAIR_TOP_RED = (L.STAIRS_RED["x"], L.STAIRS_RED["top_y"],
                 L.LEVEL_Z["L1"])
STAIR_FOOT_BLUE = (L.STAIRS_BLUE["x"], L.STAIRS_BLUE["foot_y"],
                   L.LEVEL_Z["ground"])
STAIR_TOP_BLUE = (L.STAIRS_BLUE["x"], L.STAIRS_BLUE["top_y"],
                  L.LEVEL_Z["L1"])


def _boxes(level, avoid_props):
    out = list(_HARD.get(level, ()))
    if avoid_props:
        # 已放置方块的位置由 LLC 每次规划前刷新（放进传递区/塔上的方块
        # 一旦放置就不可移动，路径必须绕开）。
        out += tuple(_PROPS.get(level, ())) + tuple(_dyn.get(level, ()))
    return out


# 动态障碍（真实场上方块的位置），由 set_dynamic_props 更新
_dyn = {"ground": [], "L1": [], "L2": []}


def set_dynamic_props(boxes):
    global _dyn
    _dyn = {k: list(v) for k, v in (boxes or {}).items()}


def _inside(x, y, boxes):
    for x0, y0, x1, y1 in boxes:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _to_idx(v):
    return int(round((v - LO) / STEP))


def _to_xy(i):
    return round(LO + i * STEP, 4)


def level_walkable(x, y, level):
    if level not in LEVEL_LIMITS:
        return False
    xmin, xmax, ymin, ymax = LEVEL_LIMITS[level]
    if xmin <= x <= xmax and ymin <= y <= ymax:
        return True
    # 交接平台在 L1 外侧，允许规划器在这条 1 m 连接带内进出平台。
    return bool(
        level == "L1" and -1.65 <= y <= -0.65
        and ((-3.62 <= x <= -2.92) or (2.92 <= x <= 3.62)))


def _free(i, j, boxes, level):
    x, y = _to_xy(i), _to_xy(j)
    if not level_walkable(x, y, level):
        return False
    return not _inside(x, y, boxes)


def _snap(i, j, boxes, level, limit=14):
    """把被障碍占住的栅格点挪到最近的自由点。

    找不到自由点返回 None；调用方不能把 None 再当成“可以直穿”。
    """
    if _free(i, j, boxes, level):
        return i, j
    for r in range(1, limit + 1):
        best = None
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if max(abs(di), abs(dj)) != r:
                    continue
                if not _free(i + di, j + dj, boxes, level):
                    continue
                d = di * di + dj * dj
                if best is None or d < best[0]:
                    best = (d, i + di, j + dj)
        if best is not None:
            return best[1], best[2]
    return None


DIRS8 = [(-1, 0), (-1, 1), (0, 1), (1, 1),
         (1, 0), (1, -1), (0, -1), (-1, -1)]
TURN_COST = 0.25


def _astar(i0, j0, i1, j1, boxes, level):
    if (i0, j0) == (i1, j1):
        return [(i0, j0)]
    # 状态 (i, j, d)：d 是上一步的方向号（-1 = 尚未走出第一步）。
    # 相邻两步只允许直行或 ±45° 变向，禁止 90° 折返式的急转弯。
    start = (i0, j0, -1)
    open_ = [(math.hypot(i1 - i0, j1 - j0), 0.0, start)]
    g = {start: 0.0}
    parent = {}
    while open_:
        _, gi, s = heapq.heappop(open_)
        if (s[0], s[1]) == (i1, j1):
            break
        if gi > g.get(s, 1e9):
            continue
        d0 = s[2]
        for d, (di, dj) in enumerate(DIRS8):
            if d0 >= 0 and d not in ((d0 - 1) % 8, d0, (d0 + 1) % 8):
                continue
            ni, nj = s[0] + di, s[1] + dj
            if not _free(ni, nj, boxes, level):
                continue
            # 不许贴着障碍拐角斜穿
            if di and dj and not (
                    _free(s[0] + di, s[1], boxes, level)
                    and _free(s[0], s[1] + dj, boxes, level)):
                continue
            ns = (ni, nj, d)
            cost = gi + (SQRT2 if di and dj else 1.0) + (
                TURN_COST if d != d0 else 0.0)
            if cost < g.get(ns, 1e9):
                g[ns] = cost
                parent[ns] = s
                heapq.heappush(open_, (cost + math.hypot(ni - i1, nj - j1),
                                       cost, ns))
    goal_states = [s for s in g if s[0] == i1 and s[1] == j1]
    if not goal_states:
        return None
    best = min(goal_states, key=lambda s: g[s])
    path = [best]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.reverse()
    return [(s[0], s[1]) for s in path]


def _simplify(cells):
    """去掉共线的中间点，让路点更像直线段。"""
    if len(cells) <= 2:
        return cells
    out = [cells[0]]
    for k in range(1, len(cells) - 1):
        a, b, c = out[-1], cells[k], cells[k + 1]
        if (b[0] - a[0]) * (c[1] - b[1]) != (b[1] - a[1]) * (c[0] - b[0]):
            out.append(b)
    out.append(cells[-1])
    return out


def plan_on_level(x0, y0, x1, y1, level, avoid_props=True,
                  strict_goal=False):
    """同一平台内从 (x0,y0) 到 (x1,y1)，返回 [(x,y,z), ...]（不含起点）。"""
    boxes = _boxes(level, avoid_props)
    start = _snap(_to_idx(x0), _to_idx(y0), boxes, level)
    goal = _snap(_to_idx(x1), _to_idx(y1), boxes, level)
    if start is None or goal is None:
        return None
    i0, j0 = start
    raw_goal = (_to_idx(x1), _to_idx(y1))
    i1, j1 = goal
    # 抓取/放置类调用必须到达指定作业位；不能悄悄挪到最近空格后
    # 仍声称已经对准。普通导航仍允许吸附，兼容栅格边界误差。
    if strict_goal and (i1, j1) != raw_goal:
        return None
    z = L.LEVEL_Z[level]
    cells = _astar(i0, j0, i1, j1, boxes, level)
    if cells is None:
        return None
    cells = _simplify(cells)
    return [(_to_xy(i), _to_xy(j), z) for i, j in cells[1:]]


def _join(*parts):
    out = []
    for part in parts:
        if part is None:
            return None
        out.extend(part)
    return out


def plan_route(a, b, avoid_props=True, strict_goal=False, team="red",
               stairs=False):
    """a/b = (x, y, level)，返回 [(x, y, z), ...]（不含起点）。

    avoid_props=False 供 TR 使用：TR 必须站到紧贴料摞的位置放料。
    """
    ax, ay, al = a
    bx, by, bl = b
    ramp_foot, ramp_top = (
        (BLUE_RAMP_FOOT, BLUE_RAMP_TOP) if team == "blue"
        else (RAMP_FOOT, RAMP_TOP))
    lift_lo, lift_hi = (
        (BLUE_LIFT_LO, BLUE_LIFT_HI) if team == "blue"
        else (LIFT_LO, LIFT_HI))
    if stairs and team == "blue":
        ramp_foot, ramp_top = STAIR_FOOT_BLUE, STAIR_TOP_BLUE

    if al == bl:
        return plan_on_level(ax, ay, bx, by, al, avoid_props, strict_goal)

    if al == "ground" and bl == "L1":
        return _join(
            plan_on_level(ax, ay, ramp_foot[0], ramp_foot[1], "ground",
                          avoid_props),
            [ramp_top],
            plan_on_level(ramp_top[0], ramp_top[1], bx, by, "L1",
                          avoid_props, strict_goal))
    if al == "L1" and bl == "ground":
        return _join(
            plan_on_level(ax, ay, ramp_top[0], ramp_top[1], "L1",
                          avoid_props),
            [ramp_foot],
            plan_on_level(ramp_foot[0], ramp_foot[1], bx, by, "ground",
                          avoid_props, strict_goal))
    if al == "L1" and bl == "L2":
        return _join(
            plan_on_level(ax, ay, lift_lo[0], lift_lo[1], "L1",
                          avoid_props),
            [lift_lo, lift_hi],
            plan_on_level(lift_hi[0], lift_hi[1], bx, by, "L2",
                          avoid_props, strict_goal))
    if al == "L2" and bl == "L1":
        return _join(
            plan_on_level(ax, ay, lift_hi[0], lift_hi[1], "L2",
                          avoid_props),
            [lift_hi, lift_lo],
            plan_on_level(lift_lo[0], lift_lo[1], bx, by, "L1",
                          avoid_props, strict_goal))
    if al == "ground" and bl == "L2":
        return _join(
            plan_on_level(ax, ay, ramp_foot[0], ramp_foot[1], "ground",
                          avoid_props),
            [ramp_top],
            plan_on_level(ramp_top[0], ramp_top[1],
                          lift_lo[0], lift_lo[1], "L1", avoid_props),
            [lift_lo, lift_hi],
            plan_on_level(lift_hi[0], lift_hi[1], bx, by, "L2",
                          avoid_props, strict_goal))
    if al == "L2" and bl == "ground":
        return _join(
            plan_on_level(ax, ay, lift_hi[0], lift_hi[1], "L2",
                          avoid_props),
            [lift_hi, lift_lo],
            plan_on_level(lift_lo[0], lift_lo[1],
                          ramp_top[0], ramp_top[1], "L1", avoid_props),
            [ramp_top, ramp_foot],
            plan_on_level(ramp_foot[0], ramp_foot[1], bx, by, "ground",
                          avoid_props, strict_goal))
    return None


def actor_path_conflict(poses, proposed, level, moving_name,
                        clearance=0.56):
    """返回当前移动者必须先让行的机器人名称，否则返回 None。

    双方都使用同一优先级表，因此不会出现“我等你、你也等我”的对称死锁。
    这里检查的是下一步位置而不是 A* 静态格子：机器人是移动实体，提前
    封住整条走廊会让策略仿真被路径失败淹没。
    """
    mover_priority = ACTOR_PRIORITY.get(moving_name)
    if mover_priority is None:
        return None
    px, py, _pz = proposed
    for name in ACTOR_NAMES:
        priority = ACTOR_PRIORITY[name]
        if name == moving_name or priority >= mover_priority:
            continue
        p = poses.get(name)
        if p is None or L.level_from_z(p[2]) != level:
            continue
        if math.hypot(p[0] - px, p[1] - py) < clearance:
            return name
    return None


def lerp_steps(p0, p1, step=0.12):
    """返回两点之间的中间点（不含起点，含终点），用于动画式移动。

    距离包含 z，所以 L1->L2 的垂直自举也会被分成多步，而不是瞬间跳变。
    """
    dist = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2
                     + (p1[2] - p0[2]) ** 2)
    n = max(1, int(math.ceil(dist / step)))
    out = []
    for i in range(1, n + 1):
        t = i / n
        out.append((p0[0] + (p1[0] - p0[0]) * t,
                    p0[1] + (p1[1] - p0[1]) * t,
                    p0[2] + (p1[2] - p0[2]) * t))
    return out


def oriented_box_intersects_aabb(cx, cy, yaw, half_forward, half_lateral,
                                 box, clearance=0.0):
    """检测旋转矩形与轴对齐障碍是否相交（SAT）。"""
    x0, y0, x1, y1 = box
    x0 -= clearance
    y0 -= clearance
    x1 += clearance
    y1 += clearance
    bx, by = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    bhx, bhy = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    ux, uy = math.cos(yaw), math.sin(yaw)
    vx, vy = -uy, ux
    dx, dy = bx - cx, by - cy
    for ax, ay in ((ux, uy), (vx, vy), (1.0, 0.0), (0.0, 1.0)):
        dist = abs(dx * ax + dy * ay)
        ra = half_forward * abs(ux * ax + uy * ay) + \
            half_lateral * abs(vx * ax + vy * ay)
        rb = bhx * abs(ax) + bhy * abs(ay)
        if dist > ra + rb:
            return False
    return True
