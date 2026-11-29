#!/usr/bin/env python3
"""BR 仿真场地的唯一几何真相（纯 Python，不依赖 ROS / Gazebo）。

仿真世界生成器 `arena.py` 和所有 ROS 节点都从这里读坐标，避免改了世界
忘了改代码。坐标系与规则一致：

    +x 东，+y 北，场地中心 = (0, 0)
    红队半场 x < 0（西），蓝队半场 x > 0（东）
    地面 z = 0，L1 台面 z = 0.6，L2 台面 z = 0.9

只保留 BR 决策演示需要的东西：地面、L1、L2、坡道、建塔处、传递区、
储存区、五色石基座、中央基座、比赛用品。
"""

import math

# ---------------------------------------------------------------- 基本尺寸
FIELD = 11.0            # 场地边长（含围栏内沿）
L1_SIZE = 6.0           # L1 平台 6x6
L2_SIZE = 3.0           # L2 平台 3x3
LEVEL_Z = {"ground": 0.0, "L1": 0.6, "L2": 0.9}

BLOCK = 0.35            # 塔基/中段边长与高度
BLOCK_HALF = BLOCK / 2
TOP = 0.20              # 塔顶边长与高度
TOP_HALF = TOP / 2
STONE_R = 0.105         # 五色石半径（规则 207~213 mm 直径）

# ---------------------------------------------------------------- 建塔处
# 坐标来自规则图 3：共 10 处 500x500 建塔处
#   L2 四角 4 处（全公共）
#   L1 最四角 4 处（每队 2 处专属：红=西侧），紧贴 L1 边沿
#   L1 南北中线 2 处（在 1000x750 公共区里，贴着 L1 南北两边，两队共用）
TOWERS = [
    {"id": "L1_SW", "level": "L1", "x": -2.75, "y": -2.75, "owner": "private"},
    {"id": "L1_NW", "level": "L1", "x": -2.75, "y": 2.75, "owner": "private"},
    {"id": "L1_SE", "level": "L1", "x": 2.75, "y": -2.75, "owner": "private"},
    {"id": "L1_NE", "level": "L1", "x": 2.75, "y": 2.75, "owner": "private"},
    {"id": "L1_P_S", "level": "L1", "x": 0.0, "y": -2.75, "owner": "public"},
    {"id": "L1_P_N", "level": "L1", "x": 0.0, "y": 2.75, "owner": "public"},
    {"id": "L2_SW", "level": "L2", "x": -1.25, "y": -1.25, "owner": "public"},
    {"id": "L2_SE", "level": "L2", "x": 1.25, "y": -1.25, "owner": "public"},
    {"id": "L2_NW", "level": "L2", "x": -1.25, "y": 1.25, "owner": "public"},
    {"id": "L2_NE", "level": "L2", "x": 1.25, "y": 1.25, "owner": "public"},
]
# L1 上两块 1000x750 公共区（贴着 L1 南北两边，跨在隔板上，隔板在这里断开）
L1_PUBLIC_RECTS = [(-0.50, -3.00, 0.50, -2.25),
                   (-0.50, 2.25, 0.50, 3.00)]
TOWER_BY_ID = {t["id"]: t for t in TOWERS}

# ---------------------------------------------------------------- 传递区
# 规则 2.18：传递区在 L1 边界处、坡道与阶梯之间，1000x1000 水平面。
# 规则 2.15：坡道 3500x1000、高 600，位于 L1 西侧，北低南高；
#            阶梯在传递区南侧。红队（西半场）用这一侧。
TRANSFER = {"x": -3.50, "y": -1.15, "level": "L1"}
TRANSFER_RECT = (-4.00, -1.65, -3.00, -0.65)   # xmin, ymin, xmax, ymax
# 两摞 0.35 m 方块的摞位，中心间距 0.50 m，沿 y 排开
TRANSFER_SLOTS = [(-3.55, -0.95), (-3.55, -1.35)]
# TR 的车头机构只装在前端一面。取料时先在正对物块的位置停住，
# 搬运时物块也保持在车头前方，而不是钉在整车中心。
TR_PICK_CLEARANCE = 0.94       # 先退到物块正面，再直线接近
TR_PICK_STANDOFF = 0.62        # 车体中心到物块中心的最终抓取距离
TR_FRONT_REACH = 0.52          # 夹持中心相对车体中心的前向距离
BR_FRONT_REACH = 0.52          # BR 也只在车头一面夹持比赛用品
BR_PICK_STANDOFF = 0.95        # 车头正对传递区物料时的车体中心距离
# TR 持球等待 BR 来接的位置（悬空，不接触传递区地面）
# 必须离两个摞位 >0.30 m，否则 TR 自己的 free_slot() 会把悬空的球当成
# “摞位被占”，供料链就再也送不进去了。
STONE_HANDOVER = {"x": -3.35, "y": -1.15, "z": 0.95}

# ---------------------------------------------------------------- 站位数
# 传递区是 1x1 的窄条：TR 在坡顶（北侧）放料，BR 从 L1 内侧（东侧）取料。
TR_RELEASE_X = -3.50           # TR 停在坡顶/传递区北沿，不进入 L1
TR_RELEASE_Y = -1.15
TR_STONE_STAND = {"x": TR_RELEASE_X, "y": TR_RELEASE_Y, "level": "L1"}
# BR 取料/接球站位：站在传递区东侧的 L1 上，面向西
BR_TRANSFER_STAND = {"x": -2.60, "y": -1.15, "level": "L1",
                     "yaw": math.pi}
# BR 观察 L2 四个建塔处的观察点（L1 中央偏南，面向北）
BR_VANTAGE = {"x": -1.90, "y": -2.20, "level": "L1", "yaw": 1.35}
# 放塔后原地扫描的塔分组：只按“同一侧”分组，不做跨台阶移动，
# 站在刚放完的塔旁抬起云台依次观察。
SCAN_GROUPS = {
    "S": ["L1_SW", "L1_P_S", "L2_SW", "L2_SE"],
    "N": ["L1_NW", "L1_P_N", "L2_NW", "L2_NE"],
}

# ---------------------------------------------------------------- 坡道
# 规则 2.15：坡道长 3500、宽 1000、高 600，沿 L1 西侧，北端在地面、
# 南端升到传递区（+600）。TR 与 BR 都走坡道，不走南侧阶梯。
RAMP = {"x": -3.50, "y0": 2.794, "y1": -0.706, "z0": 0.0, "z1": 0.6,
        "width": 1.0}
BLUE_RAMP = {"x": 3.50, "y0": 2.794, "y1": -0.706,
             "z0": 0.0, "z1": 0.6, "width": 1.0}
# 参考场地中，坡道与阶梯并排布置在同一队外侧：1x1 m 高程 0.6 m 的
# 交接平台承上，坡道从平台北端落地，阶梯从平台南沿逐级下降 3 级。
STAIRS_RED = {"x": -3.50, "top_y": -1.15, "foot_y": -3.00,
              "width": 1.0, "landing_depth": 1.0,
              "steps": 3, "step_depth": 0.30,
              "step_heights": (0.45, 0.30, 0.15)}
STAIRS_BLUE = {"x": 3.50, "top_y": -1.15, "foot_y": -3.00,
               "width": 1.0, "landing_depth": 1.0,
               "steps": 3, "step_depth": 0.30,
               "step_heights": (0.45, 0.30, 0.15)}
# L1 -> L2：规则已取消两级之间的台阶；BR 用自身机构从 L2 西沿自举上去。
# 为什么从西边：L2 四角都有建塔处（±1.25,±1.25），机器人 footprint
# 0.50x0.45（外接半径约 0.28），从南/北沿进入时只能走 x=0 走廊，而 x=0
# 是红蓝隔板延伸方向，且携带 0.35 方块时两侧净空不足；从西沿进入则
# 沿 y=-0.60 直线到塔位，与 SW 塔（-1.25,-1.25）的 y 向净空 0.65 m 充足。
# 抬升点在 L2 台面之外（x_lo=-1.86 站在 L1），抬到 z=0.9 后东进站上 L2。
L2_LIFT = {"x_lo": -1.94, "x_hi": -1.38, "y": -0.60, "z0": 0.6, "z1": 0.9}
BLUE_L2_LIFT = {"x_lo": 1.94, "x_hi": 1.38, "y": -0.60,
                "z0": 0.6, "z1": 0.9}

# ---------------------------------------------------------------- 区域
GROUND_FIRST_PUBLIC = {"x": 0.0, "y": -4.20, "size": 1.2}   # 12 个塔顶
GROUND_SECOND_PUBLIC = {"x": 0.0, "y": 4.10, "size": 1.0}   # 五色石基座
STORAGE_RED = (-5.50, 4.50, -3.50, 5.50)                  # 西北角，2000x1000
STORAGE_BLUE = (3.50, 4.50, 5.50, 5.50)                    # 东北角，镜像红方
BLUE_TRANSFER = {"x": 3.50, "y": -1.15, "level": "L1"}
BLUE_TRANSFER_RECT = (3.00, -1.65, 4.00, -0.65)
BLUE_TRANSFER_SLOTS = [(3.55, -0.95), (3.55, -1.35)]
BLUE_BR_TRANSFER_STAND = {
    "x": 2.60, "y": -1.15, "level": "L1", "yaw": 0.0}
BLUE_TR_RELEASE_X = 3.50
BLUE_TR_RELEASE_Y = -1.15
STONE_PEDESTAL = {"x": 0.0, "y": 4.10, "h": 0.50, "r": 0.135}
CENTER_PEDESTAL = {"x": 0.0, "y": 0.0, "h": 0.80, "r": 0.135}

# ---------------------------------------------------------------- 机器人
# 规则 2.3：红半场（西侧）两个 700x700 启动/重试区，间隙 100
START_ZONES_RED = [
    (-5.50, -5.50, -4.80, -4.80),   # TR 启动区
    (-4.70, -5.50, -4.00, -4.80),   # BR 启动区
]
START_ZONES_BLUE = [
    (4.80, -5.50, 5.50, -4.80),
    (4.00, -5.50, 4.70, -4.80),
]
BR_SPAWN = {"x": -4.35, "y": -5.15, "z": 0.0, "yaw": 0.0}
TR_SPAWN = {"x": -5.15, "y": -5.15, "z": 0.0, "yaw": 0.0}
BLUE_BR_SPAWN = {"x": 4.35, "y": -5.15, "z": 0.0, "yaw": math.pi}
BLUE_TR_SPAWN = {"x": 5.15, "y": -5.15, "z": 0.0, "yaw": math.pi}
TR_SPEED = 1.6
BR_SPEED = 1.6
# 决策层使用的全局先验：TR 从离开交接区到下一次带着物料返回的周期。
# 这是估计值，不依赖 TR 通信；可用于判断 BR 还能安全插入多长的观察任务。
TR_CYCLE_SEC = 20.0
# 170° 传感器只能发现塔体；即使上次相机确认“没有塔顶”，对方仍可能
# 在两次经过之间补上天空块。对仍在施工的塔定期复检存在性，采样周期
# 取 TR 周期的一半，保证大多数复检落在 TR 搬运期间。
TOP_PRESENCE_RECHECK_SEC = max(12.0, TR_CYCLE_SEC / 2.0)

# 机器人包围半径（只用于挑作业点，不做碰撞）
# 0.55 x 0.45 m 车体的外接半径约 0.355 m，再加 5 mm 安全余量。
# 之前取 0.28 m 会允许车角穿进墙体/料块。
ROBOT_RADIUS = 0.36


def stack_index_for(item):
    """用品类型 -> 它在塔里的层号（0 塔基 / 1 中段 / 2 塔顶）。"""
    return {"base": 0, "mid": 1, "top": 2}[item]


def stack_z(level, index):
    """第 index 层方块中心的世界高度。"""
    base = LEVEL_Z[level]
    if index == 0:
        return base + BLOCK_HALF
    if index == 1:
        return base + BLOCK + BLOCK_HALF
    return base + 2 * BLOCK + TOP_HALF


def block_type_from_stack(stack):
    """当前塔堆 -> 下一块应该放什么；满了返回 None。"""
    if len(stack) == 0:
        return "base"
    if len(stack) == 1:
        return "mid"
    if len(stack) == 2:
        return "top"
    return None


def tower_work_point(tower, team="red"):
    """兼容接口：只返回 BR 轴对齐作业位的位置和层级。"""
    x, y, level, _yaw = tower_stand_pose(tower, team=team)
    return (x, y, level)


def tower_stand_pose(tower, team="red"):
    """BR 放置/翻块工位；车身始终朝东西或南北，便于放正。

    作业位从塔位向同层内部退 1.0 m，但保留 x 或 y 坐标不变，
    使车身和目标塔位于同一条横线或竖线上。
    """
    level = tower["level"]
    if level == "L1" and abs(tower["x"]) < 0.05:
        # 南北两块公共建塔处跨在红蓝隔板上：作业点固定退到西侧（红队这边），
        # 不能“朝中心退”，否则会退到 L2 平台或隔板里。
        if team == "blue":
            return (tower["x"] + 0.95, tower["y"], "L1", math.pi)
        return (tower["x"] - 0.95, tower["y"], "L1", 0.0)
    # 四个角落的塔从南北方向接近，车头正对塔位。
    sign_y = 1.0 if tower["y"] >= 0.0 else -1.0
    yaw = math.pi / 2.0 if sign_y > 0.0 else -math.pi / 2.0
    return (tower["x"], tower["y"] - sign_y, level, yaw)


def storage_slots(team="red"):
    """储存区 5 列 x 2 排 x 2 层 = 20 个塔基/中段。"""
    xs = ([5.20 - 0.35 * i for i in range(5)]
          if team == "blue" else [-5.20 + 0.35 * i for i in range(5)])
    ys = (4.80, 5.20)
    return [(x, y) for x in xs for y in ys]


def top_slots():
    """地面第一公共区 5x5 棋盘、中心空置、共 12 个塔顶。"""
    cell = GROUND_FIRST_PUBLIC["size"] / 5.0       # 0.24 m
    cx = GROUND_FIRST_PUBLIC["x"]
    cy = GROUND_FIRST_PUBLIC["y"]
    slots = []
    for row in range(5):
        for col in range(5):
            if row == 2 and col == 2:
                continue
            if (row + col) % 2 != 0:
                continue
            slots.append((cx + (col - 2) * cell,
                          cy + (2 - row) * cell))
    return [(x, y, i) for i, (x, y) in enumerate(slots)]


def top_red_face_up(name, top_up_component):
    """塔顶是否由红队颜色的一面朝上。"""
    if not name.startswith("top_"):
        return False
    # 每个塔顶模型的本体 +z 面固定为红色，-z 面固定为蓝色。
    return top_up_component > 0.0


def is_top_block(name):
    return name.startswith("top_") and name[4:].isdigit()


def is_base_block(name):
    return name.startswith("base_red_") or name.startswith("base_blue_")


def is_game_block(name):
    return is_top_block(name) or is_base_block(name)


def in_transfer(x, y, team="red"):
    rect = BLUE_TRANSFER_RECT if team == "blue" else TRANSFER_RECT
    xmin, ymin, xmax, ymax = rect
    return xmin <= x <= xmax and ymin <= y <= ymax


def level_from_z(z):
    if z < 0.3:
        return "ground"
    if z < 0.78:
        return "L1"
    return "L2"
