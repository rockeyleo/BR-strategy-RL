#!/usr/bin/env python3
"""生成 BR 决策仿真世界 `worlds/br_arena.sdf`（纯标准库）。

用法：
    python3 src/br_sim/br_sim/arena.py --out worlds/br_arena.sdf

所有尺寸都来自 layout.py。生成的是静态道具（static=true），后续 TR/BR
用 Gazebo 的 set_pose 服务搬运，避免物理堆叠带来的不确定性——本框架
要验证的是决策层，不是刚体接触。
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import layout as L  # noqa: E402

COLORS = {
    "red_ground": "0.941 0.824 0.824 1",
    "blue_ground": "0.667 0.824 0.902 1",
    "public": "0.961 0.941 0.784 1",
    "red_zone": "0.875 0.133 0.133 1",
    "blue_zone": "0.196 0.0 1.0 1",
    "storage_red": "0.961 0.667 0.235 1",
    "storage_blue": "0.235 0.667 0.961 1",
    "L1_red": "0.922 0.706 0.627 1",
    "L1_blue": "0.588 0.843 0.863 1",
    "L1_public": "0.961 0.941 0.784 1",
    "tower": "0.157 0.392 0.196 1",
    "transfer": "0.961 0.667 0.235 1",
    "wood": "0.392 0.243 0.0 1",
    "fence": "0.392 0.243 0.0 1",
    "L1_side": "0.745 0.745 0.725 1",
    "L2": "0.745 0.745 0.725 1",
    "divider": "0.35 0.28 0.18 1",
    "block_red": "0.875 0.133 0.133 1",
    "block_blue": "0.196 0.0 1.0 1",
    "stone": "0.855 0.647 0.125 1",
    "tr": "0.95 0.45 0.10 1",
    "br": "0.20 0.25 0.30 1",
    "court_line": "0.78 0.78 0.76 1",
    "platform_edge": "0.20 0.24 0.28 1",
    "platform_top": "0.80 0.82 0.82 1",
    "guard": "0.78 0.58 0.12 1",
    "guard_dark": "0.24 0.25 0.24 1",
    "stadium_floor": "0.30 0.33 0.36 1",
    "stadium_wall": "0.72 0.76 0.82 1",
    "stadium_stand": "0.22 0.36 0.56 1",
    "stadium_beam": "0.30 0.33 0.38 1",
}


def material(color):
    return ("<material><ambient>%s</ambient><diffuse>%s</diffuse>"
            "<specular>0.1 0.1 0.1 1</specular></material>" % (color, color))


def box_model(name, xyz, size, color, static=True, roll=0.0,
              mass=0.0, friction=None):
    """静态/动态长方体。动态件带惯量和摩擦，才能真的倒、真的堆。"""
    inertial = ""
    surf = ""
    if not static:
        m = mass if mass > 0 else 0.3
        sx, sy, sz = size
        ixx = m / 12.0 * (sy * sy + sz * sz)
        iyy = m / 12.0 * (sx * sx + sz * sz)
        izz = m / 12.0 * (sx * sx + sy * sy)
        inertial = """
        <inertial>
          <mass>%.4f</mass>
          <inertia><ixx>%.6f</ixx><iyy>%.6f</iyy><izz>%.6f</izz>
            <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>""" % (m, ixx, iyy, izz)
    if friction is not None:
        surf = """
        <surface><friction><ode><mu>%.2f</mu><mu2>%.2f</mu2></ode></friction>
        </surface>""" % (friction, friction)
    return """
    <model name="%(name)s">
      <static>%(static)s</static>
      <allow_auto_disable>false</allow_auto_disable>
      <pose>%(x).4f %(y).4f %(z).4f %(roll).6f 0 0</pose>
      <link name="link">%(inertial)s
        <visual name="visual">
          <geometry><box><size>%(sx).4f %(sy).4f %(sz).4f</size></box></geometry>
          %(mat)s
        </visual>
        <collision name="collision">
          <geometry><box><size>%(sx).4f %(sy).4f %(sz).4f</size></box></geometry>
          %(surf)s
        </collision>
      </link>
    </model>""" % {
        "name": name, "static": "true" if static else "false",
        "x": xyz[0], "y": xyz[1], "z": xyz[2], "roll": roll,
        "sx": size[0], "sy": size[1], "sz": size[2],
        "mat": material(color), "inertial": inertial, "surf": surf}


def visual_box(name, xyz, size, color, roll=0.0, pitch=0.0, yaw=0.0):
    """纯视觉线脚/护栏，不加入碰撞，避免装饰影响运动学搬运。"""
    return """
    <model name="%(name)s">
      <static>true</static>
      <pose>%(x).4f %(y).4f %(z).4f %(r).6f %(p).6f %(w).6f</pose>
      <link name="link">
        <visual name="visual">
          <geometry><box><size>%(sx).4f %(sy).4f %(sz).4f</size></box></geometry>
          %(mat)s
        </visual>
      </link>
    </model>""" % {
        "name": name, "x": xyz[0], "y": xyz[1], "z": xyz[2],
        "sx": size[0], "sy": size[1], "sz": size[2],
        "r": roll, "p": pitch, "w": yaw, "mat": material(color)}


def cylinder_model(name, xyz, radius, height, color):
    return """
    <model name="%(name)s">
      <static>true</static>
      <pose>%(x).4f %(y).4f %(z).4f 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry><cylinder><radius>%(r).4f</radius><length>%(h).4f</length></cylinder></geometry>
          %(mat)s
        </visual>
        <collision name="collision">
          <geometry><cylinder><radius>%(r).4f</radius><length>%(h).4f</length></cylinder></geometry>
        </collision>
      </link>
    </model>""" % {"name": name, "x": xyz[0], "y": xyz[1], "z": xyz[2],
                   "r": radius, "h": height, "mat": material(color)}


def point_light(name, xyz, range_m=40.0):
    return """
    <light type="point" name="%(name)s">
      <pose>%(x).2f %(y).2f %(z).2f 0 0 0</pose>
      <diffuse>0.40 0.40 0.36 1</diffuse>
      <specular>0.05 0.05 0.05 1</specular>
      <cast_shadows>false</cast_shadows>
      <attenuation>
        <range>%(range).1f</range><constant>1</constant>
        <linear>0.03</linear><quadratic>0.003</quadratic>
      </attenuation>
    </light>""" % {"name": name, "x": xyz[0], "y": xyz[1], "z": xyz[2],
                   "range": range_m}


def sphere_model(name, xyz, radius, color):
    return """
    <model name="%(name)s">
      <static>true</static>
      <pose>%(x).4f %(y).4f %(z).4f 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry><sphere><radius>%(r).4f</radius></sphere></geometry>
          %(mat)s
        </visual>
        <collision name="collision">
          <geometry><sphere><radius>%(r).4f</radius></sphere></geometry>
        </collision>
      </link>
    </model>""" % {"name": name, "x": xyz[0], "y": xyz[1], "z": xyz[2],
                   "r": radius, "mat": material(color)}


def ramp_model(name, cfg, color):
    """斜放的长方体坡道，顶面从 (y0,z0) 线性升到 (y1,z1)。"""
    dy, dz = cfg["y1"] - cfg["y0"], cfg["z1"] - cfg["z0"]
    length = math.hypot(dy, dz)
    roll = math.atan2(dz, dy)
    return box_model(name,
                     (cfg["x"], (cfg["y0"] + cfg["y1"]) / 2.0,
                      (cfg["z0"] + cfg["z1"]) / 2.0 - 0.02),
                     (cfg["width"], length, 0.04), color, roll=roll)


def stadium_shell(add):
    """参照 gazebo_nuwa 的体育馆外壳：地面、四向看台和顶部横梁。"""
    # 馆内地面顶面比比赛地板低 1 cm，避免共面闪烁。
    add(box_model("stadium_floor", (0.0, 0.0, -0.11),
                  (32.5, 28.5, 0.20), COLORS["stadium_floor"]))
    t, height, floor = 0.25, 7.8, -0.06
    for sign, side in ((-1, "south"), (1, "north")):
        add(box_model("stadium_wall_" + side,
                      (0.0, sign * (14.0 + t / 2.0), floor + height / 2.0),
                      (32.5, t, height), COLORS["stadium_wall"]))
    for sign, side in ((-1, "west"), (1, "east")):
        add(box_model("stadium_wall_" + side,
                      (sign * (16.0 + t / 2.0), 0.0, floor + height / 2.0),
                      (t, 28.0, height), COLORS["stadium_wall"]))

    inner, depth = 8.2, 0.7
    for step in range(4):
        stand_inner = inner + step * depth
        width = depth
        stand_h = (step + 1) * 0.35
        zc = floor + stand_h / 2.0
        for sign, side in ((-1, "south"), (1, "north")):
            add(box_model("stadium_stand_%d_%s" % (step, side),
                          (0.0, sign * (stand_inner + depth / 2.0), zc),
                          (2.0 * (stand_inner + depth), width, stand_h),
                          COLORS["stadium_stand"]))
        for sign, side in ((-1, "west"), (1, "east")):
            add(box_model("stadium_stand_%d_%s" % (step, side),
                          (sign * (stand_inner + depth / 2.0), 0.0, zc),
                          (width, 2.0 * stand_inner, stand_h),
                          COLORS["stadium_stand"]))

    for i, x in enumerate((-8.0, 0.0, 8.0)):
        add(box_model("stadium_beam_%d" % i, (x, 0.0, floor + height - 0.25),
                      (0.25, 28.0, 0.30), COLORS["stadium_beam"]))
    for i, (x, y) in enumerate(((-6.0, -5.0), (-6.0, 5.0),
                                (6.0, -5.0), (6.0, 5.0))):
        add(point_light("stadium_light_%d" % i,
                        (x, y, floor + height - 0.6)))


def pedestal_ring(name, x, y, z, radius=0.17, segments=16):
    """用短方块围出参考工程里的基座护圈。"""
    out = []
    arc = 2.0 * math.pi / segments
    length = 2.0 * radius * math.sin(arc / 2.0) + 0.012
    for i in range(segments):
        a = i * arc
        out.append(visual_box(
            "%s_%02d" % (name, i),
            (x + math.cos(a) * radius, y + math.sin(a) * radius, z),
            (length, 0.035, 0.08), COLORS["stone"], yaw=a + math.pi / 2.0))
    return out


def top_block_model(name, x, y, z, roll=0.0, yaw=0.0):
    """半红半蓝塔顶。

    本体 +z/-z 分别是红/蓝端面，四个侧面的上下两半分别为红/蓝。
    初始摆放绕水平轴转 90°，使一个侧面朝上；比赛中翻正后端面朝上。
    """
    red = material(COLORS["block_red"])
    blue = material(COLORS["block_blue"])
    m = 0.15
    i = m / 12.0 * (0.2 * 0.2 + 0.2 * 0.2)
    return """
    <model name="%(name)s">
      <static>true</static>
      <allow_auto_disable>false</allow_auto_disable>
      <pose>%(x).4f %(y).4f %(z).4f %(roll).6f 0 %(yaw).6f</pose>
      <link name="link">
        <inertial><mass>%(m).3f</mass>
          <inertia><ixx>%(i).6f</ixx><iyy>%(i).6f</iyy><izz>%(i).6f</izz>
            <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <visual name="end_red"><pose>0 0 0.101 0 0 0</pose>
          <geometry><box><size>0.2 0.2 0.002</size></box></geometry>%(red)s</visual>
        <visual name="end_blue"><pose>0 0 -0.101 0 0 0</pose>
          <geometry><box><size>0.2 0.2 0.002</size></box></geometry>%(blue)s</visual>
        <visual name="north_red"><pose>0 0.101 0.05 0 0 0</pose>
          <geometry><box><size>0.2 0.002 0.1</size></box></geometry>%(red)s</visual>
        <visual name="north_blue"><pose>0 0.101 -0.05 0 0 0</pose>
          <geometry><box><size>0.2 0.002 0.1</size></box></geometry>%(blue)s</visual>
        <visual name="south_red"><pose>0 -0.101 0.05 0 0 0</pose>
          <geometry><box><size>0.2 0.002 0.1</size></box></geometry>%(red)s</visual>
        <visual name="south_blue"><pose>0 -0.101 -0.05 0 0 0</pose>
          <geometry><box><size>0.2 0.002 0.1</size></box></geometry>%(blue)s</visual>
        <visual name="east_red"><pose>0.101 0 0.05 0 0 0</pose>
          <geometry><box><size>0.002 0.2 0.1</size></box></geometry>%(red)s</visual>
        <visual name="east_blue"><pose>0.101 0 -0.05 0 0 0</pose>
          <geometry><box><size>0.002 0.2 0.1</size></box></geometry>%(blue)s</visual>
        <visual name="west_red"><pose>-0.101 0 0.05 0 0 0</pose>
          <geometry><box><size>0.002 0.2 0.1</size></box></geometry>%(red)s</visual>
        <visual name="west_blue"><pose>-0.101 0 -0.05 0 0 0</pose>
          <geometry><box><size>0.002 0.2 0.1</size></box></geometry>%(blue)s</visual>
        <collision name="collision">
          <geometry><box><size>0.2 0.2 0.2</size></box></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
          </surface>
        </collision>
      </link>
    </model>""" % {"name": name, "x": x, "y": y, "z": z,
                   "roll": roll, "yaw": yaw, "red": red, "blue": blue,
                   "m": m, "i": i}


def cont(name, geometry, pose="0 0 0 0 0 0"):
    return """
    <model name="%s">
      <static>true</static>
      <pose>%s</pose>
      <link name="link"><visual name="visual">%s%s</visual></link>
    </model>""" % (name, pose, geometry, material(COLORS["tr"]))


def embedded_br_model(x, y, z, yaw):
    """把 BR 模型直接嵌入 world，避免 GUI 错过运行时 create 消息。"""
    path = os.path.join(os.path.dirname(__file__), "..", "models",
                        "br_bot", "model.sdf")
    with open(os.path.abspath(path), "r", encoding="utf-8") as fh:
        text = fh.read()
    start = text.find("<model")
    end = text.rfind("</model>") + len("</model>")
    if start < 0 or end < len("</model>"):
        raise ValueError("BR model.sdf 缺少 <model> 根节点")
    model = text[start:end]
    return model.replace(
        "<pose>0 0 0 0 0 0</pose>",
        "<pose>%.4f %.4f %.4f 0 0 %.4f</pose>" % (x, y, z, yaw),
        1)


def build(world_name="br_arena"):
    out = []
    add = out.append
    add("""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="%s">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <scene>
      <ambient>0.75 0.75 0.75 1</ambient>
      <background>0.70 0.80 0.92 1</background>
      <grid>false</grid>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 12 0 0.45 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.4 0.2 -0.9</direction>
    </light>""" % world_name)

    add("""
    <gui fullscreen="0">
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui>
          <title>3D View</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
        <engine>ogre2</engine>
        <scene>scene</scene>
        <ambient_light>0.55 0.55 0.55</ambient_light>
        <background_color>0.35 0.40 0.45</background_color>
        <camera_pose>12 -15 14 0 0.48 2.35</camera_pose>
      </plugin>
      <plugin filename="GzSceneManager" name="GzSceneManager"/>
      <plugin filename="InteractiveViewControl" name="InteractiveViewControl"/>
      <plugin filename="WorldControl" name="WorldControl">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">floating</property>
        </gz-gui>
        <play_pause>true</play_pause>
        <step>true</step>
        <use_event>true</use_event>
      </plugin>
      <plugin filename="WorldStats" name="WorldStats">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">floating</property>
        </gz-gui>
        <sim_time>true</sim_time>
        <real_time_factor>true</real_time_factor>
        <iterations>true</iterations>
      </plugin>
    </gui>""")

    # ---------------- 体育馆外壳（借鉴 gazebo_nuwa field 建模） ----------------
    stadium_shell(add)

    # ---------------- 地面两层：红队西、蓝队东 ----------------
    # 分区必须与 +x 指向东、红队 x<0 的规则一致。此前这里按 y 分南北，
    # 导致蓝方出生点和路径虽然在东侧，地面涂装却横跨红蓝半场。
    add(box_model("ground_red", (-L.FIELD / 4, 0, -0.05),
                  (L.FIELD / 2, L.FIELD, 0.1), COLORS["red_ground"]))
    add(box_model("ground_blue", (L.FIELD / 4, 0, -0.05),
                  (L.FIELD / 2, L.FIELD, 0.1), COLORS["blue_ground"]))
    # 1 m 场地拼板缝：与参考场地的 plate 网格一致，纯视觉。
    for i in range(-5, 6):
        add(visual_box("field_grid_x_%02d" % (i + 5),
                       (i, 0.0, 0.006), (0.008, L.FIELD, 0.006),
                       COLORS["court_line"]))
        add(visual_box("field_grid_y_%02d" % (i + 5),
                       (0.0, i, 0.006), (L.FIELD, 0.008, 0.006),
                       COLORS["court_line"]))
    for tag, (x, y, sx, sy) in {
            "s": (0.0, -5.47, 11.0, 0.04),
            "n": (0.0, 5.47, 11.0, 0.04),
            "w": (-5.47, 0.0, 0.04, 11.0),
            "e": (5.47, 0.0, 0.04, 11.0),
    }.items():
        add(visual_box("field_border_" + tag, (x, y, 0.009),
                       (sx, sy, 0.006), COLORS["platform_edge"]))

    # ---------------- 比赛场地围栏 ----------------
    t, h = 0.05, 0.08
    add(box_model("fence_s", (-0.0, -5.5, h / 2), (11.0, t, h), COLORS["fence"]))
    add(box_model("fence_n", (0.0, 5.5, h / 2), (11.0, t, h), COLORS["fence"]))
    add(box_model("fence_w", (-5.5, 0.0, h / 2), (t, 11.0, h), COLORS["fence"]))
    add(box_model("fence_e", (5.5, 0.0, h / 2), (t, 11.0, h), COLORS["fence"]))

    # ---------------- 地面中央隔板（x=0，L1 之外的南北两段） ----------------
    for tag, (y0, y1) in (("s", (-5.5, -3.0)), ("n", (3.0, 5.5))):
        add(box_model("divider_ground_" + tag,
                      (0.0, (y0 + y1) / 2, 0.025),
                      (0.03, y1 - y0, 0.05), COLORS["fence"]))

    # ---------------- 区域涂装 ----------------
    z = 0.002
    add(box_model("public_first", (L.GROUND_FIRST_PUBLIC["x"],
                                   L.GROUND_FIRST_PUBLIC["y"], z),
                  (1.2, 1.2, 0.004), COLORS["public"]))
    # 规则图 6：地面第一公共区为 5x5 棋盘，塔顶只占棋盘格。
    for i in range(6):
        gp = -0.60 + 0.24 * i
        gy = L.GROUND_FIRST_PUBLIC["y"] - 0.60 + 0.24 * i
        add(visual_box("pickup_grid_x_%d" % i,
                       (gp, L.GROUND_FIRST_PUBLIC["y"], 0.006),
                       (0.008, 1.2, 0.004), COLORS["court_line"]))
        add(visual_box("pickup_grid_y_%d" % i,
                       (L.GROUND_FIRST_PUBLIC["x"], gy, 0.006),
                       (1.2, 0.008, 0.004), COLORS["court_line"]))
    add(box_model("public_second", (L.GROUND_SECOND_PUBLIC["x"],
                                    L.GROUND_SECOND_PUBLIC["y"], z),
                  (1.0, 1.0, 0.004), COLORS["public"]))
    for tag, rect, color in (
            ("red", L.STORAGE_RED, COLORS["storage_red"]),
            ("blue", L.STORAGE_BLUE, COLORS["storage_blue"])):
        x0, y0, x1, y1 = rect
        add(box_model("storage_%s_mark" % tag,
                      ((x0 + x1) / 2, (y0 + y1) / 2, z),
                      (x1 - x0, y1 - y0, 0.004), color))
    for i, (x0, y0, x1, y1) in enumerate(L.START_ZONES_RED):
        add(box_model("start_red_%d" % i,
                      ((x0 + x1) / 2, (y0 + y1) / 2, z),
                      (x1 - x0, y1 - y0, 0.004), COLORS["red_zone"]))
    for i, (x0, y0, x1, y1) in enumerate(L.START_ZONES_BLUE):
        add(box_model("start_blue_%d" % i,
                      ((x0 + x1) / 2, (y0 + y1) / 2, z),
                      (x1 - x0, y1 - y0, 0.004), COLORS["blue_zone"]))

    # ---------------- L1 平台（6x6，台面 0.6） ----------------
    add(box_model("L1_platform", (0, 0, L.LEVEL_Z["L1"] / 2),
                  (L.L1_SIZE, L.L1_SIZE, L.LEVEL_Z["L1"]), COLORS["L1_side"]))
    add(box_model("L1_top_cap", (0, 0, L.LEVEL_Z["L1"] - 0.025),
                  (6.04, 6.04, 0.05), COLORS["platform_top"]))
    add(visual_box("L1_west_fascia",
                   (-3.006, 0.0, 0.34), (0.012, 6.0, 0.46),
                   COLORS["red_zone"]))
    add(visual_box("L1_east_fascia",
                   (3.006, 0.0, 0.34), (0.012, 6.0, 0.46),
                   COLORS["blue_zone"]))
    # 红队 = 西半场（x<0），蓝队 = 东半场，按规则图 3
    add(box_model("L1_red_mark", (-1.5, 0, L.LEVEL_Z["L1"] + 0.003),
                  (3.0, 6.0, 0.006), COLORS["L1_red"]))
    add(box_model("L1_blue_mark", (1.5, 0, L.LEVEL_Z["L1"] + 0.003),
                  (3.0, 6.0, 0.006), COLORS["L1_blue"]))
    # 红蓝隔板：30 mm 厚、50 mm 高，公共区处断开
    for i, (y0, y1) in enumerate(((-5.50, -4.95), (-3.85, 3.75),
                                  (4.85, 5.50))):
        add(box_model("divider_g%d" % i, (0.0, (y0 + y1) / 2, 0.025),
                      (0.03, y1 - y0, 0.05), COLORS["divider"]))
    # L1 隔板：南北两块 1000x750 公共区处断开
    add(box_model("divider_L1", (0.0, 0.0, L.LEVEL_Z["L1"] + 0.025),
                  (0.03, 4.50, 0.05), COLORS["divider"]))
    for i, (x0, y0, x1, y1) in enumerate(L.L1_PUBLIC_RECTS):
        add(box_model("L1_public_%d" % i,
                      ((x0 + x1) / 2, (y0 + y1) / 2, L.LEVEL_Z["L1"] + 0.004),
                      (x1 - x0, y1 - y0, 0.008), COLORS["L1_public"]))
    for team, transfer, slots in (
            ("red", L.TRANSFER, L.TRANSFER_SLOTS),
            ("blue", L.BLUE_TRANSFER, L.BLUE_TRANSFER_SLOTS)):
        add(box_model("transfer_%s_landing" % team,
                      (transfer["x"], transfer["y"],
                       L.LEVEL_Z["L1"] / 2.0),
                      (1.0, 1.0, L.LEVEL_Z["L1"]),
                      COLORS["platform_top"]))
        add(box_model("transfer_%s_mark" % team,
                      (transfer["x"], transfer["y"],
                       L.LEVEL_Z["L1"] + 0.004),
                      (1.0, 1.0, 0.008), COLORS["transfer"]))
        # 传递区两个摞位：低托盘 + 四角导向柱，保证两个塔基/中段能叠稳。
        for i, (sx, sy) in enumerate(slots):
            tag_base = "%s_tray_%d" % (team, i)
            add(box_model(tag_base,
                          (sx, sy, L.LEVEL_Z["L1"] + 0.012),
                          (0.38, 0.38, 0.016), COLORS["wood"]))
            for tag, (dx, dy) in (
                    ("a", (-0.19, -0.19)), ("b", (0.19, -0.19)),
                    ("c", (-0.19, 0.19)), ("d", (0.19, 0.19))):
                add(box_model("%s_%s" % (tag_base, tag),
                              (sx + dx, sy + dy, L.LEVEL_Z["L1"] + 0.045),
                              (0.02, 0.02, 0.09), COLORS["wood"]))

    # L1 防护栏：红西、蓝东都在各自交接平台处留出 1.0 m 缺口。
    zc = L.LEVEL_Z["L1"] + 0.025
    for tag, xyz, size in (
            ("n", (0.0, 3.0, zc), (6.0, 0.05, 0.10)),
            ("e_n", (3.0, 1.175, zc), (0.05, 3.65, 0.10)),
            ("e_s", (3.0, -2.325, zc), (0.05, 1.35, 0.10)),
            ("w_n", (-3.0, 1.175, zc), (0.05, 3.65, 0.10)),
            ("w_s", (-3.0, -2.325, zc), (0.05, 1.35, 0.10)),
            ("s_w", (-2.725, -3.0, zc), (0.55, 0.05, 0.10)),
            ("s_mid", (0.0, -3.0, zc), (2.90, 0.05, 0.10)),
            ("s_e", (2.725, -3.0, zc), (0.55, 0.05, 0.10))):
        add(box_model("L1_fence_" + tag, xyz, size, COLORS["guard"]))
    for i, (x, y) in enumerate(((-3.0, -2.95), (-3.0, 3.0),
                                (-1.5, -3.0), (0.0, -3.0),
                                (1.5, -3.0), (3.0, -3.0),
                                (3.0, 0.0), (3.0, 3.0),
                                (1.5, 3.0), (0.0, 3.0),
                                (-1.5, 3.0))):
        add(visual_box("L1_fence_post_%02d" % i,
                       (x, y, L.LEVEL_Z["L1"] + 0.075),
                       (0.075, 0.075, 0.15), COLORS["guard_dark"]))

    # ---------------- L2 平台（3x3，台面 0.9） ----------------
    add(box_model("L2_platform", (0, 0, 0.75), (L.L2_SIZE, L.L2_SIZE, 0.3),
                  COLORS["L2"]))
    add(box_model("L2_top_cap", (0, 0, L.LEVEL_Z["L2"] - 0.02),
                  (3.04, 3.04, 0.04), COLORS["platform_top"]))
    for tag, xyz, size in (
            ("s", (0.0, -1.505, 0.80), (3.0, 0.012, 0.20)),
            ("n", (0.0, 1.505, 0.80), (3.0, 0.012, 0.20)),
            ("e", (1.505, 0.0, 0.80), (0.012, 3.0, 0.20))):
        add(visual_box("L2_fascia_" + tag, xyz, size,
                       COLORS["platform_edge"]))

    # ---------------- 坡道（地面 -> L1；L1 -> L2 已取消台阶） ----------------
    for team, ramp, color in (
            ("red", L.RAMP, COLORS["L1_red"]),
            ("blue", L.BLUE_RAMP, COLORS["L1_blue"])):
        add(ramp_model("ramp_" + team, ramp, color))
        dy = ramp["y1"] - ramp["y0"]
        dz = ramp["z1"] - ramp["z0"]
        ramp_len = math.hypot(dy, dz)
        ramp_roll = math.atan2(dz, dy)
        ramp_ym = (ramp["y0"] + ramp["y1"]) / 2.0
        ramp_zm = (ramp["z0"] + ramp["z1"]) / 2.0
        for side, sx in (("w", ramp["x"] - ramp["width"] / 2.0),
                         ("e", ramp["x"] + ramp["width"] / 2.0)):
            add(visual_box("ramp_%s_guard_%s" % (team, side),
                           (sx, ramp_ym, ramp_zm + 0.075),
                           (0.035, ramp_len, 0.10), COLORS["guard"],
                           roll=ramp_roll))
        for i in range(1, 8):
            t = i / 8.0
            add(visual_box("ramp_%s_chevron_%02d" % (team, i),
                           (ramp["x"], ramp["y0"] + dy * t,
                            ramp["z0"] + dz * t + 0.012),
                           (0.76, 0.025, 0.006), COLORS["guard_dark"],
                           roll=ramp_roll))
        for i, t in enumerate((0.15, 0.38, 0.62, 0.85)):
            add(visual_box("ramp_%s_pier_%02d" % (team, i),
                           (ramp["x"], ramp["y0"] + dy * t,
                            (ramp["z0"] + dz * t) / 2.0),
                           (0.84, 0.07,
                            max(0.04, ramp["z0"] + dz * t)),
                           COLORS["platform_edge"]))

    # 参考场地的 1x1 m 交接平台、3.55 m 坡道和三级台阶位于同一队外侧。
    # 红 TR 固定可走坡道；蓝 TR 按种子概率获得台阶通行能力。
    for team, stairs in (("red", L.STAIRS_RED), ("blue", L.STAIRS_BLUE)):
        for i, step_top in enumerate(stairs["step_heights"]):
            add(box_model("L1_stairs_%s_%d" % (team, i),
                          (stairs["x"],
                           stairs["top_y"] - stairs["landing_depth"] / 2.0
                           - stairs["step_depth"] * (i + 0.5),
                           step_top / 2.0),
                          (stairs["width"], stairs["step_depth"], step_top),
                          COLORS["L1_side"]))

    # ---------------- 建塔处 ----------------
    for t in L.TOWERS:
        add(box_model("tower_" + t["id"],
                      (t["x"], t["y"], L.LEVEL_Z[t["level"]] + 0.003),
                      (0.5, 0.5, 0.006), COLORS["tower"]))

    # ---------------- 基座 ----------------
    sp = L.STONE_PEDESTAL
    add(cylinder_model("stone_pedestal", (sp["x"], sp["y"], sp["h"] / 2),
                       sp["r"], sp["h"], COLORS["wood"]))
    cp = L.CENTER_PEDESTAL
    base = L.LEVEL_Z["L2"]
    add(cylinder_model("center_pedestal",
                       (cp["x"], cp["y"], base + cp["h"] / 2),
                       cp["r"], cp["h"], COLORS["wood"]))
    for item in pedestal_ring("stone_ring", sp["x"], sp["y"],
                              sp["h"] - 0.02):
        add(item)
    for item in pedestal_ring("center_ring", cp["x"], cp["y"],
                              base + cp["h"] - 0.02, radius=0.17):
        add(item)

    # 储存区料架边框，提示这里不是散落的普通障碍。蓝方必须有同构料架，
    # 否则物块存在、区域却不像可识别的储存区，回放也容易误判出生点。
    for team, rect in (
            ("red", L.STORAGE_RED), ("blue", L.STORAGE_BLUE)):
        xmin, ymin, xmax, ymax = rect
        for tag, (x, y, sx, sy) in {
                "s": ((xmin + xmax) / 2, ymin, xmax - xmin, 0.035),
                "n": ((xmin + xmax) / 2, ymax, xmax - xmin, 0.035),
                "w": (xmin, (ymin + ymax) / 2, 0.035, ymax - ymin),
                "e": (xmax, (ymin + ymax) / 2, 0.035, ymax - ymin),
        }.items():
            add(visual_box("storage_%s_rack_%s" % (team, tag),
                           (x, y, 0.025), (sx, sy, 0.05),
                           COLORS["guard_dark"]))

    # ---------------- 比赛用品：20 个塔基/中段（运动学绝对位姿） ----------------
    for i, (x, y) in enumerate(L.storage_slots("red")):
        for k in range(2):
            name = "base_red_%02d_%d" % (i, k)
            add(box_model(name, (x, y, L.BLOCK_HALF + k * L.BLOCK),
                          (L.BLOCK, L.BLOCK, L.BLOCK), COLORS["block_red"],
                          static=True))
    for i, (x, y) in enumerate(L.storage_slots("blue")):
        for k in range(2):
            name = "base_blue_%02d_%d" % (i, k)
            add(box_model(name, (x, y, L.BLOCK_HALF + k * L.BLOCK),
                          (L.BLOCK, L.BLOCK, L.BLOCK), COLORS["block_blue"],
                          static=True))

    # ---------------- 比赛用品：12 个塔顶 ----------------
    for x, y, i in L.top_slots():
        # 初始以一个半红半蓝的侧面朝上；相邻块交替侧躺方向。
        roll = math.pi / 2.0 if i % 2 == 0 else -math.pi / 2.0
        yaw = 0.0 if i % 4 < 2 else math.pi / 2.0
        add(top_block_model("top_%02d" % i, x, y, L.TOP_HALF,
                            roll=roll, yaw=yaw))

    # ---------------- 五色石 ----------------
    add(sphere_model("stone_ball",
                     (sp["x"], sp["y"], sp["h"] + L.STONE_R),
                     L.STONE_R, COLORS["stone"]))

    # ---------------- BR 作为 world 初始实体 ----------------
    # 不能等 GUI 启动后再 create：场景图可能错过一次性创建消息，
    # 表现为服务端/WebUI 有 br_bot，但 Gazebo 3D 视图完全看不到。
    add(embedded_br_model(L.BR_SPAWN["x"], L.BR_SPAWN["y"],
                          L.BR_SPAWN["z"], L.BR_SPAWN["yaw"]))
    add("""<model name="br_camera_cone"><static>true</static>
      <pose>%.3f %.3f %.3f 0 0 0</pose>
      <link name="cone">
        <visual name="fov">
          <pose>0 0 0 0 -1.570796 0</pose>
          <geometry><cone><radius>1.732</radius><length>2.0</length></cone></geometry>
          <material><ambient>0.05 0.85 1.0 1</ambient>
            <diffuse>0.05 0.75 1.0 1</diffuse>
            <emissive>0.02 0.18 0.25 1</emissive></material>
          <transparency>0.82</transparency>
          <cast_shadows>false</cast_shadows>
        </visual>
      </link>
    </model>""" % (L.BR_SPAWN["x"] + 1.0, L.BR_SPAWN["y"],
                   L.BR_SPAWN["z"] + 0.38))

    # ---------------- 蓝方对抗机器人 ----------------
    add("""<model name="blue_br"><static>true</static>
      <pose>%.3f %.3f %.3f 0 0 %.3f</pose>
      <link name="body">
        <visual name="body"><pose>0 0 0.17 0 0 0</pose>
          <geometry><box><size>0.50 0.45 0.16</size></box></geometry>
          <material><ambient>0.08 0.18 0.95 1</ambient>
            <diffuse>0.12 0.32 1.0 1</diffuse></material></visual>
        <visual name="top"><pose>0 0 0.29 0 0 0</pose>
          <geometry><box><size>0.40 0.40 0.035</size></box></geometry>
          <material><ambient>0.95 0.78 0.08 1</ambient>
            <diffuse>1 0.85 0.12 1</diffuse></material></visual>
        <visual name="front"><pose>0.27 0 0.18 0 0 0</pose>
          <geometry><box><size>0.03 0.28 0.08</size></box></geometry>
          <material><ambient>0.1 0.9 1 1</ambient>
            <diffuse>0.15 1 1 1</diffuse></material></visual>
      </link>
    </model>""" % (L.BLUE_BR_SPAWN["x"], L.BLUE_BR_SPAWN["y"],
                   L.BLUE_BR_SPAWN["z"] + 0.02, L.BLUE_BR_SPAWN["yaw"]))
    add("""<model name="blue_tr"><static>true</static>
      <pose>%.3f %.3f 0.18 0 0 %.3f</pose>
      <link name="body">
        <visual name="body"><geometry><box><size>0.55 0.45 0.36</size></box></geometry>
          <material><ambient>0.10 0.38 0.95 1</ambient>
            <diffuse>0.15 0.55 1 1</diffuse></material></visual>
        <visual name="front"><pose>0.29 0 0.06 0 0 0</pose>
          <geometry><box><size>0.03 0.30 0.10</size></box></geometry>
          <material><ambient>0.2 1 0.9 1</ambient>
            <diffuse>0.3 1 0.85 1</diffuse></material></visual>
      </link>
    </model>""" % (L.BLUE_TR_SPAWN["x"], L.BLUE_TR_SPAWN["y"],
                   L.BLUE_TR_SPAWN["yaw"]))

    # ---------------- 脚本化 TR（橙色小车，带车头机构标记） ----------------
    # 车头标记（黄色）只装在前端一面：取料时必须把这一面转向物块。
    add("""<model name="tr_actor"><static>true</static>
      <pose>%.3f %.3f 0.18 0 0 0</pose>
      <link name="body">
        <visual name="body"><geometry><box><size>0.55 0.45 0.36</size></box></geometry>
          <material><ambient>0.95 0.45 0.10 1</ambient>
            <diffuse>0.95 0.45 0.10 1</diffuse></material></visual>
        <visual name="front"><pose>0.29 0 0.06 0 0 0</pose>
          <geometry><box><size>0.03 0.30 0.10</size></box></geometry>
          <material><ambient>0.95 0.92 0.15 1</ambient>
            <diffuse>0.95 0.92 0.15 1</diffuse></material></visual>
        <visual name="front_left"><pose>0.26 0.20 -0.10 0 0 0</pose>
          <geometry><box><size>0.10 0.05 0.06</size></box></geometry>
          <material><ambient>0.2 0.2 0.2 1</ambient>
            <diffuse>0.2 0.2 0.2 1</diffuse></material></visual>
        <visual name="front_right"><pose>0.26 -0.20 -0.10 0 0 0</pose>
          <geometry><box><size>0.10 0.05 0.06</size></box></geometry>
          <material><ambient>0.2 0.2 0.2 1</ambient>
            <diffuse>0.2 0.2 0.2 1</diffuse></material></visual>
        <visual name="front_mast"><pose>0.30 0 0.20 0 0 0</pose>
          <geometry><box><size>0.035 0.12 0.28</size></box></geometry>
          <material><ambient>0.30 0.32 0.34 1</ambient>
            <diffuse>0.30 0.32 0.34 1</diffuse></material></visual>
        <visual name="front_fork_left"><pose>0.39 0.13 0.02 0 0 0</pose>
          <geometry><box><size>0.22 0.035 0.025</size></box></geometry>
          <material><ambient>0.95 0.75 0.12 1</ambient>
            <diffuse>0.95 0.75 0.12 1</diffuse></material></visual>
        <visual name="front_fork_right"><pose>0.39 -0.13 0.02 0 0 0</pose>
          <geometry><box><size>0.22 0.035 0.025</size></box></geometry>
          <material><ambient>0.95 0.75 0.12 1</ambient>
            <diffuse>0.95 0.75 0.12 1</diffuse></material></visual>
      </link>
    </model>""" % (L.TR_SPAWN["x"], L.TR_SPAWN["y"]))

    add("  </world>\n</sdf>\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="worlds/br_arena.sdf")
    args = ap.parse_args()
    text = build()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(args.out, 0o644)
    print("已生成", args.out, len(text), "字节")


if __name__ == "__main__":
    main()
