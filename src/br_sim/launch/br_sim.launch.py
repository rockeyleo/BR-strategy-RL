#!/usr/bin/env python3
"""一键启动：世界 + BR + 决策/执行层 + TR + 网页实时监控。

    ros2 launch br_sim br_sim.launch.py                 # 有界面
    ros2 launch br_sim br_sim.launch.py gui:=false      # 无界面
    ros2 launch br_sim br_sim.launch.py webview:=false  # 不启动网页监控
    ros2 launch br_sim br_sim.launch.py backend:=heuristic
    ros2 launch br_sim br_sim.launch.py backend:=laya
"""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            ExecuteProcess, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from br_sim import layout as L


def generate_launch_description():
    share = get_package_share_directory("br_sim")
    root = os.environ.get("NUWA_BR_ROOT", "")
    source_world = os.path.join(root, "src", "br_sim", "worlds", "br_arena.sdf")
    world = source_world if os.path.isfile(source_world) else \
        os.path.join(share, "worlds", "br_arena.sdf")
    bridge_cfg = os.path.join(share, "config", "bridge.yaml")

    gui = LaunchConfiguration("gui")
    backend = LaunchConfiguration("backend")
    lessons = LaunchConfiguration("lessons_path")
    webview = LaunchConfiguration("webview")
    webview_port = LaunchConfiguration("webview_port")
    replay_web = LaunchConfiguration("replay_web")
    replay_port = LaunchConfiguration("replay_port")
    tr_cycle_sec = LaunchConfiguration("tr_cycle_sec")
    top_presence_recheck_sec = LaunchConfiguration(
        "top_presence_recheck_sec")
    existence_fov_deg = LaunchConfiguration("existence_fov_deg")
    existence_range_m = LaunchConfiguration("existence_range_m")
    color_fov_deg = LaunchConfiguration("color_fov_deg")
    color_range_m = LaunchConfiguration("color_range_m")
    opponent = LaunchConfiguration("opponent")
    blue_seed = LaunchConfiguration("blue_seed")
    blue_attack_bias = LaunchConfiguration("blue_attack_bias")
    blue_performance_min = LaunchConfiguration("blue_performance_min")
    blue_performance_max = LaunchConfiguration("blue_performance_max")
    blue_stairs_probability = LaunchConfiguration("blue_stairs_probability")
    blue_profile = LaunchConfiguration("blue_profile")
    blue_profile_file = LaunchConfiguration("blue_profile_file")
    horizon = LaunchConfiguration("horizon")
    model_path = LaunchConfiguration("model_path")
    value_alpha = LaunchConfiguration("value_alpha")

    args = [
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("backend", default_value="laya"),
        DeclareLaunchArgument("laya_device", default_value="cuda"),
        DeclareLaunchArgument("noise", default_value="0.02"),
        DeclareLaunchArgument("webview", default_value="true"),
        DeclareLaunchArgument("webview_port", default_value="8765"),
        DeclareLaunchArgument("replay_web", default_value="true"),
        DeclareLaunchArgument("replay_port", default_value="8770"),
        DeclareLaunchArgument(
            "tr_cycle_sec", default_value=str(L.TR_CYCLE_SEC)),
        DeclareLaunchArgument(
            "top_presence_recheck_sec",
            default_value=str(L.TOP_PRESENCE_RECHECK_SEC)),
        DeclareLaunchArgument("existence_fov_deg", default_value="170.0"),
        DeclareLaunchArgument("existence_range_m", default_value="5.5"),
        DeclareLaunchArgument("color_fov_deg", default_value="120.0"),
        DeclareLaunchArgument("color_range_m", default_value="5.0"),
        DeclareLaunchArgument("opponent", default_value="blue"),
        DeclareLaunchArgument("blue_seed", default_value="-1"),
        DeclareLaunchArgument("blue_attack_bias", default_value="99.0"),
        DeclareLaunchArgument("blue_performance_min", default_value="0.60"),
        DeclareLaunchArgument("blue_performance_max", default_value="1.50"),
        DeclareLaunchArgument("blue_stairs_probability", default_value="0.0"),
        DeclareLaunchArgument("blue_profile", default_value="balanced_L2"),
        DeclareLaunchArgument("blue_profile_file", default_value=""),
        DeclareLaunchArgument("horizon", default_value="180.0"),
        DeclareLaunchArgument(
            "model_path",
            default_value=os.environ.get("NUWA_VALUE_WEIGHTS", "")),
        DeclareLaunchArgument("value_alpha", default_value="0.5"),
        DeclareLaunchArgument(
            "lessons_path",
            default_value=os.path.expanduser("~/.ros/br_lessons.json")),
    ]

    def _share(name):
        try:
            return get_package_share_directory(name)
        except Exception:
            return None

    ros_gz_sim = _share("ros_gz_sim")
    ros_gz_bridge = _share("ros_gz_bridge")

    if ros_gz_sim:
        gz = [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                ros_gz_sim, "launch", "gz_sim.launch.py")),
            launch_arguments={
                "gz_args": [world, PythonExpression([
                    "' -r' if '", gui, "' == 'true' else ' -s -r'"])],
            }.items(),
        )]
    else:
        # 只有 Gazebo Harmonic、没有 ros_gz_sim 时直接起 gz 服务端。
        # 本工程的节点全部走 gz transport，不依赖 ros_gz 的 ROS 话题。
        gz = [
            ExecuteProcess(
                cmd=["gz", "sim", "-s", "-r", world],
                output="screen",
                condition=IfCondition(PythonExpression([
                    "'", gui, "' != 'true'"])),
            ),
            ExecuteProcess(
                cmd=["gz", "sim", "-r", world],
                output="screen",
                condition=IfCondition(PythonExpression([
                    "'", gui, "' == 'true'"])),
            ),
        ]

    if ros_gz_bridge:
        bridge = [Node(
            package="ros_gz_bridge", executable="parameter_bridge",
            parameters=[{"config_file": bridge_cfg}],
            output="screen",
        )]
    else:
        # /odom、/cmd_vel 只给未被使用的差速插件，缺桥不影响对局。
        bridge = []

    robot = [{"robot": "br"}, {"world": "br_arena"}]
    launch_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    webview_path = os.path.join(root, "tools", "webview.py") if root else ""
    replay_path = os.path.join(root, "tools", "replay_server.py") if root else ""
    if not os.path.isfile(webview_path):
        webview_path = os.path.join(launch_root, "tools", "webview.py")
    if not os.path.isfile(replay_path):
        replay_path = os.path.join(launch_root, "tools", "replay_server.py")
    results_root = os.path.join(root or launch_root, "results")

    return LaunchDescription(args + gz + bridge + [
        ExecuteProcess(
            cmd=[sys.executable, webview_path, "--port", webview_port],
            output="screen",
            condition=IfCondition(webview),
        ),
        ExecuteProcess(
            cmd=[sys.executable, replay_path, "--port", replay_port,
                 "--root", results_root],
            output="screen",
            condition=IfCondition(replay_web),
        ),
        Node(package="br_sim", executable="writer",
             parameters=[{"world": "br_arena"}, {"rate_hz": 60.0}],
             output="screen"),
        TimerAction(period=4.0, actions=[
            Node(package="br_sim", executable="llc",
                 parameters=robot + [{"model": "br_bot"},
                                     {"noise": LaunchConfiguration("noise")},
                                     {"tr_cycle_sec": tr_cycle_sec},
                                     {"top_presence_recheck_sec":
                                      top_presence_recheck_sec},
                                     {"fov_deg": existence_fov_deg},
                                     {"range_m": existence_range_m},
                                     {"color_fov_deg": color_fov_deg},
                                     {"color_range_m": color_range_m}],
                 output="screen"),
            Node(package="br_sim", executable="decision",
                 parameters=robot + [{"backend": backend},
                                     {"lessons_path": lessons},
                                     {"model_path": model_path},
                                     {"value_alpha": value_alpha},
                                     {"laya_device": LaunchConfiguration(
                                         "laya_device")}],
                 output="screen"),
            Node(package="br_sim", executable="blue_actor",
                 parameters=[{"world": "br_arena"},
                             {"seed": blue_seed},
                             {"attack_bias": blue_attack_bias},
                             {"performance_min": blue_performance_min},
                             {"performance_max": blue_performance_max},
                             {"stairs_probability":
                              blue_stairs_probability},
                             {"profile": blue_profile},
                             {"profile_file": blue_profile_file},
                             {"horizon": horizon}],
                 output="screen",
                 condition=IfCondition(PythonExpression([
                     "'", opponent, "' == 'blue'"]))),
        ]),
        Node(package="br_sim", executable="tr_actor",
             parameters=[{"world": "br_arena"}, {"robot": "tr_actor"}],
             output="screen"),
    ])
