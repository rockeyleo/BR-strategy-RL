#!/usr/bin/env python3
"""Gazebo Transport 的极薄封装（Python 绑定，不经过 ROS 桥）。

用来做两件事：
  1. 订阅 `/world/<world>/pose/info` 拿到**带名字**的真值位姿。
     ros_gz_bridge 的 TFMessage 映射会丢掉模型名，所以这里直接用 gz 绑定。
  2. 调 `/world/<world>/set_pose` 服务搬运模型。

只在仿真侧使用；真机上这一层对应“感知 + 执行器”。
"""

import math
import threading

import gz.msgs10.boolean_pb2 as boolean_pb2
import gz.msgs10.pose_pb2 as pose_pb2
import gz.msgs10.pose_v_pb2 as pose_v_pb2
import gz.transport13 as gz_transport


class GzBridge:
    def __init__(self, world="br_arena"):
        self.world = world
        self.node = gz_transport.Node()
        self._lock = threading.Lock()
        self._poses = {}
        self._stamp = None
        self.node.subscribe(pose_v_pb2.Pose_V,
                            "/world/%s/pose/info" % world,
                            self._on_pose)

    def _on_pose(self, msg):
        data = {}
        for p in msg.pose:
            # 同一个模型会带 link/visual 的同名条目，先到先得即可；
            # 我们只按自己关心的模型名取值。
            if p.name in data:
                continue
            data[p.name] = (p.position.x, p.position.y, p.position.z,
                            p.orientation.x, p.orientation.y,
                            p.orientation.z, p.orientation.w)
        with self._lock:
            self._poses = data
            self._stamp = msg.header.stamp

    @property
    def stamp(self):
        """最近一帧位姿的仿真时间（每局重启后从 0 开始）。"""
        return self._stamp

    def sim_time(self):
        """返回最近位姿消息的仿真时间，秒；尚未收到消息时返回 None。"""
        stamp = self._stamp
        if stamp is None:
            return None
        nsec = getattr(stamp, "nsec", getattr(stamp, "nanosec", 0))
        return float(stamp.sec) + float(nsec) * 1e-9

    def poses(self):
        with self._lock:
            return dict(self._poses)

    def pose(self, name):
        with self._lock:
            return self._poses.get(name)

    def yaw(self, name):
        p = self.pose(name)
        if p is None:
            return 0.0
        x, y, z, w = p[3], p[4], p[5], p[6]
        return math.atan2(2.0 * (w * z + x * y),
                          1.0 - 2.0 * (y * y + z * z))

    def set_pose(self, name, x, y, z, yaw=0.0, timeout=1500):
        req = pose_pb2.Pose()
        req.name = name
        req.position.x = float(x)
        req.position.y = float(y)
        req.position.z = float(z)
        req.orientation.z = math.sin(yaw / 2.0)
        req.orientation.w = math.cos(yaw / 2.0)
        ok, _ = self.node.request(
            "/world/%s/set_pose" % self.world, req,
            pose_pb2.Pose, boolean_pb2.Boolean, timeout)
        return ok

    def set_pose_many(self, items, timeout=1500):
        """一次 request 搬运多个实体。

        items = [(name, x, y, z, yaw[, roll]), ...]
        roll 用于天空块翻面（让红队纯色面朝上）。
        """
        msg = pose_v_pb2.Pose_V()
        for it in items:
            name, x, y, z, yaw = it[:5]
            roll = it[5] if len(it) > 5 else 0.0
            p = msg.pose.add()
            p.name = name
            p.position.x = float(x)
            p.position.y = float(y)
            p.position.z = float(z)
            sx, cx = math.sin(roll / 2.0), math.cos(roll / 2.0)
            sz, cz = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
            p.orientation.x = cz * sx
            p.orientation.y = sz * sx
            p.orientation.z = sz * cx
            p.orientation.w = cz * cx
        ok, _ = self.node.request(
            "/world/%s/set_pose_vector" % self.world, msg,
            pose_v_pb2.Pose_V, boolean_pb2.Boolean, timeout)
        return ok

    @staticmethod
    def yaw_of_quat(qx, qy, qz, qw):
        return math.atan2(2.0 * (qw * qz + qx * qy),
                          1.0 - 2.0 * (qy * qy + qz * qz))
