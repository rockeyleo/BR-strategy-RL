#!/usr/bin/env python3
"""仿真里的**唯一位姿写者**。

每台机器人把“期望位姿”发到 `/sim/desired_pose`，本节点按固定节拍把所有
机器人的模型合并成一次 `set_pose_vector`：

  · 多机器人时不会出现两个进程同时写同一个模型（谁写谁负责，按 robot 归属检查）；
  · 被举着的方块每个 tick 都被重新钉住，不会因为执行线程空闲而掉到地上；
  · 物理推进与位姿写入同频，回放更稳定。

它只做“仿真执行”，不是机器人之间的通信通道：不向任何机器人回传数据。
"""

import json
import threading

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from .gzutil import GzBridge


class PoseWriter(Node):
    def __init__(self):
        super().__init__("sim_pose_writer")
        self.declare_parameter("world", "br_arena")
        self.declare_parameter("rate_hz", 30.0)
        self.world = self.get_parameter("world").value
        self.rate = float(self.get_parameter("rate_hz").value)

        self.gz = GzBridge(self.world)
        self.lock = threading.Lock()
        self.latest = {}          # robot -> (seq, items)
        self.once = []            # 一次性绝对位姿（放料/放球）
        self.owner = {}           # model -> robot
        self.warned = set()
        self.last_winners = {}
        self.busy = False
        self.writes = 0

        self.create_subscription(String, "/sim/desired_pose",
                                 self._on_pose, 50)
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info("位姿单写者启动：%.0f Hz" % self.rate)

    def _on_pose(self, msg):
        try:
            d = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        robot = d.get("robot")
        items = d.get("items") or []
        once = d.get("set") or []
        if not robot or (not items and not once):
            return
        with self.lock:
            if items:
                self.latest[robot] = (int(d.get("seq", 0)), items)
            if once:
                self.once.extend(once)

    @staticmethod
    def _priority(robot):
        """交接冲突时的确定性优先级。

        TR 松开后可能还会把 held 位姿发布约 0.5 s，而 BR 已经在这期间
        完成抓取。两边同时发布同一方块时不能让两条位姿都进入
        set_pose_vector：BR 是实际接管方，应稳定压过 TR 的残留位姿。
        """
        if robot in ("br", "blue_br"):
            return 20
        return 10

    def _tick(self):
        if self.busy:
            return
        with self.lock:
            latest = dict(self.latest)
            once = list(self.once)
            if not latest and not once:
                return
            claims = {}
            for robot, (_seq, items) in latest.items():
                for it in items:
                    claims.setdefault(it[0], []).append((robot, it))
            # 一次性 set_pose 只在模型没有持续位姿来源时使用，防止旧版本
            # 调用方留下的 set 与当前 carried 位姿形成双写。
            for it in once:
                if it[0] not in claims:
                    claims.setdefault(it[0], []).append(("once", it))
            batch = []
            winners = {}
            for name, candidates in claims.items():
                robot, item = max(
                    candidates,
                    key=lambda pair: (self._priority(pair[0]), pair[0]))
                batch.append(item)
                winners[name] = robot
                prev = self.last_winners.get(name)
                if prev != robot:
                    self.get_logger().info(
                        "模型 %s 位姿写者 -> %s" % (name, robot))
            # 不同发布者的频率不同（TR/蓝方 25 Hz、writer 60 Hz）。
            # 不能每个 tick 用“本 tick 出现的模型”整体覆盖 last_winners，
            # 否则模型会反复经历“缺席 -> 首次出现”并刷出数千条 ownership
            # 日志。保留粘性 owner，只在真正换手时记录。
            self.last_winners.update(winners)
            self.once = []
        if not batch:
            return
        self.busy = True
        threading.Thread(target=self._write, args=(batch,), daemon=True).start()

    def _write(self, batch):
        try:
            self.gz.set_pose_many([tuple(it) for it in batch])
            self.writes += 1
        except Exception as exc:       # 单次写失败不影响下一 tick
            self.get_logger().warn("位姿写入失败：%s" % exc)
        finally:
            self.busy = False


def main():
    rclpy.init()
    node = PoseWriter()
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
