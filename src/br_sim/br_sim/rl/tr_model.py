"""TR 供料时间表。

只建模“下一件物品 / 到达时间 / 周期”，不模拟 TR 的路径与夹爪。
真实系统由 tr_actor 执行；快速仿真用它来生成交接区的到达事件。
"""


class TRSchedule:
    """按 Gazebo tr_actor 实测评率生成交接区到达事件。

    seed 410001 实测：开局 4 趟固定任务是 blocks, blocks, top, top，
    首趟约 15.5 s 到达，随后 +13 s、+23.5 s、+23.5 s；之后再按需
    （缺塔基/中段就送 blocks，否则送 top）约 23.5 s 一趟。
    """

    FIRST_TRIP = (("base", 2, 15.5), ("base", 2, 13.0),
                  ("top", 2, 23.5), ("top", 2, 23.5))

    def __init__(self, rng, cycle=None):
        self.rng = rng
        self.cycle = float(cycle if cycle is not None else rng.uniform(21.0, 25.0))
        self.events = []
        t = 0.0
        for item, count, gap in self.FIRST_TRIP:
            t += max(0.0, gap + rng.uniform(-1.0, 1.0))
            self.events.append([t, item, count])
        # 开局 4 趟后的补料由红方缺口驱动：还缺塔基/中段就送 blocks，
        # 补完才送 top（见 _extend / FastEnv._advance_world）。
        self._last_t = t
        self.stone_at = None

    def _extend(self, supply="base"):
        item = "base" if supply == "base" else "top"
        self._last_t += self.cycle
        self.events.append([self._last_t, item, 2])

    def due(self, t, supply="base"):
        """返回时间 <= t 的到达事件，并从队列中移除。

        队列按时间单调推进；空队列只补一次未来事件，避免一次结算
        补出整场几十个“同时到达”的物料。
        """
        if not self.events:
            self._extend(supply)
        out = []
        while self.events and self.events[0][0] <= t:
            out.append(self.events.pop(0))
            if not self.events:
                self._extend(supply)
        return out

    def schedule_stone(self, t):
        # Gazebo 实测：保护法达成到 TR 把五色石送到交接区约 35~42s
        # （TR 要先从释放点绕去基座、再上坡递交）。这不是 3s 的瞬移，
        # 否则红方会在五色石竞速里几乎必胜。
        if self.stone_at is None:
            self.stone_at = t + self.rng.uniform(34.0, 42.0)
        return self.stone_at

    def stone_due(self, t):
        return self.stone_at is not None and t >= self.stone_at

    def next_delivery(self, t):
        for event_t, item, _count in self.events:
            if event_t > t:
                return item, max(0.0, event_t - t)
        return "none", 999.0

    def next_item(self, t, law):
        """交接区下一次会出现的物品；保护法满足后优先预告石头。"""
        if law and self.stone_at is not None and t < self.stone_at:
            return "stone", max(0.0, self.stone_at - t)
        return self.next_delivery(t)

    def pending_stone(self, t):
        return self.stone_at is not None and t < self.stone_at
