"""TR 供料时间表。

只建模“下一件物品 / 到达时间 / 周期”，不模拟 TR 的路径与夹爪。
真实系统由 tr_actor 执行；快速仿真用它来生成交接区的到达事件。
"""


class TRSchedule:
    def __init__(self, rng, cycle=None):
        self.cycle = float(cycle if cycle is not None else rng.uniform(16.0, 24.0))
        self.events = []
        seq = [("base", 2), ("top", 2), ("base", 2), ("top", 2), ("base", 2)]
        t = 3.0
        for item, count in seq:
            self.events.append([t, item, count])
            t += self.cycle
        self.stone_at = None

    def due(self, t):
        """返回时间 <= t 的到达事件，并从队列中移除。"""
        out = []
        while self.events and self.events[0][0] <= t:
            out.append(self.events.pop(0))
        return out

    def schedule_stone(self, t):
        if self.stone_at is None:
            self.stone_at = t + 3.0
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
