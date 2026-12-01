"""候选动作定义。

策略层只输出抽象动作，移动/抓放/合法性由快速仿真或 LLC 执行。
动作集与 br.cmd/v1 的 op 对齐，新增了观察交接区和原地观察。
"""

from dataclasses import dataclass

# 动作类型（与 LLC 的 op 尽量一一对应）
GOTO_TRANSFER = "GOTO_TRANSFER"
GOTO_VANTAGE = "GOTO_VANTAGE"
PICK = "PICK"
PLACE_TOWER = "PLACE_TOWER"
OBSERVE_TOP = "OBSERVE_TOP"
LOOK_TOP = "LOOK_TOP"
OBSERVE_TRANSFER = "OBSERVE_TRANSFER"
LOOK_TRANSFER = "LOOK_TRANSFER"
FLIP_TOP = "FLIP_TOP"
RETURN_TOP = "RETURN_TOP"
DELIVER_STONE = "DELIVER_STONE"
HOLD = "HOLD"

OP_NAMES = [
    GOTO_TRANSFER, GOTO_VANTAGE, PICK, PLACE_TOWER,
    OBSERVE_TOP, LOOK_TOP, OBSERVE_TRANSFER, LOOK_TRANSFER,
    FLIP_TOP, RETURN_TOP, DELIVER_STONE, HOLD,
]
OP_INDEX = {name: idx for idx, name in enumerate(OP_NAMES)}

ITEM_NAMES = ["none", "base", "mid", "top", "stone"]
ITEM_INDEX = {name: idx for idx, name in enumerate(ITEM_NAMES)}


@dataclass(frozen=True)
class Action:
    kind: str
    tower: str = ""
    item: str = ""

    def describe(self):
        if self.tower:
            return "%s(%s,%s)" % (self.kind, self.tower, self.item or "-")
        if self.item:
            return "%s(%s)" % (self.kind, self.item)
        return self.kind
