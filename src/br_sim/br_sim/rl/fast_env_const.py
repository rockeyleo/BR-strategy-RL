"""快速仿真共享常量。"""

from .. import layout as L

TOWER_IDS = [t["id"] for t in L.TOWERS]
TOWER_META = {t["id"]: t for t in L.TOWERS}

RED_PRIVATE = {"L1_SW", "L1_NW"}
BLUE_PRIVATE = {"L1_SE", "L1_NE"}
PUBLIC_L1 = {"L1_P_S", "L1_P_N"}

BR_START = (-4.35, -5.15)   # 与 SDF 中 br_bot 的地面出生点一致
BR_START_LEVEL = "ground"
VANTAGE_XY = (L.BR_VANTAGE["x"], L.BR_VANTAGE["y"])
TRANSFER_XY = (L.TRANSFER["x"], L.TRANSFER["y"])

DEFAULT_HORIZON = 180.0
