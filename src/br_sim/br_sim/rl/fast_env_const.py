"""快速仿真共享常量。"""

from .. import layout as L

TOWER_IDS = [t["id"] for t in L.TOWERS]
TOWER_META = {t["id"]: t for t in L.TOWERS}

RED_PRIVATE = {"L1_SW", "L1_NW"}
BLUE_PRIVATE = {"L1_SE", "L1_NE"}
PUBLIC_L1 = {"L1_P_S", "L1_P_N"}

BR_START = (L.BR_TRANSFER_STAND["x"], L.BR_TRANSFER_STAND["y"])
VANTAGE_XY = (L.BR_VANTAGE["x"], L.BR_VANTAGE["y"])
TRANSFER_XY = (L.TRANSFER["x"], L.TRANSFER["y"])

DEFAULT_HORIZON = 180.0
