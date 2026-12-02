"""状态与候选动作的定长特征编码。"""

import math

import numpy as np

from ..scoring import POINTS, STONE_POINTS
from . import actions as A
from .fast_env_const import PUBLIC_L1, TOWER_IDS, TOWER_META

# 合法候选上限：空手时 ≤ 3 移动/等待 + 3 取料 + 10 空手翻顶
# + 10 塔 × 2 种观察 ≈ 36。取 48 留余量；如果这里截断，推理端
# （decision.py 的完整候选池）和训练端的候选集合就会不一致。
MAX_CAND = 48

GLOBAL_DIM = 36
TOWER_DIM = 24
STATE_DIM = GLOBAL_DIM + TOWER_DIM * len(TOWER_IDS)

CAND_DIM = (
    len(A.OP_NAMES) + len(A.ITEM_NAMES) + len(TOWER_IDS)
    + 8 + 4
)


def _top_counts(env):
    """红方视角的塔顶统计；蓝方得分只用“已看到的蓝顶”估计。

    返回 (红顶数, 蓝顶数, 未知数, 蓝方得分下界)。蓝方塔体是谁建的无从
    观测，因此下界只累加塔顶本身的分值——这比直接读 env.blue_score
    诚实，维度不变。
    """
    red = blue = unknown = 0
    blue_pts = 0
    for tid in TOWER_IDS:
        tower = env.towers[tid]
        if not tower.top_known or not tower.seen_top:
            unknown += 1
        elif tower.seen_color == "red":
            red += 1
        elif tower.seen_color == "blue":
            blue += 1
            blue_pts += POINTS[tower.level]["top"]
        else:
            unknown += 1
    return red, blue, unknown, blue_pts


def _known_transfer_item(env):
    """只用交接区已观测到的存量推断“现在能取什么”。"""
    if env.known["stone"] > 0 and env.law:
        return "stone"
    if env.known["base"] > 0:
        return "base"
    if env.known["top"] > 0:
        return "top"
    return "none"


def encode_state(env, horizon=180.0):
    red_tops, blue_tops, unknown_tops, blue_pts = _top_counts(env)
    carried = env.carried or "none"
    next_item = _known_transfer_item(env)
    wait_norm = 0.0 if next_item != "none" else 1.0
    at_transfer = env.at_transfer
    at_vantage = env.at_vantage
    body_known = sum(1 for t in env.towers.values() if t.body_known)

    vec = [
        env.t / max(1.0, horizon),
        env.time_left / max(1.0, horizon),
        env.red_score / 500.0,
        blue_pts / 500.0,
        (env.red_score - blue_pts) / 500.0,
        float(env.law),
        env.law_progress() / 2.0,
        float(carried == "none"),
        float(carried == "base"),
        float(carried == "mid"),
        float(carried == "top"),
        float(carried == "stone"),
        env.pos[0] / 5.0,
        env.pos[1] / 5.0,
        float(env.level == "L1"),
        float(env.level == "L2"),
        float(at_transfer),
        float(at_vantage),
        env.transfer_confidence(),
        min(30.0, max(0.0, env.t - env.transfer_last_seen)) / 30.0,
        env.known["base"] / 4.0,
        env.known["top"] / 2.0,
        float(env.known["stone"] > 0),
        float(next_item == "none"),
        float(next_item == "base"),
        float(next_item == "top"),
        float(next_item == "stone"),
        wait_norm,
        1.0 - wait_norm,
        float(env.transfer_visible),
        float(env.stone_delivered),
        red_tops / 5.0,
        blue_tops / 5.0,
        unknown_tops / 10.0,
        env.invalid / 10.0,
        body_known / 10.0,
    ]
    assert len(vec) == GLOBAL_DIM, len(vec)

    for tid in TOWER_IDS:
        tower = env.towers[tid]
        body = tower.body_known
        tier = env.known_next_tier(tower) if body else None
        seen_color = tower.seen_color if tower.top_known and tower.seen_top else None
        vec.extend([
            float(tower.level == "L1"),
            float(tower.level == "L2"),
            float(env.red_can_use(tid)),
            float(TOWER_META[tid]["owner"] == "public"),
            float(body),
            float(body and len(tower.known_stack) >= 1),
            float(body and len(tower.known_stack) >= 2),
            len(tower.known_stack) / 2.0 if body else 0.0,
            float(tier == "base"),
            float(tier == "mid"),
            float(tier == "top"),
            float(tier is None),
            float(tower.top_known),
            float(tower.top_known and tower.seen_top),
            float(seen_color == "red"),
            float(seen_color == "blue"),
            float(tower.top_known and tower.seen_top and seen_color is None),
            env.color_confidence(tower) if tower.seen_top else 0.0,
            env.presence_confidence(tower) if tower.top_known else 0.0,
            min(30.0, tower.top_age) / 30.0 if tower.top_known else 1.0,
            min(30.0, tower.color_age) / 30.0 if tower.seen_top else 1.0,
            tower.flip_cd / 10.0,
            env.dist_tower(tid) / 10.0,
            float(tid in PUBLIC_L1),
        ])
    arr = np.asarray(vec, dtype=np.float32)
    assert arr.shape == (STATE_DIM,), arr.shape
    return arr


def _action_points(env, action):
    if action.kind == A.PLACE_TOWER and action.tower:
        return POINTS[TOWER_META[action.tower]["level"]][action.item]
    if action.kind == A.FLIP_TOP and action.tower:
        return POINTS[TOWER_META[action.tower]["level"]]["top"]
    if action.kind == A.PICK and action.item == "stone":
        return STONE_POINTS
    return 0.0


def _action_success(action):
    if action.kind == A.PLACE_TOWER:
        return 0.95
    if action.kind == A.PICK:
        return 0.90
    if action.kind == A.FLIP_TOP:
        return 0.85
    if action.kind in (A.OBSERVE_TOP, A.LOOK_TOP,
                       A.OBSERVE_TRANSFER, A.LOOK_TRANSFER):
        return 0.95
    return 1.0


def encode_candidates(env, actions, horizon=180.0, etas=None):
    """候选动作特征。

    `etas` 可选：给每个候选显式指定预计耗时（秒）。真实决策层的候选
    自带 ETA，直接用它可以避免桥接层重复估算；训练时传 None 走 env。
    """
    out = np.zeros((len(actions), CAND_DIM), dtype=np.float32)
    for row, action in enumerate(actions):
        op_idx = A.OP_INDEX[action.kind]
        item_idx = A.ITEM_INDEX[action.item or "none"]
        out[row, op_idx] = 1.0
        base = len(A.OP_NAMES)
        out[row, base + item_idx] = 1.0
        base += len(A.ITEM_NAMES)

        tower_idx = TOWER_IDS.index(action.tower) if action.tower in TOWER_IDS else -1
        if tower_idx >= 0:
            out[row, base + tower_idx] = 1.0
        base += len(TOWER_IDS)

        body = False
        top_known = False
        top_blue = False
        next_match = False
        law_anchor = False
        public = False
        level_l2 = False
        red_access = False
        if action.tower in TOWER_IDS:
            tower = env.towers[action.tower]
            body = tower.body_known
            top_known = tower.top_known
            top_blue = (tower.top_known and tower.seen_top
                        and tower.seen_color == "blue")
            next_match = env.known_next_tier(tower) == action.item
            law_anchor = action.tower in PUBLIC_L1
            public = TOWER_META[action.tower]["owner"] == "public"
            level_l2 = tower.level == "L2"
            red_access = env.red_can_use(action.tower)

        out[row, base:base + 8] = [
            float(level_l2), float(red_access), float(top_blue),
            float(top_known), float(body), float(next_match),
            float(law_anchor), float(public),
        ]
        base += 8
        eta = float(etas[row]) if etas is not None else (
            env.duration(action) if action.tower or action.kind in (
                A.GOTO_TRANSFER, A.GOTO_VANTAGE, A.PICK,
                A.OBSERVE_TRANSFER, A.LOOK_TRANSFER, A.RETURN_TOP,
                A.DELIVER_STONE, A.HOLD,
            ) else 2.0)
        out[row, base:base + 4] = [
            eta / 30.0,
            _action_points(env, action) / 250.0,
            _action_success(action),
            max(0.0, 1.0 - eta / 30.0),
        ]
    return out
