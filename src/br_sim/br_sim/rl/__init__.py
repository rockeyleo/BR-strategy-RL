"""BR 候选动作估值 RL 骨架。"""

from .fast_env import FastEnv
from .features import CAND_DIM, STATE_DIM, encode_candidates, encode_state

__all__ = [
    "FastEnv", "STATE_DIM", "CAND_DIM",
    "encode_state", "encode_candidates",
]
