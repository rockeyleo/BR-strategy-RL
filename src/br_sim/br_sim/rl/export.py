"""把训练 checkpoint 导出为纯 numpy 权重。

ROS 决策层不一定装 torch；导出的 `.npz` + `.json` 只依赖 numpy，由
`backends/value_backend.py` 做同样结构的前向，选择候选动作。

用法：
  PYTHONPATH=src/br_sim python3 -m br_sim.rl.export \
      --checkpoint runs/ppo.pt --out runs/value_policy.npz
"""

import argparse
import json
import os

import numpy as np
import torch

from .features import CAND_DIM, STATE_DIM
from .policy import CandidatePolicy


def _sanitize(key):
    return key.replace(".", "__")


def _restore(key):
    return key.replace("__", ".")


def export(checkpoint, out_path):
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt.get("config") or {}
    hidden = int(cfg.get("hidden", 256))
    policy = CandidatePolicy(STATE_DIM, CAND_DIM, hidden)
    policy.load_state_dict(ckpt["model"])
    policy.eval()

    weights = {
        _sanitize(key): value.detach().cpu().numpy()
        for key, value in policy.state_dict().items()
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **weights)
    meta = {
        "state_dim": STATE_DIM,
        "cand_dim": CAND_DIM,
        "hidden": hidden,
        "steps": int(ckpt.get("steps", 0)),
        "update": int(ckpt.get("update", 0)),
        "source": os.path.abspath(checkpoint),
        "keys": sorted(weights),
    }
    with open(out_path + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = export(args.checkpoint, args.out)
    print("exported %s (steps %d, hidden %d)"
          % (args.out, meta["steps"], meta["hidden"]))


if __name__ == "__main__":
    main()
