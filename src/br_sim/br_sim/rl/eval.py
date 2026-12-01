"""加载 checkpoint，在快速仿真里跑贪心评估。

逐局打印并可选写入 JSONL（`--log`），字段与训练侧 episodes.jsonl 一致：
style/seed/red/blue/margin/law/stone/invalid/sim_time/steps/return。
"""

import argparse
import json
import os

import numpy as np
import torch

from .blue_adapter import BLUE_STYLES
from .features import CAND_DIM, STATE_DIM
from .policy import CandidatePolicy
from .train import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--horizon", type=float, default=180.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--style", default="league")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--log", default="",
                    help="逐局明细 JSONL 输出路径；留空只打印")
    args = ap.parse_args()

    device = torch.device(args.device)
    policy = CandidatePolicy(STATE_DIM, CAND_DIM, args.hidden).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()

    styles = list(BLUE_STYLES) if args.style == "league" else [
        s.strip() for s in args.style.split(",") if s.strip()
    ]
    unknown = [s for s in styles if s not in BLUE_STYLES]
    if unknown:
        raise SystemExit("未知蓝方 profile: %s（可选 %s）"
                         % (",".join(unknown), ",".join(BLUE_STYLES)))

    result = evaluate(policy, device, args.horizon, styles,
                      args.episodes, args.seed)
    rows = result["rows"]
    if args.log:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        with open(args.log, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(dict(row, kind="eval"),
                                    ensure_ascii=False) + "\n")

    for row in rows:
        print("%-9s seed %5d red %3d blue %3d margin %+4d law %d stone %d "
              "invalid %d | %.1fs %2d steps ret %.2f"
              % (row["style"], row["seed"], row["red"], row["blue"],
                 row["margin"], row["law"], row["stone"], row["invalid"],
                 row["sim_time"], row["steps"], row["return"]))

    if not rows:
        return
    print("mean red %.1f blue %.1f win %.2f law %.2f stone %.2f invalid %.2f"
          % (np.mean([r["red"] for r in rows]),
             np.mean([r["blue"] for r in rows]),
             np.mean([r["red"] > r["blue"] for r in rows]),
             np.mean([r["law"] for r in rows]),
             np.mean([r["stone"] for r in rows]),
             np.mean([r["invalid"] for r in rows])))


if __name__ == "__main__":
    main()
