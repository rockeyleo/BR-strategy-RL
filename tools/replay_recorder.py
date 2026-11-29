#!/usr/bin/env python3
"""Record compact Gazebo truth poses for one adversarial episode."""

import argparse
import json
import math
import os
import sys
import time


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "br_sim"))

from br_sim import layout as L  # noqa: E402
from br_sim.gzutil import GzBridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=186.0)
    ap.add_argument("--rate", type=float, default=5.0)
    args = ap.parse_args()
    bridge = GzBridge("br_arena")
    started = time.monotonic()
    sim_start = None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        while time.monotonic() - started < args.seconds:
            poses = bridge.poses()
            sim_t = bridge.sim_time()
            if poses and sim_t is not None:
                if sim_start is None:
                    sim_start = sim_t
                blocks = {}
                for name, p in poses.items():
                    if L.is_game_block(name) or name == "stone_ball":
                        blocks[name] = [round(v, 4) for v in p]
                robots = {}
                for name in ("br_bot", "tr_actor", "blue_br", "blue_tr"):
                    p = poses.get(name)
                    if p:
                        yaw = math.atan2(
                            2.0 * (p[6] * p[5] + p[3] * p[4]),
                            1.0 - 2.0 * (p[4] * p[4] + p[5] * p[5]))
                        robots[name] = [round(p[0], 4), round(p[1], 4),
                                         round(p[2], 4),
                                         round(math.degrees(yaw), 2)]
                fh.write(json.dumps({
                    "t": round(sim_t - sim_start, 3),
                    "wall": round(time.time(), 3),
                    "robots": robots,
                    "blocks": blocks,
                }, separators=(",", ":")) + "\n")
            time.sleep(1.0 / max(0.5, args.rate))


if __name__ == "__main__":
    main()
