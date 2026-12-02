#!/usr/bin/env python3
"""练习循环：跑 episode → 收集惩罚 → 把惩罚换写成一条提示词经验 → 下一轮带上。

场景是“一队一台 TR + 一台 BR、没有对手”的空场练习，和比赛规则一致：
TR 与 BR 零通信，BR 先走，TR 等坡道清空。

用法（容器内）：
    python3 tools/practice.py --episodes 3 --seconds 120 --backend heuristic

产物：
    results/ep_XX.log         每轮完整日志
    results/ep_XX_poses.jsonl 5 Hz 位姿轨迹（用于出图）
    results/report.json       分数 / 惩罚 / 经验
    ~/.ros/br_lessons.json    累积的提示词经验（LayaBackend 会读）
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "br_sim"))

OUT = os.path.join(ROOT, "results")
LESSONS = os.path.expanduser("~/.ros/br_lessons.json")

# 惩罚 -> 提示词经验（这就是“类似 RL 的积累”，只不过作用在提示词上）
LESSON = {
    "pick_empty": "Never pick when the lower-level layer reports no matching "
                  "item in the transfer zone; the block may have been knocked "
                  "out of reach.",
    "fail:PICK": "If a pick is refused, do not repeat it; re-scan the transfer "
                 "zone before choosing again.",
    "place_occupied": "Never target a tier that already holds a block; switch "
                      "to another tower instead of retrying.",
    "fail:PLACE_TOWER": "If a placement is refused, choose a different tower "
                        "rather than repeating the same one.",
    "timeout:PLACE_TOWER": "Abandon a placement that takes too long and pick a "
                           "nearer tower.",
    "tr_deadlock": "The builder robot has right of way on the ramp; keeping the "
                   "ramp area clear lets the transporter deliver.",
    "br_stall": "If the builder keeps holding with nothing actionable for a "
                "long time, the supply chain is stuck: re-scan the transfer "
                "zone instead of waiting, and prefer delivering items the "
                "builder can use right now.",
    "tr_slot_full": "Two delivery slots full for too long means the builder is "
                    "not consuming; deliver fewer tower blocks and wait for a "
                    "slot to clear before the next trip.",
    "place_lost": "A block that slides out of a tower right after release means "
                  "the stack was not stable; re-check that tower before adding "
                  "another block to it.",
}


def record(path, seconds, stop, sim_target=None):
    from br_sim.gzutil import GzBridge
    g = GzBridge("br_arena")
    t0 = time.time()
    with open(path, "w", encoding="utf-8") as fh:
        while not stop.is_set() and time.time() - t0 < seconds:
            p = g.poses()
            if p:
                row = {"t": round(time.time() - t0, 2),
                       "br": [round(v, 3) for v in p.get("br_bot", [])[:3]],
                       "tr": [round(v, 3) for v in p.get("tr_actor", [])[:3]],
                       "b": {n: [round(v[0], 3), round(v[1], 3), round(v[2], 3)]
                             for n, v in p.items()
                             if (n.startswith("base_red_")
                                 or (n.startswith("top_") and n[4:].isdigit()))
                             or n == "stone_ball"}}
                fh.write(json.dumps(row) + "\n")
            sim_t = g.sim_time()
            if (sim_target is not None and sim_t is not None
                    and sim_t >= sim_target):
                # 按仿真时间结束对局：Gazebo 的实时倍率会波动，按墙钟
                # 截断会让同一策略在 100~500 分之间乱跳。
                stop.set()
                break
            time.sleep(0.2)


def run_episode(i, backend, seconds, noise=0.02, gui=False,
                opponent="blue", seed=-1, attack_bias=99.0,
                perf_min=0.60, perf_max=1.50):
    log = os.path.join(OUT, "ep_%02d.log" % i)
    poses = os.path.join(OUT, "ep_%02d_poses.jsonl" % i)
    # 每轮“完全重启仿真”：先确保上一轮的 gz/节点全部退出
    subprocess.run(["bash", "tools/stop.sh"], cwd=ROOT,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    stop = threading.Event()
    th = threading.Thread(target=record,
                          args=(poses, seconds * 1.9, stop, seconds),
                          daemon=True)
    th.start()
    env = os.environ.copy()
    env["NUWA_AUTO_RESTART"] = "0"
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            ["bash", "tools/start.sh", "gui:=%s" % ("true" if gui else "false"),
             "backend:=%s" % backend, "noise:=%r" % float(noise),
             "opponent:=%s" % opponent, "blue_seed:=%d" % seed,
             "blue_attack_bias:=%s" % attack_bias,
             "blue_performance_min:=%s" % perf_min,
             "blue_performance_max:=%s" % perf_max],
            cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        # 等到仿真时间走满（recorder 会置 stop），墙钟 seconds*1.9 兜底。
        wall_deadline = time.time() + seconds * 1.9
        while time.time() < wall_deadline and not stop.is_set():
            time.sleep(0.2)
        # 先 SIGINT 让 launch/gz 优雅退出，退不掉再强杀
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    stop.set()
    th.join(timeout=5)
    subprocess.run(["bash", "tools/stop.sh"], cwd=ROOT,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(4)
    return log, poses


def parse(log):
    with open(log, "r", encoding="utf-8", errors="ignore") as fh:
        txt = fh.read()
    scores = [int(v) for v in re.findall(r"总分 (\d+)", txt)]
    placed = re.findall(r"放置 (\w+) -> (\w+)（(\w+)，\+(\d+) 分", txt)
    pens = re.findall(r"惩罚事件：([^（\s]+)", txt)
    tr_pens = re.findall(r"TR 惩罚事件：([^（\s]+)", txt)
    stone = "五色石已安放" in txt
    held = "举球等待" in txt
    return {
        "score": max(scores) if scores else 0,
        "placements": [{"item": a, "tower": b, "level": c, "points": int(d)}
                       for a, b, c, d in placed],
        "penalties": pens,
        "tr_penalties": tr_pens,
        "tower_seq": [b for _a, b, _c, _d in placed],
        "stone": stone,
        "stone_delivered": stone,
        "stone_handed": held,
        "decisions": len(re.findall(r"指令 #\d+", txt)),
    }


def load_lessons():
    try:
        with open(LESSONS, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return [str(x) for x in data]
    except (OSError, ValueError):
        pass
    return []


def save_lessons(items):
    os.makedirs(os.path.dirname(LESSONS), exist_ok=True)
    with open(LESSONS, "w", encoding="utf-8") as fh:
        json.dump(items[-8:], fh, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3,
                    help="0 = 不停止，按 --seconds 一轮接一轮跑，直到 Ctrl-C")
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--gui", action="store_true",
                    help="有头运行（需要 X；不会改动显示器设置）")
    ap.add_argument("--backend", default="heuristic")
    ap.add_argument("--noise", default="0.02",
                    help="感知噪声；0 用于可复现的一致性对比")
    ap.add_argument("--opponent", default="blue", choices=("blue", "none"))
    ap.add_argument("--seed-base", type=int, default=240001)
    ap.add_argument("--attack-bias", default="99.0")
    ap.add_argument("--performance-min", default="0.60")
    ap.add_argument("--performance-max", default="1.50")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    lessons = load_lessons()
    history = []
    consistency_path = os.path.join(OUT, "consistency.json")
    runs = []

    def dump_consistency():
        scores = [r["score"] for r in runs]
        seqs = [r.get("seq", "") for r in runs]
        pls = [r.get("placements", 0) for r in runs]
        mean = sum(scores) / len(scores) if scores else 0.0
        std = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5 \
            if scores else 0.0
        top_seq = max(set(seqs), key=seqs.count) if seqs else ""
        data = {
            "backend": args.backend,
            "seconds": args.seconds,
            "runs": runs,
            "summary": {
                "n": len(runs),
                "mean_score": round(mean, 1),
                "min_score": min(scores) if scores else 0,
                "max_score": max(scores) if scores else 0,
                "std_score": round(std, 1),
                "mean_placements": round(sum(pls) / len(pls), 1) if pls else 0,
                "most_common_build_order": top_seq,
                "order_repeat_rate": (round(seqs.count(top_seq) / len(seqs), 2)
                                      if seqs else 0.0),
                "stone_delivered": sum(1 for r in runs if r.get("stone")),
            },
        }
        with open(consistency_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        return data

    i = 0
    try:
        while True:
            i += 1
            if args.episodes and i > args.episodes:
                break
            print("===== episode %d =====" % i, flush=True)
            seed = -1 if args.opponent == "none" else args.seed_base + i
            log, poses = run_episode(
                i, args.backend, args.seconds, args.noise, args.gui,
                args.opponent, seed, args.attack_bias,
                args.performance_min, args.performance_max)
            info = parse(log)
            info["episode"] = i
            info["log"] = os.path.basename(log)
            info["poses"] = os.path.basename(poses)
            # 建塔顺序 = 放置事件里塔位序列，用于跨轮一致性比较
            info["seq"] = ",".join(info.get("tower_seq") or [])
            history.append(info)
            runs.append({
                "ep": i, "score": info["score"],
                "placements": len(info.get("placements") or []),
                "penalties": info["penalties"] + info["tr_penalties"],
                "stone": bool(info.get("stone")),
                "seq": info["seq"],
            })
            print("score=%d placements=%d penalties=%s"
                  % (info["score"], len(info["placements"]),
                     info["penalties"] + info["tr_penalties"]), flush=True)
            s = dump_consistency()["summary"]
            print("一致性：n=%d mean=%.1f min=%d max=%d std=%.1f 顺序重复率=%.2f"
                  % (s["n"], s["mean_score"], s["min_score"], s["max_score"],
                     s["std_score"], s["order_repeat_rate"]), flush=True)

            new = []
            for tag in sorted(set(info["penalties"] + info["tr_penalties"])):
                text = LESSON.get(tag)
                if text and text not in lessons:
                    lessons.append(text)
                    new.append(tag)
            if new:
                save_lessons(lessons)
                print("新增经验：%s" % new, flush=True)
    except KeyboardInterrupt:
        print("手动停止", flush=True)

    report = {"backend": args.backend, "episodes": history,
              "lessons": lessons,
              "best_score": max(h["score"] for h in history)}
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("最佳分数：%d" % report["best_score"], flush=True)


if __name__ == "__main__":
    main()
