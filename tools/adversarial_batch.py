#!/usr/bin/env python3
"""Run seeded red-vs-blue matches and build an aggregate report."""

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from seed_mix import compose_seed


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "br_sim"))
from br_sim.blue_profile import (  # noqa: E402
    load_profile as load_blue_profile,
    load_profile_file as load_blue_profile_file)
LAUNCH = ROOT / "src" / "br_sim" / "launch" / "br_sim.launch.py"
OUT = ROOT / "results" / "adversarial"
EPISODES_OUT = OUT / "episodes"
ACTIVE = set()
ACTIVE_LOCK = threading.Lock()


def _register_process(proc):
    with ACTIVE_LOCK:
        ACTIVE.add(proc.pid)


def _unregister_process(proc):
    with ACTIVE_LOCK:
        ACTIVE.discard(proc.pid)


def _stop_active_processes():
    with ACTIVE_LOCK:
        pids = list(ACTIVE)
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def _percentile(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(values[lo])
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def _pearson(xs, ys):
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 3) if dx and dy else 0.0


def _parse(path, seed, pose_path=None):
    text = path.read_text(encoding="utf-8", errors="ignore")
    scores = [int(v) for v in re.findall(r"总分 (\d+)", text)]
    blue_config = None
    blue_events = []
    for line in text.splitlines():
        if "BLUE_CONFIG " in line:
            try:
                blue_config = json.loads(line.split("BLUE_CONFIG ", 1)[1])
            except json.JSONDecodeError:
                pass
        if "BLUE_EVENT " in line:
            try:
                blue_events.append(json.loads(
                    line.split("BLUE_EVENT ", 1)[1]))
            except json.JSONDecodeError:
                pass
    blue_scores = [int(e.get("score", 0)) for e in blue_events]
    red_penalties = re.findall(r"惩罚事件：([^（\\s]+)", text)
    tr_penalties = re.findall(r"TR 惩罚事件：([^（\\s]+)", text)
    failures = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        shutdown_trace = (
            "Traceback" in line
            and any("KeyboardInterrupt" in v or "ExternalShutdownException" in v
                    or "context is invalid" in v
                    for v in lines[index:index + 20]))
        if shutdown_trace:
            continue
        if "Traceback" in line or "观测生成失败" in line:
            failures.append(line)
        elif ("[ERROR]" in line and "process has died" not in line
              and "failed to terminate" not in line):
            failures.append(line)
    red_place_records = re.findall(
        r"放置 (?:base|mid|top) -> .*?\+([0-9]+) 分", text)
    red_placement_points = sum(int(v) for v in red_place_records)
    red_placements = len(red_place_records)
    red_stone = "五色石已安放" in text
    blue_attack = sum(
        1 for e in blue_events if e.get("kind") == "attack_flip")
    blue_stone = any(e.get("kind") == "stone_deliver"
                     for e in blue_events)
    blue_place = sum(1 for e in blue_events if e.get("kind") == "place")
    blue_points = sum(
        int(e.get("points", 0)) for e in blue_events
        if e.get("kind") in ("place", "stone_deliver"))
    red_expected_score = red_placement_points + (250 if red_stone else 0)
    sim_duration = None
    if pose_path is None:
        if path.name == "episode.log":
            pose_path = path.with_name("poses.jsonl")
        else:
            pose_path = path.with_name(
                path.name.replace(".log", ".poses.jsonl"))
    if pose_path.exists():
        try:
            last = pose_path.read_text(
                encoding="utf-8", errors="ignore").splitlines()[-1]
            sim_duration = float(json.loads(last)["t"])
        except (OSError, ValueError, IndexError, json.JSONDecodeError):
            pass
    issue_counts = {
        "br_no_path": len(re.findall(
            r"\[br_llc\].*无可达路径", text)),
        "tr_no_path": len(re.findall(r"TR 无可达路径", text)),
        "carry_contact": len(re.findall(r"载物接触场地", text)),
        "place_occupied": len(re.findall(r"place_occupied", text)),
        "br_stall": len(re.findall(r"br_stall", text)),
    }
    result = {
        "seed": seed,
        "log": path.name,
        "red_score": max(scores) if scores else 0,
        "red_placements": red_placements,
        "red_placement_points": red_placement_points,
        "red_expected_score": red_expected_score,
        "red_stone": red_stone,
        "red_penalties": red_penalties,
        "red_tr_penalties": tr_penalties,
        "red_decisions": len(re.findall(r"指令 #\d+", text)),
        "blue_score": max(blue_scores) if blue_scores else 0,
        "blue_placements": blue_place,
        "blue_expected_score": blue_points,
        "blue_stone": blue_stone,
        "blue_attacks": blue_attack,
        "blue_config": blue_config,
        "blue_events": blue_events,
        "runtime_errors": failures[-20:],
        "issue_counts": issue_counts,
        "sim_duration": sim_duration,
    }
    anomalies = []
    if not scores:
        anomalies.append("red_score_missing")
    if result["red_score"] < 0:
        anomalies.append("negative_red_score")
    if result["red_score"] > 1000:
        anomalies.append("red_score_out_of_range")
    if blue_config is None:
        anomalies.append("blue_config_missing")
    if failures:
        anomalies.append("runtime_error")
    if result["blue_score"] < 0:
        anomalies.append("negative_blue_score")
    if result["red_score"] != red_expected_score:
        anomalies.append("red_score_accounting_mismatch")
    if result["blue_score"] != blue_points:
        anomalies.append("blue_score_accounting_mismatch")
    result["anomalies"] = anomalies
    return result


def run_episode(index, seed, seconds, backend, attack_bias,
                perf_min, perf_max, stairs_probability,
                profile_file=""):
    OUT.mkdir(parents=True, exist_ok=True)
    episode_dir = EPISODES_OUT / ("ep_%03d_seed_%d" % (index, seed))
    episode_dir.mkdir(parents=True, exist_ok=True)
    log = episode_dir / "episode.log"
    poses = episode_dir / "poses.jsonl"
    env = os.environ.copy()
    env.update({
        "NUWA_BR_ROOT": str(ROOT),
        "ROS_DOMAIN_ID": str(20 + index % 180),
        "ROS_LOCALHOST_ONLY": "1",
        "GZ_PARTITION": "nuwa_blue_%03d_%d" % (index, seed),
        "IGN_PARTITION": "nuwa_blue_%03d_%d" % (index, seed),
    })
    profile_arg = (" blue_profile_file:=%s" % profile_file
                   if profile_file else "")
    shell = (
        "source %s/tools/env.sh >/dev/null 2>&1 && exec ros2 launch %s "
        "gui:=false webview:=false replay_web:=false backend:=%s opponent:=blue "
        "blue_seed:=%d blue_attack_bias:=%s "
        "blue_performance_min:=%s blue_performance_max:=%s "
        "blue_stairs_probability:=%s horizon:=%s%s"
        % (ROOT, LAUNCH, backend, seed, attack_bias, perf_min, perf_max,
           stairs_probability, seconds, profile_arg))
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            ["bash", "-lc", shell], cwd=ROOT, env=env,
            stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        _register_process(proc)
        time.sleep(4.0)
        recorder = subprocess.Popen(
            ["bash", "-lc",
             "source %s/tools/env.sh >/dev/null 2>&1 && "
             "PYTHONPATH=%s/src/br_sim:$PYTHONPATH python3 "
             "%s/tools/replay_recorder.py --out %s --seconds %s"
             % (ROOT, ROOT, ROOT, poses, seconds + 2.0)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT, start_new_session=True)
        _register_process(recorder)
        time.sleep(seconds + 6.0)
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            recorder.send_signal(signal.SIGTERM)
            recorder.wait(timeout=4)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(recorder.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _unregister_process(proc)
        _unregister_process(recorder)
    result = _parse(log, seed, poses)
    result.update({
        "episode": index,
        "backend": backend,
        "seconds": seconds,
        "wall_sec": round(time.monotonic() - started, 1),
        "log": str(log.relative_to(OUT)),
        "poses": str(poses.relative_to(OUT)),
        "profile_file": str(profile_file) if profile_file else "",
    })
    # Every episode gets a sidecar beside its log and pose trace. The unified
    # replay server discovers that directory without a per-run port/command.
    (episode_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def summarize(rows):
    red = [r["red_score"] for r in rows]
    blue = [r["blue_score"] for r in rows]
    attacks = [r["blue_attacks"] for r in rows]
    failures = [r for r in rows if r["anomalies"] or r["red_score"] == 0]
    review_cases = []
    if rows:
        picks = [
            ("lowest_red_score", min(rows, key=lambda r: r["red_score"])),
            ("largest_score_gap",
             max(rows, key=lambda r: r["blue_score"] - r["red_score"])),
            ("most_blue_attacks",
             max(rows, key=lambda r: r["blue_attacks"])),
            ("highest_red_score", max(rows, key=lambda r: r["red_score"])),
        ]
        seen = set()
        for label, row in picks:
            if row["episode"] in seen:
                continue
            seen.add(row["episode"])
            review_cases.append({
                "label": label, "episode": row["episode"], "seed": row["seed"],
                "red_score": row["red_score"], "blue_score": row["blue_score"],
                "blue_attacks": row["blue_attacks"],
                "poses": row.get("poses", ""), "log": row["log"],
                "replay_command": (
                    "python3 tools/replay_server.py --port 8767  # then "
                    "select %s" % row.get("poses", ""))})
    configured = [r for r in rows if r.get("blue_config")]
    red_cfg = [r["red_score"] for r in configured]
    attack_values = [
        r["blue_config"]["attack_bias"] for r in configured]
    correlations = {
        "red_vs_blue_attack_bias": _pearson(red_cfg, attack_values),
        "red_vs_blue_score": _pearson(
            [r["red_score"] for r in rows],
            [r["blue_score"] for r in rows]),
        "red_vs_blue_tr_perf": _pearson(red_cfg, [
            r["blue_config"]["tr_performance"] for r in configured]),
        "red_vs_blue_br_perf": _pearson(red_cfg, [
            r["blue_config"]["br_performance"] for r in configured]),
        "red_vs_blue_place_perf": _pearson(red_cfg, [
            r["blue_config"]["place_performance"] for r in configured]),
    }
    sampled_parameters = {
        "attack_bias": {
            "weak_lt_-0.5": sum(v < -0.5 for v in attack_values),
            "neutral": sum(-0.5 <= v <= 0.5 for v in attack_values),
            "strong_gt_0.5": sum(v > 0.5 for v in attack_values),
        },
        "blue_tr_stairs_enabled_rate": (
            round(sum(bool(r["blue_config"].get("stairs_enabled"))
                      for r in configured
                      if "stairs_enabled" in r["blue_config"])
                  / sum("stairs_enabled" in r["blue_config"]
                        for r in configured), 3)
            if any("stairs_enabled" in r["blue_config"]
                   for r in configured) else None),
    }
    for key in ("tr_performance", "br_performance", "place_performance"):
        values = [r["blue_config"][key] for r in configured]
        sampled_parameters[key] = {
            "min": round(min(values), 3) if values else 0,
            "mean": round(statistics.mean(values), 3) if values else 0,
            "max": round(max(values), 3) if values else 0,
        }

    def group_metrics(group):
        if not group:
            return {"n": 0}
        return {
            "n": len(group),
            "red_mean": round(statistics.mean(
                r["red_score"] for r in group), 1),
            "blue_mean": round(statistics.mean(
                r["blue_score"] for r in group), 1),
            "red_win_rate": round(statistics.mean(
                r["red_score"] > r["blue_score"] for r in group), 3),
            "attacks_mean": round(statistics.mean(
                r["blue_attacks"] for r in group), 2),
        }

    impact_groups = {
        "attack_strong": group_metrics([
            r for r in configured if r["blue_config"]["attack_bias"] > 0.35]),
        "attack_neutral": group_metrics([
            r for r in configured
            if -0.35 <= r["blue_config"]["attack_bias"] <= 0.35]),
        "attack_weak": group_metrics([
            r for r in configured if r["blue_config"]["attack_bias"] < -0.35]),
        "blue_fast_over_1.1x": group_metrics([
            r for r in configured
            if statistics.mean((
                r["blue_config"]["tr_performance"],
                r["blue_config"]["br_performance"],
                r["blue_config"]["place_performance"])) > 1.10]),
        "blue_slow_under_0.9x": group_metrics([
            r for r in configured
            if statistics.mean((
                r["blue_config"]["tr_performance"],
                r["blue_config"]["br_performance"],
                r["blue_config"]["place_performance"])) < 0.90]),
    }
    sim_durations = [
        r["sim_duration"] for r in rows if r.get("sim_duration") is not None]
    issue_totals = {}
    for row in rows:
        for key, value in (row.get("issue_counts") or {}).items():
            issue_totals[key] = issue_totals.get(key, 0) + int(value)
    return {
        "n": len(rows),
        "red_score": {
            "mean": round(statistics.mean(red), 1) if red else 0,
            "std": round(statistics.pstdev(red), 1) if len(red) > 1 else 0,
            "min": min(red) if red else 0,
            "p10": round(_percentile(red, 0.10), 1),
            "p50": round(_percentile(red, 0.50), 1),
            "p90": round(_percentile(red, 0.90), 1),
            "max": max(red) if red else 0,
        },
        "blue_score": {
            "mean": round(statistics.mean(blue), 1) if blue else 0,
            "max": max(blue) if blue else 0,
        },
        "red_stone_rate": round(
            sum(r["red_stone"] for r in rows) / len(rows), 3)
        if rows else 0,
        "blue_stone_rate": round(
            sum(r["blue_stone"] for r in rows) / len(rows), 3)
        if rows else 0,
        "blue_attack_mean": round(statistics.mean(attacks), 2)
        if attacks else 0,
        "red_win_rate": round(sum(
            r["red_score"] > r["blue_score"] for r in rows) / len(rows), 3)
        if rows else 0,
        "anomaly_count": sum(bool(r["anomalies"]) for r in rows),
        "zero_score_count": sum(r["red_score"] == 0 for r in rows),
        "correlations": correlations,
        "sampled_parameters": sampled_parameters,
        "impact_groups": impact_groups,
        "issue_totals": issue_totals,
        "sim_duration": {
            "mean": round(statistics.mean(sim_durations), 1)
            if sim_durations else 0,
            "min": round(min(sim_durations), 1) if sim_durations else 0,
            "max": round(max(sim_durations), 1) if sim_durations else 0,
        },
        "failure_examples": [
            {"episode": r["episode"], "seed": r["seed"],
             "red_score": r["red_score"], "blue_score": r["blue_score"],
             "anomalies": r["anomalies"], "log": r["log"],
             "poses": r.get("poses", ""),
             "replay_command": (
                 "python3 tools/replay_server.py --port 8767  # then "
                 "select %s" % r.get("poses", ""))}
            for r in failures[:20]],
        "review_cases": review_cases,
    }


def write_report(rows):
    summary = summarize(rows)
    payload = {"summary": summary, "episodes": rows}
    (OUT / "report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Red vs seeded blue adversarial report",
        "",
        "Blue is an independent kinematic scripted opponent. It chooses "
        "uniformly among legal incomplete towers, samples movement/placement "
        "speed from 60%-150% of the corresponding red reference, and uses a "
        "seeded attack strength in [-1, 1]. There is no inter-team messaging.",
        "Each process ran for 180 wall-clock seconds. Four-way parallel Gazebo "
        "runs can have a slower scene clock than wall time; the measured "
        "Gazebo-time range is shown below. Use `--jobs 1` for strict real-time "
        "physics-clock screening.",
    ]
    if (summary["sampled_parameters"].get("blue_tr_stairs_enabled_rate")
            is None):
        lines += [
            "",
            "> Historical baseline: these logs predate the blue/red mirrored "
            "ramp, transfer, stair and path-recovery corrections. Re-run the "
            "batch before using "
            "the scores as a post-change benchmark.",
        ]
    lines += [
        "",
        "| metric | value |",
        "|---|---:|",
        "| episodes | %d |" % summary["n"],
        "| red backend | %s |" % (
            rows[0].get("backend", "unknown") if rows else "unknown"),
        "| blue profile | %s |" % ", ".join(sorted({
            (row.get("blue_config") or {}).get("profile", {}).get(
                "name", "unknown") for row in rows})) or "unknown",
        "| episode duration | %.1f s |" % (
            rows[0].get("seconds", 0) if rows else 0),
        "| Gazebo sim duration mean/min/max | %.1f / %.1f / %.1f s |" % (
            summary["sim_duration"]["mean"], summary["sim_duration"]["min"],
            summary["sim_duration"]["max"]),
        "| red score mean | %.1f |" % summary["red_score"]["mean"],
        "| red score std | %.1f |" % summary["red_score"]["std"],
        "| red p10 / p50 / p90 | %.1f / %.1f / %.1f |" % (
            summary["red_score"]["p10"], summary["red_score"]["p50"],
            summary["red_score"]["p90"]),
        "| red min / max | %d / %d |" % (
            summary["red_score"]["min"], summary["red_score"]["max"]),
        "| blue score mean | %.1f |" % summary["blue_score"]["mean"],
        "| red win rate | %.1f%% |" % (summary["red_win_rate"] * 100),
        "| red stone rate | %.1f%% |" % (summary["red_stone_rate"] * 100),
        "| blue stone rate | %.1f%% |" % (summary["blue_stone_rate"] * 100),
        "| blue attacks / episode | %.2f |" % summary["blue_attack_mean"],
        "| anomaly episodes | %d |" % summary["anomaly_count"],
        "| zero-score episodes | %d |" % summary["zero_score_count"],
        "| BR no-path events | %d |" % summary["issue_totals"].get(
            "br_no_path", 0),
        "| TR no-path events | %d |" % summary["issue_totals"].get(
            "tr_no_path", 0),
        "| carry-contact events | %d |" % summary["issue_totals"].get(
            "carry_contact", 0),
        "| occupied-placement events | %d |" % summary["issue_totals"].get(
            "place_occupied", 0),
        "",
        "## Seed-parameter correlations with red score",
        "",
        "| factor | Pearson r |",
        "|---|---:|",
    ]
    for key, value in summary["correlations"].items():
        lines.append("| %s | %.3f |" % (key, value))
    lines += [
        "",
        "## Blue parameter sampling",
        "",
        "```json",
        json.dumps(summary["sampled_parameters"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Impact groups",
        "",
        "| group | n | red mean | blue mean | red win | attacks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, value in summary["impact_groups"].items():
        lines.append("| %s | %d | %.1f | %.1f | %.1f%% | %.2f |" % (
            key, value.get("n", 0), value.get("red_mean", 0),
            value.get("blue_mean", 0), value.get("red_win_rate", 0) * 100,
            value.get("attacks_mean", 0)))
    lines += [
        "",
        "## Key replays",
        "",
    ]
    for item in summary["review_cases"]:
        lines.append(
            "- %s: ep %d seed %d red=%d blue=%d attacks=%d `%s`" % (
                item["label"], item["episode"], item["seed"],
                item["red_score"], item["blue_score"],
                item["blue_attacks"], item["replay_command"]))
    lines += [
        "",
        "## Failure examples",
        "",
    ]
    for item in summary["failure_examples"]:
        lines.append(
            "- ep %d seed %d: red=%d blue=%d, anomalies=%s, log=%s, "
            "replay=`%s`" % (
                item["episode"], item["seed"], item["red_score"],
                item["blue_score"], ",".join(item["anomalies"]) or "zero_score",
                item["log"], item["replay_command"]))
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "report.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "episode", "seed", "red_score", "blue_score", "red_stone",
            "blue_stone", "blue_attacks", "attack_bias", "tr_perf",
            "br_perf", "place_perf", "anomalies", "log", "poses"])
        for row in rows:
            cfg = row.get("blue_config") or {}
            writer.writerow([
                row["episode"], row["seed"], row["red_score"],
                row["blue_score"], int(row["red_stone"]),
                int(row["blue_stone"]), row["blue_attacks"],
                cfg.get("attack_bias", ""), cfg.get("tr_performance", ""),
                cfg.get("br_performance", ""),
                cfg.get("place_performance", ""),
                "|".join(row["anomalies"]), row["log"],
                row.get("poses", "")])
    return summary


def main():
    global OUT, EPISODES_OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=240001)
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--backend", default="laya")
    ap.add_argument("--attack-bias", default="99.0",
                    help="99 samples uniformly from -1 (weak) to +1 (strong)")
    ap.add_argument("--performance-min", default="0.60")
    ap.add_argument("--performance-max", default="1.50")
    ap.add_argument("--seed-list", default="",
                    help="逗号分隔的 seed 列表，优先于 seed-base 递增")
    ap.add_argument("--blue-stairs-probability", default="0.0")
    ap.add_argument("--blue-profile-file", default="",
                    help="蓝方 profile JSON 文件（控制台写入）")
    ap.add_argument("--blue-profile", default="balanced_L2",
                    help="未给 profile 文件时的 preset 名或完整 JSON")
    ap.add_argument("--out", default=str(OUT),
                    help="batch output root; logs are grouped per episode")
    ap.add_argument("--report-only", action="store_true",
                    help="reparse existing episode logs and rebuild report")
    args = ap.parse_args()
    OUT = Path(args.out).resolve()
    EPISODES_OUT = OUT / "episodes"
    OUT.mkdir(parents=True, exist_ok=True)

    try:
        if args.blue_profile_file:
            profile_path = Path(args.blue_profile_file).resolve()
            blue_profile, profile_key = load_blue_profile_file(profile_path)
        else:
            blue_profile, profile_key = load_blue_profile(args.blue_profile)
            profile_path = OUT / "blue_profile.json"
            profile_path.write_text(json.dumps(
                blue_profile, ensure_ascii=False, indent=2),
                encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise SystemExit("蓝方 profile 无效：%s" % exc)
    print("blue profile: %s (%s)" % (blue_profile["name"], profile_key),
          flush=True)

    def handle_signal(_signum, _frame):
        _stop_active_processes()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if args.report_only:
        rows = []
        for line in (OUT / "episodes.jsonl").read_text(
                encoding="utf-8").splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            log = OUT / old["log"]
            if not log.exists():
                legacy = OUT / Path(old["log"]).name
                log = legacy if legacy.exists() else log
            poses = None
            if old.get("poses"):
                poses = OUT / old["poses"]
                if not poses.exists():
                    legacy = OUT / Path(old["poses"]).name
                    poses = legacy if legacy.exists() else None
            row = _parse(log, old["seed"], poses)
            row["episode"] = old["episode"]
            row["backend"] = old.get("backend", args.backend)
            row["seconds"] = old.get("seconds", args.seconds)
            row["wall_sec"] = old.get("wall_sec", 0)
            row["log"] = old["log"]
            row["poses"] = old.get(
                "poses", old["log"].replace(".log", ".poses.jsonl"))
            rows.append(row)
        rows.sort(key=lambda row: row["episode"])
        summary = write_report(rows)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    rows = []
    result_path = OUT / "episodes.jsonl"
    result_path.write_text("", encoding="utf-8")
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, args.jobs)) as pool:
        seed_list = [int(s) for s in args.seed_list.split(",") if s.strip()]
        base_jobs = []
        for i in range(args.start_index,
                       args.start_index + args.episodes):
            idx = i - args.start_index
            base = (seed_list[idx] if idx < len(seed_list)
                    else args.seed_base + i)
            base_jobs.append((i, base))
        # 蓝方参数并入种子：同一 base seed 下改动参数即得到不同种子。
        jobs = [(i, compose_seed(
            base, args.performance_min, args.performance_max,
            args.attack_bias, args.blue_stairs_probability, profile_key))
            for i, base in base_jobs]
        if jobs:
            print("seed fold: base %d -> %d (pmin=%s pmax=%s attack=%s "
                  "stairs=%s profile=%s)"
                  % (base_jobs[0][1], jobs[0][1], args.performance_min,
                     args.performance_max, args.attack_bias,
                     args.blue_stairs_probability, profile_key), flush=True)
        futures = [
            pool.submit(run_episode, i, seed, args.seconds, args.backend,
                        args.attack_bias, args.performance_min,
                        args.performance_max, args.blue_stairs_probability,
                        str(profile_path))
            for i, seed in jobs]
        for fut in concurrent.futures.as_completed(futures):
            row = fut.result()
            rows.append(row)
            rows.sort(key=lambda r: r["episode"])
            with result_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary = write_report(rows)
            print("[%d/%d] ep=%d seed=%d red=%d blue=%d attacks=%d anomalies=%s"
                  % (len(rows), args.episodes, row["episode"], row["seed"],
                     row["red_score"], row["blue_score"],
                     row["blue_attacks"], row["anomalies"]), flush=True)
            print("  running mean red=%.1f red_win=%.1f%%" % (
                summary["red_score"]["mean"], summary["red_win_rate"] * 100),
                flush=True)
    print("report:", OUT / "report.md", flush=True)
    print("json:", OUT / "report.json", flush=True)


if __name__ == "__main__":
    main()
