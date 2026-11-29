#!/usr/bin/env python3
"""NUWA BR 统一 Web 控制台：仿真 + 批量测试 + 调试记录 + 回放 + LAYA 决策。

在容器内启动：
    python3 tools/console.py                 # http://localhost:8791
    python3 tools/console.py --port 8791

它是控制层，不改变红/蓝策略：
  · 启动仿真 = 调 tools/start.sh（默认无 GUI，可选 GUI）
  · 批量测试 = 调 tools/adversarial_batch.py，后台线程跟踪进度
  · 调试记录 = 扫描 results/ 下的 result.json / poses.jsonl
  · 回放     = 内嵌 tools/replay_server.py 的目录与播放器（端口复用本服务）
  · LAYA     = 读决策节点写出的快照 results/console/last_decision.json
"""

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
RESULTS = ROOT / "results"
CONSOLE_DIR = RESULTS / "console"
SNAPSHOT = CONSOLE_DIR / "last_decision.json"
LOCK_FILE = ROOT / ".br_sim.launch.lock"
MAX_LOG_LINES = 1200

sys.path.insert(0, str(TOOLS))
import replay_server as replay  # noqa: E402
from seed_mix import compose_seed  # noqa: E402

replay.RESULTS_ROOT = RESULTS
replay.LAYOUT = replay._layout_payload()

RUNTIME_LOCK = threading.Lock()
SIM = {"proc": None, "started": 0.0, "params": {}, "cmd": [],
       "log_path": "", "lines": deque(maxlen=MAX_LOG_LINES)}
BATCH = {"proc": None, "started": 0.0, "params": {}, "cmd": [],
         "out": "", "log_path": "", "lines": deque(maxlen=MAX_LOG_LINES),
         "progress": [], "mean": None, "summary": None, "error": ""}

PROGRESS_RE = re.compile(
    r"\[(\d+)/(\d+)\]\s+ep=(\d+)\s+seed=(\d+)\s+red=(-?\d+)\s+"
    r"blue=(-?\d+)\s+attacks=(\d+)\s+anomalies=(.*)$")
MEAN_RE = re.compile(r"running mean red=([\d.]+) red_win=([\d.]+)%")


def _alive(proc):
    return proc is not None and proc.poll() is None


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _fetch_json(url, timeout=0.6):
    try:
        with urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _sim_lock_held():
    if not LOCK_FILE.exists():
        return False
    try:
        handle = open(LOCK_FILE, "a+")
    except OSError:
        return False
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return False
    finally:
        handle.close()


def _pump(proc, lines, log_handle, on_line=None):
    try:
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            lines.append(line)
            if log_handle is not None:
                try:
                    log_handle.write(line + "\n")
                    log_handle.flush()
                except OSError:
                    pass
            if on_line is not None:
                try:
                    on_line(line)
                except Exception:
                    pass
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        if log_handle is not None:
            try:
                log_handle.close()
            except OSError:
                pass


# --------------------------------------------------------------------- 仿真
def _num(params, key, default):
    try:
        return float(params.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def start_sim(params):
    if _alive(BATCH["proc"]):
        return 409, "批量测试正在运行，先停止批量测试再启动仿真"
    if _alive(SIM["proc"]):
        return 409, "仿真已在运行"
    if _sim_lock_held():
        return 409, "已有 nuwa_br 实例在运行（.br_sim.launch.lock 被占用）"

    gui = bool(params.get("gui", False))
    mode = "loop" if str(params.get("mode", "once")) == "loop" else "once"
    backend = "laya" if str(params.get("backend", "heuristic")) == "laya" \
        else "heuristic"
    seconds = max(20.0, min(900.0, _num(params, "seconds", 180.0)))
    seed = str(params.get("seed", "")).strip() or "-1"
    if not re.fullmatch(r"-?\d+", seed):
        return 400, "蓝方 seed 必须是整数，留空表示随机"
    base_seed = int(seed)
    if base_seed < 0:
        base_seed = random.SystemRandom().randrange(1 << 30)
    perf_min = max(0.1, min(5.0, _num(params, "performance_min", 0.50)))
    perf_max = max(0.1, min(5.0, _num(params, "performance_max", 1.75)))
    if perf_min > perf_max:
        perf_min, perf_max = perf_max, perf_min
    attack = str(params.get("attack_bias", "99.0")).strip() or "99.0"
    try:
        attack_value = float(attack)
    except ValueError:
        return 400, "攻击倾向必须是数值（99 表示随机）"
    attack = "99.0" if abs(attack_value - 99.0) < 1e-6 else \
        str(max(-1.0, min(1.0, attack_value)))
    stairs = str(max(0.0, min(1.0, _num(params, "stairs_probability", 0.0))))
    # 蓝方参数并入种子：同一输入 seed 下改动任一参数都会得到不同种子。
    effective_seed = compose_seed(
        base_seed, perf_min, perf_max, attack, stairs)
    log_on = bool(params.get("log", True))

    CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = CONSOLE_DIR / ("sim_%s.log" % stamp) if log_on else None
    log_handle = None
    if log_path is not None:
        try:
            log_handle = open(log_path, "w", encoding="utf-8")
        except OSError:
            log_path, log_handle = None, None
    try:
        SNAPSHOT.unlink()
    except OSError:
        pass

    cmd = [
        "bash", "tools/start.sh",
        "gui:=%s" % ("true" if gui else "false"),
        "backend:=%s" % backend,
        "webview:=true", "webview_port:=8765", "replay_web:=false",
        "blue_seed:=%s" % effective_seed,
        "blue_attack_bias:=%s" % attack,
        "blue_performance_min:=%s" % perf_min,
        "blue_performance_max:=%s" % perf_max,
        "blue_stairs_probability:=%s" % stairs,
    ]
    env = os.environ.copy()
    env.update({
        "NUWA_BR_ROOT": str(ROOT),
        "NUWA_AUTO_RESTART": "1" if mode == "loop" else "0",
        "NUWA_EPISODE_SECONDS": str(seconds),
        "NUWA_FORCE_NVIDIA": "1" if gui else "0",
        "NUWA_DECISION_SNAPSHOT": str(SNAPSHOT),
    })
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            start_new_session=True)
    except OSError as exc:
        if log_handle is not None:
            log_handle.close()
        return 500, "启动失败：%s" % exc

    with RUNTIME_LOCK:
        SIM["lines"].clear()
        SIM.update({
            "proc": proc, "started": time.time(), "cmd": cmd,
            "log_path": str(log_path or ""),
            "params": {
                "gui": gui, "backend": backend, "seconds": seconds,
                "mode": mode,
                "seed": str(base_seed), "base_seed": base_seed,
                "effective_seed": effective_seed,
                "performance_min": perf_min,
                "performance_max": perf_max, "attack_bias": attack,
                "stairs_probability": stairs, "log": log_on,
            },
        })
    threading.Thread(target=_pump, args=(proc, SIM["lines"], log_handle),
                     daemon=True).start()
    if mode == "once":
        threading.Thread(target=_once_watchdog,
                         args=(proc, seconds, SIM["started"]),
                         daemon=True).start()
    return 200, {"ok": True, "pid": proc.pid,
                 "log": str(log_path or ""), "cmd": cmd}


def _once_watchdog(proc, seconds, started_at):
    """单局模式：到设定仿真时长后自动停止。

    start.sh 只在 NUWA_AUTO_RESTART=1 的循环模式里按仿真时间计时；
    单局模式直接 exec ros2 launch，不会自己停，这里补一个看门狗。
    """
    deadline = started_at + seconds + 90.0
    wall_cutoff = started_at + seconds + 45.0
    while _alive(proc) and time.time() < deadline:
        state = _fetch_json("http://127.0.0.1:8765/state", timeout=0.8)
        if state is not None:
            try:
                if float(state.get("t") or 0.0) >= seconds:
                    break
            except (TypeError, ValueError):
                pass
        elif time.time() >= wall_cutoff:
            break
        time.sleep(1.0)
    with RUNTIME_LOCK:
        current = SIM["proc"] is proc and SIM["started"] == started_at
    if current and _alive(proc):
        SIM["lines"].append(
            "=== 到达 %s s，控制台自动停止仿真 ===" % seconds)
        stop_sim()


def stop_sim():
    if _alive(BATCH["proc"]):
        return 409, "批量测试正在运行；停止仿真会误杀批量实例，请先停批量测试"
    proc = SIM["proc"]
    if _alive(proc):
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        subprocess.run(["bash", str(TOOLS / "stop.sh")], cwd=str(ROOT),
                       timeout=40, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    with RUNTIME_LOCK:
        SIM["proc"] = None if not _alive(SIM["proc"]) else SIM["proc"]
    return 200, {"ok": True}


def _latest_scores(lines):
    """从仿真输出里解析当前红/蓝比分（红=最新“总分”，蓝=最新事件）。"""
    red = None
    blue = None
    for line in lines:
        for value in re.findall(r"总分 (\d+)", line):
            red = int(value)
        marker = "BLUE_EVENT "
        if marker in line:
            try:
                event = json.loads(line.split(marker, 1)[1])
            except (ValueError, json.JSONDecodeError):
                continue
            score = event.get("score")
            if isinstance(score, (int, float)):
                blue = int(score)
    return {"red": red, "blue": blue}


def sim_status():
    proc = SIM["proc"]
    running = _alive(proc)
    exit_code = None if proc is None or running else proc.poll()
    live = _fetch_json("http://127.0.0.1:8765/state") if running else None
    with RUNTIME_LOCK:
        return {
            "running": running,
            "pid": proc.pid if running else None,
            "exit_code": exit_code,
            "started": SIM["started"],
            "uptime": round(time.time() - SIM["started"], 1)
            if SIM["started"] else 0,
            "params": SIM["params"],
            "cmd": SIM["cmd"],
            "log": SIM["log_path"],
            "lock_held": _sim_lock_held(),
            "live": live,
            "scores": _latest_scores(list(SIM["lines"])),
            "log_lines": list(SIM["lines"])[-300:],
        }


# --------------------------------------------------------------------- 批量
def _sanitize_name(name):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "").strip())
    return name.strip("._")[:60]


def _load_batch_summary(out):
    payload = _read_json(Path(out) / "report.json")
    if not isinstance(payload, dict):
        return None
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        return None
    episodes = payload.get("episodes") or []
    return {
        "n": summary.get("n"),
        "red_score": summary.get("red_score"),
        "blue_score": summary.get("blue_score"),
        "red_win_rate": summary.get("red_win_rate"),
        "red_stone_rate": summary.get("red_stone_rate"),
        "blue_attack_mean": summary.get("blue_attack_mean"),
        "anomaly_count": summary.get("anomaly_count"),
        "zero_score_count": summary.get("zero_score_count"),
        "sim_duration": summary.get("sim_duration"),
        "issue_totals": summary.get("issue_totals"),
        "episodes": [{
            "episode": row.get("episode"), "seed": row.get("seed"),
            "red_score": row.get("red_score"),
            "blue_score": row.get("blue_score"),
            "blue_attacks": row.get("blue_attacks"),
            "anomalies": row.get("anomalies"),
        } for row in episodes],
    }


def _batch_on_line(state, line):
    match = PROGRESS_RE.search(line)
    if match:
        done, total, episode, seed, red, blue, attacks, anomalies = \
            match.groups()
        if not any(row["episode"] == int(episode)
                   for row in state["progress"]):
            state["progress"].append({
                "done": int(done), "total": int(total),
                "episode": int(episode), "seed": int(seed),
                "red_score": int(red), "blue_score": int(blue),
                "blue_attacks": int(attacks),
                "anomalies": anomalies.strip(),
            })
        state["summary"] = _load_batch_summary(state["out"])
    mean = MEAN_RE.search(line)
    if mean:
        state["mean"] = {"red": float(mean.group(1)),
                         "red_win": float(mean.group(2))}


def start_batch(params):
    if _alive(SIM["proc"]):
        return 409, "仿真正在运行；启动批量测试前请先停止仿真"
    if _alive(BATCH["proc"]):
        return 409, "批量测试已在运行"
    if _sim_lock_held():
        return 409, "已有 nuwa_br 实例在运行（.br_sim.launch.lock 被占用）"

    seeds = []
    raw_seeds = str(params.get("seeds", "")).strip()
    if raw_seeds:
        for token in raw_seeds.replace("，", ",").split(","):
            token = token.strip()
            if not token:
                continue
            if not re.fullmatch(r"-?\d+", token):
                return 400, "seed 列表里有非整数：%s" % token
            seeds.append(int(token))
        if not seeds:
            return 400, "seed 列表为空"
        if len(seeds) > 500:
            return 400, "一次最多 500 局"
        episodes = len(seeds)
    else:
        episodes = int(max(1, min(500, _num(params, "episodes", 10))))

    jobs = int(max(1, min(8, _num(params, "jobs", 1))))
    seconds = max(20.0, min(900.0, _num(params, "seconds", 180.0)))
    backend = "laya" if str(params.get("backend", "heuristic")) == "laya" \
        else "heuristic"
    perf_min = max(0.1, min(5.0, _num(params, "performance_min", 0.50)))
    perf_max = max(0.1, min(5.0, _num(params, "performance_max", 1.75)))
    if perf_min > perf_max:
        perf_min, perf_max = perf_max, perf_min
    try:
        attack_value = float(params.get("attack_bias", 99.0))
    except (TypeError, ValueError):
        return 400, "攻击倾向必须是数值（99 表示随机）"
    attack = "99.0" if abs(attack_value - 99.0) < 1e-6 else \
        str(max(-1.0, min(1.0, attack_value)))
    stairs = str(max(0.0, min(1.0, _num(params, "stairs_probability", 0.0))))
    seed_base = int(_num(params, "seed_base", 240001))
    log_on = bool(params.get("log", True))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = _sanitize_name(params.get("name", "")) or \
        ("console_batch_%s" % stamp)
    out = RESULTS / name
    if out.exists():
        out = RESULTS / ("%s_%s" % (name, stamp))
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "console.log" if log_on else None
    log_handle = None
    if log_path is not None:
        try:
            log_handle = open(log_path, "w", encoding="utf-8")
        except OSError:
            log_path, log_handle = None, None

    cmd = [
        sys.executable, str(TOOLS / "adversarial_batch.py"),
        "--episodes", str(episodes), "--jobs", str(jobs),
        "--backend", backend, "--seconds", str(seconds),
        "--attack-bias", attack,
        "--performance-min", str(perf_min),
        "--performance-max", str(perf_max),
        "--blue-stairs-probability", stairs,
        "--out", str(out),
    ]
    if seeds:
        cmd += ["--seed-list", ",".join(str(s) for s in seeds)]
    else:
        cmd += ["--seed-base", str(seed_base)]

    env = os.environ.copy()
    env.update({"NUWA_BR_ROOT": str(ROOT)})
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            start_new_session=True)
    except OSError as exc:
        if log_handle is not None:
            log_handle.close()
        return 500, "启动失败：%s" % exc

    with RUNTIME_LOCK:
        BATCH.update({
            "proc": proc, "started": time.time(), "cmd": cmd,
            "out": str(out), "log_path": str(log_path or ""),
            "progress": [], "mean": None, "summary": None,
            "params": {
                "episodes": episodes, "seeds": seeds, "jobs": jobs,
                "backend": backend, "seconds": seconds,
                "attack_bias": attack, "performance_min": perf_min,
                "performance_max": perf_max, "stairs_probability": stairs,
                "seed_base": seed_base, "log": log_on,
            },
        })
        BATCH["lines"].clear()

    def on_line(line):
        with RUNTIME_LOCK:
            _batch_on_line(BATCH, line)

    def reader():
        _pump(proc, BATCH["lines"], log_handle, on_line)
        with RUNTIME_LOCK:
            BATCH["summary"] = _load_batch_summary(BATCH["out"])

    threading.Thread(target=reader, daemon=True).start()
    return 200, {"ok": True, "pid": proc.pid, "out": str(out),
                 "log": str(log_path or ""), "cmd": cmd}


def stop_batch():
    proc = BATCH["proc"]
    if _alive(proc):
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        subprocess.run(["bash", str(TOOLS / "stop.sh")], cwd=str(ROOT),
                       timeout=40, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    with RUNTIME_LOCK:
        if not _alive(BATCH["proc"]):
            BATCH["proc"] = None
            BATCH["summary"] = _load_batch_summary(BATCH["out"])
    return 200, {"ok": True}


def batch_status():
    proc = BATCH["proc"]
    with RUNTIME_LOCK:
        return {
            "running": _alive(proc),
            "pid": proc.pid if _alive(proc) else None,
            "exit_code": None if proc is None or _alive(proc)
            else proc.poll(),
            "started": BATCH["started"],
            "uptime": round(time.time() - BATCH["started"], 1)
            if BATCH["started"] else 0,
            "params": BATCH["params"],
            "out": BATCH["out"],
            "log": BATCH["log_path"],
            "mean": BATCH["mean"],
            "summary": BATCH["summary"],
            "progress": list(BATCH["progress"]),
            "log_lines": list(BATCH["lines"])[-400:],
        }


# --------------------------------------------------------------------- 记录
def _iter_poses():
    seen = set()
    for pattern in ("*.poses.jsonl", "poses.jsonl"):
        for poses in RESULTS.rglob(pattern):
            if CONSOLE_DIR in poses.parents:
                continue
            resolved = poses.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            yield poses


def scan_records(query="", days=0, anomaly_only=False, limit=200):
    report_index = replay._load_report_index(RESULTS)
    now = time.time()
    rows = []
    for poses in _iter_poses():
        meta = replay._metadata_for(poses, report_index)
        try:
            relative = poses.relative_to(RESULTS).as_posix()
        except ValueError:
            relative = str(poses)
        batch = relative.split("/")[0] if "/" in relative else ""
        result = _read_json(poses.with_name("result.json")) or {}
        episode = result.get("episode")
        if episode is None:
            match = re.search(r"ep_(\d+)", relative)
            episode = int(match.group(1)) if match else None
        try:
            mtime = max(
                poses.stat().st_mtime,
                poses.with_name("result.json").stat().st_mtime
                if poses.with_name("result.json").exists() else 0.0)
        except OSError:
            mtime = 0.0
        rows.append({
            "id": hashlib.sha1(
                str(poses.resolve()).encode("utf-8")).hexdigest()[:16],
            "relative": relative,
            "batch": batch,
            "episode": episode,
            "seed": meta.get("seed"),
            "backend": result.get("backend"),
            "red_score": meta.get("red_score", 0),
            "blue_score": meta.get("blue_score", 0),
            "blue_attacks": meta.get("blue_attacks", 0),
            "anomalies": meta.get("anomalies") or [],
            "duration": meta.get("duration", 0),
            "mtime": round(mtime, 3),
            "mtime_str": datetime.fromtimestamp(mtime).strftime(
                "%m-%d %H:%M:%S") if mtime else "-",
        })
    if days and days > 0:
        rows = [row for row in rows if row["mtime"] >= now - days * 86400]
    if anomaly_only:
        rows = [row for row in rows if row["anomalies"]]
    needle = (query or "").strip().lower()
    if needle:
        rows = [row for row in rows if needle in " ".join([
            str(row.get("batch", "")), row["relative"],
            str(row.get("seed")), str(row.get("episode")),
            str(row.get("backend")), " ".join(row["anomalies"]),
        ]).lower()]
    rows.sort(key=lambda row: row["mtime"], reverse=True)
    total = len(rows)
    return {"records": rows[:max(1, limit)], "total": total,
            "root": str(RESULTS)}


def _record_by_id(ident):
    for poses in _iter_poses():
        if hashlib.sha1(str(poses.resolve()).encode(
                "utf-8")).hexdigest()[:16] != ident:
            continue
        result = _read_json(poses.with_name("result.json")) or {}
        logs = [poses.parent / "episode.log",
                poses.with_name(poses.name.replace(".poses.jsonl", ".log"))]
        log_rel = result.get("log")
        if log_rel:
            logs.insert(0, RESULTS / log_rel)
        return poses, next((p for p in logs if p.exists()), None)
    return None, None


def record_log(ident, tail=600):
    poses, log = _record_by_id(ident)
    if poses is None:
        return 404, {"error": "记录不存在"}
    if log is None:
        return 404, {"error": "该记录没有日志文件"}
    try:
        lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError as exc:
        return 500, {"error": str(exc)}
    return 200, {
        "id": ident, "name": log.name, "path": str(log),
        "total_lines": len(lines),
        "text": "\n".join(lines[-max(1, tail):]),
    }


def _active_batch_root():
    if _alive(BATCH["proc"]) and BATCH["out"]:
        try:
            return Path(BATCH["out"]).resolve()
        except OSError:
            return None
    return None


def _under(path, root):
    try:
        path.resolve().relative_to(root)
        return True
    except (OSError, ValueError):
        return False


def delete_record(ident):
    poses, log = _record_by_id(ident)
    if poses is None:
        return 404, {"error": "记录不存在"}
    active = _active_batch_root()
    if active is not None and _under(poses, active):
        return 409, {"error": "该局属于正在运行的批量测试，停止后再删除"}
    targets = [poses]
    if log is not None:
        targets.append(log)
    for suffix in (".result.json", ".failure.json"):
        extra = poses.with_name(poses.name.replace(".poses.jsonl", suffix))
        if extra.exists():
            targets.append(extra)
    result_json = poses.with_name("result.json")
    directory = poses.parent
    try:
        if result_json.exists() and directory.parent.name == "episodes":
            shutil.rmtree(directory)
            return 200, {"ok": True, "deleted": [str(directory)]}
        if directory.name.startswith("import_"):
            shutil.rmtree(directory)
            return 200, {"ok": True, "deleted": [str(directory)]}
        deleted = []
        for path in targets:
            try:
                path.unlink()
                deleted.append(str(path))
            except FileNotFoundError:
                continue
        return 200, {"ok": True, "deleted": deleted}
    except OSError as exc:
        return 500, {"error": "删除失败：%s" % exc}


def delete_batch(name):
    name = str(name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name) or name in (".", ".."):
        return 400, {"error": "批次名不合法"}
    target = (RESULTS / name).resolve()
    if target.parent != RESULTS.resolve() or not target.is_dir():
        return 404, {"error": "批次不存在"}
    active = _active_batch_root()
    if active is not None and target == active:
        return 409, {"error": "该批次正在运行，停止后再删除"}
    try:
        shutil.rmtree(target)
    except OSError as exc:
        return 500, {"error": "删除失败：%s" % exc}
    return 200, {"ok": True, "deleted": [str(target)]}


def delete_records(payload):
    if payload.get("id"):
        return delete_record(str(payload["id"]))
    if payload.get("batch"):
        return delete_batch(str(payload["batch"]))
    return 400, {"error": "需要 id 或 batch"}


# --------------------------------------------------------------------- 面板
def _snapshot_history_path():
    return Path(str(SNAPSHOT) + ".history.jsonl")


HISTORY_CACHE = {"key": None, "recent": []}


def _read_tail_lines(path, size=256 * 1024):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            handle.seek(max(0, end - size))
            data = handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return []
    return data.splitlines()


def _history_records(limit=30):
    path = _snapshot_history_path()
    try:
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        HISTORY_CACHE.update({"key": None, "recent": []})
        return []
    if HISTORY_CACHE["key"] == key:
        return HISTORY_CACHE["recent"]
    rows = []
    for line in reversed(_read_tail_lines(path)):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(rows) >= limit:
            break
    rows.reverse()
    HISTORY_CACHE.update({"key": key, "recent": rows})
    return rows


def _history_meta(rows):
    meta = []
    for row in rows:
        pool = row.get("pool") or []
        chosen = row.get("chosen") or {}
        meta.append({
            "ts": row.get("ts"),
            "sim_t": row.get("sim_t"),
            "elapsed": (row.get("obs") or {}).get("elapsed_sec"),
            "backend": row.get("backend"),
            "op": chosen.get("op"),
            "utility": chosen.get("utility"),
            "pool": len(pool),
            "prompt_len": len(row.get("prompt") or ""),
        })
    return meta


def laya_history(ts=None):
    rows = _history_records(60)
    if ts is None:
        return {"records": rows[-20:]}
    for row in reversed(rows):
        if str(row.get("ts")) == str(ts):
            return {"record": row}
    return {"record": None}


def laya_status():
    try:
        stat = SNAPSHOT.stat()
    except OSError:
        return {"available": False, "snapshot": str(SNAPSHOT),
                "recent": _history_meta(_history_records())}
    payload = _read_json(SNAPSHOT)
    if not isinstance(payload, dict):
        return {"available": False, "snapshot": str(SNAPSHOT),
                "recent": _history_meta(_history_records())}
    return {
        "available": True,
        "snapshot": str(SNAPSHOT),
        "age": round(max(0.0, time.time() - stat.st_mtime), 2),
        "data": payload,
        "recent": _history_meta(_history_records()),
    }


def catalog_payload():
    replay._catalog_refresh()
    return {"episodes": sorted(
        replay.EPISODES.values(),
        key=lambda row: (str(row.get("seed") or ""), row["relative"]))}


# --------------------------------------------------------------------- HTTP
HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NUWA BR 仿真控制台</title>
<style>
:root{--bg:#f4f4f5;--fg:#18181b;--muted:#52525b;--card:#fff;--line:#d4d4d8;
--accent:#18181b;--ok:#15803d;--warn:#b45309;--bad:#b91c1c;--blue:#1d4ed8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 system-ui,"Noto Sans CJK SC",sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:18px}
.top{display:flex;align-items:center;gap:14px;margin-bottom:12px;flex-wrap:wrap}
h1{font-size:20px;margin:0}.pill{font-size:12px;border-radius:999px;
padding:4px 12px;background:#e4e4e7;color:#3f3f46}
.pill.on{background:#dcfce7;color:#166534}.pill.off{background:#fee2e2;color:#991b1b}
.pill.busy{background:#fef3c7;color:#92400e}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px;min-width:0}.card.wide{grid-column:1/-1}
.card h2{font-size:15px;margin:0 0 10px;display:flex;gap:8px;align-items:baseline}
.card h2 small{font-size:12px;color:var(--muted);font-weight:400}
.fields{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));
gap:8px}.field{display:grid;gap:3px}.field label{font-size:12px;color:var(--muted)}
input,select,button{font:inherit;min-height:34px;border:1px solid var(--line);
border-radius:6px;background:#fff;color:var(--fg);padding:5px 8px;min-width:0}
button{cursor:pointer;white-space:nowrap}button.primary{background:var(--accent);
color:#fff;border-color:var(--accent)}button.danger{color:var(--bad);
border-color:#fca5a5;background:#fef2f2}button.ghost{background:#fafafa}
button:disabled{opacity:.45;cursor:not-allowed}
.actions{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap;align-items:center}
.check{display:flex;gap:6px;align-items:center;font-size:13px;color:#3f3f46;
min-height:34px}.check input{min-height:auto}
.status{font-size:12px;color:var(--muted);margin-top:8px;min-height:18px}
.metrics{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;margin-top:8px}
.metrics b{font-variant-numeric:tabular-nums}
pre.log{background:#0f172a;color:#dbeafe;border-radius:8px;padding:9px;
height:200px;overflow:auto;font:11.5px/1.5 ui-monospace,monospace;
white-space:pre-wrap;margin:8px 0 0}
pre.prompt{background:#fbfbfc;border:1px solid var(--line);border-radius:8px;
padding:10px;max-height:280px;overflow:auto;white-space:pre-wrap;
font:12px/1.6 ui-monospace,monospace}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:left;padding:5px 6px;border-bottom:1px solid #e4e4e7;
vertical-align:top}th{color:var(--muted);font-weight:500;font-size:12px}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{max-height:360px;overflow:auto;border:1px solid #e4e4e7;border-radius:8px}
.chip{display:inline-block;border-radius:5px;padding:1px 5px;margin:1px 3px 1px 0;
font:11px ui-monospace,monospace;background:#f4f4f5;color:#3f3f46}
.chip.pos{background:#e7f6ec;color:#166534}.chip.neg{background:#fdeaea;
color:#991b1b}.chip.hl{background:#18181b;color:#fff}
tr.chosen td{background:#f0fdf4}
.ubar{height:6px;background:#e4e4e7;border-radius:3px;overflow:hidden;min-width:70px}
.ubar i{display:block;height:100%;background:#2563eb}.ubar.neg i{background:#dc2626}
.muted{color:var(--muted)}.small{font-size:11.5px}
details{margin-top:8px}summary{cursor:pointer;font-size:12px;color:var(--muted)}
.kv{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:#3f3f46;margin:6px 0}
a{color:var(--blue)}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
</style></head><body><div class="wrap">
<div class="top"><h1>NUWA BR 仿真控制台</h1>
<span id="pill" class="pill">加载中</span>
<span class="small muted" id="where"></span></div>
<div class="grid">

<section class="card"><h2>仿真控制 <small>start.sh</small></h2>
<div class="fields">
  <div class="field"><label>红方后端</label>
    <select id="sim_backend"><option value="heuristic">heuristic</option>
    <option value="laya">laya</option></select></div>
  <div class="field"><label>运行模式</label>
    <select id="sim_mode"><option value="once">只跑一局</option>
    <option value="loop">持续测试（自动重开）</option></select></div>
  <div class="field"><label>时长 (s)</label>
    <input id="sim_seconds" type="number" value="180" min="20" max="900"></div>
  <div class="field"><label>蓝方 seed（空=随机，会与下方参数折叠）</label>
    <input id="sim_seed" placeholder="如 271301"></div>
  <div class="field"><label>performance min</label>
    <input id="sim_pmin" type="number" step="0.05" value="0.50"></div>
  <div class="field"><label>performance max</label>
    <input id="sim_pmax" type="number" step="0.05" value="1.75"></div>
  <div class="field"><label>attack bias（99=随机）</label>
    <input id="sim_attack" type="number" step="0.05" value="99.0"></div>
  <div class="field"><label>楼梯概率</label>
    <input id="sim_stairs" type="number" step="0.05" value="0.0"></div>
  <div class="field"><label>界面</label>
    <label class="check"><input id="sim_gui" type="checkbox"> Gazebo 3D GUI</label>
  </div>
  <div class="field"><label>日志</label>
    <label class="check"><input id="sim_log" type="checkbox" checked>
    保存日志文件</label></div>
</div>
<div class="actions">
  <button class="primary" onclick="startSim()">启动仿真</button>
  <button class="danger" onclick="stopSim()">停止仿真</button>
  <button class="ghost" onclick="window.open('//'+location.hostname+':8765/','_blank')">
    实时地图</button>
</div>
<div class="status" id="sim_status">—</div>
<div class="metrics" id="sim_metrics"></div>
<pre class="log" id="sim_log_view">（暂无输出）</pre>
</section>

<section class="card"><h2>批量测试 <small>adversarial_batch.py</small></h2>
<div class="fields">
  <div class="field"><label>局数</label>
    <input id="bat_episodes" type="number" value="10" min="1" max="500"></div>
  <div class="field"><label>并行 jobs</label>
    <input id="bat_jobs" type="number" value="1" min="1" max="8"></div>
  <div class="field"><label>起始 seed（会与参数折叠）</label>
    <input id="bat_seed_base" type="number" value="240001"></div>
  <div class="field"><label>seed 列表（可选，会与参数折叠）</label>
    <input id="bat_seeds" placeholder="271301,271302"></div>
  <div class="field"><label>红方后端</label>
    <select id="bat_backend"><option value="heuristic">heuristic</option>
    <option value="laya">laya</option></select></div>
  <div class="field"><label>每局时长 (s)</label>
    <input id="bat_seconds" type="number" value="180" min="20" max="900"></div>
  <div class="field"><label>performance min</label>
    <input id="bat_pmin" type="number" step="0.05" value="0.50"></div>
  <div class="field"><label>performance max</label>
    <input id="bat_pmax" type="number" step="0.05" value="1.75"></div>
  <div class="field"><label>attack bias</label>
    <input id="bat_attack" type="number" step="0.05" value="99.0"></div>
  <div class="field"><label>楼梯概率</label>
    <input id="bat_stairs" type="number" step="0.05" value="0.0"></div>
  <div class="field"><label>批次名（可选）</label>
    <input id="bat_name" placeholder="console_batch_时间戳"></div>
  <div class="field"><label>日志</label>
    <label class="check"><input id="bat_log" type="checkbox" checked>
    保存日志文件</label></div>
</div>
<div class="actions">
  <button class="primary" onclick="startBatch()">开始批量测试</button>
  <button class="danger" onclick="stopBatch()">停止</button>
</div>
<div class="status" id="bat_status">—</div>
<div class="metrics" id="bat_metrics"></div>
<pre class="log" id="bat_log_view">（暂无输出）</pre>
</section>

<section class="card wide"><h2>调试记录 <small>搜索 results/ 下最近的对局</small></h2>
<div class="fields" style="grid-template-columns:2fr 1fr 1fr auto auto">
  <div class="field"><label>关键词（批次 / seed / episode）</label>
    <input id="rec_q" placeholder="如 rounds10 或 271301"></div>
  <div class="field"><label>最近天数（0=全部）</label>
    <input id="rec_days" type="number" value="7" min="0"></div>
  <div class="field"><label>数量上限</label>
    <input id="rec_limit" type="number" value="100" min="1" max="500"></div>
  <div class="field"><label>过滤</label>
    <label class="check"><input id="rec_anom" type="checkbox"> 只看异常</label></div>
  <div class="field"><label>&nbsp;</label>
    <button class="primary" onclick="loadRecords()">搜索</button></div>
</div>
<div class="status" id="rec_status">—</div>
<div class="scroll" style="margin-top:8px"><table>
<thead><tr><th>时间</th><th>批次</th><th>局 / seed</th><th>后端</th>
<th>红 / 蓝</th><th>异常</th><th>时长</th><th></th></tr></thead>
<tbody id="rec_body"><tr><td colspan="8" class="muted">点击“搜索”加载记录</td></tr></tbody>
</table></div>
<div class="small muted" style="margin-top:6px">
2D 回放为只读播放器；需要 Gazebo 3D 复现时使用
<code>bash tools/replay_episode.sh &lt;seed&gt;</code>。</div>
</section>

<section class="card wide"><h2>LAYA 决策面板
<small id="laya_meta">等待决策快照</small></h2>
<div class="actions" style="margin-top:0;margin-bottom:6px">
  <label class="small muted" for="laya_select">查看决策</label>
  <select id="laya_select" onchange="pickLaya(this.value)">
    <option value="latest">实时最新</option></select>
  <span class="small muted" id="laya_hint"></span>
</div>
<div class="kv" id="laya_kv"></div>
<div class="field"><label>当前提示词</label>
  <pre class="prompt" id="laya_prompt">（暂无）</pre></div>
<div class="scroll" style="margin-top:10px"><table>
<thead><tr><th>候选动作</th><th>效用</th><th>权重分项</th></tr></thead>
<tbody id="laya_body"><tr><td colspan="3" class="muted">等待仿真产生决策…</td></tr></tbody>
</table></div>
<details><summary>全部候选（含未进入 pool 的）</summary>
<div class="scroll" style="margin-top:6px"><table>
<thead><tr><th>id</th><th>op</th><th>utility</th><th>权重</th></tr></thead>
<tbody id="laya_all"><tr><td colspan="4" class="muted">—</td></tr></tbody>
</table></div></details>
</section>

</div></div><script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;',
  '>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function numVal(id,def){const v=parseFloat($(id).value);return isNaN(v)?def:v;}
function intVal(id,def){const v=parseInt($(id).value,10);return isNaN(v)?def:v;}
function autoScroll(el){el.scrollTop=el.scrollHeight;}

async function post(path,body){
  const res=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body||{})});
  const data=await res.json().catch(()=>({error:'响应不是 JSON'}));
  if(!res.ok)throw new Error(data.error||('HTTP '+res.status));
  return data;
}
async function getJSON(path){
  const res=await fetch(path);if(!res.ok)throw new Error('HTTP '+res.status);
  return res.json();
}

function simParams(){return {backend:$('sim_backend').value,
  mode:$('sim_mode').value,
  seconds:numVal('sim_seconds',180),seed:$('sim_seed').value.trim(),
  performance_min:numVal('sim_pmin',0.5),
  performance_max:numVal('sim_pmax',1.75),
  attack_bias:$('sim_attack').value.trim()||'99.0',
  stairs_probability:numVal('sim_stairs',0),
  gui:$('sim_gui').checked,log:$('sim_log').checked};}
async function startSim(){
  try{const r=await post('/api/sim/start',simParams());
    $('sim_status').textContent='已启动 pid='+r.pid+
      (r.log?' · 日志 '+r.log:'');setTimeout(refreshSim,800);}
  catch(e){$('sim_status').textContent='启动失败：'+e.message;}
}
async function stopSim(){
  try{await post('/api/sim/stop',{});$('sim_status').textContent='已发送停止';
    setTimeout(refreshSim,800);}catch(e){$('sim_status').textContent='停止失败：'+e.message;}
}
function setPill(text,cls){const p=$('pill');p.textContent=text;p.className='pill '+(cls||'');}
async function refreshSim(){
  try{const s=await getJSON('/api/sim/status');
    if(s.running){setPill('仿真运行中','on');
      $('sim_status').textContent='pid '+(s.pid||'-')+' · 已运行 '+s.uptime+
        ' s · 后端 '+(s.params.backend||'-')+
        ' · 种子 '+(s.params.effective_seed??'-')+
        (s.params.mode==='loop'?' · 持续测试':' · 单局')+
        (s.params.gui?' · GUI':' · 无界面');
    }else if(s.lock_held){setPill('外部实例占用','busy');
      $('sim_status').textContent='检测到 .br_sim.launch.lock 被其他进程占用';
    }else{setPill('空闲','off');
      $('sim_status').textContent='未运行'+(s.exit_code!==null&&s.exit_code!==undefined?
        '（上次退出码 '+s.exit_code+'）':'');}
    if(s.log) $('sim_status').textContent+=' · 日志 '+s.log;
    const live=s.live||{};const m=[];
    const sc=s.scores||{};
    if(sc.red!==null&&sc.red!==undefined||sc.blue!==null&&sc.blue!==undefined){
      m.push('<span>我方 <b>'+(sc.red??'-')+'</b> / 对方 <b>'+
        (sc.blue??'-')+'</b></span>');}
    if(live.t!==undefined)m.push('<span>时间 <b>'+Number(live.t).toFixed(1)+'</b> s</span>');
    if(live.score!==undefined)m.push('<span>估算得分 <b>'+live.score+'</b></span>');
    if(live.br&&live.br.length)m.push('<span>红BR <b>'+
      live.br.slice(0,2).map(v=>Number(v).toFixed(2)).join(', ')+'</b></span>');
    if(live.blue_br&&live.blue_br.length)m.push('<span>蓝BR <b>'+
      live.blue_br.slice(0,2).map(v=>Number(v).toFixed(2)).join(', ')+'</b></span>');
    $('sim_metrics').innerHTML=m.join('');
    const view=$('sim_log_view');
    view.textContent=(s.log_lines||[]).join('\n')||'（暂无输出）';
    autoScroll(view);
  }catch(e){setPill('控制台异常','off');$('sim_status').textContent=e.message;}
}

function batchParams(){return {episodes:intVal('bat_episodes',10),
  jobs:intVal('bat_jobs',1),seed_base:intVal('bat_seed_base',240001),
  seeds:$('bat_seeds').value.trim(),backend:$('bat_backend').value,
  seconds:numVal('bat_seconds',180),
  performance_min:numVal('bat_pmin',0.5),
  performance_max:numVal('bat_pmax',1.75),
  attack_bias:$('bat_attack').value.trim()||'99.0',
  stairs_probability:numVal('bat_stairs',0),
  name:$('bat_name').value.trim(),log:$('bat_log').checked};}
async function startBatch(){
  try{const r=await post('/api/batch/start',batchParams());
    $('bat_status').textContent='已启动 pid='+r.pid+' · 输出 '+r.out;
    setTimeout(refreshBatch,800);}
  catch(e){$('bat_status').textContent='启动失败：'+e.message;}
}
async function stopBatch(){
  try{await post('/api/batch/stop',{});$('bat_status').textContent='已发送停止';
    setTimeout(refreshBatch,800);}catch(e){$('bat_status').textContent='停止失败：'+e.message;}
}
async function refreshBatch(){
  try{const s=await getJSON('/api/batch/status');
    const done=s.progress.length, total=s.params&&s.params.episodes||'-';
    $('bat_status').textContent=(s.running?'运行中 pid '+s.pid:'已结束')+
      ' · 完成 '+done+'/'+total+(s.out?' · '+s.out:'')+
      (s.mean?' · running mean red '+s.mean.red.toFixed(1)+
        ' / 胜率 '+s.mean.red_win.toFixed(1)+'%':'');
    const m=s.summary;const parts=[];
    if(m&&m.red_score)parts.push('<span>红分 mean <b>'+
      Number(m.red_score.mean).toFixed(1)+'</b> (p50 '+m.red_score.p50+')</span>');
    if(m&&m.red_win_rate!==undefined)parts.push('<span>胜率 <b>'+
      (m.red_win_rate*100).toFixed(1)+'%</b></span>');
    if(m&&m.blue_score)parts.push('<span>蓝分 mean <b>'+
      Number(m.blue_score.mean).toFixed(1)+'</b></span>');
    if(m&&m.anomaly_count!==undefined)parts.push('<span>异常局 <b>'+
      m.anomaly_count+'</b></span>');
    if(m&&m.n!==undefined)parts.push('<span>已完成 <b>'+m.n+'</b> 局</span>');
    $('bat_metrics').innerHTML=parts.join('');
    const view=$('bat_log_view');
    view.textContent=(s.log_lines||[]).join('\n')||'（暂无输出）';
    autoScroll(view);
  }catch(e){$('bat_status').textContent=e.message;}
}

let RECORDS={};
async function loadRecords(){
  try{$('rec_status').textContent='搜索中…';
    const q=new URLSearchParams({q:$('rec_q').value.trim(),
      days:String(intVal('rec_days',0)),limit:String(intVal('rec_limit',100)),
      anomaly:$('rec_anom').checked?'1':'0'});
    const data=await getJSON('/api/records?'+q.toString());
    RECORDS={};for(const r of data.records)RECORDS[r.id]=r;
    const body=$('rec_body');
    if(!data.records.length){body.innerHTML=
      '<tr><td colspan="8" class="muted">没有匹配记录</td></tr>';
      $('rec_status').textContent='共 0 条';return;}
    body.innerHTML=data.records.map(r=>{
      const anomalies=(r.anomalies||[]).length?
        '<span class="chip neg">'+esc(r.anomalies.join(','))+'</span>':
        '<span class="muted">—</span>';
      const batchBtn=r.batch?' <button class="ghost" style="min-height:22px;'+
        'padding:0 5px;font-size:11px" onclick="deleteBatch(\''+
        esc(r.batch)+'\')" title="删除整个批次">删批次</button>':'';
      return '<tr><td class="num">'+esc(r.mtime_str)+'</td><td>'+
        esc(r.batch||'根目录')+batchBtn+'</td><td>'+esc(r.episode??'-')+' / '+
        esc(r.seed??'-')+'</td><td>'+esc(r.backend||'-')+'</td><td class="num">'+
        r.red_score+' / '+r.blue_score+'</td><td>'+anomalies+
        '</td><td class="num">'+Number(r.duration||0).toFixed(1)+
        ' s</td><td><button class="ghost" onclick="openReplay(\''+
        r.id+'\')">回放</button> <button class="ghost" onclick="openLog(\''+
        r.id+'\')">日志</button> <button class="danger" onclick="deleteRecord(\''+
        r.id+'\')">删除</button></td></tr>';}).join('');
    $('rec_status').textContent='显示 '+data.records.length+' / 共 '+
      data.total+' 条（'+data.root+'）';
  }catch(e){$('rec_status').textContent='搜索失败：'+e.message;}
}
function openReplay(id){window.open('/replay?episode='+encodeURIComponent(id),'_blank');}
function openLog(id){window.open('/api/record/log?id='+encodeURIComponent(id),'_blank');}
async function deleteRecord(id){
  const r=RECORDS[id]||{};
  const label=(r.batch||'')+' ep '+(r.episode??'-')+' seed '+(r.seed??'-');
  if(!confirm('删除该局记录与日志？\n'+label))return;
  try{await post('/api/records/delete',{id:id});
    $('rec_status').textContent='已删除 '+label;await loadRecords();}
  catch(e){$('rec_status').textContent='删除失败：'+e.message;}
}
async function deleteBatch(name){
  if(!name)return;
  if(!confirm('删除批次 '+name+' 的全部记录与日志？此操作不可恢复。'))return;
  try{await post('/api/records/delete',{batch:name});
    $('rec_status').textContent='已删除批次 '+name;await loadRecords();}
  catch(e){$('rec_status').textContent='删除失败：'+e.message;}
}

function weightsHTML(w){
  if(!w)return '<span class="muted">—</span>';
  const order=[['base','基础'],['eta','路线'],['passage','通道'],
    ['success','成功率'],['urgency','时间压力'],['time_fit','来不及'],
    ['repeat_penalty','重复惩罚']];
  return order.filter(([k])=>w[k]!==undefined&&Number(w[k])!==0)
    .map(([k,label])=>{const v=Number(w[k]);
      return '<span class="chip '+(v>=0?'pos':'neg')+'">'+label+' '+
        (v>0?'+':'')+v.toFixed(1)+'</span>';}).join('')||
    '<span class="muted">无扣分项</span>';
}
function ubar(v,max){
  const pct=max>0?Math.min(100,Math.abs(v)/max*100):0;
  return '<div class="ubar'+(v<0?' neg':'')+'"><i style="width:'+
    pct.toFixed(1)+'%"></i></div>';
}
let lastPrompt='';
let layaSel='latest', layaSig='', layaCache={};
function renderLaya(d,label){
  const pool=d.pool||[];const chosen=d.chosen||{};const picked=d.picked||{};
  const max=Math.max(1,...pool.map(c=>Math.abs(Number(c.utility)||0)));
  $('laya_meta').textContent='后端 '+(d.backend||'-')+' · '+label+
    ' · '+(d.pool_mode==='wide'?
      '宽候选 '+pool.length+'/'+(d.planning_pool||[]).length:'规划优先 '+
      pool.length)+' 候选 · 选中 '+(chosen.op||'-')+
    (picked.confidence!==undefined?' (conf '+Number(picked.confidence).toFixed(2)+')':'');
  const obs=d.obs||{};
  $('laya_kv').innerHTML=[
    ['剩余时间',obs.time_left!==undefined?Number(obs.time_left).toFixed(1)+' s':'-'],
    ['携带',obs.carried||'-'],['得分',obs.score??'-'],
    ['TR 等待',obs.zone&&obs.zone.eta_sec!==undefined?obs.zone.eta_sec+' s':'-'],
    ['交接区可见',obs.zone&&obs.zone.visible?'是':'否'],
    ['保护法',obs.law&&obs.law.satisfied?'满足':'未满足'],
    ['理由',picked.reason||'-'],
  ].map(([k,v])=>'<span>'+esc(k)+' <b>'+esc(v)+'</b></span>').join('');
  if((d.prompt||'')!==lastPrompt){lastPrompt=d.prompt||'';
    $('laya_prompt').textContent=lastPrompt||'（当前后端未生成 LAYA 提示词）';}
  const criteria=d.criteria||{};
  $('laya_body').innerHTML=pool.length?pool.map(c=>{
    const isChosen=c.id===chosen.id;
    return '<tr'+(isChosen?' class="chosen"':'')+'><td><b>'+
      esc(c.op)+'</b> <span class="small muted">'+esc(c.id)+
      (isChosen?' · 已选':'')+'</span>'+
      (c.eta_sec!==undefined?' <span class="chip">eta '+c.eta_sec+
        's</span>':'')+
      (c.success_probability!==undefined?' <span class="chip">成功 '+
        Math.round(c.success_probability*100)+'%</span>':'')+
      (c.law_role&&c.law_role!=='not_needed'?' <span class="chip hl">'+
        esc(c.law_role)+'</span>':'')+
      '<div class="small muted" style="margin-top:3px">'+
      esc(c.description||'')+'</div>'+
      (criteria[c.id]?'<div class="small muted" style="margin-top:2px">'+
        'LLM 看到：'+esc(criteria[c.id])+'</div>':'')+'</td>'+
      '<td class="num" style="min-width:110px"><b>'+
        Number(c.utility).toFixed(1)+'</b>'+ubar(Number(c.utility)||0,max)+
      '</td><td>'+weightsHTML(c.weights)+'</td></tr>';}).join(''):
    '<tr><td colspan="3" class="muted">暂无候选</td></tr>';
  const all=d.all||[];
  $('laya_all').innerHTML=all.length?all.map(c=>'<tr><td>'+esc(c.id)+
    '</td><td>'+esc(c.op)+'</td><td class="num">'+
    Number(c.utility||0).toFixed(1)+'</td><td>'+
    (c.in_pool?'<span class="chip hl">入选</span> ':'')+
    weightsHTML(c.weights)+'</td></tr>').join(''):'<tr><td colspan="4" class="muted">'+
    (d.all?'—':'历史快照不保存全部候选')+'</td></tr>';
}
function updateLayaSelect(recent){
  const sig=(recent||[]).map(r=>r.ts).join(',');
  if(sig===layaSig)return;
  layaSig=sig;
  const sel=$('laya_select');
  const opts=['<option value="latest">实时最新</option>'];
  for(const r of (recent||[]).slice().reverse()){
    const when=r.elapsed!==undefined&&r.elapsed!==null?
      ('第'+Number(r.elapsed).toFixed(1)+'s'):
      new Date(Number(r.ts)*1000).toLocaleTimeString('zh-CN',{hour12:false});
    opts.push('<option value="'+esc(r.ts)+'">'+esc(when+' · '+r.op+' · '+
      r.pool+'候'+(r.prompt_len?' · 提示词':' · 单候选'))+'</option>');
  }
  sel.innerHTML=opts.join('');
  if([...sel.options].some(o=>o.value===layaSel))sel.value=layaSel;
  else{layaSel='latest';sel.value='latest';}
}
async function refreshLaya(){
  try{const s=await getJSON('/api/laya');
    updateLayaSelect(s.recent||[]);
    if(layaSel!=='latest'){
      const rec=layaCache[layaSel];
      if(rec)renderLaya(rec,'历史 '+(rec.obs&&rec.obs.elapsed_sec!==undefined?
        '第'+Number(rec.obs.elapsed_sec).toFixed(1)+'s':
        new Date(Number(rec.ts)*1000).toLocaleTimeString('zh-CN',
          {hour12:false})));
      return;
    }
    if(!s.available){$('laya_meta').textContent='等待决策快照（启动仿真后出现）';
      return;}
    renderLaya(s.data,'快照 '+s.age+' s 前');
  }catch(e){$('laya_meta').textContent='读取失败：'+e.message;}
}
async function pickLaya(val){
  layaSel=val;
  $('laya_hint').textContent=val==='latest'?'':'已固定在历史决策，选择“实时最新”恢复';
  if(val==='latest'||layaCache[val]){refreshLaya();return;}
  try{const r=await getJSON('/api/laya/history?ts='+encodeURIComponent(val));
    if(r.record){layaCache[val]=r.record;refreshLaya();}
    else{$('laya_hint').textContent='该决策已不在历史缓存中';}
  }catch(e){$('laya_hint').textContent='读取历史失败：'+e.message;}
}

$('where').textContent=location.origin;
refreshSim();refreshBatch();refreshLaya();
setInterval(refreshSim,1000);
setInterval(refreshBatch,1500);
setInterval(refreshLaya,1000);
</script></body></html>"""


def _serve_replay_html():
    html = HTML_REPLAY
    html = html.replace(
        "loadCatalog().catch",
        "loadCatalog(new URLSearchParams(location.search).get('episode'))"
        ".catch", 1)
    return html.encode("utf-8")


HTML_REPLAY = replay.HTML


class Handler(BaseHTTPRequestHandler):
    server_version = "nuwa-console/1.0"

    def _send(self, status, body, ctype):
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _text(self, status, text, ctype="text/plain; charset=utf-8"):
        self._send(status, text.encode("utf-8"), ctype)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 1024 * 1024:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            return self._text(200, HTML, "text/html; charset=utf-8")
        if parsed.path == "/api/sim/status":
            return self._json(200, sim_status())
        if parsed.path == "/api/batch/status":
            return self._json(200, batch_status())
        if parsed.path == "/api/laya":
            return self._json(200, laya_status())
        if parsed.path == "/api/laya/history":
            return self._json(200, laya_history(
                query.get("ts", [None])[0]))
        if parsed.path == "/api/records":
            days = 0
            try:
                days = int(query.get("days", ["0"])[0] or 0)
            except ValueError:
                pass
            limit = 200
            try:
                limit = int(query.get("limit", ["200"])[0] or 200)
            except ValueError:
                pass
            return self._json(200, scan_records(
                query.get("q", [""])[0], days,
                query.get("anomaly", ["0"])[0] == "1", limit))
        if parsed.path == "/api/record/log":
            ident = query.get("id", [""])[0]
            status, payload = record_log(ident)
            return self._json(status, payload)
        if parsed.path == "/api/health":
            return self._json(200, {"ok": True, "time": time.time()})
        if parsed.path == "/replay":
            return self._send(200, _serve_replay_html(),
                              "text/html; charset=utf-8")
        if parsed.path == "/api/catalog":
            return self._json(200, catalog_payload())
        if parsed.path == "/data":
            ident = query.get("episode", [""])[0]
            record = replay.EPISODES.get(ident)
            if record is None:
                catalog_payload()
                record = replay.EPISODES.get(ident)
            if record is None:
                return self._json(404, {"error": "episode not found"})
            try:
                return self._json(200, replay._load_episode(record))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                return self._json(422, {"error": str(exc)})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/import":
            return self._handle_import(query)
        body = self._body()
        try:
            if parsed.path == "/api/sim/start":
                status, payload = start_sim(body)
            elif parsed.path == "/api/sim/stop":
                status, payload = stop_sim()
            elif parsed.path == "/api/batch/start":
                status, payload = start_batch(body)
            elif parsed.path == "/api/batch/stop":
                status, payload = stop_batch()
            elif parsed.path == "/api/records/delete":
                status, payload = delete_records(body)
            else:
                status, payload = 404, {"error": "not found"}
        except Exception as exc:  # 控制台不能因单个请求崩溃
            status, payload = 500, {"error": str(exc)}
        return self._json(status, payload)

    def _handle_import(self, query):
        ident = query.get("id", [""])[0]
        kind = query.get("kind", [""])[0]
        if not re.fullmatch(r"import_[A-Za-z0-9_-]{1,80}", ident):
            return self._json(400, {"error": "invalid import id"})
        if kind not in ("poses", "log"):
            return self._json(400, {"error": "invalid kind"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 512 * 1024 * 1024:
            return self._json(413, {"error": "invalid upload size"})
        target_dir = RESULTS / "imports" / ident
        target_dir.mkdir(parents=True, exist_ok=True)
        name = "episode.poses.jsonl" if kind == "poses" else "episode.log"
        target = target_dir / name
        temp = target.with_suffix(target.suffix + ".tmp")
        remaining = length
        with temp.open("wb") as handle:
            while remaining:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                remaining -= len(chunk)
        if remaining:
            try:
                temp.unlink()
            except OSError:
                pass
            return self._json(400, {"error": "short upload"})
        os.replace(temp, target)
        ident_out = ""
        poses = target_dir / "episode.poses.jsonl"
        if poses.exists():
            ident_out = replay._episode_id(poses)
        return self._json(200, {"ok": True, "episode_id": ident_out})

    def log_message(self, *_args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    def stop_server(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop_server)
    signal.signal(signal.SIGTERM, stop_server)
    print("NUWA BR console: http://localhost:%d" % args.port, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
