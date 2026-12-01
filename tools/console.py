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
sys.path.insert(0, str(ROOT / "src" / "br_sim"))
import replay_server as replay  # noqa: E402
from seed_mix import compose_seed  # noqa: E402
from br_sim.blue_profile import (  # noqa: E402
    PRESETS as BLUE_PRESETS, load_profile as load_blue_profile,
    preset_catalog as blue_preset_catalog,
    profile_summary as blue_profile_summary)

replay.RESULTS_ROOT = RESULTS
replay.LAYOUT = replay._layout_payload()

RUNTIME_LOCK = threading.Lock()
SIM = {"proc": None, "started": 0.0, "params": {}, "cmd": [],
       "log_path": "", "poses_path": "", "recorder": None,
       "lines": deque(maxlen=MAX_LOG_LINES),
       "last_live": None, "finished": False, "exit_code": None}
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


def _serve_log(path):
    """读取控制台保存的日志文件，供 UI 直接查看。"""
    if not path:
        return 404, "未启用日志保存：启动时未勾选“保存日志文件”"
    target = Path(path)
    if not target.is_file():
        return 404, "日志文件尚未生成：%s" % path
    try:
        return 200, target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return 500, "读取日志失败：%s" % exc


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
    profile_raw = str(params.get("profile", "") or "").strip() \
        or "balanced_L2"
    try:
        blue_profile, profile_key = load_blue_profile(profile_raw)
    except ValueError as exc:
        return 400, str(exc)
    # 蓝方参数并入种子：同一输入 seed 下改动任一参数都会得到不同种子。
    effective_seed = compose_seed(
        base_seed, perf_min, perf_max, attack, stairs, profile_key)
    log_on = bool(params.get("log", True))

    CONSOLE_DIR.mkdir(parents=True, exist_ok=True)
    profile_path = CONSOLE_DIR / "blue_profile.json"
    try:
        profile_path.write_text(json.dumps(
            blue_profile, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        return 500, "写入蓝方 profile 失败：%s" % exc
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = CONSOLE_DIR / ("sim_%s.log" % stamp) if log_on else None
    poses_path = CONSOLE_DIR / ("sim_%s.poses.jsonl" % stamp) \
        if log_on else None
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
        "blue_profile_file:=%s" % profile_path,
        "horizon:=%s" % seconds,
    ]
    env = os.environ.copy()
    env.update({
        "NUWA_BR_ROOT": str(ROOT),
        "NUWA_AUTO_RESTART": "1" if mode == "loop" else "0",
        "NUWA_EPISODE_SECONDS": str(seconds),
        "NUWA_FORCE_NVIDIA": "1" if gui else "0",
        "NUWA_DECISION_SNAPSHOT": str(SNAPSHOT),
        "ROS_LOCALHOST_ONLY": "1",
        "GZ_PARTITION": "nuwa_console_%s" % stamp,
        "IGN_PARTITION": "nuwa_console_%s" % stamp,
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

    recorder = None
    if mode == "once" and poses_path is not None:
        rec_cmd = (
            "sleep 3; source %s/tools/env.sh >/dev/null 2>&1 && "
            "PYTHONPATH=%s/src/br_sim:$PYTHONPATH python3 "
            "%s/tools/replay_recorder.py --out %s --seconds %s"
            % (ROOT, ROOT, ROOT, poses_path,
               max(seconds * 3.0 + 60.0, seconds + 120.0)))
        try:
            recorder = subprocess.Popen(
                ["bash", "-lc", rec_cmd], cwd=str(ROOT), env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                start_new_session=True)
        except OSError:
            recorder = None

    with RUNTIME_LOCK:
        SIM["lines"].clear()
        SIM.update({
            "proc": proc, "started": time.time(), "cmd": cmd,
            "log_path": str(log_path or ""),
            "poses_path": str(poses_path or ""),
            "recorder": recorder,
            "last_live": None, "finished": False, "exit_code": None,
            "params": {
                "gui": gui, "backend": backend, "seconds": seconds,
                "mode": mode,
                "seed": str(base_seed), "base_seed": base_seed,
                "effective_seed": effective_seed,
                "performance_min": perf_min,
                "performance_max": perf_max, "attack_bias": attack,
                "stairs_probability": stairs, "log": log_on,
                "profile": blue_profile["name"],
                "profile_key": profile_key,
                "profile_path": str(profile_path),
            },
        })
    threading.Thread(target=_pump, args=(proc, SIM["lines"], log_handle),
                     daemon=True).start()
    if mode == "once":
        threading.Thread(target=_once_watchdog,
                         args=(proc, seconds, SIM["started"]),
                         daemon=True).start()
    return 200, {"ok": True, "pid": proc.pid,
                 "log": str(log_path or ""), "poses": str(poses_path or ""),
                 "cmd": cmd}


def _latest_sim_time():
    """从蓝方日志里取最新仿真时间；比看 8765 的 /state 更可靠。"""
    with RUNTIME_LOCK:
        lines = list(SIM["lines"])
    for line in reversed(lines):
        if "BLUE_EVENT " in line:
            raw = line.split("BLUE_EVENT ", 1)[1]
        elif "BLUE_PLAN " in line:
            raw = line.split("BLUE_PLAN ", 1)[1]
        else:
            continue
        try:
            payload = json.loads(raw)
        except (ValueError, json.JSONDecodeError):
            continue
        value = payload.get("sim_t", payload.get("t"))
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _saw_final():
    """蓝方到达 horizon 时会写 kind=final；这是最可靠的本局结束信号。"""
    with RUNTIME_LOCK:
        lines = list(SIM["lines"])
    for line in reversed(lines):
        if "BLUE_EVENT " not in line:
            continue
        try:
            payload = json.loads(line.split("BLUE_EVENT ", 1)[1])
        except (ValueError, json.JSONDecodeError):
            continue
        if payload.get("kind") == "final":
            return True
    return False


def _once_watchdog(proc, seconds, started_at):
    """单局模式：蓝方写出 kind=final 后立即停止本局。

    仿真可能跑得比墙钟慢，墙钟只作为完全拿不到蓝方日志时的兜底。
    """
    hard_deadline = started_at + max(seconds * 3.0 + 120.0,
                                     seconds + 180.0)
    while _alive(proc) and time.time() < hard_deadline:
        if _saw_final():
            break
        state = _fetch_json("http://127.0.0.1:8765/state", timeout=0.8)
        if state is not None:
            with RUNTIME_LOCK:
                SIM["last_live"] = state
        elif _latest_sim_time() is None \
                and time.time() >= started_at + seconds + 60.0:
            break
        time.sleep(1.0)
    with RUNTIME_LOCK:
        current = SIM["proc"] is proc and SIM["started"] == started_at
    if current:
        if _alive(proc):
            SIM["lines"].append(
                "=== 到达 %s s，控制台自动停止仿真 ===" % seconds)
        stop_sim()


def stop_sim():
    if _alive(BATCH["proc"]):
        return 409, "批量测试正在运行；停止仿真会误杀批量实例，请先停批量测试"
    proc = SIM["proc"]
    exit_code = None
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
    if proc is not None:
        exit_code = proc.poll()
    with RUNTIME_LOCK:
        recorder = SIM["recorder"]
    if recorder is not None and recorder.poll() is None:
        try:
            os.killpg(recorder.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            recorder.wait(timeout=4)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(recorder.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        subprocess.run(["bash", str(TOOLS / "stop.sh")], cwd=str(ROOT),
                       timeout=40, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    with RUNTIME_LOCK:
        poses_path = SIM["poses_path"]
        log_path = SIM["log_path"]
        params = dict(SIM["params"])
        SIM["recorder"] = None
        SIM["finished"] = True
        if exit_code is not None:
            SIM["exit_code"] = exit_code
        SIM["proc"] = None if not _alive(SIM["proc"]) else SIM["proc"]
    if poses_path:
        _write_sim_result(poses_path, log_path, params)
    return 200, {"ok": True}


def _write_sim_result(poses_path, log_path, params):
    """给单局仿真补一份 result.json，让调试记录能显示得分/种子。"""
    if not poses_path:
        return
    target = Path(poses_path).with_name(
        Path(poses_path).name.replace(".poses.jsonl", ".result.json"))
    text = ""
    if log_path:
        try:
            text = Path(log_path).read_text(
                encoding="utf-8", errors="ignore")
        except OSError:
            pass
    lines = text.splitlines() if text else list(SIM["lines"])
    blue_scores = []
    attacks = 0
    last_t = 0.0
    seed = params.get("base_seed", params.get("effective_seed"))
    anomalies = []
    for line in lines:
        payload = None
        if "BLUE_EVENT " in line:
            try:
                payload = json.loads(line.split("BLUE_EVENT ", 1)[1])
            except (ValueError, json.JSONDecodeError):
                pass
            if payload is not None:
                score = payload.get("score")
                if isinstance(score, (int, float)):
                    blue_scores.append(int(score))
                attacks += int(payload.get("kind") == "attack_flip")
                value = payload.get("sim_t")
                if isinstance(value, (int, float)):
                    last_t = max(last_t, float(value))
        elif "BLUE_PLAN " in line:
            try:
                payload = json.loads(line.split("BLUE_PLAN ", 1)[1])
            except (ValueError, json.JSONDecodeError):
                pass
            if payload is not None:
                value = payload.get("t")
                if isinstance(value, (int, float)):
                    last_t = max(last_t, float(value))
        if "Traceback" in line and "KeyboardInterrupt" not in line \
                and "ExternalShutdownException" not in line:
            anomalies.append("runtime_error")
    totals = [int(v) for v in re.findall(r"总分 (\d+)", text)]
    result = {
        "seed": seed,
        "effective_seed": params.get("effective_seed"),
        "backend": params.get("backend"),
        "episode": None,
        "seconds": params.get("seconds"),
        "profile": params.get("profile"),
        "red_score": max(totals) if totals else 0,
        "blue_score": max(blue_scores) if blue_scores else 0,
        "blue_attacks": attacks,
        "duration": round(last_t, 2),
        "anomalies": anomalies,
    }
    try:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    except OSError:
        pass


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


def _parse_json_tail(lines, prefix, limit=24):
    out = []
    for line in lines:
        idx = line.find(prefix)
        if idx < 0:
            continue
        try:
            payload = json.loads(line[idx + len(prefix):])
        except ValueError:
            continue
        if isinstance(payload, dict):
            out.append(payload)
    return out[-limit:]


def sim_status():
    proc = SIM["proc"]
    running = _alive(proc)
    live = _fetch_json("http://127.0.0.1:8765/state") if running else None
    sim_t = _latest_sim_time()
    with RUNTIME_LOCK:
        if live is not None:
            SIM["last_live"] = live
        lines = list(SIM["lines"])
        plans = _parse_json_tail(lines, "BLUE_PLAN ", limit=32)
        configs = _parse_json_tail(lines, "BLUE_CONFIG ", limit=1)
        exit_code = None if running else SIM["exit_code"]
        if not running and exit_code is None and proc is not None:
            exit_code = proc.poll()
        return {
            "running": running,
            "finished": bool(SIM["finished"]
                             or (not running and SIM["params"])),
            "pid": proc.pid if running else None,
            "exit_code": exit_code,
            "started": SIM["started"],
            "uptime": round(time.time() - SIM["started"], 1)
            if SIM["started"] else 0,
            "params": SIM["params"],
            "cmd": SIM["cmd"],
            "log": SIM["log_path"],
            "lock_held": _sim_lock_held(),
            "live": SIM["last_live"],
            "sim_t": sim_t,
            "scores": _latest_scores(lines),
            "blue_plan": plans[-1] if plans else None,
            "blue_plan_history": plans,
            "blue_config": configs[-1] if configs else None,
            "log_lines": lines[-300:],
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
    profile_raw = str(params.get("profile", "") or "").strip() \
        or "balanced_L2"
    try:
        blue_profile, profile_key = load_blue_profile(profile_raw)
    except ValueError as exc:
        return 400, str(exc)
    seed_base = int(_num(params, "seed_base", 240001))
    log_on = bool(params.get("log", True))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = _sanitize_name(params.get("name", "")) or \
        ("console_batch_%s" % stamp)
    out = RESULTS / name
    if out.exists():
        out = RESULTS / ("%s_%s" % (name, stamp))
    out.mkdir(parents=True, exist_ok=True)
    profile_path = out / "blue_profile.json"
    try:
        profile_path.write_text(json.dumps(
            blue_profile, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        return 500, "写入蓝方 profile 失败：%s" % exc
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
        "--blue-profile-file", str(profile_path),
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
                "profile": blue_profile["name"],
                "profile_key": profile_key,
                "profile_path": str(profile_path),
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
        if not result:
            result = _read_json(poses.with_name(
                poses.name.replace(".poses.jsonl", ".result.json"))) or {}
        episode = result.get("episode")
        if episode is None:
            match = re.search(r"ep_(\d+)", relative)
            episode = int(match.group(1)) if match else None
        try:
            extra = poses.with_name(
                poses.name.replace(".poses.jsonl", ".result.json"))
            mtime = poses.stat().st_mtime
            for candidate in (poses.with_name("result.json"), extra):
                if candidate.exists():
                    mtime = max(mtime, candidate.stat().st_mtime)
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


def list_sim_logs(limit=200):
    """列出控制台保存的仿真/批量日志，供“调试记录”页直接打开。"""
    rows = []
    for path in CONSOLE_DIR.glob("sim_*.log"):
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append({
            "name": path.name, "kind": "sim", "size": stat.st_size,
            "has_poses": path.with_name(
                path.name.replace(".log", ".poses.jsonl")).exists(),
            "mtime": stat.st_mtime,
            "mtime_str": datetime.fromtimestamp(stat.st_mtime).strftime(
                "%m-%d %H:%M:%S"),
        })
    for path in RESULTS.glob("*/console.log"):
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append({
            "name": "%s/console.log" % path.parent.name,
            "kind": "batch", "size": stat.st_size,
            "mtime": stat.st_mtime,
            "mtime_str": datetime.fromtimestamp(stat.st_mtime).strftime(
                "%m-%d %H:%M:%S"),
        })
    rows.sort(key=lambda row: row["mtime"], reverse=True)
    return {"logs": rows[:max(1, limit)], "total": len(rows)}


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
    <input id="sim_seconds" type="number" value="180" min="20" max="900"
      title="到达该时长后自动结束本局；控制台会保留终局比分、蓝方计划与日志"></div>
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
  <div class="field"><label>蓝方 profile</label>
    <select id="sim_profile" onchange="updateProfileDesc('sim')">
      <option value="balanced_L2">均衡 L2（balanced_L2）</option>
      <option value="law_racer">抢法流（law_racer）</option>
      <option value="L2_double">L2 双塔（L2_double）</option>
      <option value="sniper">顶塔狙击（sniper）</option>
      <option value="flip_hunter">翻顶猎人（flip_hunter）</option>
      <option value="fortress">堡垒（fortress）</option>
      <option value="endgame_top">终局囤顶（endgame_top）</option>
      <option value="denier">封锁者（denier）</option>
      <option value="custom">自定义 JSON（custom）</option>
    </select></div>
  <div class="field" style="grid-column:span 2"><label>自定义 profile JSON（选 custom 时使用）</label>
    <textarea id="sim_profile_json" rows="3"
      placeholder='{"name":"custom","law":{"anchor":"L2","partner":"L1_PRIV"},"attack":{"flip_rate":0.4}}'></textarea></div>
  <div class="muted" id="sim_profile_desc" style="grid-column:span 2;font-size:12px;line-height:1.6"></div>
  <div class="field"><label>界面</label>
    <label class="check"><input id="sim_gui" type="checkbox"> Gazebo 3D GUI</label>
  </div>
  <div class="field"><label>日志</label>
    <label class="check"><input id="sim_log" type="checkbox" checked
      title="保存完整输出，并以 5 Hz 记录位姿轨迹；结束后可在调试记录中回放">
    保存日志与回放轨迹</label></div>
</div>
<div class="actions">
  <button class="primary" onclick="startSim()">启动仿真</button>
  <button class="danger" onclick="stopSim()">停止仿真</button>
  <button class="ghost" onclick="window.open('/api/sim/log','_blank')">
    日志文件</button>
  <button class="ghost" onclick="window.open('//'+location.hostname+':8765/','_blank')">
    实时地图</button>
</div>
<div class="status" id="sim_status">—</div>
<div class="muted" id="sim_log_path" style="font-size:12px;line-height:1.6"></div>
<div class="metrics" id="sim_metrics"></div>
<div class="kv" id="sim_plan_kv"></div>
<div class="muted" id="sim_profile_live" style="font-size:12px;line-height:1.7;margin-top:6px"></div>
<pre class="log" id="sim_plan_view">（等待蓝方计划…）</pre>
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
  <div class="field"><label>蓝方 profile</label>
    <select id="bat_profile" onchange="updateProfileDesc('bat')">
      <option value="balanced_L2">均衡 L2（balanced_L2）</option>
      <option value="law_racer">抢法流（law_racer）</option>
      <option value="L2_double">L2 双塔（L2_double）</option>
      <option value="sniper">顶塔狙击（sniper）</option>
      <option value="flip_hunter">翻顶猎人（flip_hunter）</option>
      <option value="fortress">堡垒（fortress）</option>
      <option value="endgame_top">终局囤顶（endgame_top）</option>
      <option value="denier">封锁者（denier）</option>
      <option value="custom">自定义 JSON（custom）</option>
    </select></div>
  <div class="field" style="grid-column:span 2"><label>自定义 profile JSON（选 custom 时使用）</label>
    <textarea id="bat_profile_json" rows="3"
      placeholder='{"name":"custom","law":{"anchor":"L1_PUB"},"attack":{"flip_rate":0.6}}'></textarea></div>
  <div class="muted" id="bat_profile_desc" style="grid-column:span 2;font-size:12px;line-height:1.6"></div>
  <div class="field"><label>批次名（可选）</label>
    <input id="bat_name" placeholder="console_batch_时间戳"></div>
  <div class="field"><label>日志</label>
    <label class="check"><input id="bat_log" type="checkbox" checked
      title="把批量测试的控制台输出写入批次目录下的 console.log">
    保存日志文件</label></div>
</div>
<div class="actions">
  <button class="primary" onclick="startBatch()">开始批量测试</button>
  <button class="danger" onclick="stopBatch()">停止</button>
  <button class="ghost" onclick="window.open('/api/batch/log','_blank')">
    日志文件</button>
</div>
<div class="status" id="bat_status">—</div>
<div class="muted" id="bat_log_path" style="font-size:12px;line-height:1.6"></div>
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
单局仿真勾选“保存日志与回放轨迹”后，结束后会自动出现在上表，可直接回放；
批次测试的每局本来就带位姿轨迹。</div>
<div class="small muted" style="margin-top:6px">
2D 回放为只读播放器；需要 Gazebo 3D 复现时使用
<code>bash tools/replay_episode.sh &lt;seed&gt;</code>。</div>
<details id="rec_log_box" style="margin-top:10px">
<summary class="muted">历史日志（缺少位姿轨迹，不能回放）</summary>
<div class="status" id="rec_log_status">—</div>
<div id="rec_log_list" class="muted" style="font-size:12px;line-height:1.9"></div>
</details>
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
function profileValue(sel,area){
  const name=$(sel).value;
  if(name!=='custom')return name;
  const text=$(area).value.trim();
  return text||'{"name":"custom"}';
}
let PROFILE_CATALOG=[];
async function loadProfileCatalog(){
  try{
    const data=await getJSON('/api/profiles');
    PROFILE_CATALOG=data.profiles||[];
    for(const [selId,areaId] of [['sim_profile','sim_profile_json'],
                                 ['bat_profile','bat_profile_json']]){
      const sel=$(selId);if(!sel)continue;
      const cur=sel.value;
      sel.innerHTML=PROFILE_CATALOG.map(p=>
        '<option value="'+esc(p.key)+'">'+esc(p.label)+'（'+esc(p.key)+'）</option>'
      ).join('');
      if([...sel.options].some(o=>o.value===cur))sel.value=cur;
    }
    updateProfileDesc('sim');updateProfileDesc('bat');
  }catch(e){}
}
function updateProfileDesc(which){
  const sel=$(which==='sim'?'sim_profile':'bat_profile');
  const out=$(which==='sim'?'sim_profile_desc':'bat_profile_desc');
  if(!sel||!out)return;
  const info=PROFILE_CATALOG.find(p=>p.key===sel.value);
  out.textContent=info?info.desc:'';
}
function lawText(v){return {L1_PUB:'L1 公共塔',L1_PRIV:'L1 专属塔',L2:'L2 塔'}[v]||v||'-';}
function topTimingText(v){
  return {early:'尽早封顶',late:'终局封顶',by_owner:'按塔归属封顶'}[v]||v||'-';}
function profileExplain(p){
  if(!p)return '';
  const law=p.law||{},st=p.stone||{},b=p.build||{},top=p.top||{},
        a=p.attack||{},c=p.contest||{},lg=p.logistics||{},sch=p.scheduler||{};
  return [
    '保护法：锚点 '+lawText(law.anchor)+' / 搭档 '+lawText(law.partner)+
      ' / 兜底 '+lawText(law.fallback),
    '石头：延迟 '+(st.delay_min??'-')+'–'+(st.delay_max??'-')+' s，'+
      (st.commit?'到点必抢':'先收尾再抢'),
    '建塔：专属权重 '+b.w_home_private+' / 公共L1 '+b.w_public_l1+
      ' / L2 '+b.w_public_l2+'，同时最多 '+b.max_open+' 座',
    '塔顶：'+topTimingText(top.timing)+'，预留 '+top.reserve+
      ' 座，回抢权重 '+top.reflip,
    '攻击：翻顶率 '+a.flip_rate+'，抢二层 '+a.steal_2layer+
      '，剩余 >'+a.min_remaining+' s 才出手',
    '物流：装载 '+(lg.load_pref>=3?'最多 3 件':'2 件')+
      '，混合容忍 '+lg.mixed_trip+'，缓冲 '+lg.buffer_target+
      ' 件，囤顶 '+lg.top_hoard,
    '调度：重规划 '+sch.replan_period+' s，终局 λ '+sch.lambda_end+
      (c.claim_empty>0?'，抢空位权重 '+c.claim_empty:'')
  ].join(' · ');
}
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
  profile:profileValue('sim_profile','sim_profile_json'),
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
    if(SIM_WAS_RUNNING&&!s.running) loadRecords();
    SIM_WAS_RUNNING=!!s.running;
    if(s.running){setPill('仿真运行中','on');
      $('sim_status').textContent='pid '+(s.pid||'-')+' · 已运行 '+s.uptime+
        ' s · 后端 '+(s.params.backend||'-')+
        ' · 种子 '+(s.params.effective_seed??'-')+
        ' · profile '+(s.params.profile||'-')+
        (s.params.mode==='loop'?' · 持续测试':' · 单局')+
        (s.params.gui?' · GUI':' · 无界面');
    }else if(s.finished){setPill('本局已结束','off');
      $('sim_status').textContent='本局已结束'+
        (s.params&&s.params.seconds?'（'+s.params.seconds+' s）':'')+
        ' · profile '+((s.params&&s.params.profile)||'-')+
        (s.exit_code!==null&&s.exit_code!==undefined?
          ' · 退出码 '+s.exit_code:'');
    }else if(s.lock_held){setPill('外部实例占用','busy');
      $('sim_status').textContent='检测到 .br_sim.launch.lock 被其他进程占用';
    }else{setPill('空闲','off');
      $('sim_status').textContent='未运行'+(s.exit_code!==null&&s.exit_code!==undefined?
        '（上次退出码 '+s.exit_code+'）':'');}
    if(s.log) $('sim_status').textContent+=' · 日志 '+s.log;
    if(s.params&&s.params.log===false){
      $('sim_log_path').textContent='本次启动未勾选“保存日志文件”';
    }else if(s.log){
      $('sim_log_path').innerHTML='日志文件：<code>'+esc(s.log)+'</code>'+
        (s.finished?'（已保存）':'（写入中）')+
        ' · <a href="/api/sim/log" target="_blank">打开</a>';
    }else{
      $('sim_log_path').textContent='';
    }
    const live=s.live||{};const m=[];
    const sc=s.scores||{};
    if(sc.red!==null&&sc.red!==undefined||sc.blue!==null&&sc.blue!==undefined){
      m.push('<span>我方 <b>'+(sc.red??'-')+'</b> / 对方 <b>'+
        (sc.blue??'-')+'</b></span>');}
    const gameT=(s.finished&&s.params&&s.params.seconds!=null)
      ?Number(s.params.seconds)
      :((s.sim_t!==null&&s.sim_t!==undefined)?s.sim_t:live.t);
    if(gameT!==undefined)m.push('<span>时间 <b>'+Number(gameT).toFixed(1)+'</b> s</span>');
    if(live.score!==undefined)m.push('<span>估算得分 <b>'+live.score+'</b></span>');
    if(live.br&&live.br.length)m.push('<span>红BR <b>'+
      live.br.slice(0,2).map(v=>Number(v).toFixed(2)).join(', ')+'</b></span>');
    if(live.blue_br&&live.blue_br.length)m.push('<span>蓝BR <b>'+
      live.blue_br.slice(0,2).map(v=>Number(v).toFixed(2)).join(', ')+'</b></span>');
    $('sim_metrics').innerHTML=m.join('');
    const p=s.blue_plan;
    if(p){
      const kv=[];
      kv.push('<span>阶段 <b>'+esc(p.phase||'-')+'</b></span>');
      kv.push('<span>动作 <b>'+esc(p.kind||'-')+'</b></span>');
      if(p.target)kv.push('<span>目标 <b>'+esc(p.target)+'</b></span>');
      if(p.need)kv.push('<span>缺层 <b>'+esc(p.need)+'</b></span>');
      if(p.eta!==undefined)kv.push('<span>ETA <b>'+p.eta+'</b> s</span>');
      if(p.staged!==undefined)kv.push('<span>缓冲 <b>'+p.staged+'</b></span>');
      kv.push('<span>保护法 <b>'+(p.law?'已满足':'未满足')+'</b></span>');
      if(p.stone)kv.push('<span>石头 <b>已拿</b></span>');
      if(p.stone_lost)kv.push('<span>石头 <b>对方</b></span>');
      $('sim_plan_kv').innerHTML=kv.join('');
    }
    const cfg=s.blue_config;
    $('sim_profile_live').textContent=(cfg&&cfg.profile)?
      ('实际生效：'+profileExplain(cfg.profile)):'';
    if(s.blue_plan_history&&s.blue_plan_history.length){
      $('sim_plan_view').textContent=s.blue_plan_history.slice(-14).map(x=>
        't='+x.t+'s  '+x.phase+'  '+x.kind+
        (x.target?'  '+x.target:'')+(x.need?'  '+x.need:'')+
        (x.eta!==undefined?'  eta='+x.eta:'')+
        (x.value!==undefined?'  v='+x.value:'')+
        (x.staged!==undefined?'  buf='+x.staged:'')
      ).join('\n');
    }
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
  profile:profileValue('bat_profile','bat_profile_json'),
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
      ' · profile '+((s.params&&s.params.profile)||'-')+
      ' · 完成 '+done+'/'+total+(s.out?' · '+s.out:'')+
      (s.mean?' · running mean red '+s.mean.red.toFixed(1)+
        ' / 胜率 '+s.mean.red_win.toFixed(1)+'%':'');
    if(s.log){
      $('bat_log_path').innerHTML='日志文件：<code>'+esc(s.log)+'</code> · '+
        '<a href="/api/batch/log" target="_blank">打开</a>';
    }else{
      $('bat_log_path').textContent='';
    }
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
let SIM_WAS_RUNNING=false;
async function loadSimLogs(){
  try{
    const d=await getJSON('/api/logs?limit=500');
    const legacy=d.logs.filter(l=>!l.has_poses);
    const box=$('rec_log_box'), list=$('rec_log_list');
    if(!legacy.length){box.style.display='none';list.textContent='';return;}
    box.style.display='';
    $('rec_log_status').textContent='共 '+legacy.length+
      ' 个历史日志（无位姿轨迹，不能回放）';
    list.innerHTML=legacy.map(l=>
      '<a href="/api/log?name='+encodeURIComponent(l.name)+
      '" target="_blank">'+esc(l.name)+'</a> '+
      '<span class="muted">'+esc(l.mtime_str)+' · '+
      (l.size/1024).toFixed(1)+' KB</span>'
    ).join('<br>');
  }catch(e){$('rec_log_status').textContent='日志列表加载失败：'+e.message;}
}
async function loadRecords(){
  loadSimLogs();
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
loadProfileCatalog();
loadSimLogs();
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
        if parsed.path == "/api/sim/log":
            status, text = _serve_log(SIM["log_path"])
            return self._text(status, text)
        if parsed.path == "/api/batch/log":
            status, text = _serve_log(BATCH["log_path"])
            return self._text(status, text)
        if parsed.path == "/api/logs":
            try:
                limit = int(query.get("limit", ["200"])[0] or 200)
            except ValueError:
                limit = 200
            return self._json(200, list_sim_logs(limit))
        if parsed.path == "/api/log":
            name = query.get("name", [""])[0]
            if not re.fullmatch(
                    r"(?:sim_[0-9_]+\.log|[A-Za-z0-9_.-]+/console\.log)",
                    name):
                return self._text(404, "无效的日志文件名")
            target = (CONSOLE_DIR / name) if name.startswith("sim_") \
                else (RESULTS / name)
            try:
                target.resolve().relative_to(RESULTS.resolve())
            except ValueError:
                return self._text(404, "无效的日志路径")
            status, text = _serve_log(str(target))
            return self._text(status, text)
        if parsed.path == "/api/profiles":
            return self._json(200, {"profiles": blue_preset_catalog()})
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
