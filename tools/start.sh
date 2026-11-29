#!/usr/bin/env bash
# 启动 BR 仿真：bash tools/start.sh [gui:=false] [backend:=laya]
set -e
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
WORLD="$ROOT/src/br_sim/worlds/br_arena.sdf"
if [ ! -f "$WORLD" ] || [ src/br_sim/br_sim/arena.py -nt "$WORLD" ] \
    || [ src/br_sim/br_sim/layout.py -nt "$WORLD" ] \
    || [ src/br_sim/models/br_bot/model.sdf -nt "$WORLD" ]; then
  TMP_WORLD=$(mktemp "$WORLD.tmp.XXXXXX")
  /usr/bin/python3 src/br_sim/br_sim/arena.py --out "$TMP_WORLD" >/dev/null
  mv "$TMP_WORLD" "$WORLD"
fi
# 同一 world 名只能有一个 gz 服务端，否则 set_pose 会被另一个实例抢走
bash "$ROOT/tools/stop.sh" >/dev/null 2>&1 || true
source "$ROOT/tools/env.sh"

# 开发态直接使用源码 launch/world/model，避免安装目录里的旧 SDF 造成
# “源码改了但 GUI 仍显示旧场地”。Python 节点仍由 colcon 安装入口启动。
exec 9>"$ROOT/.br_sim.launch.lock"
flock -n 9 || {
  echo "已有 nuwa_br 实例在运行" >&2
  exit 1
}

AUTO_RESTART="${NUWA_AUTO_RESTART:-1}"
EPISODE_SECONDS="${NUWA_EPISODE_SECONDS:-180}"
if [ "$AUTO_RESTART" != "1" ]; then
  exec ros2 launch "$ROOT/src/br_sim/launch/br_sim.launch.py" "$@"
fi

WEB_PORT=8765
WEB_ENABLED=1
for arg in "$@"; do
  case "$arg" in
    webview_port:=*) WEB_PORT="${arg#webview_port:=}" ;;
    webview:=false) WEB_ENABLED=0 ;;
  esac
done

LAUNCH_PID=
stopping=0
stop_episode() {
  if [ "$stopping" = "1" ]; then
    return 0
  fi
  stopping=1
  if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    kill -INT "$LAUNCH_PID" 2>/dev/null || true
  fi
  for _ in $(seq 1 20); do
    if [ -z "$LAUNCH_PID" ] \
        || ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      break
    fi
    sleep 0.2
  done
  bash "$ROOT/tools/stop.sh" >/dev/null 2>&1 || true
  wait "$LAUNCH_PID" 2>/dev/null || true
}
trap 'stop_episode; exit 130' INT TERM

round=0
while true; do
  round=$((round + 1))
  echo "=== nuwa_br episode $round (${EPISODE_SECONDS}s) ==="
  ros2 launch "$ROOT/src/br_sim/launch/br_sim.launch.py" "$@" &
  LAUNCH_PID=$!
  episode_t0=$(date +%s)
  while kill -0 "$LAUNCH_PID" 2>/dev/null; do
    sim_t=0
    if [ "$WEB_ENABLED" = "1" ]; then
      sim_t=$(curl -fsS "http://localhost:${WEB_PORT}/state" 2>/dev/null \
        | /usr/bin/python3 -c \
          'import json,sys; print(float(json.load(sys.stdin).get("t", 0.0)))' \
        2>/dev/null || echo 0)
    fi
    wall_t=$(( $(date +%s) - episode_t0 ))
    if /usr/bin/python3 -c \
        "import sys; raise SystemExit(0 if float('${sim_t}') >= float('${EPISODE_SECONDS}') else 1)" \
        2>/dev/null; then
      echo "=== episode $round finished at ${EPISODE_SECONDS}s, restarting ==="
      stop_episode
      break
    fi
    # WebUI 关闭时退化为墙钟保护；额外留 8 s 给 Gazebo/节点初始化。
    if [ "$WEB_ENABLED" = "0" ] \
        && [ "$wall_t" -ge $((EPISODE_SECONDS + 8)) ]; then
      echo "=== episode $round wall-clock limit, restarting ==="
      stop_episode
      break
    fi
    sleep 0.5
  done
  stop_episode
  [ "$stopping" = "1" ] && stopping=0
  sleep 1
done
