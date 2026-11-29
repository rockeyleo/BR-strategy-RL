#!/usr/bin/env bash
# 只停本工作空间的仿真，避免误杀 gazebo_nuwa 等其他工程。
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATTERN="$ROOT/tools/start.sh|$ROOT/src/br_sim/launch/br_sim.launch.py|$ROOT/install/br_sim/|$ROOT/src/br_sim/worlds/br_arena.sdf|$ROOT/install/br_sim/share/br_sim/worlds/br_arena.sdf|$ROOT/tools/webview.py|$ROOT/tools/replay_server.py|ros_gz_sim create.*br_bot"
declare -A ANCESTORS
ancestor=$$
while [ "$ancestor" -gt 1 ]; do
  ANCESTORS[$ancestor]=1
  ancestor=$(ps -o ppid= -p "$ancestor" 2>/dev/null | tr -d ' ')
  [ -n "$ancestor" ] || break
done

collect_pids() {
  {
    # 调用方可能用绝对路径启动 start.sh；pgrep -f 会把 start.sh 自己也
    # 匹配进来，进而 SIGINT 自己的父进程，形成“停不下来”的自锁。
    # 与下面的 /proc 扫描一样，先剔除当前清理进程的所有祖先。
    for pid in $(pgrep -f "$PATTERN" 2>/dev/null || true); do
      [ -n "${ANCESTORS[$pid]:-}" ] && continue
      echo "$pid"
    done
    # `gz sim` 会继续 fork 出 `gz sim server` / `gz sim gui`，它们的
    # cmdline 里已不再带 world 路径；按工作目录识别这些子进程，避免
    # 只杀父进程后残留服务端，造成下一轮两个同名 world 互相抢位姿。
    # 用一次 ps 取全表再解析：逐个 readlink /proc 在进程很多时会非常慢。
    while read -r pid cmd; do
      [ -n "$pid" ] || continue
      # start.sh 会先调用 stop.sh 清理上一轮；绝不能把正在执行清理的
      # start.sh 自身当成上一轮父进程杀掉。
      [ -n "${ANCESTORS[$pid]:-}" ] && continue
      case "$cmd" in
        "gz sim"|"gz sim "*|"bash tools/start.sh"*|"/usr/bin/bash tools/start.sh"*|"$ROOT/tools/start.sh"*)
          ;;
        *) continue ;;
      esac
      [ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" = "$ROOT" ] || continue
      echo "$pid"
    done < <(ps -eo pid=,args= 2>/dev/null)
  } | sort -nu
}

mapfile -t PIDS < <(collect_pids)
[ "${#PIDS[@]}" -gt 0 ] && kill -INT "${PIDS[@]}" 2>/dev/null || true

for _ in $(seq 1 20); do
  mapfile -t PIDS < <(collect_pids)
  [ "${#PIDS[@]}" -eq 0 ] && break
  sleep 0.25
done

# 顽固实例（segfault 后的半死进程）强杀。只杀仍匹配本工程的 PID。
mapfile -t PIDS < <(collect_pids)
[ "${#PIDS[@]}" -gt 0 ] && kill -9 "${PIDS[@]}" 2>/dev/null || true
sleep 0.5
echo "已停止 nuwa_br 相关进程"
