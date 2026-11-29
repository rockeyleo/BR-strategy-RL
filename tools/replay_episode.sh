#!/usr/bin/env bash
# 一键复现某一局：从该局 result.json 读出蓝方参数，用同一 seed 在 Gazebo(3D GUI) 里重跑。
#
# 用法（容器内）：
#   bash tools/replay_episode.sh 271301              # 按 seed 自动找最新一局
#   bash tools/replay_episode.sh results/rounds10vantage/episodes/ep_009_seed_271301
#   bash tools/replay_episode.sh 271301 --no-gui     # 无界面，纯看日志
#   bash tools/replay_episode.sh 271301 --loop       # 跑完自动开下一局
#   bash tools/replay_episode.sh 271301 --dry-run    # 只打印将执行的命令
#
# 说明：
#   · 仿真记录都在 nuwa_br/results/<批次>/episodes/ep_XXX_seed_YYY/ 下
#     （episode.log / poses.jsonl / result.json），本脚本按 seed 自动定位。
#   · 蓝方强度由 seed 与 performance 区间共同决定，默认 [0.50, 1.75]，
#     与 results/rounds10vantage 这批一致；老批次如果用了别的区间，
#     要用 --perf-min/--perf-max 覆盖，否则蓝方强度会对不上。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TARGET=""
BACKEND="${BACKEND:-heuristic}"
GUI=1
LOOP=0
DRY_RUN=0
PERF_MIN="${BLUE_PERF_MIN:-0.50}"
PERF_MAX="${BLUE_PERF_MAX:-1.75}"
ATTACK_BIAS="${BLUE_ATTACK_BIAS:-99.0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?--backend 需要一个值}"; shift 2 ;;
    --perf-min) PERF_MIN="${2:?--perf-min 需要一个值}"; shift 2 ;;
    --perf-max) PERF_MAX="${2:?--perf-max 需要一个值}"; shift 2 ;;
    --gui) GUI=1; shift ;;
    --no-gui) GUI=0; shift ;;
    --loop) LOOP=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "未知参数：$1" >&2; exit 2 ;;
    *) TARGET="$1"; shift ;;
  esac
done

if [ -z "$TARGET" ]; then
  echo "用法：bash tools/replay_episode.sh <seed | episode目录> [--no-gui] [--loop] [--dry-run]" >&2
  exit 2
fi

# 定位这一局的记录目录
if [ -d "$TARGET" ]; then
  EP_DIR="$(cd "$TARGET" && pwd)"
else
  case "$TARGET" in
    *[!0-9]*) echo "既不是目录也不是 seed：$TARGET" >&2; exit 2 ;;
  esac
  EP_DIR="$(ls -dt results/*/episodes/*_seed_"$TARGET" 2>/dev/null | head -1 || true)"
  if [ -z "$EP_DIR" ]; then
    echo "在 results/*/episodes/ 下找不到 seed=$TARGET 的局。" >&2
    echo "现有记录批次：" >&2
    find results -maxdepth 1 -mindepth 1 -type d 2>/dev/null \
      | sort | sed 's/^/  /' >&2
    exit 1
  fi
  EP_DIR="$(cd "$EP_DIR" && pwd)"
fi

RESULT_JSON="$EP_DIR/result.json"
if [ ! -f "$RESULT_JSON" ]; then
  echo "缺少 $RESULT_JSON：旧格式记录没有蓝方配置，无法精确复现。" >&2
  exit 1
fi

# 读取 seed 与蓝方参数（只读，不修改记录）
read -r SEED STAIRS TRP BRP PLP < <(python3 - "$RESULT_JSON" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    record = json.load(fh)
cfg = record.get("blue_config") or {}
print(record.get("seed", cfg.get("seed")),
      cfg.get("stairs_probability", 0.0),
      cfg.get("tr_performance", "?"),
      cfg.get("br_performance", "?"),
      cfg.get("place_performance", "?"))
PY
)

GUI_ARG=false
[ "$GUI" = 1 ] && GUI_ARG=true

# 开 GUI 时必须走独显：容器里 Mesa 一旦退回 llvmpipe，Gazebo 的 Qt 主线程
# 会超时卡死（窗口无响应）。无界面运行时保持之前的速度取 0。
FORCE_NVIDIA="${NUWA_FORCE_NVIDIA:-$([ "$GUI" = 1 ] && echo 1 || echo 0)}"

echo "复现：$EP_DIR"
echo "  seed=$SEED  backend=$BACKEND  3D GUI=$([ "$GUI" = 1 ] && echo 开 || echo 关)"
echo "  蓝方 performance 区间 [$PERF_MIN, $PERF_MAX]"
echo "  该局记录值 tr=$TRP br=$BRP place=$PLP（重跑时应一致）"

CMD=(bash tools/start.sh "gui:=$GUI_ARG" "backend:=$BACKEND"
     webview:=false replay_web:=false
     "blue_seed:=$SEED" "blue_attack_bias:=$ATTACK_BIAS"
     "blue_performance_min:=$PERF_MIN" "blue_performance_max:=$PERF_MAX"
     "blue_stairs_probability:=$STAIRS")

if [ "$DRY_RUN" = 1 ]; then
  printf '  NUWA_AUTO_RESTART=%s NUWA_FORCE_NVIDIA=%s' \
    "$LOOP" "$FORCE_NVIDIA"
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec env "NUWA_AUTO_RESTART=$LOOP" "NUWA_FORCE_NVIDIA=$FORCE_NVIDIA" \
  "${CMD[@]}"
