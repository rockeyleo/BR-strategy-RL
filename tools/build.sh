#!/usr/bin/env bash
# 生成世界并编译 br_sim
set -e
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
/usr/bin/python3 src/br_sim/br_sim/arena.py --out src/br_sim/worlds/br_arena.sdf
source /opt/ros/humble/setup.bash
if [ -f /opt/ros_gz_ws/install/setup.bash ]; then
  source /opt/ros_gz_ws/install/setup.bash
fi
PYTHONNOUSERSITE=1 colcon build --symlink-install --packages-select br_sim
echo "完成：source $ROOT/tools/env.sh"
