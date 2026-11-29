#!/usr/bin/env bash
# 进入 nuwa_br 环境：ROS 2 Humble + ros_gz(Harmonic) + 本工作空间
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export NUWA_BR_ROOT="$ROOT"
source /opt/ros/humble/setup.bash
if [ -f /opt/ros_gz_ws/install/setup.bash ]; then
  source /opt/ros_gz_ws/install/setup.bash
elif [ -n "$GZ_WS" ] && [ -f "$GZ_WS/install/setup.bash" ]; then
  source "$GZ_WS/install/setup.bash"
fi
if [ -f "$ROOT/install/setup.bash" ]; then
  source "$ROOT/install/setup.bash"
fi
export GZ_SIM_RESOURCE_PATH="$ROOT/src/br_sim/models:$ROOT/install/br_sim/share/br_sim/models:${GZ_SIM_RESOURCE_PATH:-}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
# 容器内 Mesa 可能把 Gazebo 错分到不可用的 iGPU/iris，再退回 llvmpipe，
# 导致 Qt 主线程超时（GUI 显示 N/A/无响应）。有 NVIDIA GLVND 时显式走独显。
NVIDIA_EGL_JSON=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [ "${NUWA_FORCE_NVIDIA:-1}" = "1" ] \
    && [ "${LIBGL_ALWAYS_SOFTWARE:-0}" != "1" ] \
    && [ -r "$NVIDIA_EGL_JSON" ]; then
  export __NV_PRIME_RENDER_OFFLOAD=1
  export __GLX_VENDOR_LIBRARY_NAME=nvidia
  export __EGL_VENDOR_LIBRARY_FILENAMES="$NVIDIA_EGL_JSON"
fi
unset QT_XCB_GL_INTEGRATION
