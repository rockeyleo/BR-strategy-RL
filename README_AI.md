# BR 决策层 RL 训练 · 服务器部署指南（面向 AI/运维执行）

本文件是**可执行手册**：按顺序执行命令即可在服务器上完成
「环境准备 → 冒烟验收 → 正式训练 → 评估 → 导出 → ROS 决策层上线」。

约定：
- `REPO` = 本仓库根目录（即包含 `src/br_sim` 的目录）。
- 训练只用纯 Python（numpy + torch），**不需要 ROS / Gazebo**。
- ROS/Gazebo 仅在最后一步用 `backend:=value` 跑比赛时使用。
- 所有命令默认在 `REPO` 下执行。

执行规则（给 AI）：
1. 严格按第 4 节验收；任何一项失败先停下，按第 11 节排查，不要直接开长训。
2. 正式训练前确认第 2 节的 `cuda True`；若为 `False`，先向用户确认是否接受 CPU 训练。
3. 长训必须用 `nohup`/`tmux`，并每 10 次更新检查一次 `metrics.jsonl` 的
   `eval_red`，以及 `episodes.jsonl` 里的 `margin` 分布。
4. 不要修改 `decision.py` 的硬优先/安全逻辑；RL 只是候选重排序。
5. 报告中必须给出：训练命令、`eval_*` 最新值、产物路径、未完成项。

---

## 0. 一页速查

```bash
cd "$REPO"
export PYTHONPATH=src/br_sim

# 验收
python3 -m unittest discover -s src/br_sim/test -v
python3 -m br_sim.rl.train --steps 1024 --envs 8 --horizon 60 \
  --rollout 32 --epochs 1 --minibatch 128 --device cpu \
  --out /tmp/smoke/ppo.pt --save-every 0

# 正式训练
python3 -m br_sim.rl.train \
  --steps 20000000 --envs 64 --workers 8 \
  --horizon 180 --rollout 64 --epochs 4 --minibatch 512 \
  --lr 3e-4 --gamma 0.99 --lam 0.95 --hidden 256 \
  --device auto --style league \
  --eval-every 10 --eval-episodes 3 --save-every 20 \
  --out runs/ppo.pt

# 评估 + 导出
python3 -m br_sim.rl.eval --checkpoint runs/best.pt \
  --episodes 5 --horizon 180 --style league --device cpu
python3 -m br_sim.rl.export \
  --checkpoint runs/best.pt --out runs/value_policy.npz

# ROS 上线（需要 ros_gz）
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --packages-select br_sim --symlink-install
source install/setup.bash
export NUWA_BR_ROOT="$REPO"
export GZ_SIM_RESOURCE_PATH="$REPO/src/br_sim/models:$GZ_SIM_RESOURCE_PATH"
ros2 launch br_sim br_sim.launch.py backend:=value \
  model_path:="$REPO/runs/value_policy.npz" value_alpha:=0.5 gui:=false
```

---

## 1. 前置检查

```bash
python3 -V                      # 需要 >= 3.10
nvidia-smi -L 2>/dev/null || true
```

- 有 NVIDIA GPU：强烈建议使用。RTX 5060 级别实测约 2300 steps/s
  （64 envs / 8 workers）；纯 CPU 训练会慢一个数量级以上。
- 无 GPU：可以跑，但请把 `--hidden` 降到 128，并减少 `--envs`。

---

## 2. 安装依赖

```bash
cd "$REPO"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip

# 按服务器 CUDA 版本二选一（示例为 cu124）
pip install torch --index-url https://download.pytorch.org/whl/cu124
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r src/br_sim/requirements-train.txt
```

校验：

```bash
python3 - <<'PY'
import numpy, torch
print("numpy", numpy.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
```

期望：打印版本；GPU 机器 `cuda True`。

---

## 3. 传输代码到服务器

在本地执行（排除构建产物与训练输出）：

```bash
rsync -av \
  --exclude build --exclude install --exclude log \
  --exclude results --exclude runs --exclude __pycache__ \
  ./nuwa_br_rl/ user@server:~/nuwa_br_rl/
```

也可以直接 `git clone`。`runs/` 已在 `.gitignore`，不会提交模型。

---

## 4. 冒烟验收（必须全部通过再开长训）

```bash
cd "$REPO"
export PYTHONPATH=src/br_sim

# 4.1 语法
python3 -m py_compile src/br_sim/br_sim/rl/*.py \
  src/br_sim/br_sim/backends/*.py

# 4.2 回归测试（5 个用例）
python3 -m unittest discover -s src/br_sim/test -v

# 4.3 训练冒烟（CPU 也能在几秒内跑完）
python3 -m br_sim.rl.train --steps 1024 --envs 8 \
  --horizon 60 --rollout 32 --epochs 1 --minibatch 128 \
  --device cpu --out /tmp/smoke/ppo.pt --save-every 0
```

通过标准：
- unittest 输出 `OK`；
- 训练打印至少 1 行 `update ...`，最后 `done steps ...`；
- `/tmp/smoke/ppo.pt` 与 `/tmp/smoke/episodes.jsonl` 存在，后者至少一行。

---

## 5. 正式训练

### 5.1 推荐命令

```bash
cd "$REPO"
export PYTHONPATH=src/br_sim
mkdir -p runs

python3 -m br_sim.rl.train \
  --steps 20000000 \
  --envs 64 --workers 8 \
  --horizon 180 --rollout 64 \
  --epochs 4 --minibatch 512 \
  --lr 3e-4 --gamma 0.99 --lam 0.95 --hidden 256 \
  --device auto --style league \
  --eval-every 10 --eval-episodes 3 --save-every 20 \
  --out runs/ppo.pt
```

### 5.2 参数说明

| 参数 | 含义 | 常用值 |
|---|---|---|
| `--steps` | 环境步数（非 update 数），可能小幅超出 | 20M 起 |
| `--envs` | 并行环境数 | 32 / 64 / 128 |
| `--workers` | 仿真子进程数；`0` 或 `1` = 进程内 | 8 / 16 |
| `--horizon` | 单局仿真时长（秒） | 180 |
| `--rollout` | 每次 PPO 更新的 rollout 长度 | 64 / 128 |
| `--epochs` | PPO 每批数据重复训练轮数 | 3 / 4 |
| `--minibatch` | 小批量大小 | 256 / 512 |
| `--hidden` | MLP 隐层宽度 | 128 / 256 |
| `--device` | `auto` / `cuda` / `cpu` | auto |
| `--style` | `league` 或逗号分隔：`balanced,fast,law,flip,fortress` | league |
| `--eval-every` | 每 N 次更新做贪心评估；0 关闭 | 10 |
| `--eval-episodes` | 每个 profile 的评估局数 | 3 |
| `--save-every` | 每 N 次更新覆盖保存 `--out`；0 只结束时保存 | 20 |
| `--log` | 聚合指标 JSONL；默认 `<out 目录>/metrics.jsonl` | 路径 |
| `--episode-log` | 逐局明细 JSONL；默认 `<out 目录>/episodes.jsonl` | 路径 |
| `--resume` | 从 checkpoint 续训 | 路径 |
| `--config` | JSON 配置，命令行显式参数优先 | 路径 |

### 5.3 用配置文件（可选）

`--config` 的键名是 argparse 的 dest（下划线），例如：

```json
{
  "steps": 20000000,
  "envs": 64,
  "workers": 8,
  "horizon": 180.0,
  "rollout": 64,
  "epochs": 4,
  "minibatch": 512,
  "lr": 0.0003,
  "gamma": 0.99,
  "lam": 0.95,
  "hidden": 256,
  "seed": 1,
  "style": "league",
  "device": "auto",
  "out": "runs/ppo.pt",
  "save_every": 20,
  "eval_every": 10,
  "eval_episodes": 3
}
```

```bash
python3 -m br_sim.rl.train --config config.json
# 命令行仍可覆盖，例如：
python3 -m br_sim.rl.train --config config.json --envs 32
```

### 5.4 后台运行与监控

```bash
nohup python3 -m br_sim.rl.train \
  --config config.json --out runs/ppo.pt \
  > runs/train.log 2>&1 &

tail -f runs/train.log
tail -f runs/metrics.jsonl
tail -f runs/episodes.jsonl
```

`metrics.jsonl` 每行一次更新，关键字段：

| 字段 | 含义 |
|---|---|
| `steps` / `episodes` | 累计环境步数 / 完成局数 |
| `ret` | 最近 50 局平均回报 |
| `win` / `law` / `stone` / `invalid` | 最近 50 局胜率/保护法/送石/非法动作均值 |
| `policy_loss` / `value_loss` / `entropy` | PPO 指标 |
| `steps_per_sec` | 含更新开销的总吞吐 |
| `eval_red` / `eval_blue` / `eval_win` / `eval_law` | 固定种子贪心评估 |

`episodes.jsonl` 每行一局（训练局 `kind="train"`，周期评估局 `kind="eval"`），
用来判断“这一局到底打成什么样”：

| 字段 | 含义 |
|---|---|
| `kind` / `update` / `global_steps` | 来源、所属更新、累计步数 |
| `style` / `seed` | 蓝方 profile、本局种子 |
| `red` / `blue` / `margin` | 红方得分、蓝方得分、分差（正=红方领先） |
| `blue_top` / `blue_stone` | 蓝方塔顶分、蓝方送石分（奖励里只罚这两项） |
| `law` / `stone` / `invalid` | 是否达成保护法、是否送出五色石、非法动作次数 |
| `sim_time` / `steps` | 实际结束时间（秒）、决策步数 |
| `ret` | 本局累计回报 |

输出文件（均在 `--out` 所在目录）：

| 文件 | 内容 |
|---|---|
| `ppo.pt` | 最新权重 + 优化器 + steps/update + 训练参数 |
| `best.pt` | 评估胜率最好的权重（`--eval-every` 开启时） |
| `metrics.jsonl` | 聚合指标日志（每次更新一行） |
| `episodes.jsonl` | 逐局明细日志（每局一行） |
| `run_config.json` | 本次实际参数快照 |

### 5.5 断点续训

```bash
python3 -m br_sim.rl.train \
  --config config.json --steps 40000000 \
  --resume runs/ppo.pt --out runs/ppo.pt
```

说明：续训恢复权重、Adam 状态、steps/update 计数；`--hidden` 会自动采用
checkpoint 里记录的值。RNG 不恢复，续训后数据顺序会与不间断训练不同，属正常。

### 5.6 奖励与惩罚（当前实现）

每步回报（`src/br_sim/br_sim/rl/fast_env.py` 的 `FastEnv.step`）：

```
r = 0.01·Σ本步得分项（按记分表逐项拆开）
  + 0.20·(保护法 0→1)
  + 0.10·(五色石送达 0→1)
  + 0.02·成功取塔基/塔顶 + 0.05·成功取五色石
  + 0.10·(第一次进入 L1)
  − 0.004                       # 每步时间成本
  + 观察信息奖励                 # 单次动作 0.02~0.03，封顶 0.06
  − 0.001 × 低置信目标数         # 单局累计封顶 0.3
  − min(1.0, 0.2 + 0.2×(连续非法次数−1))
终局追加：0.01·(红方总分 + 搬运分 − 蓝方塔顶分 − 蓝方送石分)
```

得分项按记分表（附录 2）拆分，`info["score_events"]` 会逐项返回本步入账：

| 得分动作 | 奖励分值（× 0.01） |
|---|---|
| L1 塔基 / 中段 / 塔顶 | 10+5 / 20+5 / 40 |
| L2 塔基 / 中段 / 塔顶 | 20+5 / 40+5 / 80 |
| 翻顶 | 0（只抢塔顶归属/保护法，Gazebo 实测不计分） |
| 五色石送达 | 250 + 5 搬运 = 255 |

| 项 | 含义 | 备注 |
|---|---|---|
| 红方得分 | 放塔基/中段/塔顶、送石 | 逐项入账，塔基/中段另计 5 分搬运分；翻顶不计分 |
| 蓝方塔顶分 | 蓝方放/翻出来的塔顶 | 只在终局扣，红方可干预 |
| 蓝方送石分 | 蓝方拿到五色石 | 只在终局扣 |
| 蓝方塔基/中段 | 蓝方自建塔体 | **不计奖惩**（BR 无法干预） |
| 保护法 / 送石 | 一次性事件奖励 | 送石主要以 255 分体现 |
| 取料 / 首次进 L1 | 过程奖励 | 引导“先上 L1、从交接区取料” |
| 时间成本 | 每步固定 0.004 | 按步不按秒，长动作只收一次 |
| 观察信息 | 塔顶未知→已知、颜色新增/变化 | 蓝方翻顶被主动看到也算 |
| 低置信惩罚 | 曾观测过但置信度已低于 0.2 的目标 | 从未看过的目标不计，避免常数罚款 |
| 非法动作 | 空抓、错层、超距观察等 | 连续非法逐次加重 0.2→1.0，成功动作后清零 |

注意：
- 因为蓝方塔基/中段不计惩罚，`ret` 会比 `margin` 乐观；判断比赛效果请看
  `episodes.jsonl` 的 `red/blue/margin`。
- 蓝方塔顶/送石只做终局结算，信用分配比逐步惩罚更稀疏，这是刻意选择。
- 若想调整尺度，常量集中在 `fast_env.py` 顶部（`INFO_REWARD_*`、
  `CONF_*`）与 `step()` 末尾。

---

## 6. 评估

```bash
cd "$REPO"
export PYTHONPATH=src/br_sim
python3 -m br_sim.rl.eval \
  --checkpoint runs/best.pt \
  --episodes 5 --horizon 180 \
  --style league --device cpu \
  --log runs/eval_episodes.jsonl
```

每局打印 `style/seed/red/blue/margin/law/stone/invalid/sim_time/steps/ret`，
最后一行是均值；`--log` 可把同样的逐局明细写到 JSONL。
若训练时改过 `--hidden`，评估也要传同样的 `--hidden`（默认 256）。

---

## 7. 导出给 ROS 决策层

```bash
cd "$REPO"
export PYTHONPATH=src/br_sim
python3 -m br_sim.rl.export \
  --checkpoint runs/best.pt \
  --out runs/value_policy.npz
```

产物：
- `runs/value_policy.npz`：纯 numpy 权重，运行时**不需要 torch**；
- `runs/value_policy.npz.json`：维度、hidden、steps、来源 checkpoint。

---

## 8. ROS / Gazebo 上线

> 需要环境里有 `ros_gz`。当前开发容器已安装 `ros-humble-ros-gz`
> （Gazebo Harmonic，`gz sim --versions` 可见），可直接跑。

```bash
cd "$REPO"
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --packages-select br_sim --symlink-install
source install/setup.bash

export NUWA_BR_ROOT="$REPO"
export GZ_SIM_RESOURCE_PATH="$REPO/src/br_sim/models:$GZ_SIM_RESOURCE_PATH"

ros2 launch br_sim br_sim.launch.py \
  backend:=value \
  model_path:="$REPO/runs/value_policy.npz" \
  value_alpha:=0.5 \
  gui:=false
```

参数：

| 参数 | 含义 |
|---|---|
| `backend` | `heuristic`（规则）/ `value`（合法候选中取 Q 最大）/ `laya` |
| `model_path` | 导出的 `.npz`；也可用环境变量 `NUWA_VALUE_WEIGHTS` |
| `value_alpha` | 已弃用：`value` 直接 argmax Q，不再做 utility 混合（保留参数兼容旧命令） |

安全行为：
- 权重缺失、维度不符、obs 字段异常、数值异常 → **自动回退 heuristic**，
  决策日志的 `reason` 会带 `weights missing` / `value error`；
- `decision.py` 只负责合法性/硬规则过滤（如未上 L1 只能上坡、持石必须送），
  `value` 后端在这些候选上直接取 Q 最大，不再按 utility 剪枝或混合；
- 候选池不再限制 top-4/6，全部合法候选都会交给 `value` 排序；
- BR 起步在地面且尚未到过 L1 时，候选池只保留“沿坡道上 L1 交接区”
  （`GOTO_ZONE TRANSFER`），不会再生成观察、放置或等待动作。

---

## 9. 文件地图（改代码前先看这里）

| 路径 | 作用 |
|---|---|
| `src/br_sim/br_sim/rl/fast_env.py` | 快速仿真：信念/真值、合法动作、奖励 |
| `src/br_sim/br_sim/rl/fast_env_const.py` | 塔/区域/时间常数 |
| `src/br_sim/br_sim/rl/actions.py` | 12 种宏动作定义 |
| `src/br_sim/br_sim/rl/blue_adapter.py` | 计时版脚本蓝方（行走+作业耗时） |
| `src/br_sim/br_sim/rl/tr_model.py` | TR 供料时间表 |
| `src/br_sim/br_sim/rl/features.py` | 状态 276 维 / 候选 39 维编码（只用可观测量） |
| `src/br_sim/br_sim/rl/policy.py` | 候选打分网络 `Q(s,a)` + `V(s)` |
| `src/br_sim/br_sim/rl/ppo.py` | GAE + PPO 更新 |
| `src/br_sim/br_sim/rl/train.py` | 训练入口（批量推理、评估、续训、日志） |
| `src/br_sim/br_sim/rl/vec_env.py` | 进程内 / 多进程并行仿真后端 |
| `src/br_sim/br_sim/rl/eval.py` | 贪心评估 |
| `src/br_sim/br_sim/rl/export.py` | checkpoint → numpy `.npz` |
| `src/br_sim/br_sim/rl/bridge.py` | `br.obs/v3` → 训练特征 |
| `src/br_sim/br_sim/backends/value_backend.py` | numpy 前向 + 候选重排序 + 回退 |
| `src/br_sim/br_sim/decision.py` | 决策层；`backend:=value` 接入点 |
| `src/br_sim/br_sim/backends/base.py` | 后端注册 |
| `src/br_sim/test/test_rl_value.py` | 回归测试 |
| `src/br_sim/requirements-train.txt` | 训练依赖 |

---

## 10. 验收清单（交付前逐项确认）

- [ ] `python3 -m unittest discover -s src/br_sim/test -v` → `OK`
- [ ] 冒烟训练生成 `/tmp/smoke/ppo.pt`
- [ ] 正式训练生成 `runs/ppo.pt`、`runs/best.pt`、`runs/metrics.jsonl`、`runs/episodes.jsonl`、`runs/run_config.json`
- [ ] `episodes.jsonl` 中能看到逐局 `red/blue/margin/law/stone/invalid/sim_time`
- [ ] `metrics.jsonl` 中 `eval_red` 随训练上升，`invalid` 下降
- [ ] 导出生成 `value_policy.npz` 与 `.json`
- [ ] 决策节点日志出现 `backend=value` 且无加载错误
- [ ] Gazebo 对局能持续发布指令（需要 `ros_gz`）
- [ ] 对局起步时决策日志只出现 `GOTO_ZONE TRANSFER`（未上 L1 硬规则）
- [ ] 把 `model_path` 指向不存在的文件时，决策仍能跑（回退 heuristic）

---

## 11. 故障排查

| 现象 | 处理 |
|---|---|
| `No module named br_sim` | `export PYTHONPATH=src/br_sim`，并在 `REPO` 下执行 |
| 多进程 worker 启动失败 | 用 `python3 -m br_sim.rl.train`（不要交互式 `python`）；确保 `PYTHONPATH` 被子进程继承 |
| `CUDA out of memory` | 降 `--envs` / `--rollout` / `--minibatch`，或 `--hidden 128` |
| 训练很慢 | 确认 `--device auto` 选中 CUDA；CPU 下把 `--envs` 降到 16 以内 |
| 评估 `red=0` 且一直 `GOTO_VANTAGE` | 训练步数不足或 entropy 过早塌缩；继续训练并观察 `eval_red`，必要时重启一次 |
| `invalid` 偏高 | 属探索期；确认用的是当前代码（top_age/color_age 剪枝），继续训练 |
| 评估/导出报 hidden 不匹配 | 评估传 `--hidden <训练值>`；续训会自动读取 checkpoint 的 hidden |
| `model_path` 不生效 | 确认传的是 `.npz` 而不是 `.pt`；或设置 `NUWA_VALUE_WEIGHTS` |
| `ros2: command not found` | `source /opt/ros/<distro>/setup.bash` |
| `colcon: command not found` | `sudo apt install python3-colcon-common-extensions` |
| ROS 找不到 br_sim | `source install/setup.bash`，必要时重新 `colcon build` |
| `ros_gz` 缺失 | 换到带 Gazebo 的仿真容器/机器执行第 8 步 |

---

## 12. 已知边界

1. 蓝方目前是 `ScriptedBlue` 五档 profile，尚未接入
   `blue_planner.py` 的真实蓝方规划器。
2. 真实 `obs` 不含蓝方比分、TR 下一件物品的精确类型：
   桥接层用 `blue_score=0`、`next_item="none"` 保守填充；
   部署侧由决策层做合法性过滤，`value` 直接取 Q 最大，不做 utility 混合。
3. 快速仿真的速度/时长常数是估计值，尚未用 Gazebo 日志校准；
   校准入口集中在 `fast_env_const.py` 与 `fast_env.duration()`。
4. 当前训练/评估/导出全链路为纯 Python；只有第 8 步需要 ROS。
