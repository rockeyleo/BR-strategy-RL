# Value 策略 vs Heuristic 基线：同种子 Gazebo A/B（2026-12-02）

## 结论

在相同种子、相同 180 s 时长、同一 Gazebo 世界中，训练后的 value 策略在全部 6 个种子上
均不低于规则基线（heuristic）。每种子 2 局，合计 12 对配对：

- heuristic 均值 **471.7**
- value 均值 **615.8**
- 按种子均值的配对差 **+144.2**（6/6 胜，配对 t≈12.9）
- 12 个单局中 value 无一低于同种子 heuristic

## 口径

| 项 | 值 |
|---|---|
| 权重 | `runs/aligned_v6/value_policy.npz` |
| 导出检查点 | `runs/aligned_v6/best.pt`（第 28,508,160 步） |
| 每局时长 | 180 s 仿真时间 |
| 后端 | `br_sim.launch.py` 启动的真实 Gazebo 仿真（非 FastEnv） |
| 种子 | 410001-410006，同一 `--seed-base` 下 heuristic / value 各跑 1 局 |
| 样本 | 每种子 2 轮，共 12 对（`ab8` 覆盖 6 个种子，`ab7`/`ab9` 各补 3 个） |

单局命令（每局会覆盖 `results/ep_01.log`，跑完需另存）：

```bash
env -u LD_LIBRARY_PATH bash -lc '
  source tools/env.sh && unset LD_LIBRARY_PATH &&
  NUWA_VALUE_WEIGHTS=$PWD/runs/aligned_v6/value_policy.npz \
  /usr/bin/python3 tools/practice.py --episodes 1 --seconds 180 \
    --backend value --seed-base <seed-1>'
```

heuristic 局把 `--backend value` 换成 `--backend heuristic`，且不设 `NUWA_VALUE_WEIGHTS`。

## 每种子结果（局内两局 → 均值）

| 种子 | heuristic | value | 配对差 |
|---|---|---|---|
| 410001 | 460 / 280 → 370 | 510 / 570 → 540 | +170 |
| 410002 | 570 / 540 → 555 | 670 / 670 → 670 | +115 |
| 410003 | 500 / 360 → 430 | 570 / 570 → 570 | +140 |
| 410004 | 540 / 540 → 540 | 600 / 730 → 665 | +125 |
| 410005 | 540 / 540 → 540 | 670 / 670 → 670 | +130 |
| 410006 | 500 / 290 → 395 | 570 / 590 → 580 | +185 |
| **均值** | **471.7** | **615.8** | **+144.2** |

## 有效性校验

逐局检查 value 决策日志（见 `checks.csv`）：

- 每局 `value: argmax` 决策 64-72 条，确认策略在真实推理，而不是空转。
- `weights missing` / `value error` 事件均为 **0**，没有静默退回规则基线。
- `br_stall` 惩罚 **0** 次；HOLD 只出现在“仅 1 个合法候选”的等料场景（TR 供料节奏），
  不构成死循环。
- 所有 value 局均显式加载 `runs/aligned_v6/value_policy.npz`。

## 失分点说明

value 与 heuristic 出现的是同一批执行层问题：`place_occupied → fail:PLACE_TOWER`、
`return_top_fail`、`error:OBSERVE_TOP`。它们来自 LLC 的塔占用/层高缓存与兜底路径，
双方共有，不随策略变化；进一步提分应优先修执行层与 FastEnv/Gazebo 对齐，而不是继续重训。

## 文件

- `pairs.csv`：12 局的种子、后端、得分、放置数与惩罚列表
- `summary.json`：每种子均值与配对统计
- `checks.csv`：value 局推理条数、fallback、stall、HOLD 统计
- `logs/*.txt`：每局 stdout 摘要（原始逐局 ROS 日志较大，未入库）

权重已随仓库提供（`git add -f` 绕过 `.gitignore`）：

- `runs/aligned_v6/value_policy.npz`：运行时推理权重（numpy，无 torch 依赖）
- `runs/aligned_v6/value_policy.npz.json`：导出元数据（维度、步数、来源 checkpoint）
- `runs/aligned_v6/best.pt`：训练最优检查点（可用于续训或重新导出）
- `runs/aligned_v6/run_config.json`：训练配置

`results/` 下的逐局 ROS 日志仍按 `.gitignore` 约定不入库，按上文命令重新生成即可。
