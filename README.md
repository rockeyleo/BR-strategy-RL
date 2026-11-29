# nuwa_br —— “女娲补天” BR/TR Gazebo 仿真

第二十六届全国大学生机器人大赛“女娲补天”项目的仿真环境：**决策层与模型/执行层解耦**，
BR（建筑机器人）由可替换的决策后端驱动，TR（搬运机器人）为脚本化角色，两者**零通信**。

---

## 1. 分层架构

```
┌──────────────────────────────┐
│ 决策层  decision (2 s 一次)   │  /br/cmd   抽象指令：PICK / PLACE_TOWER /
│ 后端：heuristic | laya | rl   │             DELIVER_STONE / OBSERVE_TOP /
│                               │             FLIP_TOP / GOTO_ZONE / HOLD
└──────────────▲───────────────┘
               │ /br/obs（语义观测，无坐标）
┌──────────────┴───────────────┐
│ 下位机层 llc (2 Hz 观测)      │  移动、路径规划、识别、对齐、虚拟夹爪
│ 地形/道具真值 → 语义化裁剪    │  /br/penalty  /br/progress
└──────────────▲───────────────┘
               │ /sim/desired_pose（25 Hz）
┌──────────────┴───────────────┐
│ 单写者 writer (60 Hz)         │  一次 set_pose_vector 批量搬运所有实体
└──────────────▲───────────────┘
               │ gz Transport
┌──────────────┴───────────────┐        ┌──────────────────────────┐
│ Gazebo Harmonic (gz-sim 8)    │◀──────│ TR 脚本 tr_actor (25 Hz)  │
│ 场地 / 道具 / 物理            │        │ 只订阅 /tr/operator       │
└──────────────────────────────┘        └──────────────────────────┘
```

设计约束：

- **决策层不做**移动、路径规划、识别、细对齐、夹取——只从合法候选里选一个；
- **BR 只拿到允许的信息**：语义化观测（层级、塔的块序列、传递区可见物、保护法、剩余时间、
  各动作 ETA、惩罚账本），不含世界坐标；
- **TR 与 BR 零通信**：TR 节点不订阅任何 `/br/*`，BR 不订阅任何 `/tr/*`；
  两者只通过 Gazebo 世界（各自“看”同一批塔/物块）间接对齐；
- **单写者**：所有机器人只发期望位姿，由 `writer` 统一写 gz，避免多进程抢 `set_pose`。

---

## 2. 场地与规则映射

| 项目 | 数值 |
|---|---|
| 场地 | 11000 × 11000 mm，围栏顶面 +80 mm |
| L1 平台 | 6000 × 6000 mm，台面 z = 0.60 m |
| L2 平台 | 3000 × 3000 mm，台面 z = 0.90 m（中心柱 r = 0.25 m） |
| 坡道 | 红蓝各一条，3500 × 1000 × 600 mm，位于各自 L1 外侧，**北低南高** |
| 台阶 | 红蓝各一条 1 m 宽三级阶梯，位于各自交接平台南沿，与坡道并排 |
| 传递区 | 红蓝各一个 1000 × 1000 mm 抬升平台，位于坡道与阶梯之间 |
| 隔板 | 30 mm 厚 / 50 mm 高，公共区处断开 |
| 建塔处 | 10 × 500×500 mm：L2 四角 (±1.25, ±1.25)、L1 四角 (±2.75, ±2.75)、L1 南北公共 (0, ±2.75) |
| 公共区 | 2 × 1000×750 mm，贴 L1 南北边 |
| 红队储存区 | 2000 × 1000 mm，西北角 (-5.5, 4.5)–(-3.5, 5.5)，20 个塔基/中段 |
| 蓝队储存区 | 2000 × 1000 mm，东北角 (3.5, 4.5)–(5.5, 5.5)，20 个塔基/中段 |
| 五色石基座 | (0, 4.10)，交付点为 L2 中央基座 (0, 0) |

坐标系：+x 东、+y 北、原点场地中心；红队 = 西半场（x < 0）。

规则要点（已实现）：

- TR 固定开局顺序：2 个塔基/中段 → 2 个塔基/中段 → 天空块 → 天空块 →
  等待保护法满足 → 五色石；完成递球后按
  塔基/中段 → 天空块 → 塔基/中段 → 天空块循环补料；
- TR 只在地面、坡道和自己一侧的传递区运行；车体不进入 L1/L2，也不越过中线；
- 储存区的塔基/中段优先从同一列一次取上下两块；塔顶按 5×5 棋盘、
  中心空置的规则摆放，放上塔时只有红面朝上才计为全塔；
- 球必须**由 TR 直接递到 BR 夹爪前**，不落地；
- 红 TR 和双方 BR 走坡道；蓝 TR 每个种子按
  `blue_stairs_probability` 决定是否具备台阶通行能力，规划时显式选择
  坡道或台阶，并在台阶段停车头方向；
- BR 用自身机构从 **L2 西沿**自举上 L2；L2 四角都是塔位，南/北向进入净空不足；
- BR 的 L2 自举严格正向：接近 LIFT_LO 时对齐 `+x`，升降全过程保持
  `yaw=0` 和固定 y 坐标，抵达目标层后才允许转向；
- 塔基 + 中段**成对拿、成对放**（空塔一次叠两层）；
- BR 与 TR 都从各自车头一面夹持；车体按 0.36 m 外接半径 + 4 cm 安全余量
  规划，载物逐帧检查旋转包围盒，检测到接触会中止路径并记 `carry_contact`；
- BR/TR 按全向轮底盘建模，平层路段同时平移和自旋；坡道段锁定朝向。
  塔块释放时平滑对齐到最近的四分之一转方向，保持横平竖直；
- 路径 A* 只把固定结构和比赛用品作为硬障碍。移动机器人使用统一优先级
  在每一步局部让行，避免对手暂时经过走廊时把路线误判为“无可达路径”；
- BR 放完料后若交接区不可见会主动返回；已在交接站位但没有眼前任务时
  使用 `SCAN` 左右扫动云台，不会无意义地原地等待；
- Gazebo 中的半透明青色圆锥实时显示 BR 的 120° 彩色相机朝向；
- 塔顶扫描优先级为 `0.68 × 信息年龄压力 + 0.32 × 距离压力`；相机距离内
  使用不移动车体的 `LOOK_AT_TOP`，超出距离才用 `OBSERVE_TOP` 前往塔位；
- BR 放置和翻块前会进入横线或竖线上的轴对齐工位；五色石从中央基座西侧
  朝东递交；
- 五色石使用最后可见位置、消失时长和 TR 持球关系估计归属；未取球却在
  交接点消失时输出 `suspected_opponent_taken`、概率和证据；
- 对手私有塔和对面公共塔可进入主动翻块候选。越接近终局 WTA 紧迫度越高，
  候选同时输出成功率、得分/破坏价值和期望得分；
- 放置必须站到充分近（L1 ≤ 1.15 m、L2 ≤ 0.95 m，层差 ≤ 0.20 m），否则拒绝并记 `place_far`；
- 一局 180 s，结束后完全重启仿真。

---

## 3. 目录

```
nuwa_br/
├── src/br_sim/
│   ├── br_sim/
│   │   ├── arena.py        场地/道具/TR 模型 → 生成 br_arena.sdf
│   │   ├── layout.py       全部坐标常量（塔、坡道、传递区、储存区…）
│   │   ├── motion.py       分层栅格 A*（禁锐角、动态障碍）、坡道/自举点
│   │   ├── llc.py          下位机层：观测、指令执行、取放、惩罚
│   │   ├── decision.py     决策层：候选生成、效用、ETA、下发指令
│   │   ├── tr_actor.py     脚本化 TR（车头取料、让行、递球）
│   │   ├── writer.py       位姿单写者（60 Hz）
│   │   ├── gzutil.py       gz Transport 封装（位姿订阅/批量 set_pose）
│   │   └── backends/       heuristic / laya / rl
│   ├── launch/br_sim.launch.py
│   ├── worlds/br_arena.sdf  （由 arena.py 生成）
│   └── models/br_bot/
├── tools/
│   ├── build.sh / start.sh / stop.sh / env.sh
│   ├── practice.py         连续训练 + 一致性统计
│   ├── plot.py             俯视/等轴测/得分图（SVG+PNG）
│   ├── anim.py             轨迹动画 GIF + 关键帧
│   ├── webview.py          网页实时监控（默认 8765）
│   └── replay_server.py    统一回放目录、导入和播放器（默认 8767）
└── results/                日志、位姿、图、consistency.json
```

---

## 4. 快速开始

依赖：ROS 2 Humble、Gazebo Harmonic（gz-sim 8）、`ros_gz`、Python 3.10。

```bash
cd /home/closure/dev/ROS2/nuwa_br
bash tools/build.sh                 # colcon build
bash tools/start.sh                 # 有界面
bash tools/start.sh gui:=false      # 无界面（WebUI 仍启动）
bash tools/start.sh backend:=laya   # 换决策后端
bash tools/start.sh webview:=false  # 不启动网页监控
bash tools/stop.sh                  # 全部停止
```

`tools/start.sh` 默认以仿真时间计时：每轮 180 s 后关闭 Gazebo、节点和 WebUI，
再自动启动下一轮。可用 `NUWA_EPISODE_SECONDS=...` 改轮次长度，
`NUWA_AUTO_RESTART=0` 关闭自动重启。

蓝方对抗默认启用。每局由 `blue_seed` 固定以下随机量：

- TR/BR 运动倍率与放置倍率分别从 `0.60..1.50` 采样；
- 攻击倾向从很弱 `-1` 到很强 `+1`；
- 每次放置从所有合法蓝方/公共塔位中随机选择；
- 满足保护法后，经过 `3..25 s` 随机延迟再争五色石；
- 每次任务间随机插入翻红方塔顶，高攻击倾向且终局阶段更频繁。

快速关闭蓝方可用 `opponent:=none`。100 局种子批量与报告：

```bash
python3 tools/adversarial_batch.py --episodes 100 --seconds 180 --jobs 2
# 报告：results/adversarial/report.md / report.json

# 所有旧回放自动编入同一个目录；选择任意一局播放
python3 tools/replay_server.py --port 8767
# 浏览器打开 http://localhost:8767，也可在同一页面上传任意
# *.poses.jsonl（日志可选）。上传文件集中写入 results/imports/<id>/
```

新批次每局集中保存为
`results/adversarial/episodes/ep_XXX_seed_YYY/{episode.log,poses.jsonl,result.json}`。
旧的扁平实验文件仍被回放中心递归发现，因此不会因目录升级丢失。

历史（蓝方镜像修正前）的种子范围 `1000001..1000100` 结果：红方均分 `239.3`
（p50 `180`，最高 `570`），蓝方均分 `849.2`，红方胜率 `1%`。
该结果仅作为修正前基线；详细异常和关键局记录在
`results/adversarial/report.md`。

launch 参数：`gui`、`backend`、`laya_device`、`lessons_path`、`noise`（感知噪声，
默认 0.02）、`webview`（默认 true）、`webview_port`（默认 8765）、
`replay_web`（默认 true）、`replay_port`（默认 8770）、
`tr_cycle_sec`（TR 单次往返时间先验，默认 20 s，运行时会用“空区→有料”
实测样本自适应校正）。WebUI 地址为
<http://localhost:8765>，统一回放中心为 <http://localhost:8770>。
`top_presence_recheck_sec` 控制“上次相机确认无塔顶”
的施工中塔体多久复检一次，默认取 TR 周期的一半（16 s）。
`blue_stairs_probability` 默认 `0.35`，控制每局蓝 TR 是否具有台阶通行能力。

传感器参数：`existence_fov_deg=170`、`existence_range_m=5.5`、
`color_fov_deg=120`、`color_range_m=2.6`。170° 存在性传感器不识别塔顶；
塔顶存在性和颜色由 120° 相机的独立云台确认，`OBSERVE_TOP` 不再转动车体。
观测包含观察时间、遮挡、短期记忆和周期性存在性复检。
相机对准后必须稳定停留 3 s 才产生新的塔顶识别结果；等待期间若交接区
出现物料或 TR，会提前中断观察。
塔顶颜色复检按区域分级：非公共/私有塔一旦确认颜色即视为不可变；公共 L1
每 7 s 过期、公共 L2 每 18 s 过期，决策层直接消费
`color_recheck_needed` 和 `top_color_recheck_policy`。

---

## 5. 接口

### 观测 `/br/obs`（schema `br.obs/v3`，2 Hz）

```json
{
  "schema": "br.obs/v3",
  "time_left": 142.3,
  "match": {"score": 140, "elapsed_sec": 37.7, "wta_urgency": 0.0},
  "robot": {"level": "L1", "carried": "base", "carried_count": 2, "state": "idle"},
  "towers": [{"id": "L2_SW", "level": "L2", "owner": "public", "visible": true,
              "stack": ["base", "mid"], "state": "building",
              "known_stack": ["base", "mid"], "known_stack_size": 2,
              "top_presence": "absent", "top_color": "unknown",
              "top_color_age_sec": 18.2, "needs_top_check": true,
              "top_check_reason": "periodic_recheck",
              "color_recheck_needed": true,
              "top_color_recheck_policy": "public_l2_slow",
              "range": "near", "eta_sec": 9.4}],
  "zones": {"TRANSFER": {"visible": true, "items": ["base", "top"],
                         "stacks": "2+1", "eta_sec": 6.2}},
  "timing": {"tr_cycle_estimate_sec": 20.0,
             "tr_cycle_prior_sec": 20.0,
             "transfer_last_scan_age_sec": 1.2,
             "estimated_wait_sec": 22.0,
             "observation_window_sec": 20.0},
  "perception": {"existence_fov_deg": 170.0, "existence_range_m": 5.5,
                 "color_fov_deg": 120.0, "color_range_m": 2.6},
  "stone": {"location": "stone_base", "visible": true,
             "last_seen_age_sec": 0.3,
             "suspected_opponent_taken": false,
             "stolen_probability": 0.0, "evidence": "none"},
  "law": {"satisfied": false, "full_towers": 1, "full_public": 1,
          "full_private": 0, "remaining_full_towers": 1,
          "public_requirement_satisfied": true, "public_started": true,
          "public_anchor_id": "L1_P_S", "public_anchor_state": "complete"},
  "penalty": {"total": 1, "by_op": {"pick_empty": 1}}
}
```

### 指令 `/br/cmd`（schema `br.cmd/v1`）

```json
{"op": "PLACE_TOWER", "args": {"tower": "L2_SW", "item": "base"},
 "eta_sec": 11.4, "time_left": 142.3, "confidence": 0.82, "reason": "..."}
```

### 其他话题

| 话题 | 说明 |
|---|---|
| `/sim/desired_pose` | 机器人期望位姿（JSON，含 `set` 一次性绝对位姿） |
| `/br/penalty` | 惩罚事件（`pick_empty`、`place_far`、`place_lost`、`place_occupied`、`br_stall`…） |
| `/br/progress` | 放置/得分进度 |
| `/tr/operator` | 人工输入 `GO` / `HOLD` / `YIELD`（TR 唯一的订阅） |

---

## 6. 决策与打分

- 候选由决策层生成（合法性已在 LLC 侧裁剪：红队 L1 只给西半场 + 公共塔，L2 全公共）；
- 观测额外给出 `home_private`、`home_half_public`、`center_public`、
  `opponent_half` 和对应 `risk`/`risk_penalty`；LAYA 提示词明确要求高估公共区与
  对方半场的碰撞/干扰风险，只有保护法或没有安全本区选择时才考虑高风险塔；
- 效用示例：L2 塔基/中段/顶 = 20/40/80，L1 = 10/20/40；公共塔普通加成 +2、
  顶 +4；保护法只对唯一 `public_anchor` 给一次性 +12，成对上手空塔 +6、
  远 −3、跨层 −8、L2 自举风险 −5；场地区域风险按
  L2 对面半场/L2 本侧公共/L1 中央公共/本方私有分别扣 14/7/8/1；
  同类惩罚每次 −8~−10；
- 剩余时间不足的动作 −30 并在描述中标注；
- ETA 不再只是展示字段：超过 2 s 的预计耗时按每秒钟扣效用，防止舍近求远；
- 交接区已有有效物料时，决策候选会被裁剪为 `PICK`，不会先跑去扫描塔顶；
  空区等待时间按“有料/空区”相变和 TR 周期估计，并输出置信度；
- `HOLD` 是带时长的动作：`{"op":"HOLD","args":{"seconds":6.0}}`；该时长会同时
  进入 LAYA 候选描述和 ETA，下位机等待对应秒数后重新规划；
- 后端只在 top-4 候选里选：`heuristic`（取最大效用）、`laya`（自然语言提示 + 结构化
  `Time budget (JSON)`）、`rl`（占位）。

---

## 7. 训练、可视化与一致性

```bash
# 连续训练（每轮 180 s，完全重启仿真），Ctrl-C 停止
python3 tools/practice.py --episodes 0 --seconds 180 --backend heuristic --noise 0.0

# 单轮/有界面
python3 tools/practice.py --episodes 1 --seconds 180 --gui

# 出图
python3 tools/plot.py --episode 1      # results/ep_01_field.png / _iso.png
python3 tools/anim.py --episode 1      # results/ep_01_anim.gif / _strip.png

# 网页实时监控（默认已由 start.sh 启动；独立 debug 时可手动运行）
python3 tools/webview.py --port 8765
```

`results/consistency.json` 记录每轮得分、放置数、惩罚、是否送达五色石、建塔顺序，
以及均值/极差/标准差和顺序重复率，用于检查多轮一致性。

当前已知：感知噪声可归零，但墙钟推进 + 物理接触仍会造成轮间差异（约 ±150 分）；
彻底对齐需把运动推进改为仿真时间锁步。

---

## 8. 已知限制

- 容器内 Gazebo GUI 需要 GPU/EGL 直通；缺 `iris` 驱动时窗口不可见（可用宿主 NVIDIA EGL 或
  `libgl1-mesa-dri` + 软件渲染尝试）；
- 比赛用品是静态运动学实体，由位姿单写者直接驱动；交接冲突按唯一所有权仲裁，
  不再依赖刚体接触，也不会因双写产生抽搐；
- TR/BR 为运动学搬运，不和方块做真实接触力交互；
- 阶梯、围栏细节尚未完整建模（当前只影响视觉，不影响规则判定）。
