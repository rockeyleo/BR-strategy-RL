#!/usr/bin/env python3
"""BR 决策层：只做“在抽象动作里选一个”。

输入 `/<robot>/obs` 是下位机层裁剪后的语义观测：
    · 没有任何坐标，只有存在性、层级、粗细远近、惩罚计数
    · 转运区只在视野内出现，塔只在同层且可见时出现

输出 `/<robot>/cmd` 是抽象指令：GOTO_ZONE / PICK / PLACE_TOWER /
DELIVER_STONE / OBSERVE_TOP / FLIP_TOP / HOLD。动作合法性、禁止动作、
兜底全部留在本层，
所以换成别的 LLM / RL 时规则不会被绕过。

模型后端只负责在候选里挑一个；候选与打分是本层算的。
"""

import json
import os
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from .backends import build_decision_backend
from .scoring import POINTS
from . import layout as L

DECIDE_PERIOD = 1.0
# value 后端刚被惩罚的动作在候选池里冷却多久（仿真秒）。
VALUE_BLOCK_SEC = 3.0


def next_tier(stack):
    if not stack:
        return "base"
    if len(stack) == 1:
        return "mid"
    if len(stack) == 2:
        return "top"
    return None


def top_observation_age(tower):
    """塔顶观测有多久没更新；从未看过时返回一个大数。"""
    for key in ("top_checked_age_sec", "top_color_age_sec"):
        value = tower.get(key)
        if value is not None:
            return float(value)
    return 999.0


def top_observation_pressure(tower):
    """观测年龄相对该塔复检周期的压力，用于扫描候选的 WTA 效用。"""
    age = top_observation_age(tower)
    if age >= 999.0:
        return 1.0
    interval = float(tower.get("top_color_recheck_sec") or 18.0)
    return max(0.0, min(1.5, age / max(1.0, interval)))


class BrDecision(Node):
    def __init__(self):
        super().__init__("br_decision")
        self.declare_parameter("robot", "br")
        self.declare_parameter("backend", "heuristic")
        self.declare_parameter("decide_period", DECIDE_PERIOD)
        self.declare_parameter("laya_device", "cuda")
        self.declare_parameter("lessons_path", "")
        # 训练好的价值函数权重（`python -m br_sim.rl.export` 产物）。
        # backend:=value 时生效；权重缺失会自动退回规则基线。
        self.declare_parameter(
            "model_path", os.environ.get("NUWA_VALUE_WEIGHTS", ""))
        self.declare_parameter("value_alpha", 0.5)
        # 只用于 Web 控制台调试面板：设置后每次决策写一份 JSON 快照。
        # 默认关闭，不改变决策与仿真行为。
        self.declare_parameter(
            "snapshot_path", os.environ.get("NUWA_DECISION_SNAPSHOT", ""))

        self.robot = self.get_parameter("robot").value
        self.backend = build_decision_backend(
            self.get_parameter("backend").value,
            device=self.get_parameter("laya_device").value,
            lessons_path=self.get_parameter("lessons_path").value,
            weights=self.get_parameter("model_path").value,
            alpha=float(self.get_parameter("value_alpha").value))
        self.period = float(self.get_parameter("decide_period").value)
        self.snapshot_path = str(
            self.get_parameter("snapshot_path").value or "")

        self.obs = None
        self.deciding = False
        self.cmd_id = 0
        self.last_t = 0.0
        self.last_sig = None
        self.last_pen = 0
        self.hold_streak = 0
        # 同一座塔的翻顶冷却：LLC 偶发把红顶误报为蓝顶时，模型会无限
        # 重复“翻红→仍报蓝→再翻”，实测单局 125 次空转。10 s 内不重复。
        self.recent_flip = {}
        # 刚被惩罚过的动作签名 -> 解禁时间。只用于 value 候选池：
        # 该后端按 Q 排序，决策层的 utility 降权对它不生效。
        self.blocked_sigs = {}
        # 刚因 place_occupied 失败的塔 -> 解禁时间。塔的层高缓存可能过期，
        # 同一座塔换一个 item 也是同一个错误，所以按塔冷却而不是按签名。
        self.blocked_towers = {}
        # 放完 L1 塔后优先观察同侧塔顶；过期后仍按观测年龄参与 WTA
        self.pending_scan = None
        self.pending_scan_at = 0.0
        self.last_scan_group = None
        # 首局起步在地面：还没上过 L1 前只允许“上 L1”这一个动作。
        self.ever_l1 = False

        self.create_subscription(String, "/%s/obs" % self.robot,
                                 self._on_obs, 10)
        self.pub = self.create_publisher(String, "/%s/cmd" % self.robot, 10)
        self.create_timer(0.25, self.tick)
        self.get_logger().info("决策层启动：robot=%s backend=%s"
                               % (self.robot, self.backend.name))

    def _on_obs(self, msg):
        try:
            self.obs = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _obs_now(self, obs=None):
        """冷却/节流的计时基准：用 LLC 观测里的仿真时间，缺失时退回墙钟。"""
        obs = self.obs if obs is None else obs
        value = (obs or {}).get("sim_now")
        if value is None:
            return time.monotonic()
        return float(value)

    @staticmethod
    def _cand_sig(cand):
        return (cand.get("op"),
                json.dumps(cand.get("args") or {}, sort_keys=True))

    # ------------------------------------------------------------ 候选
    def _eta(self, op, args, obs):
        """动作预计完成时间（秒），直接采用下位机给出的路线 ETA 再加抓/放耗时。

        ETA 是结构化输入的一部分：剩余时间不够的动作不应该被选中，否则
        模型会在哨响前几秒派一个要跑 20 s 的任务。
        """
        zone = obs["zones"]["TRANSFER"]
        tgt = args.get("tower")
        tower = next((t for t in obs["towers"] if t["id"] == tgt), None)
        if op == "PICK":
            eta = float(zone.get("eta_sec") or 8.0) + 2.0
            if args.get("item") == "stone":
                eta += 1.5
            return round(min(60.0, eta), 1)
        if op == "RETURN_TOP":
            # 开回交接区 + 慢慢把天空块放到地面，时间代价明显更大。
            return round(min(60.0, float(
                zone.get("eta_sec") or 8.0) + 12.0), 1)
        if op == "PLACE_TOWER":
            base = float(tower.get("eta_sec") if tower else 8.0)
            return round(min(60.0, base + 2.0), 1)
        if op == "DELIVER_STONE":
            # 慢速（0.8 m/s）+ 跨层：走到中心基座约 25 s，安放 2 s
            return 27.0
        if op in ("OBSERVE_TOP", "FLIP_TOP"):
            base = float(tower.get("eta_sec") if tower else 8.0)
            extra = 3.5 if op == "OBSERVE_TOP" else 4.0
            if op == "FLIP_TOP" and args.get("carry"):
                # 手里拿着天空块：先暂放、翻完再取回，额外约 5 s。
                extra += 5.0
            return round(min(60.0, base + extra), 1)
        if op == "LOOK_AT_TOP":
            return 3.5
        if op == "HOLD":
            return round(min(15.0, max(
                0.5, float(args.get("seconds", 2.0)))), 1)
        if op == "GOTO_ZONE":
            zname = str(args.get("zone", "TRANSFER")).upper()
            zinfo = (obs.get("zones") or {}).get(zname) or {}
            return round(min(60.0, float(
                zinfo.get("eta_sec") or zone.get("eta_sec") or 8.0)), 1)
        return 2.0

    def candidates(self, obs):
        carried = obs["robot"]["carried"]
        by_tag = (obs.get("penalty") or {}).get("by_op") or {}
        out = []

        def add(op, desc, util, args=None, **meta):
            args = args or {}
            eta = self._eta(op, args, obs)
            match = obs.get("match") or {}
            urgency = float(match.get("wta_urgency", 0.0))
            tower = next(
                (t for t in obs.get("towers", [])
                 if t["id"] == args.get("tower")), None)
            if "success_probability" in meta:
                success = float(meta.pop("success_probability"))
            elif op == "PLACE_TOWER" and tower:
                success = (0.92 if tower["range"] == "near" else 0.84)
                if tower["level"] == "L2":
                    success -= 0.06
            elif op == "PICK":
                success = 0.92 if args.get("item") == "stone" else 0.96
            elif op == "DELIVER_STONE":
                success = 0.90
            elif op == "OBSERVE_TOP":
                success = 0.86
            elif op == "FLIP_TOP":
                success = 0.82
            else:
                success = 1.0
            if "score_value" in meta:
                score_value = float(meta.pop("score_value"))
            elif op == "PLACE_TOWER" and tower:
                score_value = POINTS[tower["level"]][args.get("item", "base")]
            elif op == "PICK":
                score_value = (250.0 if args.get("item") == "stone"
                               else 45.0 if args.get("item") == "top"
                               else 25.0)
            elif op == "DELIVER_STONE":
                score_value = 250.0
            elif op == "FLIP_TOP" and tower:
                score_value = POINTS[tower["level"]]["top"]
            else:
                score_value = 0.0
            passage_cost = (float(tower.get("passage_cost", 0.0))
                            if tower else 0.0)
            base_util = float(util)
            # 距离/路线耗时不能只是一条展示信息。超过 2 s 的部分按秒
            # 直接扣效用，避免为一点塔分舍近求远。
            eta_cost = 1.1 * max(0.0, eta - 2.0)
            util -= eta_cost
            # 穿过已计分塔块附近会增加碰倒既有塔的风险。
            util -= passage_cost
            # 成功率与 WTA 时间压力同时进入效用；元数据也会交给 LAYA。
            success_cost = 10.0 * (1.0 - success)
            util -= success_cost
            urgency_gain = urgency * min(12.0, score_value * 0.035)
            util += urgency_gain
            # 记录效用分项，供 Web 调试面板展示；不参与任何策略判断。
            weights = {
                "base": round(base_util, 2),
                "eta": round(-eta_cost, 2),
                "passage": round(-passage_cost, 2),
                "success": round(-success_cost, 2),
                "urgency": round(urgency_gain, 2),
                "time_fit": 0.0,
                "repeat_penalty": 0.0,
                "total": round(float(util), 2),
            }
            if eta > obs["time_left"] - 1.0:
                # 剩余时间不够完成：仍然给出候选（以免无解），但显著降权，
                # 并把“来不及”写进描述，模型能直接看到。
                util -= 30.0
                weights["time_fit"] = -30.0
                weights["total"] = round(float(util), 2)
                desc += " (does not fit in the remaining %.0f s)" % \
                    obs["time_left"]
            out.append({"id": "c%d" % len(out), "op": op,
                        "description": desc, "utility": float(util),
                        "weights": weights,
                        "args": args, "eta_sec": eta,
                        "success_probability": success,
                        "score_value": score_value,
                        "expected_score_gain": round(
                            success * score_value, 1),
                        "wta_urgency": urgency,
                        "passage_cost": passage_cost,
                        "scored_block_passage_cost": float(
                            tower.get("scored_block_passage_cost", 0.0)
                            if tower else 0.0),
                        "blocking_scored_towers": list(
                            tower.get("blocking_scored_towers", [])
                            if tower else []),
                        **meta})

        # 硬规则：BR 还没上过 L1 时，唯一合法动作是沿坡道上 L1。
        # 起步/重试阶段在地面，任何观察、放置、等待都应该被排除。
        if (str((obs.get("robot") or {}).get("level") or "") == "ground"
                and not self.ever_l1):
            add("GOTO_ZONE",
                "Not on L1 yet. The only legal action is to drive up the "
                "ramp to the L1 transfer stand; do not scan, place or wait.",
                1000.0, {"zone": "TRANSFER"})
            return out

        if carried == "stone":
            add("DELIVER_STONE",
                "Carry the sacred stone to the central pedestal on L2; "
                "this is the 250-point final goal.", 1000.0)
            return out

        if carried in ("base", "mid", "top"):
            demote = 8 * by_tag.get("place_occupied", 0)
            top_place_option = False
            for t in obs["towers"]:
                if (not t.get("placeable", True)
                        or t["state"] == "toppled"):
                    continue
                # 当前视野里没有目标并不等于没有合法目标。曾经确认过的
                # 塔可以靠语义 ID 导航过去；否则例如夹着天空块时，一座
                # 二层塔转到车后就会让 BR 只能无限 HOLD。
                if not t["visible"] and not t.get("observed_before", False):
                    continue
                known_stack = (t["stack"] if t["visible"]
                               else t.get("known_stack", []))
                need = next_tier(known_stack)
                if need is None:
                    continue
                if carried == "top" and need != "top":
                    continue
                if carried != "top" and need == "top":
                    continue
                util = POINTS[t["level"]][need]
                if t["owner"] == "public":
                    util += 2
                if need == "top":
                    util += 4
                if t["level"] == "L2":
                    # 上 L2 要自举，失败=摔块+长时间停机，风险高于账面 3 分
                    util -= 5
                # 红队非法/对面半场的 L1 私有塔已在 LLC 侧裁掉；
                # 决策层只消费语义观测，不再读取塔的世界坐标。
                role = t.get("law_role", "not_needed")
                util += float(t.get("law_marginal_value", 0.0))
                if role == "second_full_candidate":
                    util += 3
                elif (obs["law"].get("public_requirement_satisfied")
                      and t["owner"] == "public"
                      and role != "public_quota_complete"):
                    # 公共区额度已经满足后，其它公共塔不再有保护法收益。
                    util -= 4
                if t["range"] == "far":
                    util -= 3
                if t["level"] != obs["robot"]["level"]:
                    util -= 8          # 跨层要上下坡道，别为了 3 分来回跑
                # LLC 以语义标签给出受攻击/越界风险，不在决策层读取坐标。
                util -= float(t.get("risk_penalty", 0.0))
                if (obs["robot"].get("carried_count", 1) == 2
                        and not known_stack and need == "base"):
                    util += 6          # 手里是一对：空塔一次叠两层，省一趟
                util -= demote
                if need == "top":
                    top_place_option = True
                add("PLACE_TOWER",
                    "Place a %s block on tower %s (%s %s, current stack %s, "
                    "%s, zone %s, risk %s, law role %s, law marginal +%.0f, "
                    "worth %d points, scored-block passage cost %.1f via %s)."
                    % (need, t["id"], t["level"], t["owner"],
                       "/".join(known_stack) or "empty", t["range"],
                       t.get("zone", "unknown"), t.get("risk", "medium"),
                       role, float(t.get("law_marginal_value", 0.0)),
                       POINTS[t["level"]][need],
                       float(t.get("passage_cost", 0.0)),
                       ",".join(t.get("blocking_scored_towers", []))
                       or "none"),
                    util, {"tower": t["id"], "item": need},
                    law_role=role,
                    owner=t["owner"],
                    zone=t.get("zone", "unknown"),
                    law_marginal_value=float(
                        t.get("law_marginal_value", 0.0)))
            # 手里拿着天空块也允许去翻对面已确认的蓝顶：先把块暂放在
            # 作业位后方，翻完再取回，因此耗时明显更长、成功率更低。
            if (carried == "top"
                    and obs["robot"].get("carried_count", 1) == 1):
                timing = obs.get("timing") or {}
                wait = float(timing.get("estimated_wait_sec") or 0.0)
                for t in obs["towers"]:
                    if (t["state"] == "toppled" or t.get("hostile")
                            or not t.get("top_presence_known")
                            or not t.get("top_present")
                            or t.get("top_color") != "blue"
                            or t.get("top_color_stale")
                            or t.get("top_color_age_sec") is None
                            or float(t.get("flip_cooldown_sec", 0.0)) > 0.0
                            or self._obs_now(obs) - self.recent_flip.get(
                                t["id"], 0.0) <= 10.0):
                        continue
                    carry_eta = self._eta(
                        "FLIP_TOP",
                        {"tower": t["id"], "target_color": "red",
                         "carry": True}, obs)
                    if wait < carry_eta:
                        # 暂放 + 翻顶 + 取回要十几秒，TR 马上到就别做。
                        continue
                    add("FLIP_TOP",
                        "Carrying the tower-top block, set it down beside "
                        "tower %s's stand, flip the confirmed blue cap to "
                        "red, then pick the carried block back up. This "
                        "detour costs about %.0f s and fails more often "
                        "than a clean flip; estimated TR wait %.1f s."
                        % (t["id"], carry_eta, wait),
                        52.0,
                        {"tower": t["id"], "target_color": "red",
                         "carry": True},
                        success_probability=0.68,
                        score_value=POINTS[t["level"]]["top"])
            if not out:
                # 手里拿着块，但所有“已知”的塔都满了/不需要这一层。
                # 这不等于场上真的没地方放：BR 的存在性感知只有
                # 170°/5.5 m，站在旧塔位可能根本看不见 L2 和公共塔。
                # 换到观察点重新看清结构，别原地等到终场。
                vantage = (obs.get("zones") or {}).get("VANTAGE") or {}
                return_failed = int(by_tag.get("return_top_fail", 0)) > 0
                if (not vantage.get("at_stand", False)
                        and not return_failed):
                    add("GOTO_ZONE",
                        "Drive to the L1 vantage point to re-acquire the "
                        "structure of the L2 and public towers: no currently "
                        "known tower can accept the carried block, but most "
                        "of the field is outside the 170-degree view here.",
                        10.0, {"zone": "VANTAGE"})
                else:
                    add("HOLD",
                        "Hold the carried block at the vantage point: every "
                        "tower in view is complete or cannot accept this "
                        "tier. Hold for 2.0 s before re-planning.",
                        1.0,
                        {"seconds": 2.0, "interruptible": True})
                    if carried == "top":
                        # 连观察点都找不到能放天空块的塔：把块放回交接区
                        # 腾出夹爪。耗时长、成功率低，失败时块仍在手里。
                        timing = obs.get("timing") or {}
                        add("RETURN_TOP",
                            "No legal tower accepts the carried tower-top "
                            "block. Drive back and set it down beside the "
                            "transfer stand to free the gripper; this is "
                            "slow and often fails (estimated TR wait "
                            "%.1f s)."
                            % float(timing.get("estimated_wait_sec") or 0.0),
                            24.0, {}, success_probability=0.55)
            return out

        zone = obs["zones"]["TRANSFER"]
        items = zone["items"] if zone["visible"] else []
        demote = 10 * by_tag.get("pick_empty", 0)
        # 只要有一座“差一块顶”的塔就可以拿天空块：TR 只保证“2 摞塔基/中段
        # + 2 个天空块”，若非要等两座塔都到 2 层，两个摞位会被天空块占死。
        # 取“天空块”只需要知道有一座已观测的二层塔，不需要此刻能从
        # 交接区直接看见它；否则 BR 一转身就会误以为没有可封顶的塔。
        at_two = sum(
            1 for t in obs["towers"]
            if t.get("placeable", True)
            and t["state"] != "toppled"
            and int(t.get("known_stack_size", len(t["stack"]))) == 2)
        need_top = at_two >= 1
        need_block = any(
            t.get("placeable", True)
            and t["state"] != "toppled"
            and int(t.get("known_stack_size", len(t["stack"]))) < 2
            for t in obs["towers"])
        if "base" in items and need_block:
            add("PICK",
                "Pick a 0.35 m block from the transfer zone; it can become "
                "either the base or the middle section of a tower.",
                60.0 - demote, {"item": "base"})
        if "top" in items and need_top:
            add("PICK",
                "Pick a tower-top block from the transfer zone to complete a "
                "tower.", 55.0 - demote, {"item": "top"})
        if "stone" in items and obs["law"]["satisfied"]:
            # 五色石 +250 是全场单笔最高分：保护法一旦满足且球已递到，
            # 它的优先级必须压过继续砌塔（否则模型总想“再多砌一层”）。
            add("PICK",
                "Pick the sacred stone that the transport robot is holding out "
                "(protection law is satisfied; unlocks the 250-point goal, "
                "the single highest reward of the match).",
                120.0 - demote, {"item": "stone"})
            # 五色石先到先得：一旦它在交接区且保护法满足，就必须立刻
            # 取走。留出送石所需的 ~27 s，之后不再给其它候选。
            stone_only = [c for c in out
                          if c["op"] == "PICK"
                          and (c.get("args") or {}).get("item") == "stone"]
            if stone_only and float(obs.get("time_left") or 0.0) > 35.0:
                return stone_only

        # 交接区已有 BR 能取的有效物料时，不允许为了扫描塔顶而离开。
        # 先把当前物料取走，再重新估计 TR 的下一趟时间。
        if any(c["op"] == "PICK" for c in out):
            return out

        # 与训练环境 FastEnv.legal_actions 对齐：空手时“回交接区取料 /
        # 去观察点重扫”始终是合法候选。决策层若不给这两个移动候选，
        # 模型学到的“空手就回传区”在实机上无法执行，会在塔边或背对
        # 交接区时反复 HOLD，整局断料断石（VALUE 410001/410002 实测）。
        if not zone.get("at_stand", False):
            add("GOTO_ZONE",
                "Drive back to the L1 transfer stand to pick the next block "
                "or the sacred stone; picking is only possible at the stand.",
                5.0, {"zone": "TRANSFER"})

        timing = obs.get("timing") or {}
        wait = float(timing.get("estimated_wait_sec") or 0.0)
        items_waiting = bool(timing.get("items_waiting_at_transfer"))
        for t in obs["towers"]:
            if t["state"] == "toppled":
                continue
            age = t.get("top_color_age_sec")
            unknown = t.get("top_color") == "unknown"
            stale = bool(t.get("top_color_stale"))
            top_known = bool(t.get("top_presence_known"))
            top_present = bool(t.get("top_present"))
            color_recheck = bool(t.get(
                "color_recheck_needed",
                top_present and (
                    unknown or stale or bool(t.get("color_occluded_by")))))
            needs_top_check = bool(t.get("needs_top_check"))
            check_reason = t.get("top_check_reason", "unobserved")
            match = obs.get("match") or {}
            late_game = float(match.get("wta_urgency", 0.0)) >= 0.10
            scannable = bool(
                t.get("camera_reachable")
                or t["visible"]
                or (late_game and t.get("enemy_controlled")
                    and t.get("observed_before")))
            if (scannable and (not top_known or needs_top_check or
                    color_recheck)):
                observe_op = ("LOOK_AT_TOP"
                              if t.get("camera_reachable") else "OBSERVE_TOP")
                scan_eta = self._eta(
                    observe_op, {"tower": t["id"]}, obs)
                # 等待时间够不够：原地转云台只要几秒；开车去观察还要留出
                # 返程，但 LLC 会在交接区来料时提前让行，所以不再按半个
                # TR 周期保守留白，否则整段等待都只能 HOLD。
                margin = 3.0 if observe_op == "LOOK_AT_TOP" else 2.5
                scan_window = wait - scan_eta - margin
                if items_waiting or scan_window <= 0.0:
                    continue
                if not top_known or check_reason == "new_structure":
                    util = 35.0
                elif color_recheck:
                    policy = t.get("top_color_recheck_policy")
                    util = (38.0 if policy == "public_l1_fast"
                            else 28.0 if policy == "public_l2_slow"
                            else 35.0)
                elif check_reason == "periodic_recheck":
                    # 已知暂时无塔顶的塔会周期性复检；它不应压过眼前
                    # 的交接收料，但一旦 TR 离开就值得补看最新结构。
                    util = 24.0
                else:
                    util = 18.0
                util += 28.0 * float(t.get("inspection_priority", 0.0))
                # 观测越旧越值得补看，避免总是重复看刚看过的塔。
                util += 10.0 * top_observation_pressure(t)
                add(observe_op,
                    "Inspect tower %s's top existence and colour. "
                    "Current top presence=%s, colour=%s, age=%s s, stale=%s, "
                    "occluded_by=%s, check_reason=%s, range=%s, "
                    "inspection_priority=%.3f (age and distance combined), "
                    "estimated TR wait %.1f s."
                    % (t["id"], t.get("top_presence", "unknown"),
                       t.get("top_color", "unknown"),
                       "unknown" if age is None else "%.1f" % age,
                       stale, ",".join(t.get("color_occluded_by") or [])
                       or "none", check_reason, t["range"],
                       float(t.get("inspection_priority", 0.0)), wait),
                    util, {"tower": t["id"]})
            if (not t.get("hostile") and top_known and top_present
                    and t.get("top_color") == "blue" and not stale
                    and age is not None
                    and float(t.get("flip_cooldown_sec", 0.0)) <= 0.0
                    and self._obs_now(obs) - self.recent_flip.get(
                        t["id"], 0.0) > 10.0):
                flip_eta = self._eta(
                    "FLIP_TOP",
                    {"tower": t["id"], "target_color": "red"}, obs)
                add("FLIP_TOP",
                    "Lift tower %s's confirmed blue-topped cap, flip it, and "
                    "replace it on the same tower so the red face is up. "
                    "Estimated TR wait %.1f s."
                    % (t["id"], wait),
                    72.0 if wait >= flip_eta else 28.0,
                    {"tower": t["id"], "target_color": "red"},
                    score_value=POINTS[t["level"]]["top"])
            # 这里不再生成“把红顶翻成蓝顶”的进攻候选：红顶只可能是本方
            # 放的，把它翻蓝等于把整座塔送给对手（实测每局都会发生，
            # 刚放完 +80 分紧接着又自己翻掉）。只保留蓝顶翻红的抢塔候选。

        # 空闲且交接区暂无料可取时，可以反复“就地观察”，不再固定等 20 s。
        # 对每个观测组，按最久没更新的塔排序；camera_reachable 的塔用
        # LOOK_AT_TOP（原地转云台、不移动车体），与 Gazebo 语义一致。
        # 循环 A 已经生成过同塔 LOOK 候选时不再重复添加。
        if carried in (None, "", "none") and not items_waiting:
            previous = self.last_scan_group
            for group_id, ids in L.SCAN_GROUPS.items():
                members = [
                    t for t in obs["towers"]
                    if t["id"] in ids
                    and t["state"] != "toppled"
                    and (t["visible"] or t.get("observed_before"))
                    and t.get("camera_reachable")
                    and (not t.get("top_presence_known")
                         or t.get("needs_top_check")
                         or bool(t.get("color_recheck_needed")))]
                if not members:
                    continue
                members.sort(key=lambda t: -top_observation_age(t))
                for member in members[:3]:
                    tid = member["id"]
                    if any(c["op"] == "LOOK_AT_TOP"
                           and (c.get("args") or {}).get("tower") == tid
                           for c in out):
                        continue
                    eta = self._eta("LOOK_AT_TOP", {"tower": tid}, obs)
                    # 交接区马上来料时先别扫；确实看不到交接区时照扫，
                    # 到达的 TR 会等 BR 回来。
                    if wait < eta + 5.0 and zone["visible"]:
                        continue
                    util = 22.0 + 26.0 * top_observation_pressure(member)
                    if member.get("top_color") == "blue":
                        # 蓝顶塔补看后可能立刻转成“翻顶抢塔”，信息更值钱。
                        util += 4.0
                    if (self.pending_scan in ids
                            and self._obs_now(obs) - self.pending_scan_at
                            <= 15.0):
                        # 刚在这侧放完塔：优先看完同侧塔顶再走。
                        util += 6.0
                    if previous and previous[0] == group_id:
                        util -= max(
                            0.0, 8.0 - (self._obs_now(obs) - previous[1]))
                    add("LOOK_AT_TOP",
                        "Stay in place, rotate the camera to tower %s and "
                        "confirm its top. No body movement; the same "
                        "single-tower look the RL policy is trained on."
                        % tid,
                        util, {"tower": tid})

        if any(c["op"] in ("OBSERVE_TOP", "LOOK_AT_TOP", "FLIP_TOP")
               for c in out):
            hold_util = -min(15.0, 0.35 * max(0.0, wait))
            hold_sec = round(min(6.0, max(1.0, 0.25 * max(0.0, wait))), 1)
            add("HOLD",
                "Defer observation/flipping for now and preserve the current "
                "position for %.1f s. Estimated TR arrival is %.1f s, so the "
                "remaining wait after this HOLD is approximately %.1f s."
                % (hold_sec, wait, max(0.0, wait - hold_sec)),
                hold_util, {"seconds": hold_sec, "interruptible": True})

        # 没有正收益动作（例如终局时间不足把候选全压成负分，或只剩默认
        # 的 HOLD）时，不要原地等：先去交接区看一眼。TR 只能看到车的位姿、
        # 无法喊人，“清空交接区”必须由 BR 主动巡视来触发。
        useful = [c["utility"] for c in out if c["op"] != "HOLD"]
        if not useful or max(useful) < 0.0:
            if not zone["visible"] or not zone.get("at_stand", False):
                add("GOTO_ZONE",
                    "Drive to the transfer zone on L1 to check whether the "
                    "transport robot has delivered competition items. Keep "
                    "moving instead of waiting at an obsolete tower location.",
                    12.0, {"zone": "TRANSFER"})
            else:
                hold_sec = round(min(5.0, max(2.0, wait)), 1)
                add("HOLD",
                    "Stay at the transfer stand with the camera aimed at the "
                    "incoming material; no known tower direction currently "
                    "needs a scan. Re-plan in %.1f s." % hold_sec,
                    2.0, {"seconds": hold_sec, "interruptible": True})
        return out

    def _write_snapshot(self, obs, cands, pool, picked, chosen,
                        pool_mode="strict", planning_pool=None):
        """把本次决策的提示词、候选权重与选择结果写到 JSON 文件。

        仅供 Web 控制台读取；路径为空时完全跳过，仿真行为不受影响。
        """
        if not self.snapshot_path:
            return
        robot = obs.get("robot") or {}
        match = obs.get("match") or {}
        zone = (obs.get("zones") or {}).get("TRANSFER") or {}
        towers = []
        for t in obs.get("towers", []):
            towers.append({
                "id": t.get("id"), "level": t.get("level"),
                "owner": t.get("owner"), "state": t.get("state"),
                "visible": t.get("visible"), "range": t.get("range"),
                "eta_sec": t.get("eta_sec"), "stack": t.get("stack"),
                "law_role": t.get("law_role"),
                "law_marginal_value": t.get("law_marginal_value"),
                "passage_cost": t.get("passage_cost"),
                "top_presence": t.get("top_presence"),
                "top_color": t.get("top_color"),
            })
        payload = {
            "schema": "br.decision_snapshot/v1",
            "ts": round(time.time(), 3),
            "sim_t": obs.get("stamp"),
            "robot": self.robot,
            "backend": self.backend.name,
            "pool_mode": pool_mode,
            "planning_pool": planning_pool or [],
            "prompt": getattr(self.backend, "last_prompt", ""),
            "criteria": getattr(self.backend, "last_criteria", {}),
            "picked": picked,
            "chosen": {
                "id": chosen.get("id"), "op": chosen.get("op"),
                "args": chosen.get("args"),
                "utility": chosen.get("utility"),
                "eta_sec": chosen.get("eta_sec"),
                "description": chosen.get("description"),
                "weights": chosen.get("weights"),
            },
            "pool": pool,
            "all": [{
                "id": c.get("id"), "op": c.get("op"),
                "utility": c.get("utility"), "weights": c.get("weights"),
                "in_pool": any(c is p for p in pool),
            } for c in cands],
            "obs": {
                "time_left": obs.get("time_left"),
                "team": robot.get("team"),
                "carried": robot.get("carried"),
                "carried_count": robot.get("carried_count"),
                "state": robot.get("state"),
                "score": match.get("score"),
                "elapsed_sec": match.get("elapsed_sec"),
                "wta_urgency": match.get("wta_urgency"),
                "zone": {k: zone.get(k) for k in (
                    "visible", "at_stand", "eta_sec", "items", "stacks")},
                "law": obs.get("law") or {},
                "penalty": obs.get("penalty") or {},
                "stone": obs.get("stone") or {},
                "towers": towers,
            },
        }
        try:
            directory = os.path.dirname(self.snapshot_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            temp = self.snapshot_path + ".tmp"
            with open(temp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, default=str)
            os.replace(temp, self.snapshot_path)
        except (OSError, TypeError, ValueError):
            # 调试面板不可写不能影响比赛流程
            return
        try:
            self._append_snapshot_history(payload)
        except Exception:
            pass

    def _append_snapshot_history(self, payload):
        """追加一条决策历史，供控制台回看最近一次真正调用 LAYA 的提示词。

        最新快照每秒覆盖，而多数时刻只有一个合法候选（不生成提示词），
        所以单独保留一小段历史。超过 8 MB 时滚动一次，避免无限增长。
        """
        history = self.snapshot_path + ".history.jsonl"
        try:
            if os.path.getsize(history) > 8 * 1024 * 1024:
                os.replace(history, history + ".1")
        except OSError:
            pass
        record = {key: value for key, value in payload.items()
                  if key != "all"}
        with open(history, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str)
                     + "\n")

    # ------------------------------------------------------------ 主循环
    def tick(self):
        if self.obs is None or self.deciding:
            return
        robot = self.obs["robot"]
        if robot["state"] != "idle":
            return
        now = self._obs_now()
        if now - self.last_t < self.period:
            return
        self.deciding = True
        try:
            self._decide(now)
        finally:
            self.deciding = False

    def _decide(self, now):
        obs = self.obs
        cands = self.candidates(obs)
        if not cands:
            return
        # 硬规则：BR 还没上过 L1 时，唯一合法动作是沿坡道上去。
        # 落地/重试阶段也不允许先去扫描或原地等待。
        robot_level = str((obs.get("robot") or {}).get("level") or "")
        if robot_level in ("L1", "L2"):
            self.ever_l1 = True
        elif not self.ever_l1:
            climb = next(
                (c for c in cands
                 if c["op"] == "GOTO_ZONE"
                 and str((c.get("args") or {}).get("zone") or "").upper()
                 == "TRANSFER"), None)
            if climb is not None:
                cands = [climb]
        use_value = self.backend.name == "value"
        # 连续两次 HOLD 后不再允许原地等（value 后端也要遵守）：真实对局
        # 里曾出现“唯一候选是 LOOK、但 Q(LOOK)<Q(HOLD)”导致 90s HOLD 死循环；
        # 这条规则保证还有别的动作时一定先做别的。
        if self.hold_streak >= 2:
            non_hold = [c for c in cands if c["op"] != "HOLD"]
            if non_hold:
                cands = non_hold
        pen_total = (obs.get("penalty") or {}).get("total", 0)
        if self.last_sig and pen_total - self.last_pen > 0:
            until = self._obs_now() + VALUE_BLOCK_SEC
            self.blocked_sigs[self.last_sig] = until
            if self.last_sig[0] == "PLACE_TOWER":
                try:
                    tgt = json.loads(self.last_sig[1]).get("tower")
                except (TypeError, ValueError):
                    tgt = None
                if tgt:
                    self.blocked_towers[tgt] = until
        real = [c for c in cands if c["op"] != "HOLD"]
        pick_candidates = [c for c in cands if c["op"] == "PICK"]
        has_observation = any(
            c["op"] in ("OBSERVE_TOP", "LOOK_AT_TOP") for c in cands)
        ranked = sorted(cands if has_observation else (real or cands),
                        key=lambda c: -c["utility"])
        law = obs["law"]
        anchor_candidates = [
            c for c in ranked
            if c["op"] == "PLACE_TOWER"
            and c.get("law_role") == "public_anchor"
        ] if not law.get("public_requirement_satisfied") else []
        if pick_candidates:
            # 交接区有可取的料时，取料是硬优先动作；TR 的到达时刻不需要
            # 再猜，因为眼前已经有比扫描塔顶更直接的进展。
            pool = sorted(pick_candidates, key=lambda c: -c["utility"])
        elif anchor_candidates:
            # 公共区条件只计一次，且必须先把已经选定的锚塔做完。
            # 这是硬策略，不交给概率模型重新选择。
            pool = anchor_candidates[:1]
        elif (law.get("public_started")
              and not law.get("public_requirement_satisfied")):
            # 锚塔暂不能接受当前层时，改放本区第二塔，禁止另开公共塔。
            safe = [c for c in ranked
                    if not (c["op"] == "PLACE_TOWER"
                            and c.get("owner") == "public")]
            pool = (safe or ranked)[:4]
        else:
            pool = ranked + []
        # 保证 LAYA 至少看到一个保护法锚塔和一个第二全塔候选，
        # 避免公共区高原始分把安全的私有塔完全挤出 top-4。
        if not pick_candidates and not anchor_candidates:
            guaranteed = []
            for wanted in ("second_full_candidate",):
                extra = next((c for c in ranked
                              if c["op"] == "PLACE_TOWER"
                              and c.get("law_role") == wanted), None)
                if extra is not None and extra not in guaranteed:
                    guaranteed.append(extra)
            pool = guaranteed + [c for c in ranked if c not in guaranteed]
            pool = pool[:4]
        if has_observation:
            hold = next(c for c in cands if c["op"] == "HOLD")
            if hold not in pool:
                if len(pool) >= 4:
                    pool[-1] = hold
                else:
                    pool.append(hold)
        planning_pool = [{
            "op": c["op"], "utility": round(float(c["utility"]), 2),
            "args": c["args"]} for c in pool]
        pool_mode = "strict"
        if self.backend.name in ("laya", "value") and len(pool) < 6:
            # 规划层有时只留一个硬优先动作（取料/锚塔），LAY A 就退化成
            # 给规划盖章。把其余合法候选一起交给模型排序；硬优先动作仍
            # 排在最前，并继续由提示词明确约束（如“有料必须先取”）。
            wide = list(pool)
            for cand in sorted(cands, key=lambda c: -c["utility"]):
                if len(wide) >= 6:
                    break
                if all(cand is not other for other in wide):
                    wide.append(cand)
            if len(wide) > len(pool):
                pool = wide
                pool_mode = "wide"
        if use_value:
            # 决策层只做合法性/硬规则过滤，排序完全交给 value 的 argmax Q。
            # value 不使用 utility，所以“上次动作刚失败”的降权对它无效，
            # 会把同一动作重试十几次（实测单局 20+ 次 fail:PICK）。
            # 这里只对刚罚过的同一签名候选做短冷却，其余候选照常交给模型。
            now_sig = self._obs_now()
            self.blocked_sigs = {k: v for k, v in self.blocked_sigs.items()
                                 if v > now_sig}
            self.blocked_towers = {k: v for k, v in self.blocked_towers.items()
                                   if v > now_sig}
            pool = [
                c for c in cands
                if self.blocked_sigs.get(self._cand_sig(c), 0.0) <= now_sig
                and not (c.get("op") == "PLACE_TOWER"
                         and self.blocked_towers.get(
                             (c.get("args") or {}).get("tower"), 0.0)
                         > now_sig)]
            if not pool:
                pool = list(cands)
            pool_mode = "value_full"
        for i, c in enumerate(pool):
            c["id"] = "c%d" % i
        pen_delta = pen_total - self.last_pen
        if self.last_sig and pen_delta > 0:
            # 上一次动作换来了惩罚：同签名候选直接降权，避免死循环
            for c in pool:
                if (c["op"], json.dumps(c["args"], sort_keys=True)) == self.last_sig:
                    c["utility"] -= 40
                    c.setdefault("weights", {})
                    c["weights"]["repeat_penalty"] = -40.0
                    c["weights"]["total"] = round(float(c["utility"]), 2)
            pool.sort(key=lambda c: -c["utility"])
        zone = obs["zones"]["TRANSFER"]
        tower_digest = ",".join(
            "%s=%s%s" % (t["id"],
                         "/".join(t.get("known_stack") or []) or "0",
                         "V" if t["visible"] else "")
            for t in obs.get("towers", []))
        self.get_logger().info(
            "候选[%s]：%s | carried=%s(%d) zone_vis=%s at_stand=%s wait=%.1f "
            "t_left=%.1f towers[%s]"
            % (pool_mode,
               ", ".join("%s=%.1f" % (c["op"], c["utility"])
                         for c in pool[:5]),
               obs["robot"].get("carried"),
               int(obs["robot"].get("carried_count") or 0),
               zone.get("visible"), zone.get("at_stand"),
               float((obs.get("timing") or {}).get(
                   "estimated_wait_sec") or 0.0),
               float(obs.get("time_left") or 0.0), tower_digest))
        picked = self.backend.choose(obs, pool)
        chosen = next((c for c in pool if c["id"] == picked["id"]), None)
        if chosen is None:
            chosen = max(pool, key=lambda c: c["utility"])
        self.hold_streak = (self.hold_streak + 1
                            if chosen["op"] == "HOLD" else 0)
        self._write_snapshot(obs, cands, pool, picked, chosen,
                             pool_mode, planning_pool)

        # LAYA 推理可能耗时数秒；节流时间必须记录“推理完成”的时刻，
        # 而不是 tick 开始时刻，否则旧时间戳会让下一次 timer 立刻重复
        # 发布同一个指令。
        self.last_t = self._obs_now()
        self.last_pen = pen_total
        # 记录“刚放完 L1 塔”，下一次决策先顺路去固定观测点扫塔顶
        if chosen["op"] == "PLACE_TOWER":
            tower_id = chosen["args"].get("tower")
            tower = next((t for t in obs.get("towers", [])
                          if t["id"] == tower_id), None)
            if tower is not None and tower.get("level") == "L1":
                self.pending_scan = tower_id
                self.pending_scan_at = self._obs_now()
            else:
                self.pending_scan = None
        elif chosen["op"] in ("OBSERVE_TOP", "LOOK_AT_TOP"):
            self.pending_scan = None
            tid = chosen["args"].get("tower")
            group_id = next(
                (gid for gid, ids in L.SCAN_GROUPS.items() if tid in ids), None)
            self.last_scan_group = (group_id, self._obs_now())
        if chosen["op"] == "FLIP_TOP":
            self.recent_flip[chosen["args"].get("tower")] = self._obs_now()
        self.last_sig = (chosen["op"], json.dumps(chosen["args"], sort_keys=True))
        self.cmd_id += 1
        msg = {
            "schema": "br.cmd/v1",
            "robot": self.robot,
            "cmd_id": self.cmd_id,
            "stamp": obs.get("stamp"),
            "backend": self.backend.name,
            "op": chosen["op"],
            "args": chosen["args"],
            "confidence": round(float(picked.get("confidence", 0.0)), 3),
            "reason": picked.get("reason", ""),
            "eta_sec": chosen.get("eta_sec"),
            "time_left": obs.get("time_left"),
        }
        self.pub.publish(String(data=json.dumps(msg, ensure_ascii=False)))
        self.get_logger().info(
            "指令 #%d [%s] %s %s conf=%.2f | %s"
            % (self.cmd_id, self.backend.name, chosen["op"],
               json.dumps(chosen["args"], ensure_ascii=False),
               float(picked.get("confidence", 0.0)), picked.get("reason", "")))


def main():
    rclpy.init()
    node = BrDecision()
    try:
        # 决策 tick 本身是同步的；单线程 executor 避免 Humble 的
        # MultiThreadedExecutor 在空闲 timer 上反复留下 never-retrieved 日志。
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
