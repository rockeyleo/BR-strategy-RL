#!/usr/bin/env python3
"""用 LAYA 从“决策层已经筛过的合法候选”里选一个。

关键点：
  · 模型只做**排序/选择**，不做动作合法性判断——合法性在 decision.py。
  · 模型输入是下位机层上传的语义观测（无坐标、无真值）+ 候选描述。
  · 练习积累下来的经验（lessons）作为额外约束拼进提示词，见 practice.py。
  · 模型不可用/超时自动退回规则基线，仿真不中断。
"""

import json
import os
import threading

from .base import DecisionBackend

DEFAULT_LESSONS = os.path.expanduser("~/.ros/br_lessons.json")


def load_lessons(path=None):
    path = path or DEFAULT_LESSONS
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return [str(x) for x in data][-8:]
    except (OSError, ValueError):
        pass
    return []


def _obs_to_text(obs, lessons=(), candidates=()):
    r = obs["robot"]
    law = obs["law"]
    parts = [
        "Robocon 2027 Nuwa builder robot decision.",
        "Team %s. Time left %.0f seconds." % (r["team"], obs["time_left"]),
        "Match score %s, elapsed %.1f s, WTA urgency %.2f." % (
            (obs.get("match") or {}).get("score", "unknown"),
            float((obs.get("match") or {}).get("elapsed_sec", 0.0)),
            float((obs.get("match") or {}).get("wta_urgency", 0.0))),
        "Robot is on %s, carrying %s, state %s."
        % (r["level"], r["carried"], r["state"]),
        "Protection law satisfied: %s (%d full towers, %d on public areas)."
        % ("yes" if law["satisfied"] else "no",
           law["full_towers"], law["full_public"]),
        "Protection plan: public requirement satisfied=%s, public started=%s, "
        "anchor=%s (%s), remaining full towers=%d."
        % ("yes" if law.get("public_requirement_satisfied") else "no",
           "yes" if law.get("public_started") else "no",
           law.get("public_anchor_id") or "none",
           law.get("public_anchor_state") or "none",
           int(law.get("remaining_full_towers", 0))),
        "Perception: 170-degree lidar-style sensor, %.1f m, sees tower/base/"
        "middle existence but cannot see the sky block on top; 120-degree "
        "colour camera on an independent pan mount, %.1f m, confirms both "
        "top presence and colour after a mandatory 3.0 s stable dwell. "
        "LOOK_AT_TOP/OBSERVE_TOP turn only this camera after positioning, not "
        "the vehicle body. Far "
        "or occluded results are unknown, never evidence of absence or colour."
        % (float(obs.get("perception", {}).get("existence_range_m", 0.0)),
           float(obs.get("perception", {}).get("color_range_m", 0.0))),
        "Timing: estimated TR cycle %.1f s, transfer last scanned %s s ago, "
        "estimated wait %.1f s, usable observation window %.1f s. HOLD is an "
        "explicit dwell action: its args.seconds and eta_sec are the number of "
        "seconds the robot plans to stay still before re-planning. HOLD is "
        "interruptible: newly visible transfer material or a nearby TR ends it "
        "early."
        % (float(obs.get("timing", {}).get("tr_cycle_estimate_sec", 0.0)),
           obs.get("timing", {}).get("transfer_last_scan_age_sec"),
           float(obs.get("timing", {}).get("estimated_wait_sec", 0.0)),
           float(obs.get("timing", {}).get("observation_window_sec", 0.0))),
        "Sacred stone: location=%s, visible=%s, last seen %.1f s ago, "
        "suspected opponent takeover=%s (p=%.2f, evidence=%s)."
        % (obs["stone"]["location"], obs["stone"].get("visible", False),
           float(obs["stone"].get("last_seen_age_sec") or 0.0),
           obs["stone"].get("suspected_opponent_taken", False),
           float(obs["stone"].get("stolen_probability", 0.0)),
           obs["stone"].get("evidence", "none")),
    ]
    towers = []
    for t in obs["towers"]:
        if not t["visible"]:
            continue
        towers.append("%s (%s, %s, %s) base_mid=%s, top_presence=%s, "
                      "top_color=%s, needs_top_check=%s (%s), "
                      "color_age=%ss, color_stale=%s, "
                      "color_recheck_needed=%s, color_policy=%s, "
                      "occluded_by=%s, "
                      "zone %s, risk %s, law role %s, law marginal +%.0f, "
                      "range %s, eta %.0fs"
                      % (t["id"], t["level"], t["owner"], t["state"],
                         "/".join([x for x in t["stack"] if x != "top"])
                         or "empty",
                         t.get("top_presence", "unknown"),
                         t.get("top_color", "unknown"),
                         t.get("needs_top_check", False),
                         t.get("top_check_reason", "unobserved"),
                         t.get("top_color_age_sec"),
                         t.get("top_color_stale", False),
                         t.get("color_recheck_needed", False),
                         t.get("top_color_recheck_policy", "unobserved"),
                         ",".join(t.get("color_occluded_by") or [])
                         or "none",
                         t.get("zone", "unknown"), t.get("risk", "medium"),
                         t.get("law_role", "not_needed"),
                         float(t.get("law_marginal_value", 0.0)),
                         t["range"],
                         float(t.get("eta_sec") or 0.0)))
    parts.append("Visible towers: " + ("; ".join(towers) if towers else "none"))
    zone = obs["zones"]["TRANSFER"]
    if zone["visible"]:
        parts.append("Transfer zone: items %s, stacks %s, eta %.0fs"
                     % (", ".join(zone["items"]) or "none", zone["stacks"],
                        float(zone.get("eta_sec") or 0.0)))
    else:
        parts.append("Transfer zone not visible.")
    # 结构化时间预算：剩余时间 + 每个候选的预计完成时间
    budget = {"time_left_sec": obs["time_left"],
              "candidates": {c["id"]: c.get("eta_sec") for c in candidates}}
    parts.append("Time budget (JSON): " + json.dumps(budget,
                                                    ensure_ascii=False))
    pen = obs.get("penalty") or {}
    if pen.get("total"):
        parts.append("Penalties so far: %d (%s)."
                     % (pen["total"], json.dumps(pen.get("by_op", {}))))
    if lessons:
        parts.append("Lessons from earlier practice: "
                     + " ".join("(%d) %s" % (i + 1, s)
                                for i, s in enumerate(lessons)))
    return " ".join(parts)


class LayaBackend(DecisionBackend):
    name = "laya"

    def __init__(self, device=None, model="english", lessons_path="",
                 **_kwargs):
        self.device = device or os.environ.get("LAYA_DEVICE", "cuda")
        self.model = model
        self.lessons = load_lessons(lessons_path or None)
        self._router = None
        self._lock = threading.Lock()
        # 最近一次推理的输入，供 Web 调试面板展示（只读诊断，不参与策略）
        self.last_prompt = ""
        self.last_criteria = {}

    def _ensure(self):
        if self._router is not None:
            return self._router
        from laya import Router          # 延迟导入：不用 LAYA 时不占内存
        try:
            self._router = Router(preload=False, device=self.device)
        except Exception:
            self._router = Router(preload=False)
        return self._router

    def choose(self, obs, candidates):
        if len(candidates) == 1:
            c = candidates[0]
            self.last_prompt = ""
            self.last_criteria = {}
            return {"id": c["id"], "confidence": 1.0,
                    "reason": "only legal candidate"}
        state = _obs_to_text(obs, self.lessons, candidates)
        criteria = {}
        for c in candidates:
            eta = c.get("eta_sec")
            fits = "fits" if eta is None or eta <= obs["time_left"] else \
                "does NOT fit in the remaining time"
            criteria[c["id"]] = (
                "%s [eta %s s, %s, success %.0f%%, score value %.0f, "
                "expected score %.1f, WTA urgency %.2f]"
                % (c["description"], eta, fits,
                   float(c.get("success_probability", 1.0)) * 100.0,
                   float(c.get("score_value", 0.0)),
                   float(c.get("expected_score_gain", 0.0)),
                   float(c.get("wta_urgency", 0.0))))
        self.last_prompt = state
        self.last_criteria = criteria
        questions = {
            "action": {
                "type": "choice",
                "instructions": (
                    "Which single action should the fully autonomous builder "
                    "robot take next to maximize its final competition score "
                    "while obeying the rules? Respect the lessons. Note: if "
                    "the protection law is satisfied and the sacred stone is "
                    "offered in the transfer zone, picking it up is worth a "
                    "250-point delivery and always outranks building more "
                    "towers. Treat opponent_half towers as high risk and "
                    "avoid them unless they are essential for the protection "
                    "law or no safe home-side option can accept the item. "
                    "Treat center_public and public L2 towers as medium/high "
                    "risk, not as ordinary safe placements; prefer "
                    "home_private towers when their score is competitive. Do "
                    "not trade a large collision or interference risk for a "
                    "small point gain. The protection law requires at least "
                    "two full towers and only ONE of them must be in a public "
                    "area. Public protection-law value is binary and must not "
                    "be counted twice. If public_requirement_satisfied is yes, "
                    "do not start another public tower for protection-law "
                    "value. Before the requirement is satisfied, commit to "
                    "the single tower with law role public_anchor and finish "
                    "it; do not start a second public tower. Then prefer a "
                    "home_private or otherwise lower-risk tower as the second "
                    "full tower. The 170-degree sensor can discover that a "
                    "tower exists but cannot establish whether its sky block "
                    "is present, nor its colour. When a newly detected tower "
                    "has unknown top presence, schedule OBSERVE_TOP. A tower "
                    "whose top was previously confirmed absent is rechecked "
                    "periodically because an opponent may add a top without "
                    "changing the tower body's 170-degree return. A blue "
                    "top is actionable only when a recent camera observation "
                    "confirms blue; otherwise choose OBSERVE_TOP first. "
                    "Self-placed or self-flipped tops are cached directly. "
                    "Home-private tower top colours cannot be changed by the "
                    "opponent, so once confirmed they are immutable and must "
                    "not be re-observed merely because they are old or "
                    "occluded. Opponent-private tops are volatile and may be "
                    "sabotaged. Public L1 tops are easiest to flip and are "
                    "checked frequently; public L2 tops are checked less "
                    "frequently. Follow color_recheck_needed rather than "
                    "applying one stale timeout to every tower. "
                    "Hostile/opponent-private towers may be flipped "
                    "offensively from red to blue. Consider sabotage more "
                    "strongly late in the match when WTA urgency is high, but "
                    "discount it by the stated success probability and travel "
                    "risk. "
                    "Choose between OBSERVE_TOP and HOLD yourself using "
                    "estimated_wait_sec and "
                    "observation_window_sec to schedule inspection while TR "
                    "is away fetching the next item. Minimise ETA: a small "
                    "score gain never justifies a much longer trip. Prefer "
                    "nearby, unoccluded observations. Never drive away to scan "
                    "while transfer items are waiting; pick them first. The "
                    "scored-block passage cost estimates collision risk near "
                    "already-scored tower blocks; treat it as a safety cost, "
                    "not merely a longer route. "
                    "arrival estimate is derived from empty/filled transitions "
                    "at the transfer zone, so treat low-confidence estimates "
                    "conservatively. Choose FLIP_TOP only after a recent "
                    "confirmed blue observation and when enough TR wait budget "
                    "remains. Stale colour information must be re-observed "
                    "before a flip. If stolen_probability is high and the "
                    "stone is not visible, stop allocating future time to an "
                    "undelivered stone and continue score-producing actions."),
                "criteria": criteria,
            }
        }
        with self._lock:
            try:
                res = self._ensure().predict(
                    state, questions, model=self.model)
            except Exception as exc:      # 模型坏了不能拖垮比赛流程
                from .heuristic import HeuristicBackend
                r = HeuristicBackend().choose(obs, candidates)
                r["reason"] = "laya unavailable (%s); %s" % (exc, r["reason"])
                return r
        ans = res["answers"]["action"]
        choice = ans["choice"]
        probs = ans.get("probabilities", {})
        return {
            "id": choice if choice in criteria else candidates[0]["id"],
            "confidence": float(probs.get(choice, ans.get("confidence", 0.0))),
            "reason": "laya %s p=%.3f | %s"
                      % (res.get("routing", {}).get("model", "?"),
                         float(probs.get(choice, 0.0)),
                         json.dumps(probs, ensure_ascii=False)),
        }
