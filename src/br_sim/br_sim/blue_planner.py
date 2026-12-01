#!/usr/bin/env python3
"""蓝方在线调度器：把 profile 变成每局的顺序决策。

这里不做固定时间表。每一步重新评估：
  · 当前处于哪个阶段（保护法 / 等石 / 拿石 / 得分 / 终局）；
  · 每个塔位缺哪一层（PAIR / MID_TOP / TOP）；
  · TR 能带什么、BR 能取什么（联合契约）；
  · 预计耗时、截止期余量、传递区缓冲和战略权重。

“拿几座塔”是价值/时间过滤后的结果，不是 profile 里的常数。
"""

import itertools
import math
import time

from . import layout as L
from .scoring import POINTS


class BluePlanner:
    def __init__(self, team):
        self.team = team
        self.last_phase = None
        self.claim_count = 0
        self.last_action = None
        self.commit_until = 0.0

    # ------------------------------------------------------------ 阶段
    def update_campaign(self, now, elapsed):
        team = self.team
        if team._law_ok():
            if not team.protection_ever:
                team.protection_ever = True
                lo = team.profile["stone"]["delay_min"]
                hi = team.profile["stone"]["delay_max"]
                delay = team.rng.uniform(min(lo, hi), max(lo, hi))
                team.stone_due = now + delay
                team._event("law_satisfied")
                team._log_plan("LAW_SATISFIED",
                               delay=round(delay, 2))
        elif team.protection_ever and team.stone_due is None:
            team.stone_due = now

        # 全知对手：如果石头已经出现在中央基座上，说明对方先拿到了。
        if (not team.stone_done and not team.stone_lost):
            stone = team.gz.poses().get("stone_ball")
            if (stone is not None
                    and stone[2] > L.LEVEL_Z["L2"] + 0.35
                    and math.hypot(stone[0], stone[1]) < 0.40):
                team.stone_lost = True
                team._event("stone_lost")

        if team.stone_done:
            phase = "SCORE"
        elif (team.protection_ever and not team.stone_lost
              and now >= (team.stone_due or now)):
            phase = "STONE"
        elif not team.protection_ever:
            phase = "LAW" if elapsed > 3.0 else "SUPPLY"
        else:
            phase = "SCORE"
        if team.horizon - elapsed < 40.0 and phase in ("SCORE", "LAW"):
            phase = "ENDGAME"
        team.phase = phase
        if phase != self.last_phase:
            team._log_plan("PHASE", phase=phase)
            self.last_phase = phase

    # ------------------------------------------------------------ 塔位
    @staticmethod
    def tower_zone(t):
        if t["level"] == "L2":
            return "L2"
        return "L1_PUB" if t["owner"] == "public" else "L1_PRIV"

    def tower_distance(self, t):
        team = self.team
        wx, wy, level, _yaw = L.tower_stand_pose(t, team="blue")
        with team.lock:
            bx, by = team.br_pos[0], team.br_pos[1]
        return (math.hypot(wx - bx, wy - by)
                + (0.35 if level == "L2" else 0.0))

    @staticmethod
    def _blue_layers(slots):
        return all(s is not None and s[0].startswith("base_blue_")
                   for s in slots)

    def need_for(self, t, height=None, slots=None):
        """返回该塔下一层该做什么；None 表示没有可做的合法层。"""
        team = self.team
        if height is None or slots is None:
            height, slots = team._tower_layers(t)
        if height == 0 and all(s is None for s in slots):
            return "PAIR"
        if height == 1 and slots[0] is not None \
                and slots[0][0].startswith("base_blue_"):
            return "MID_TOP"
        if height == 2 and slots[2] is None:
            if t["owner"] == "public" or self._blue_layers(slots[:2]):
                return "TOP"
        return None

    def _reachable(self, t):
        wx, wy, level, _yaw = L.tower_stand_pose(t, team="blue")
        return self.team._route_exists("br", wx, wy, level)

    def law_candidate(self, kind, exclude=None):
        team = self.team
        profile = team.profile
        pref = profile["law"][kind]
        poses = team.gz.poses()
        cands = []
        for t in L.TOWERS:
            if not team._blue_tower_legal(t):
                continue
            zone = self.tower_zone(t)
            if kind == "anchor" and zone not in ("L1_PUB", "L2"):
                continue
            if kind == "partner":
                if pref == "L1_PRIV" and zone != "L1_PRIV":
                    continue
                if pref == "L2" and zone != "L2":
                    continue
            if exclude is not None and t["id"] == exclude["id"]:
                continue
            height, slots = team._tower_layers(t, poses)
            need = self.need_for(t, height, slots)
            if need is None or not self._reachable(t):
                continue
            score = 0.0
            if pref == zone:
                score += 30.0
            # 已经开工的塔不放弃：沉没成本在这里是真实优势。
            if height > 0:
                score += 20.0 * height
            score -= self.tower_distance(t)
            cands.append((score, t))
        if not cands:
            # fallback：仍然要求公共锚点，但不挑 L1_PUB / L2。
            fallback = profile["law"]["fallback"]
            for t in L.TOWERS:
                if not team._blue_tower_legal(t):
                    continue
                if exclude is not None and t["id"] == exclude["id"]:
                    continue
                zone = self.tower_zone(t)
                if kind == "anchor" and zone not in ("L1_PUB", "L2"):
                    continue
                if kind == "partner" and zone != ("L2" if fallback == "L2"
                                                  else "L1_PRIV"):
                    continue
                height, slots = team._tower_layers(t, poses)
                if self.need_for(t, height, slots) is None:
                    continue
                if not self._reachable(t):
                    continue
                cands.append((10.0 * height - self.tower_distance(t), t))
        if not cands:
            return None
        return max(cands, key=lambda item: item[0])[1]

    def open_towers(self, poses=None):
        """已经开工但还没封顶的塔；用于 max_open 和 3 件装载判断。"""
        team = self.team
        poses = poses if poses is not None else team.gz.poses()
        out = []
        for t in L.TOWERS:
            if not team._blue_tower_legal(t):
                continue
            height, slots = team._tower_layers(t, poses)
            if 0 < height < 3 and self.need_for(t, height, slots) is not None:
                out.append(t)
        return out

    def blue_full_count(self, poses):
        """顶色为蓝的完整塔数量（§3.5.7 只看顶色）。"""
        team = self.team
        count = 0
        for t in L.TOWERS:
            if not team._blue_tower_legal(t):
                continue
            height, slots = team._tower_layers(t, poses)
            if height != 3:
                continue
            name, kind, r33 = slots[2]
            if kind == "top" and not L.top_red_face_up(name, r33):
                count += 1
        return count

    # ------------------------------------------------------------ 需求
    def demands(self, now, elapsed):
        team = self.team
        profile = team.profile
        poses = team.gz.poses()
        remaining = team.horizon - elapsed
        out = []
        if not team.protection_ever:
            anchor = self.law_candidate("anchor")
            partner = self.law_candidate("partner", exclude=anchor)
            for target, priority in ((anchor, 130.0), (partner, 115.0)):
                if target is None:
                    continue
                height, slots = team._tower_layers(target, poses)
                need = self.need_for(target, height, slots)
                if need is not None:
                    out.append({"target": target, "need": need,
                                "priority": priority, "reason": "law"})
            # 公共塔只放了一层时，补 mid 的防守优先级高于开新塔。
            for t in L.TOWERS:
                if t["owner"] != "public" or not team._blue_tower_legal(t):
                    continue
                height, slots = team._tower_layers(t, poses)
                if (height == 1 and slots[0] is not None
                        and slots[0][0].startswith("base_blue_")):
                    out.append({"target": t, "need": "MID_TOP",
                                "priority": 108.0, "reason": "defend"})

        if (team.protection_ever and not team.stone_done
                and not team.stone_lost
                and now >= (team.stone_due or now)):
            # commit=false 的 profile 先让位给高分收尾，末段仍会拿石。
            stone_priority = 260.0
            if not profile["stone"]["commit"] and remaining > 90.0:
                stone_priority = 60.0
            out.append({"target": None, "need": "STONE",
                        "priority": stone_priority, "reason": "stone"})

        stone_pending = (team.protection_ever and not team.stone_done
                         and not team.stone_lost
                         and now < (team.stone_due or now))
        if team.protection_ever:
            weights = profile["build"]
            started = len(self.open_towers(poses))
            reserve = profile["top"]["reserve"]
            full = self.blue_full_count(poses)
            for t in L.TOWERS:
                if not team._blue_tower_legal(t):
                    continue
                zone = self.tower_zone(t)
                weight = {
                    "L1_PRIV": weights["w_home_private"],
                    "L1_PUB": weights["w_public_l1"],
                    "L2": weights["w_public_l2"],
                }[zone]
                if weight <= 0.0:
                    continue
                height, slots = team._tower_layers(t, poses)
                need = self.need_for(t, height, slots)
                if need is None:
                    continue
                # max_open：已经摊开太多塔时，不再开新塔，先把现有塔封顶。
                if (need == "PAIR" and height == 0
                        and started >= weights["max_open"]):
                    continue
                priority = 40.0 * weight
                if need == "TOP":
                    priority += 22.0 * weights["finish_first"]
                    timing = profile["top"]["timing"]
                    if timing == "early":
                        priority += 24.0
                    elif timing == "late" and remaining < 55.0:
                        priority += 55.0
                    # reserve：蓝顶还没攒够 reserve 座时更积极补顶。
                    if full < reserve:
                        priority += 10.0
                elif need == "PAIR":
                    priority += 6.0 * weights["pair_first"]
                out.append({"target": t, "need": need,
                            "priority": priority,
                            "reason": "score"})

        # 抢空位的 denier：不是封锁，只是压缩对方的便宜选项。
        if (not team.protection_ever
                and profile["contest"]["claim_empty"] > 0.0
                and self.claim_count < profile["contest"]["max_claims"]):
            for t in L.TOWERS:
                if t["owner"] != "public" or not team._blue_tower_legal(t):
                    continue
                height, slots = team._tower_layers(t, poses)
                if height == 0 and all(s is None for s in slots):
                    out.append({"target": t, "need": "PAIR",
                                "priority": 95.0
                                * profile["contest"]["claim_empty"],
                                "reason": "claim"})

        if remaining > profile["attack"]["min_remaining"]:
            for t in L.TOWERS:
                if t["owner"] != "public" or not team._blue_tower_legal(t):
                    continue
                height, slots = team._tower_layers(t, poses)
                if (height == 2 and slots[2] is None
                        and profile["attack"]["steal_2layer"] > 0.0):
                    out.append({"target": t, "need": "TOP",
                                "priority": 78.0
                                * profile["attack"]["steal_2layer"],
                                "reason": "snipe"})
                elif (height == 3 and slots[2] is not None
                      and L.top_red_face_up(slots[2][0], slots[2][2])):
                    flip_priority = (65.0 * team.attack_skill + 20.0) \
                        * profile["attack"]["flip_rate"]
                    # reflip：本来是我们 base/mid 的塔被翻顶后，回抢意愿更高。
                    if self._blue_layers(slots[:2]):
                        flip_priority *= (0.5 + 1.5
                                          * profile["top"]["reflip"])
                    out.append({
                        "target": t, "need": "FLIP",
                        "priority": flip_priority,
                        "reason": "flip"})

        # 终局/狙击 profile 需要提前囤顶；只在不影响拿石时做。
        hoard = profile["logistics"]["top_hoard"]
        if hoard > 0 and remaining > 45.0 and not stone_pending:
            if self.count_staged_tops() < hoard and sum(
                    1 for d in out if d["need"] == "TOP") == 0:
                out.append({"target": L.TOWERS[0], "need": "TOP_BUFFER",
                            "priority": 34.0, "reason": "hoard"})
        return out

    def count_staged_tops(self):
        team = self.team
        with team.lock:
            names = [e[0] for e in team.staged]
            names += [n for n, _r in team.br_carry]
        return sum(1 for name in names if L.is_top_block(name))

    # ------------------------------------------------------------ 动作
    def _points_for(self, t, need):
        level = t["level"]
        if need == "PAIR":
            return POINTS[level]["base"] + POINTS[level]["mid"]
        if need == "MID_TOP":
            return POINTS[level]["mid"] + POINTS[level]["top"]
        if need == "TOP":
            return POINTS[level]["top"]
        return 0

    def actions(self, demands, elapsed):
        team = self.team
        profile = team.profile
        remaining = team.horizon - elapsed
        margin = profile["scheduler"]["deadline_margin"]
        poses = team.gz.poses()
        now = team.t0 + elapsed
        stone_pending = (team.protection_ever and not team.stone_done
                         and not team.stone_lost
                         and now < (team.stone_due or now))
        stone_gap = ((team.stone_due or now) - now) if stone_pending else None
        out = []
        for demand in demands:
            need = demand["need"]
            if need == "STONE":
                if team.stone_done or team.stone_lost:
                    continue
                eta = 30.0
                if eta + margin > remaining:
                    continue
                out.append({**demand, "kind": "STONE", "eta": eta,
                            "value": demand["priority"]})
                continue
            if need == "TOP_BUFFER":
                out.append({**demand, "kind": "TOP_BUFFER", "eta": 13.0,
                            "value": demand["priority"]})
                continue
            target = demand["target"]
            if target is None:
                continue
            if need == "FLIP":
                if not self._reachable(target):
                    continue
                eta = self.tower_distance(target) / 1.30 + 6.0
                if eta + margin > remaining:
                    continue
                out.append({**demand, "kind": "FLIP", "eta": eta,
                            "value": demand["priority"]})
                continue
            if not self._reachable(target):
                continue
            height, slots = team._tower_layers(target, poses)
            if self.need_for(target, height, slots) != need:
                continue
            br_eta = (self.tower_distance(target) / 1.30 + 2.5
                      + (1.5 if target["level"] == "L2" else 0.0))
            if need == "PAIR":
                boxes = 3 if profile["logistics"]["load_pref"] >= 3 else 2
                tr_eta = 8.0 + 2.2 * boxes
            elif need == "MID_TOP":
                tr_eta = 13.0 + (1.0 - profile["logistics"]["mixed_trip"]) * 7.0
            else:
                tr_eta = 10.0
            eta = tr_eta + br_eta
            if eta + margin > remaining:
                continue
            # 等石窗口里只做短动作，避免拖延拿石。
            if stone_gap is not None and eta > stone_gap + 2.0:
                continue
            value = demand["priority"] + 0.15 * self._points_for(target, need)
            # 保护法还没满足时，抢一个公共 2 层塔的顶等于直接拿资格。
            if (need == "TOP" and not team.protection_ever
                    and target["owner"] == "public"):
                value += 25.0
            out.append({**demand, "kind": need, "eta": eta, "value": value})
        return out

    def choose(self, actions, elapsed):
        team = self.team
        if not actions:
            return None
        lam = 1.0 + team.profile["scheduler"]["lambda_end"] * (
            elapsed / max(1.0, team.horizon)) ** 2
        now = time.time()
        best = None
        best_u = -1e18
        for action in actions:
            utility = (action["value"] - lam * action["eta"])
            utility *= team.rng.uniform(0.97, 1.03)
            # commit_lock：刚承诺的动作在锁定期内保持粘性，避免来回换塔。
            if (self.last_action is not None and now < self.commit_until
                    and action["kind"] == self.last_action["kind"]
                    and action.get("target") is not None
                    and self.last_action.get("target") is not None
                    and action["target"]["id"]
                    == self.last_action["target"]["id"]):
                utility += 8.0
            if utility > best_u:
                best_u = utility
                best = action
        return best

    # ------------------------------------------------------------ 放置目标
    def _target_score(self, t, items, poses=None):
        team = self.team
        height, slots = team._tower_layers(t, poses)
        need = self.need_for(t, height, slots)
        if need is None:
            return -1e18
        score = 0.0
        if need == "TOP":
            score += 40.0 + 22.0 * team.profile["build"]["finish_first"]
        elif need == "MID_TOP":
            score += 32.0
        elif need == "PAIR":
            score += 22.0
        zone = self.tower_zone(t)
        score += 10.0 * {
            "L1_PRIV": team.profile["build"]["w_home_private"],
            "L1_PUB": team.profile["build"]["w_public_l1"],
            "L2": team.profile["build"]["w_public_l2"],
        }[zone]
        # 公共塔只有一层时优先补 mid，避免被对方抢层。
        if (need == "MID_TOP" and t["owner"] == "public"
                and height == 1):
            score += 18.0
        score -= 0.5 * self.tower_distance(t)
        return score

    def best_place_target(self, items):
        team = self.team
        targets = team._legal_targets_for(items)
        if not targets:
            return None
        poses = team.gz.poses()
        return max(targets, key=lambda t: self._target_score(t, items, poses))

    def best_staged_take(self, staged):
        """在缓冲料里枚举 ≤2 件的组合，返回 (target, names)。

        这一步就是“一次性 TR/BR 组合”的核心：不是固定取前两件，
        而是看哪两件能在当前塔况下形成合法、收益最高的放置序列。
        """
        team = self.team
        best = (None, [])
        best_score = -1e18
        entries = list(staged)
        poses = team.gz.poses()
        for take in (2, 1):
            if len(entries) < take:
                continue
            for combo in itertools.combinations(entries, take):
                # 放置顺序必须 base/mid 在前、top 在后；取料顺序无所谓。
                ordered = sorted(
                    combo, key=lambda e: (L.is_top_block(e[0]), e[0]))
                items = [(e[0], e[5]) for e in ordered]
                for target in team._legal_targets_for(items):
                    score = self._target_score(target, items, poses)
                    if score > best_score:
                        best_score = score
                        best = (target, [e[0] for e in ordered])
        return best

    # ------------------------------------------------------------ 执行
    def execute(self, action, elapsed):
        team = self.team
        kind = action["kind"]
        target = action.get("target")
        team._log_plan(
            kind,
            target=(target["id"] if target is not None else None),
            need=action.get("need"), reason=action.get("reason"),
            eta=round(float(action.get("eta", 0.0)), 1),
            value=round(float(action.get("value", 0.0)), 1),
            staged=len(team.staged))
        if kind == "STONE":
            if not team._try_stone():
                team.stone_due = time.time() + 5.0
            return
        if kind == "FLIP":
            team._attack_once(elapsed)
            return
        if kind == "TOP_BUFFER":
            names = team._pick_items(L.TOWERS[0], boxes=0, tops=1)
            if names:
                team._deliver_to_br(take=0)
            return
        if target is None:
            return
        if kind == "PAIR":
            boxes = 2
            # buffer_target：允许 TR 多带 1 件垫高传递区缓冲，减少回程。
            if (team.profile["logistics"]["load_pref"] >= 3
                    and len(team.staged)
                    < team.profile["logistics"]["buffer_target"]
                    and len(self.open_towers()) >= 2):
                boxes = 3
            if action.get("reason") == "claim":
                self.claim_count += 1
            names = team._pick_items(target, boxes=boxes, tops=0)
        elif kind == "MID_TOP":
            names = team._pick_items(target, boxes=1, tops=1)
        elif kind == "TOP":
            names = team._pick_items(target, boxes=0, tops=1)
        else:
            return
        if not names:
            return
        with team.lock:
            loaded = len(team.tr_carry)
        if loaded <= 0:
            return
        take = 2 if kind in ("PAIR", "MID_TOP") else 1
        take = min(take, loaded, 2)
        team.tr_target = target["id"]
        team.br_target = target["id"]
        if not team._deliver_to_br(take=take):
            return
        with team.lock:
            carried = list(team.br_carry)
        if not carried:
            return
        # 交付途中对手可能已占塔，按最新塔况重新验证目标再放。
        legal = {t["id"] for t in team._legal_targets_for(carried)}
        if target["id"] not in legal:
            target = self.best_place_target(carried)
        if target is None:
            team._stage_carried()
            return
        team._place_at_tower(target, carried)

    # ------------------------------------------------------------ 主循环
    def step(self, now, elapsed):
        team = self.team
        self.update_campaign(now, elapsed)
        with team.lock:
            tr_items = list(team.tr_carry)
            br_items = list(team.br_carry)
            staged = [list(e) for e in team.staged]
            busy = bool(team.tr_anim or team.br_anim
                        or team.tr_held or team.br_held)
        if busy:
            return
        if br_items:
            target = self.best_place_target(br_items)
            if target is not None:
                team._place_at_tower(target, br_items)
                return
            # 暂时没有合法塔位：放回传递区缓冲，绝不放场地表面。
            team._stage_carried()
            return
        if tr_items:
            take = self.desired_take(tr_items)
            team._deliver_to_br(take=take)
            return
        if staged:
            target, names = self.best_staged_take(staged)
            if target is not None and names:
                team._take_staged(names)
                with team.lock:
                    carried = list(team.br_carry)
                if carried:
                    team._place_at_tower(target, carried)
                return
        action = self.choose(self.actions(
            self.demands(now, elapsed), elapsed), elapsed)
        if action is None:
            time.sleep(team.profile["scheduler"]["idle_wait"])
            return
        self.last_action = action
        self.commit_until = now + team.profile["scheduler"]["commit_lock"]
        self.execute(action, elapsed)

    def desired_take(self, tr_items):
        team = self.team
        with team.lock:
            target_id = team.br_target or team.tr_target
        if target_id:
            for t in L.TOWERS:
                if t["id"] != target_id:
                    continue
                height, slots = team._tower_layers(t)
                need = self.need_for(t, height, slots)
                if need in ("PAIR", "MID_TOP"):
                    return min(2, len(tr_items))
                if need == "TOP":
                    return 1
        # 没有明确目标：盒子优先取 2，顶只取 1。
        boxes = sum(1 for n, _r in tr_items
                    if not L.is_top_block(n))
        return min(2, boxes) if boxes else 1
