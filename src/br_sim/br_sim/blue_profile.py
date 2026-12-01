#!/usr/bin/env python3
"""蓝方策略 profile：只描述偏好、能力和调度旋钮。

profile 不包含时间表。具体拿几座塔、先拿哪一层、什么时候转去拿石，
由 BluePlanner 每局根据 profile + 当前场面在线计算。
"""

import copy
import hashlib
import json

DEFAULTS = {
    "name": "balanced_L2",
    "law": {
        "anchor": "L2",          # L1_PUB / L2
        "partner": "L1_PRIV",    # L1_PRIV / L2
        "fallback": "L1_PUB",    # L1_PUB / L2
    },
    "stone": {"delay_min": 0.0, "delay_max": 5.0, "commit": True},
    "build": {
        "w_home_private": 0.30,
        "w_public_l1": 0.30,
        "w_public_l2": 0.60,
        "pair_first": 1.0,
        "finish_first": 0.9,
        "max_open": 3,
    },
    "top": {"timing": "by_owner", "reserve": 1, "reflip": 0.5},
    "attack": {
        "flip_rate": 0.20,
        "prefer": ["L2", "L1_PUB"],
        "steal_2layer": 0.30,
        "min_remaining": 25.0,
    },
    "contest": {"claim_empty": 0.0, "max_claims": 0},
    "logistics": {
        "load_pref": 2,          # 2 / 3
        "mixed_trip": 0.35,      # 0..1，混合 trip 的绕行容忍度
        "top_hoard": 0,          # 额外囤顶数量
        "buffer_target": 1,      # 传递区目标缓冲
    },
    "scheduler": {
        "replan_period": 0.4,
        "deadline_margin": 4.0,
        "idle_wait": 1.0,
        "commit_lock": 6.0,
        "lambda_end": 1.2,
    },
    "perf": {
        "reach_l2_from_l1": False,
    },
}

# 只写与 DEFAULTS 的差异，读取时做深合并。
PRESETS = {
    "balanced_L2": {},
    "law_racer": {
        "law": {"anchor": "L1_PUB", "partner": "L1_PRIV", "fallback": "L2"},
        "stone": {"delay_min": 0.0, "delay_max": 3.0},
        "build": {"w_home_private": 0.35, "w_public_l1": 0.55,
                  "w_public_l2": 0.20, "finish_first": 0.7},
        "attack": {"flip_rate": 0.10, "steal_2layer": 0.0},
        "logistics": {"load_pref": 2, "mixed_trip": 0.05},
        "scheduler": {"lambda_end": 1.4},
    },
    "L2_double": {
        "law": {"anchor": "L2", "partner": "L2", "fallback": "L1_PUB"},
        "stone": {"delay_min": 5.0, "delay_max": 15.0},
        "build": {"w_home_private": 0.20, "w_public_l1": 0.20,
                  "w_public_l2": 1.00, "finish_first": 0.8},
        "attack": {"flip_rate": 0.10},
        "logistics": {"load_pref": 2, "mixed_trip": 0.25},
    },
    "sniper": {
        "law": {"anchor": "L2", "partner": "L1_PRIV", "fallback": "L1_PUB"},
        "top": {"timing": "late", "reserve": 2, "reflip": 0.6},
        "build": {"finish_first": 1.0},
        "attack": {"flip_rate": 0.20, "steal_2layer": 1.0,
                   "prefer": ["L2", "L1_PUB"]},
        "logistics": {"load_pref": 2, "mixed_trip": 0.10},
        "scheduler": {"lambda_end": 1.6},
    },
    "flip_hunter": {
        "law": {"anchor": "L1_PUB", "partner": "L1_PRIV", "fallback": "L2"},
        "stone": {"delay_min": 0.0, "delay_max": 3.0},
        "build": {"w_public_l2": 0.45, "finish_first": 0.8},
        "attack": {"flip_rate": 0.75, "prefer": ["L2", "L1_PUB"],
                   "steal_2layer": 0.20, "min_remaining": 20.0},
        "scheduler": {"lambda_end": 1.1},
    },
    "fortress": {
        "law": {"anchor": "L1_PUB", "partner": "L1_PRIV",
                "fallback": "L1_PUB"},
        "build": {"w_home_private": 0.65, "w_public_l1": 0.35,
                  "w_public_l2": 0.05},
        "attack": {"flip_rate": 0.05, "steal_2layer": 0.0},
        "logistics": {"load_pref": 2, "mixed_trip": 0.15},
    },
    "endgame_top": {
        "law": {"anchor": "L2", "partner": "L1_PRIV", "fallback": "L1_PUB"},
        "top": {"timing": "late", "reserve": 3, "reflip": 0.6},
        "attack": {"flip_rate": 0.45, "prefer": ["L2", "L1_PUB"]},
        "logistics": {"load_pref": 3, "top_hoard": 2, "buffer_target": 2},
        "scheduler": {"lambda_end": 1.3},
    },
    "denier": {
        "law": {"anchor": "L1_PUB", "partner": "L1_PRIV", "fallback": "L2"},
        "build": {"w_home_private": 0.30, "w_public_l1": 0.55,
                  "w_public_l2": 0.55},
        "contest": {"claim_empty": 1.0, "max_claims": 2},
        "attack": {"flip_rate": 0.10, "steal_2layer": 0.20},
        "logistics": {"load_pref": 2, "mixed_trip": 0.10},
    },
}

_LAW_ANCHORS = ("L1_PUB", "L2")
_LAW_PARTNERS = ("L1_PRIV", "L2")
_LAW_FALLBACKS = ("L1_PUB", "L2", "L1_PRIV")
_TOP_TIMINGS = ("early", "late", "by_owner")
_ATTACK_LEVELS = ("L2", "L1_PUB")

# 给控制台/日志用的中文说明：只解释打法，不参与任何计算。
PRESET_DOCS = {
    "balanced_L2": {
        "label": "均衡 L2",
        "desc": "默认均衡打法：先拿公共 L2，保护法与得分兼顾，适合作为基准。",
    },
    "law_racer": {
        "label": "抢法流",
        "desc": "优先满足保护法：公共 L1 锚点 + 专属搭档，法成后尽早拿石。",
    },
    "L2_double": {
        "label": "L2 双塔",
        "desc": "两座公共 L2 都抢，晚拿石，靠高空公共塔压制。",
    },
    "sniper": {
        "label": "顶塔狙击",
        "desc": "守顶/抢顶优先，靠公共塔顶色和终局翻顶取分。",
    },
    "flip_hunter": {
        "label": "翻顶猎人",
        "desc": "高频翻顶，专抢对方公共塔顶，适合对抗堆塔流。",
    },
    "fortress": {
        "label": "堡垒",
        "desc": "优先本方 L1 专属塔，低攻击、稳守自家塔。",
    },
    "endgame_top": {
        "label": "终局囤顶",
        "desc": "提前囤天空块，终局集中封顶/翻顶，TR 可带 3 件。",
    },
    "denier": {
        "label": "封锁者",
        "desc": "抢公共空位、压缩对手选项，拖慢对方建塔节奏。",
    },
}

CUSTOM_DOC = {
    "label": "自定义 JSON",
    "desc": "按字段覆盖默认值；未写的字段自动继承 balanced_L2，启动后可在"
            "“蓝方计划”下方查看实际生效参数。",
}


def preset_catalog():
    """给 UI 的 profile 目录（中文名 + 一句解释）。"""
    out = []
    for name in PRESETS:
        info = PRESET_DOCS.get(name, {})
        out.append({"key": name,
                    "label": info.get("label", name),
                    "desc": info.get("desc", "")})
    out.append({"key": "custom", **CUSTOM_DOC})
    return out



def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _num(value, lo, hi, default):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out:  # NaN
        return default
    return max(lo, min(hi, out))


def _choice(value, allowed, default):
    text = str(value)
    return text if text in allowed else default


def normalize_profile(data):
    """把任意输入收敛成完整、可安全使用的 profile。"""
    merged = _deep_merge(DEFAULTS, data or {})
    name = str(merged.get("name") or "custom")
    law = merged["law"]
    stone = merged["stone"]
    build = merged["build"]
    top = merged["top"]
    attack = merged["attack"]
    contest = merged["contest"]
    logistics = merged["logistics"]
    scheduler = merged["scheduler"]
    perf = merged["perf"]

    prefer = []
    for item in attack.get("prefer") or []:
        level = str(item)
        if level in _ATTACK_LEVELS and level not in prefer:
            prefer.append(level)
    if not prefer:
        prefer = ["L2", "L1_PUB"]

    return {
        "name": name,
        "law": {
            "anchor": _choice(law.get("anchor"), _LAW_ANCHORS, "L2"),
            "partner": _choice(law.get("partner"), _LAW_PARTNERS, "L1_PRIV"),
            "fallback": _choice(law.get("fallback"), _LAW_FALLBACKS, "L1_PUB"),
        },
        "stone": {
            "delay_min": _num(stone.get("delay_min"), 0.0, 90.0, 0.0),
            "delay_max": _num(stone.get("delay_max"), 0.0, 90.0, 5.0),
            "commit": bool(stone.get("commit", True)),
        },
        "build": {
            "w_home_private": _num(build.get("w_home_private"), 0.0, 2.0, 0.3),
            "w_public_l1": _num(build.get("w_public_l1"), 0.0, 2.0, 0.3),
            "w_public_l2": _num(build.get("w_public_l2"), 0.0, 2.0, 0.6),
            "pair_first": _num(build.get("pair_first"), 0.0, 2.0, 1.0),
            "finish_first": _num(build.get("finish_first"), 0.0, 2.0, 0.9),
            "max_open": int(_num(build.get("max_open"), 1, 6, 3)),
        },
        "top": {
            "timing": _choice(top.get("timing"), _TOP_TIMINGS, "by_owner"),
            "reserve": int(_num(top.get("reserve"), 0, 6, 1)),
            "reflip": _num(top.get("reflip"), 0.0, 1.0, 0.5),
        },
        "attack": {
            "flip_rate": _num(attack.get("flip_rate"), 0.0, 1.0, 0.2),
            "prefer": prefer,
            "steal_2layer": _num(attack.get("steal_2layer"), 0.0, 1.0, 0.3),
            "min_remaining": _num(attack.get("min_remaining"), 5.0, 90.0,
                                  25.0),
        },
        "contest": {
            "claim_empty": _num(contest.get("claim_empty"), 0.0, 1.0, 0.0),
            "max_claims": int(_num(contest.get("max_claims"), 0, 6, 0)),
        },
        "logistics": {
            "load_pref": int(_num(logistics.get("load_pref"), 2, 3, 2)),
            "mixed_trip": _num(logistics.get("mixed_trip"), 0.0, 1.0, 0.35),
            "top_hoard": int(_num(logistics.get("top_hoard"), 0, 6, 0)),
            "buffer_target": int(_num(logistics.get("buffer_target"), 0, 3, 1)),
        },
        "scheduler": {
            "replan_period": _num(scheduler.get("replan_period"), 0.1, 3.0,
                                  0.4),
            "deadline_margin": _num(scheduler.get("deadline_margin"), 0.5,
                                    30.0, 4.0),
            "idle_wait": _num(scheduler.get("idle_wait"), 0.1, 5.0, 1.0),
            "commit_lock": _num(scheduler.get("commit_lock"), 0.0, 60.0, 6.0),
            "lambda_end": _num(scheduler.get("lambda_end"), 0.0, 4.0, 1.2),
        },
        "perf": {
            "reach_l2_from_l1": bool(perf.get("reach_l2_from_l1", False)),
        },
    }


def load_profile(raw=""):
    """接受 preset 名字或完整 JSON，返回 (profile, key)。

    key 用于启动层把 profile 并入种子，保证同一 seed 下改 profile 会换局。
    """
    text = str(raw or "").strip()
    if not text:
        text = "balanced_L2"
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("profile JSON 解析失败：%s" % exc)
        if not isinstance(data, dict):
            raise ValueError("profile JSON 必须是对象")
        base = data
        canonical = json.dumps(data, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"))
        key = "json:" + hashlib.sha256(
            canonical.encode("utf-8")).hexdigest()[:16]
    else:
        if text not in PRESETS:
            raise ValueError("未知 profile：%s（可用：%s）"
                             % (text, ", ".join(sorted(PRESETS))))
        base = {"name": text}
        key = "preset:" + text
    profile = normalize_profile(
        _deep_merge(DEFAULTS, _deep_merge(PRESETS.get(
            str(base.get("name")), {}), base)))
    if text.startswith("{"):
        profile["name"] = str(base.get("name") or "custom")
    return profile, key


def load_profile_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return load_profile(json.dumps(data, ensure_ascii=False))


def profile_summary(profile):
    """给日志/UI 的紧凑摘要。"""
    return {
        "name": profile["name"],
        "law": dict(profile["law"]),
        "stone": dict(profile["stone"]),
        "build": dict(profile["build"]),
        "top": dict(profile["top"]),
        "attack": dict(profile["attack"]),
        "contest": dict(profile["contest"]),
        "logistics": dict(profile["logistics"]),
        "scheduler": dict(profile["scheduler"]),
        "perf": dict(profile["perf"]),
    }


def preset_names():
    return sorted(PRESETS)
