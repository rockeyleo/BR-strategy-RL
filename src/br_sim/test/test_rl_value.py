"""RL 环境与部署桥接的关键回归测试。

运行：
  PYTHONPATH=src/br_sim python3 -m unittest discover -s src/br_sim/test -v
"""

import os
import tempfile
import unittest

import numpy as np

from br_sim.rl import actions as A
from br_sim.rl.fast_env import FastEnv
from br_sim.rl.fast_env_const import TOWER_IDS, TOWER_META


class TestFastEnv(unittest.TestCase):
    def test_build_full_tower_with_one_block_type(self):
        env = FastEnv(horizon=180.0, seed=7, style="balanced")
        env.transfer["base"] = 2
        env.transfer["top"] = 1
        env._observe_transfer()
        tid = "L1_SW"
        env._observe_tower(tid)
        seq = [
            A.Action(A.GOTO_TRANSFER),
            A.Action(A.PICK, item="base"),
            A.Action(A.PLACE_TOWER, tid, "base"),
            A.Action(A.PICK, item="base"),
            A.Action(A.PLACE_TOWER, tid, "mid"),
            A.Action(A.PICK, item="top"),
            A.Action(A.PLACE_TOWER, tid, "top"),
        ]
        for action in seq:
            for _ in range(20):
                self.assertIn(action, env.legal_actions(), action.describe())
                _state, _reward, _done, info = env.step(action)
                if not info["failed"]:
                    break
            self.assertFalse(info["invalid"], action.describe())
        self.assertEqual(env.towers[tid].stack, ["base", "mid"])
        self.assertEqual(env.towers[tid].top, "red")
        self.assertEqual(env.red_score, 70)

    def test_legal_actions_never_empty(self):
        for style in ("balanced", "fast", "law", "flip", "fortress"):
            env = FastEnv(horizon=60.0, seed=3, style=style)
            while not env.done:
                actions = env.legal_actions()
                self.assertTrue(actions, style)
                env.step(actions[0])

    def test_state_has_no_privileged_fields(self):
        """蓝方比分和 TR 未来事件都不能进红方特征。"""
        from br_sim.rl.features import encode_state
        env = FastEnv(horizon=60.0, seed=5, style="balanced")
        before = encode_state(env, env.horizon)
        env.blue_score = 999
        env.tr.stone_at = env.t + 1.0
        after = encode_state(env, env.horizon)
        np.testing.assert_array_equal(before, after)

    def test_terminal_reward_ignores_blue_base_points(self):
        def terminal_reward(blue_base=0, blue_top=0):
            env = FastEnv(horizon=10.0, seed=2, style="balanced")
            env.blue.next_t = 1e9
            env.t = env.horizon - 0.1
            env.red_score = 200
            env.blue_score = 100 + blue_base
            env.blue_top_score = blue_top
            _s, reward, done, _info = env.step(A.Action(A.HOLD))
            self.assertTrue(done)
            return reward

        base_reward = terminal_reward()
        self.assertAlmostEqual(terminal_reward(blue_base=100), base_reward,
                               places=6)
        # 蓝方塔顶分仍然在终局扣红方：100 分 = -1.0。
        self.assertLess(terminal_reward(blue_top=100), base_reward - 0.9)

    def test_observation_gives_info_reward(self):
        env = FastEnv(horizon=60.0, seed=3, style="balanced")
        env.blue.next_t = 1e9
        env.t = 5.0
        tid = "L1_SW"
        # 存在性传感器会免费给出“有塔顶”，颜色仍要靠相机：这里验证
        # 首次相机确认颜色比已经看过一次多拿信息奖励。
        env.towers[tid].stack = ["base", "mid"]
        env.towers[tid].top = "red"
        env.step(A.Action(A.GOTO_TRANSFER))
        fresh = 0.0
        for _ in range(20):
            _s, fresh, _d, info = env.step(A.Action(A.OBSERVE_TOP, tid))
            if not info["failed"]:
                break

        env2 = FastEnv(horizon=60.0, seed=3, style="balanced")
        env2.blue.next_t = 1e9
        env2.t = 5.0
        env2.towers[tid].stack = ["base", "mid"]
        env2.towers[tid].top = "red"
        env2.step(A.Action(A.GOTO_TRANSFER))
        env2._observe_tower(tid)
        known = 0.0
        for _ in range(20):
            _s, known, _d, info = env2.step(A.Action(A.OBSERVE_TOP, tid))
            if not info["failed"]:
                break
        self.assertGreater(fresh - known, 0.015)

    def test_low_confidence_penalty_is_capped(self):
        env = FastEnv(horizon=140.0, seed=4, style="balanced")
        env.blue.next_t = 1e9
        for tid in TOWER_IDS:
            env._observe_tower(tid)
        env._observe_transfer()
        while not env.done:
            env.step(A.Action(A.HOLD))
        self.assertAlmostEqual(env.conf_penalty_total, -0.3, places=6)

    def test_blue_does_not_refresh_red_belief(self):
        env = FastEnv(horizon=180.0, seed=1, style="flip")
        tid = "L2_SW"
        env.towers[tid].stack = ["base", "mid"]
        env.towers[tid].top = "red"
        env._observe_tower(tid)
        self.assertEqual(env.towers[tid].seen_color, "red")
        # 蓝方把顶翻蓝，但红方信念必须仍是“红”，直到自己再看一次。
        env.towers[tid].top = "blue"
        self.assertEqual(env.towers[tid].seen_color, "red")

    def test_look_occluded_by_nearer_tower(self):
        env = FastEnv(horizon=180.0, seed=5, style="balanced")
        env.blue.next_t = 1e9
        env.pos = (-4.5, -2.75)
        env.level = "L1"
        env.ever_l1 = True
        env.towers["L1_SW"].stack = ["base", "mid"]
        env.towers["L1_P_S"].body_known = False
        env.towers["L1_P_S"].top_known = False
        env.towers["L1_P_S"].seen_top = False
        # L1_SW 更高且更近，挡住到 L1_P_S 的视线。
        self.assertTrue(env.look_blocked("L1_P_S"))
        action = A.Action(A.LOOK_TOP, "L1_P_S")
        self.assertNotIn(action, env.legal_actions())
        _s, _r, _d, info = env.step(action)
        self.assertFalse(info["invalid"])
        # 彩色相机被挡：颜色没刷新；但 170° 存在性传感器仍在 5.5 m 内
        # 看到了塔体，所以 top_known 会被被动置真。
        self.assertIsNone(env.towers["L1_P_S"].seen_color)
        self.assertFalse(env.towers["L1_P_S"].seen_top)


def _synthetic_obs():
    towers = []
    for tid, meta in TOWER_META.items():
        towers.append({
            "id": tid, "level": meta["level"], "owner": meta["owner"],
            "visible": False, "stack": [], "known_stack": [],
            "known_stack_size": 0, "observed_before": False,
            "placeable": tid not in ("L1_SE", "L1_NE"),
            "hostile": False, "top_present": False,
            "top_presence_known": False, "top_color": "unknown",
            "top_checked_age_sec": None, "top_color_age_sec": None,
            "flip_cooldown_sec": 0.0, "eta_sec": 8.0,
        })
    for tower in towers:
        if tower["id"] == "L1_SW":
            tower.update(visible=True, observed_before=True, state="empty")
    return {
        "time_left": 150.0,
        "match": {"score": 100.0, "elapsed_sec": 30.0, "wta_urgency": 0.1},
        "robot": {"level": "L1", "carried": None, "carried_count": 0,
                  "state": "idle", "pose": [-2.6, -1.15]},
        "zones": {
            "TRANSFER": {"visible": True, "at_stand": True,
                         "items": ["base"], "last_items": ["base"],
                         "stacks": "1", "eta_sec": 6.0},
            "VANTAGE": {"at_stand": False, "eta_sec": 9.0},
        },
        "towers": towers,
        "stone": {"location": "unknown"},
        "timing": {"transfer_last_scan_age_sec": 1.0,
                   "estimated_wait_sec": 0.0,
                   "items_waiting_at_transfer": True},
        "law": {"satisfied": False},
        "penalty": {"total": 0},
    }


def _candidates():
    return [
        {"id": "c0", "op": "PICK", "args": {"item": "base"},
         "utility": 60.0, "eta_sec": 8.0},
        {"id": "c1", "op": "OBSERVE_TOP", "args": {"tower": "L2_SW"},
         "utility": 35.0, "eta_sec": 10.0},
        {"id": "c2", "op": "GOTO_ZONE", "args": {"zone": "VANTAGE"},
         "utility": 10.0, "eta_sec": 9.0},
        {"id": "c3", "op": "HOLD", "args": {"seconds": 2},
         "utility": 1.0, "eta_sec": 2.0},
    ]


class TestValueBackend(unittest.TestCase):
    def test_fallback_without_weights(self):
        from br_sim.backends.value_backend import ValueBackend
        backend = ValueBackend(weights="/nonexistent/model.npz")
        picked = backend.choose(_synthetic_obs(), _candidates())
        self.assertEqual(picked["id"], "c0")
        self.assertIn("weights missing", picked["reason"])

    def test_numpy_matches_torch_and_chooses(self):
        torch = __import__("torch")
        from br_sim.rl.policy import CandidatePolicy
        from br_sim.rl.features import STATE_DIM, CAND_DIM
        from br_sim.rl.export import export
        from br_sim.backends.value_backend import ValueBackend, _NumpyPolicy

        torch.manual_seed(3)
        policy = CandidatePolicy(STATE_DIM, CAND_DIM, 64)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ppo.pt")
            npz = os.path.join(tmp, "policy.npz")
            torch.save({"model": policy.state_dict(),
                        "config": {"hidden": 64}, "steps": 0,
                        "update": 0}, ckpt)
            export(ckpt, npz)

            rng = np.random.default_rng(0)
            state = rng.normal(size=STATE_DIM).astype(np.float32)
            cands = rng.normal(size=(6, CAND_DIM)).astype(np.float32)
            with torch.no_grad():
                q_torch, _v = policy(
                    torch.as_tensor(state)[None],
                    torch.as_tensor(cands)[None],
                    torch.ones(1, 6, dtype=torch.bool))
            q_numpy = _NumpyPolicy(npz).q_values(
                state.astype(np.float64), cands.astype(np.float64))
            np.testing.assert_allclose(
                q_torch[0].numpy(), q_numpy, rtol=1e-5, atol=1e-5)

            backend = ValueBackend(weights=npz, alpha=0.5)
            picked = backend.choose(_synthetic_obs(), _candidates())
            self.assertIn(picked["id"], [c["id"] for c in _candidates()])
            self.assertGreater(picked["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
