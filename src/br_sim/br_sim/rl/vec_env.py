"""向量化快速仿真后端。

训练主进程只负责策略推理与 PPO 更新，仿真推进可以放在：
    · LocalGroup   —— 进程内多环境（默认，便于调试）；
    · ProcessGroup —— 多进程并行多环境（服务器上吃满 CPU）。

两种后端接口一致：
    obs, _ = backend.reset()
    obs, rewards, dones, terms = backend.step(action_indices)
其中 obs 是整批定长数组，terms 是 [(全局环境下标, 终局指标), ...]。

注意：候选动作列表在观测时缓存，step 只传下标，避免每步在进程间搬运
`Action` 对象；进程间只传定长特征数组。
"""

import multiprocessing as mp

import numpy as np

from .blue_adapter import BLUE_STYLES
from .fast_env import FastEnv
from .features import (
    CAND_DIM, MAX_CAND, STATE_DIM, encode_candidates, encode_state,
)


def _pad(cands):
    n = len(cands)
    out = np.zeros((MAX_CAND, CAND_DIM), dtype=np.float32)
    out[:n] = cands
    mask = np.zeros(MAX_CAND, dtype=bool)
    mask[:n] = True
    return out, mask


def observe(env):
    """返回 (候选动作列表, 状态, padding 后的候选, mask)。"""
    actions = env.legal_actions()
    if len(actions) > MAX_CAND:
        actions = actions[:MAX_CAND]
    state = encode_state(env, env.horizon)
    cands = encode_candidates(env, actions, env.horizon)
    cands_pad, mask = _pad(cands)
    return actions, state, cands_pad, mask


def observe_batch(envs):
    n = len(envs)
    states = np.zeros((n, STATE_DIM), dtype=np.float32)
    cands = np.zeros((n, MAX_CAND, CAND_DIM), dtype=np.float32)
    masks = np.zeros((n, MAX_CAND), dtype=bool)
    actions = []
    for i, env in enumerate(envs):
        acts, state, cand, mask = observe(env)
        states[i] = state
        cands[i] = cand
        masks[i] = mask
        actions.append(acts)
    return {"states": states, "cands": cands, "masks": masks}, actions


def _terminal_metrics(env):
    return {
        "red": env.red_score,
        "blue": env.blue_score,
        "blue_top": env.blue_top_score,
        "blue_stone": env.blue_stone_score,
        "margin": env.red_score - env.blue_score,
        "law": int(env.law),
        "stone": int(env.stone_delivered),
        "invalid": env.invalid,
        "style": env._style,
        "sim_time": round(env.t, 2),
        "steps": env.steps,
    }


def _cat_obs(obs_list):
    return {
        key: np.concatenate([o[key] for o in obs_list], axis=0)
        for key in ("states", "cands", "masks")
    }


def _pick_style(rng, styles):
    return styles[int(rng.integers(len(styles)))] if len(styles) > 1 else styles[0]


class LocalGroup:
    """进程内多环境：同一事件循环里串行推进。"""

    def __init__(self, envs, styles, seed=0):
        self.envs = list(envs)
        self.styles = list(styles)
        self.rng = np.random.default_rng(seed)
        self._obs = None
        self._actions = None

    @property
    def n_envs(self):
        return len(self.envs)

    def reset(self):
        self._obs, self._actions = observe_batch(self.envs)
        return self._obs, []

    def step(self, indices):
        n = self.n_envs
        rewards = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=np.float32)
        terms = []
        for i, env in enumerate(self.envs):
            action = self._actions[i][int(indices[i])]
            _state, reward, done, _info = env.step(action)
            rewards[i] = reward
            dones[i] = float(done)
            if done:
                terms.append((i, _terminal_metrics(env)))
                env.reset(seed=int(self.rng.integers(0, 2 ** 31 - 1)),
                          style=_pick_style(self.rng, self.styles))
        self._obs, self._actions = observe_batch(self.envs)
        return self._obs, rewards, dones, terms

    def close(self):
        pass


def _worker_main(conn, cfg):
    """子进程：独占一组环境，收到下标就推进，返回下一批定长观测。"""
    styles = cfg["styles"]
    envs = [
        FastEnv(horizon=cfg["horizon"], seed=cfg["seed"] + i * 997,
                style=styles[i % len(styles)])
        for i in range(cfg["envs"])
    ]
    rng = np.random.default_rng(cfg["seed"] + 7919)
    actions = None
    try:
        while True:
            cmd = conn.recv()
            if cmd is None:
                break
            if cmd == "reset":
                for env in envs:
                    env.reset(seed=int(rng.integers(0, 2 ** 31 - 1)),
                              style=_pick_style(rng, styles))
                obs, actions = observe_batch(envs)
                conn.send(obs)
                continue

            rewards = np.zeros(len(envs), dtype=np.float32)
            dones = np.zeros(len(envs), dtype=np.float32)
            terms = []
            for i, env in enumerate(envs):
                action = actions[i][int(cmd[i])]
                _state, reward, done, _info = env.step(action)
                rewards[i] = reward
                dones[i] = float(done)
                if done:
                    terms.append((i, _terminal_metrics(env)))
                    env.reset(seed=int(rng.integers(0, 2 ** 31 - 1)),
                              style=_pick_style(rng, styles))
            obs, actions = observe_batch(envs)
            conn.send((obs, rewards, dones, terms))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        conn.close()


class ProcessGroup:
    """多进程并行环境组；跨进程只传定长数组与下标。"""

    def __init__(self, total_envs, workers, horizon, styles, seed=0):
        workers = max(1, min(int(workers), int(total_envs)))
        self.styles = list(styles)
        self.conns = []
        self.procs = []
        self.sizes = []
        self.offsets = []
        ctx = mp.get_context("spawn")
        base, rem = divmod(int(total_envs), workers)
        offset = 0
        for w in range(workers):
            n = base + (1 if w < rem else 0)
            if n <= 0:
                continue
            parent, child = ctx.Pipe()
            cfg = {
                "envs": n,
                "horizon": float(horizon),
                "styles": self.styles,
                "seed": int(seed) + w * 100003 + offset,
            }
            proc = ctx.Process(target=_worker_main, args=(child, cfg),
                               daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
            self.sizes.append(n)
            self.offsets.append(offset)
            offset += n
        self.n_envs = int(total_envs)
        self._obs = None

    def reset(self):
        for conn in self.conns:
            conn.send("reset")
        obs_list = [conn.recv() for conn in self.conns]
        self._obs = _cat_obs(obs_list)
        return self._obs, []

    def step(self, indices):
        indices = np.asarray(indices).reshape(-1)
        for conn, offset, size in zip(self.conns, self.offsets, self.sizes):
            conn.send([int(x) for x in indices[offset:offset + size]])

        rewards = []
        dones = []
        terms = []
        obs_list = []
        for conn, offset in zip(self.conns, self.offsets):
            obs, reward, done, term = conn.recv()
            obs_list.append(obs)
            rewards.append(reward)
            dones.append(done)
            terms.extend([(i + offset, m) for i, m in term])
        self._obs = _cat_obs(obs_list)
        return (self._obs, np.concatenate(rewards), np.concatenate(dones),
                terms)

    def close(self):
        for conn in self.conns:
            try:
                conn.send(None)
            except (BrokenPipeError, EOFError):
                pass
        for proc in self.procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()


BLUE_STYLE_NAMES = list(BLUE_STYLES)
