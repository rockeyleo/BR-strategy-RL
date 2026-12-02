"""PPO 训练入口（服务器版）。

特性：
    · 批量推理：每轮 rollout 对全部并行环境一次前向；
    · 并行仿真：`--workers N` 用多进程推进环境，0 表示进程内；
    · 断点续训：`--resume ckpt.pt` 恢复权重/优化器/步数，`--save-every` 周期保存；
    · 指标日志：默认写 `<out 目录>/metrics.jsonl`，方便远程监控；
    · 设备自适应：`--device auto` 有 CUDA 就用 CUDA。

示例：
  PYTHONPATH=src/br_sim python3 -m br_sim.rl.train \
      --steps 2000000 --envs 16 --workers 8 --horizon 180 \
      --rollout 64 --epochs 4 --out runs/ppo.pt
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from .blue_adapter import BLUE_STYLES
from .fast_env import FastEnv
from .features import CAND_DIM, MAX_CAND, STATE_DIM
from .policy import CandidatePolicy
from .ppo import PPOConfig, compute_gae, ppo_update
from .vec_env import LocalGroup, ProcessGroup, observe


class Traj:
    def __init__(self):
        self.states = []
        self.cands = []
        self.masks = []
        self.actions = []
        self.logps = []
        self.values = []
        self.rewards = []
        self.dones = []


def episode_row(env, ret, style=None, seed=None):
    """一局结束时的明细，训练/评估/单独评估共用同一字段名。"""
    return {
        "style": style if style is not None else env._style,
        "seed": seed,
        "red": env.red_score,
        "blue": env.blue_score,
        "blue_top": env.blue_top_score,
        "blue_stone": env.blue_stone_score,
        "margin": env.red_score - env.blue_score,
        "law": int(env.law),
        "stone": int(env.stone_delivered),
        "invalid": env.invalid,
        "sim_time": round(env.t, 2),
        "steps": env.steps,
        "return": round(float(ret), 4),
    }


def evaluate(policy, device, horizon, styles, episodes, seed):
    """贪心跑固定种子的小评估集（多局并批推进）。

    返回值里 `rows` 是逐局明细（写入 episodes.jsonl 用），其余是聚合值。
    多局在同一批里推进，策略只做一次批量前向，评估耗时随局数亚线性增长，
    避免周期评估把训练主循环卡住。
    """
    jobs = [(style, seed + s_idx * 1000 + ep)
            for s_idx, style in enumerate(styles)
            for ep in range(episodes)]
    if not jobs:
        return {"red": 0.0, "blue": 0.0, "win": 0.0,
                "law": 0.0, "stone": 0.0, "rows": []}
    envs = [FastEnv(horizon=horizon, seed=job_seed, style=job_style)
            for job_style, job_seed in jobs]
    rets = [0.0] * len(envs)
    rows = [None] * len(envs)
    active = list(range(len(envs)))
    while active:
        states = np.zeros((len(active), STATE_DIM), dtype=np.float32)
        cands = np.zeros((len(active), MAX_CAND, CAND_DIM), dtype=np.float32)
        masks = np.zeros((len(active), MAX_CAND), dtype=bool)
        cand_actions = []
        for k, i in enumerate(active):
            acts, state, cand, mask = observe(envs[i])
            states[k] = state
            cands[k] = cand
            masks[k] = mask
            cand_actions.append(acts)
        with torch.no_grad():
            idx = policy.act_batch(
                torch.as_tensor(states, device=device),
                torch.as_tensor(cands, device=device),
                torch.as_tensor(masks, device=device),
                deterministic=True)[0].cpu().numpy()
        still = []
        for k, i in enumerate(active):
            action = cand_actions[k][int(idx[k])]
            _s, reward, done, _info = envs[i].step(action)
            rets[i] += float(reward)
            if done:
                rows[i] = episode_row(envs[i], rets[i],
                                      style=jobs[i][0], seed=jobs[i][1])
            else:
                still.append(i)
        active = still
    return {
        "red": float(np.mean([r["red"] for r in rows])),
        "blue": float(np.mean([r["blue"] for r in rows])),
        "win": float(np.mean([r["red"] > r["blue"] for r in rows])),
        "law": float(np.mean([r["law"] for r in rows])),
        "stone": float(np.mean([r["stone"] for r in rows])),
        "rows": rows,
    }


def finish(traj, last_value, gamma, lam, batch):
    if not traj.states:
        return
    returns, advs = compute_gae(
        traj.rewards, traj.values, traj.dones, last_value, gamma, lam)
    batch["states"].extend(traj.states)
    batch["cands"].extend(traj.cands)
    batch["masks"].extend(traj.masks)
    batch["actions"].extend(traj.actions)
    batch["logp"].extend(traj.logps)
    batch["returns"].extend(returns)
    batch["advantages"].extend(advs)


def to_batch_tensors(batch, device):
    return {
        "states": torch.as_tensor(np.stack(batch["states"]), dtype=torch.float32,
                                  device=device),
        "cands": torch.as_tensor(np.stack(batch["cands"]), dtype=torch.float32,
                                 device=device),
        "mask": torch.as_tensor(np.stack(batch["masks"]), dtype=torch.bool,
                                device=device),
        "actions": torch.as_tensor(batch["actions"], dtype=torch.long,
                                   device=device),
        "logp": torch.as_tensor(batch["logp"], dtype=torch.float32,
                                device=device),
        "returns": torch.as_tensor(batch["returns"], dtype=torch.float32,
                                   device=device),
        "advantages": torch.as_tensor(batch["advantages"], dtype=torch.float32,
                                      device=device),
    }


def _atomic_save(payload, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_json(payload, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _parse_styles(raw):
    raw = (raw or "league").strip()
    if raw == "league":
        return list(BLUE_STYLES)
    styles = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in styles if s not in BLUE_STYLES]
    if unknown:
        raise SystemExit("未知蓝方 profile: %s（可选 %s）"
                         % (",".join(unknown), ",".join(BLUE_STYLES)))
    return styles or list(BLUE_STYLES)


def _resolve_workers(raw, envs):
    """`--workers auto`：按 CPU 核数分一半给仿真，至少 2 个进程。"""
    text = str(raw).strip().lower()
    if text in ("auto", "-1"):
        cores = os.cpu_count() or 4
        return max(1, min(int(envs), max(2, cores // 2)))
    return int(raw)


def _resolve_device(raw):
    if raw and raw != "auto":
        return torch.device(raw)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_backend(args, styles):
    if args.workers and args.workers > 1:
        return ProcessGroup(args.envs, args.workers, args.horizon,
                            styles, seed=args.seed)
    envs = [
        FastEnv(horizon=args.horizon,
                seed=args.seed + 1000 * i,
                style=styles[i % len(styles)])
        for i in range(args.envs)
    ]
    return LocalGroup(envs, styles, seed=args.seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", default="0",
                    help="仿真子进程数；0 表示进程内串行推进，auto 按核数自动")
    ap.add_argument("--horizon", type=float, default=180.0)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--style", default="league",
                    help="league 或逗号分隔的 %s" % ",".join(BLUE_STYLES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/ppo.pt")
    ap.add_argument("--resume", default="",
                    help="从 checkpoint 续训")
    ap.add_argument("--save-every", type=int, default=10,
                    help="每 N 次更新覆盖保存一次；0 只在结束时保存")
    ap.add_argument("--log", default="",
                    help="JSONL 指标日志路径；默认 <out 目录>/metrics.jsonl")
    ap.add_argument("--episode-log", default="",
                    help="逐局明细 JSONL；默认 <out 目录>/episodes.jsonl")
    ap.add_argument("--eval-every", type=int, default=10,
                    help="每 N 次更新做一次贪心评估；0 关闭")
    ap.add_argument("--eval-episodes", type=int, default=3,
                    help="每个蓝方 profile 的评估局数")
    ap.add_argument("--best-out", default="",
                    help="按评估胜率保存最佳模型；默认 <out 目录>/best.pt")
    ap.add_argument("--config", default="",
                    help="JSON 配置文件，命令行显式参数优先")
    pre_args = ap.parse_args()
    if pre_args.config:
        with open(pre_args.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        known = {action.dest for action in ap._actions}
        ap.set_defaults(**{k: v for k, v in cfg.items() if k in known})
        args = ap.parse_args()
    else:
        args = pre_args

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
    styles = _parse_styles(args.style)
    args.workers = _resolve_workers(args.workers, args.envs)
    cores = os.cpu_count() or 4
    if device.type == "cuda":
        # 主进程只做推理/PPO，仿真进程才是 CPU 大户；限制线程数防止抢核。
        torch.set_num_threads(min(8, cores))
    elif args.workers > 1:
        torch.set_num_threads(max(1, cores - args.workers))

    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        cfg = checkpoint.get("config") or {}
        if cfg.get("hidden"):
            args.hidden = int(cfg["hidden"])

    policy = CandidatePolicy(STATE_DIM, CAND_DIM, args.hidden).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    ppo_cfg = PPOConfig(gamma=args.gamma, lam=args.lam, epochs=args.epochs,
                        minibatch=args.minibatch, lr=args.lr)

    step_count = 0
    update = 0
    if checkpoint is not None:
        policy.load_state_dict(checkpoint["model"])
        if checkpoint.get("optimizer"):
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        step_count = int(checkpoint.get("steps", 0))
        update = int(checkpoint.get("update", 0))
        print("resume %s: steps=%d updates=%d"
              % (args.resume, step_count, update))

    log_path = args.log or os.path.join(
        os.path.dirname(args.out) or ".", "metrics.jsonl")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8")
    episode_path = args.episode_log or os.path.join(
        os.path.dirname(args.out) or ".", "episodes.jsonl")
    os.makedirs(os.path.dirname(episode_path) or ".", exist_ok=True)
    episode_file = open(episode_path, "a", encoding="utf-8")

    def log_episode(row):
        episode_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    best_out = args.best_out or os.path.join(
        os.path.dirname(args.out) or ".", "best.pt")
    run_cfg_path = os.path.join(
        os.path.dirname(args.out) or ".", "run_config.json")
    _atomic_json(vars(args), run_cfg_path)
    best_key = (-1.0, -1e9)

    backend = _build_backend(args, styles)
    n_envs = backend.n_envs
    obs, _ = backend.reset()
    mode = ("%d 个仿真进程" % args.workers if args.workers > 1
            else "进程内")
    print("device %s | envs %d（%s）| horizon %.0fs | rollout %d | styles %s"
          % (device, n_envs, mode, args.horizon, args.rollout,
             ",".join(styles)), flush=True)
    trajs = [Traj() for _ in range(n_envs)]
    ep_returns = np.zeros(n_envs, dtype=np.float64)
    stats = []
    last_steps = step_count
    last_time = time.time()
    t_start = time.time()

    def save(tag="", path=None):
        payload = {
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "steps": step_count,
            "update": update,
            "args": vars(args),
            "config": {
                "state_dim": STATE_DIM,
                "cand_dim": CAND_DIM,
                "hidden": args.hidden,
                "horizon": args.horizon,
            },
        }
        _atomic_save(payload, path or args.out)
        if tag:
            print("saved %s (%s)" % (path or args.out, tag), flush=True)

    try:
        while step_count < args.steps:
            batch = {k: [] for k in (
                "states", "cands", "masks", "actions", "logp",
                "returns", "advantages")}
            for _ in range(args.rollout):
                states_t = torch.as_tensor(obs["states"], device=device)
                cands_t = torch.as_tensor(obs["cands"], device=device)
                masks_t = torch.as_tensor(obs["masks"], device=device)
                idx_t, logp_t, value_t = policy.act_batch(
                    states_t, cands_t, masks_t)
                idx_np = idx_t.cpu().numpy()
                logp_np = logp_t.cpu().numpy()
                value_np = value_t.cpu().numpy()

                next_obs, rewards, dones, terms = backend.step(idx_np)
                for i in range(n_envs):
                    traj = trajs[i]
                    traj.states.append(obs["states"][i])
                    traj.cands.append(obs["cands"][i])
                    traj.masks.append(obs["masks"][i])
                    traj.actions.append(int(idx_np[i]))
                    traj.logps.append(float(logp_np[i]))
                    traj.values.append(float(value_np[i]))
                    traj.rewards.append(float(rewards[i]))
                    traj.dones.append(float(dones[i]))
                    ep_returns[i] += float(rewards[i])
                for i, metrics in terms:
                    ret = float(ep_returns[i])
                    stats.append(dict(metrics, ret=ret))
                    log_episode(dict(metrics, kind="train", update=update + 1,
                                     global_steps=step_count,
                                     ret=round(ret, 4)))
                    ep_returns[i] = 0.0
                    finish(trajs[i], 0.0, ppo_cfg.gamma, ppo_cfg.lam, batch)
                    trajs[i] = Traj()
                obs = next_obs
                step_count += n_envs

            # 半截轨迹用当前 V(s) 做 bootstrap
            last_values = policy.value_batch(
                torch.as_tensor(obs["states"], device=device)).cpu().numpy()
            for i, traj in enumerate(trajs):
                if traj.states:
                    finish(traj, float(last_values[i]),
                           ppo_cfg.gamma, ppo_cfg.lam, batch)
                    trajs[i] = Traj()

            if not batch["states"]:
                continue
            tensors = to_batch_tensors(batch, device)
            metrics = ppo_update(policy, optimizer, tensors, ppo_cfg)
            update += 1

            now = time.time()
            dt = max(1e-6, now - last_time)
            sps = (step_count - last_steps) / dt
            last_steps = step_count
            last_time = now
            recent = stats[-50:]
            mean_ret = float(np.mean([s["ret"] for s in recent])) if recent else 0.0
            win = float(np.mean([s["red"] > s["blue"] for s in recent])) if recent else 0.0
            law = float(np.mean([s["law"] for s in recent])) if recent else 0.0
            stone = float(np.mean([s["stone"] for s in recent])) if recent else 0.0
            inv = float(np.mean([s["invalid"] for s in recent])) if recent else 0.0
            eval_metrics = None
            if args.eval_every and update % args.eval_every == 0:
                eval_metrics = evaluate(
                    policy, device, args.horizon, styles,
                    args.eval_episodes, args.seed + 90000)
            record = {
                "update": update,
                "steps": step_count,
                "episodes": len(stats),
                "ret": round(mean_ret, 4),
                "win": round(win, 3),
                "law": round(law, 3),
                "stone": round(stone, 3),
                "invalid": round(inv, 3),
                "policy_loss": round(metrics["policy_loss"], 5),
                "value_loss": round(metrics["value_loss"], 5),
                "entropy": round(metrics["entropy"], 4),
                "steps_per_sec": round(sps, 1),
                "elapsed_sec": round(now - t_start, 1),
            }
            if eval_metrics is not None:
                record.update({
                    "eval_red": round(eval_metrics["red"], 1),
                    "eval_blue": round(eval_metrics["blue"], 1),
                    "eval_win": round(eval_metrics["win"], 3),
                    "eval_law": round(eval_metrics["law"], 3),
                })
            if eval_metrics is not None:
                for row in eval_metrics["rows"]:
                    log_episode(dict(row, kind="eval", update=update,
                                     global_steps=step_count))
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_file.flush()
            episode_file.flush()
            eval_note = ""
            if eval_metrics is not None:
                eval_note = " | eval red %.0f blue %.0f win %.2f law %.2f" % (
                    eval_metrics["red"], eval_metrics["blue"],
                    eval_metrics["win"], eval_metrics["law"])
            print(
                "update %4d steps %8d eps %6d ret %6.2f win %.2f law %.2f "
                "stone %.2f inv %.2f | pl %.4f vl %.3f ent %.2f | %.0f/s %5.0fs%s"
                % (update, step_count, len(stats), mean_ret, win, law, stone,
                   inv, metrics["policy_loss"], metrics["value_loss"],
                   metrics["entropy"], sps, now - t_start, eval_note),
                flush=True)

            if eval_metrics is not None:
                key = (eval_metrics["win"],
                       eval_metrics["red"] - eval_metrics["blue"])
                if key > best_key:
                    best_key = key
                    save("best", best_out)

            if args.save_every and update % args.save_every == 0:
                save("update %d" % update)
    except KeyboardInterrupt:
        print("interrupted, saving...", flush=True)
    finally:
        try:
            backend.close()
        finally:
            save("final")
            log_file.close()
            episode_file.close()
            print("done steps %d updates %d log %s episodes %s"
                  % (step_count, update, log_path, episode_path), flush=True)


if __name__ == "__main__":
    main()
