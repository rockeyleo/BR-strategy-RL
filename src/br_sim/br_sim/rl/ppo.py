"""PPO 更新与 GAE。"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 256
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    lr: float = 3e-4


def compute_gae(rewards, values, dones, last_value,
                gamma=0.99, lam=0.95):
    """单条轨迹的 GAE；dones 只用于截断。"""
    adv = 0.0
    next_value = float(last_value)
    out = []
    for reward, value, done in zip(
            reversed(rewards), reversed(values), reversed(dones)):
        nonterminal = 1.0 - float(done)
        delta = float(reward) + gamma * next_value * nonterminal - float(value)
        adv = delta + gamma * lam * nonterminal * adv
        out.append(adv)
        next_value = float(value)
    out.reverse()
    returns = [a + float(v) for a, v in zip(out, values)]
    return returns, out


def _masked_log_softmax(q, mask):
    q = q.masked_fill(~mask, -1e9)
    return torch.log_softmax(q, dim=-1)


def ppo_update(policy, optimizer, batch, cfg: PPOConfig):
    states = batch["states"]
    cands = batch["cands"]
    mask = batch["mask"]
    actions = batch["actions"]
    old_logp = batch["logp"]
    returns = batch["returns"]
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (
        advantages.std() + 1e-8)

    n = states.size(0)
    order = torch.randperm(n)
    metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    updates = 0
    for _ in range(cfg.epochs):
        for start in range(0, n, cfg.minibatch):
            idx = order[start:start + cfg.minibatch]
            q, value = policy(states[idx], cands[idx], mask[idx])
            logp = _masked_log_softmax(q, mask[idx])
            chosen = logp.gather(1, actions[idx].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(chosen - old_logp[idx])
            adv = advantages[idx]
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1.0 - cfg.clip,
                                  1.0 + cfg.clip) * adv
            policy_loss = -torch.min(unclipped, clipped).mean()

            value_loss = F.mse_loss(value, returns[idx])
            probs = torch.exp(logp)
            probs = torch.where(mask[idx], probs,
                                torch.zeros_like(probs))
            entropy = -(probs * torch.where(
                mask[idx], logp, torch.zeros_like(logp))).sum(dim=1).mean()
            loss = (policy_loss + cfg.value_coef * value_loss
                    - cfg.entropy_coef * entropy)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            metrics["policy_loss"] += float(policy_loss.detach())
            metrics["value_loss"] += float(value_loss.detach())
            metrics["entropy"] += float(entropy.detach())
            updates += 1
    for key in metrics:
        metrics[key] /= max(1, updates)
    return metrics
