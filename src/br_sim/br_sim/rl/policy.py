"""候选动作打分网络：Q(s,a) + V(s)。"""

import torch
import torch.nn as nn

from .features import CAND_DIM, STATE_DIM


class CandidatePolicy(nn.Module):
    def __init__(self, state_dim=STATE_DIM, cand_dim=CAND_DIM, hidden=256):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.cand_encoder = nn.Sequential(
            nn.Linear(cand_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.v_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, states, cands, mask):
        """states [B,S], cands [B,N,C], mask [B,N] -> q [B,N], v [B]."""
        h = self.state_encoder(states)
        c = self.cand_encoder(cands)
        hh = h.unsqueeze(1).expand(-1, c.size(1), -1)
        q = self.q_head(torch.cat([hh, c], dim=-1)).squeeze(-1)
        q = q.masked_fill(~mask, -1e9)
        v = self.v_head(h).squeeze(-1)
        return q, v

    @torch.no_grad()
    def act(self, state, cands, mask, deterministic=False):
        q, v = self.forward(
            state.unsqueeze(0), cands.unsqueeze(0), mask.unsqueeze(0))
        q = q[0]
        logits = q
        logp = torch.log_softmax(logits, dim=-1)
        if deterministic:
            action = int(torch.argmax(q).item())
        else:
            action = int(torch.distributions.Categorical(
                logits=logits).sample().item())
        return action, float(logp[action]), float(v[0])

    @torch.no_grad()
    def act_batch(self, states, cands, mask, deterministic=False):
        """整批采样：states [B,S], cands [B,N,C], mask [B,N]。"""
        q, value = self.forward(states, cands, mask)
        logp = torch.log_softmax(q, dim=-1)
        if deterministic:
            idx = torch.argmax(q, dim=-1)
        else:
            idx = torch.distributions.Categorical(logits=q).sample()
        chosen = logp.gather(1, idx.unsqueeze(1)).squeeze(1)
        return idx, chosen, value

    @torch.no_grad()
    def value_batch(self, states):
        h = self.state_encoder(states)
        return self.v_head(h).squeeze(-1)

    @torch.no_grad()
    def value(self, state):
        h = self.state_encoder(state.unsqueeze(0))
        return float(self.v_head(h).squeeze(-1)[0])
