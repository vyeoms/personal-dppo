import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / (half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, dim, time_emb_dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(time_emb_dim, 2 * dim)
        nn.init.zeros_(self.time_proj.weight)
        nn.init.zeros_(self.time_proj.bias)

    def forward(self, x, t_emb):
        scale, shift = self.time_proj(t_emb).chunk(2, dim=-1)
        h = self.lin(x)
        h = h * (1.0 + scale) + shift
        return x + F.silu(h)


class PolicyMLP(nn.Module):
    """Observation-conditioned MLP for diffusion policies.

    Takes (noisy_action, timestep, observation) and predicts clean action.
    Observation is concatenated with the noisy action at the input.
    """

    def __init__(
        self,
        action_dim: int,
        obs_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        time_emb_dim: int = 64,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.obs_dim = obs_dim

        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )

        self.input_proj = nn.Linear(action_dim + obs_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_dim, time_emb_dim) for _ in range(num_layers)]
        )
        self.out = nn.Linear(hidden_dim, action_dim)

    def forward(self, x, t, labels=None):
        t_emb = self.time_mlp(self.time_emb(t))
        if labels is not None:
            x = torch.cat([x, labels], dim=-1)
        h = F.silu(self.input_proj(x))
        for block in self.blocks:
            h = block(h, t_emb)
        return self.out(h)
