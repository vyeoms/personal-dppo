import torch.nn as nn


class Critic(nn.Module):
    """MLP value function V(obs) -> scalar."""

    def __init__(self, obs_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        layers = [nn.Linear(obs_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)
