import numpy as np
import torch


class RolloutBuffer:
    """Fixed-size rollout buffer for on-policy PPO collection."""

    def __init__(self, buffer_size, obs_dim, action_dim, chain_length, device):
        self.buffer_size = buffer_size
        self.device = device

        self.obs = torch.zeros(buffer_size, obs_dim, device=device)
        self.actions = torch.zeros(buffer_size, action_dim, device=device)
        self.chains = torch.zeros(buffer_size, chain_length + 1, action_dim, device=device)
        self.log_probs = torch.zeros(buffer_size, device=device)
        self.rewards = torch.zeros(buffer_size, device=device)
        self.values = torch.zeros(buffer_size, device=device)
        self.dones = torch.zeros(buffer_size, device=device)
        self.advantages = torch.zeros(buffer_size, device=device)
        self.returns = torch.zeros(buffer_size, device=device)
        self.ptr = 0

    def store(self, obs, action, chain, log_prob, reward, value, done):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.chains[i] = chain
        self.log_probs[i] = log_prob
        self.rewards[i] = float(reward)
        self.values[i] = value
        self.dones[i] = float(done)
        self.ptr += 1

    def compute_gae(self, last_value, gamma=0.99, gae_lambda=0.95):
        last_gae = 0.0
        for t in reversed(range(self.ptr)):
            next_non_terminal = 1.0 - self.dones[t]
            next_value = last_value if t == self.ptr - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns[:self.ptr] = self.advantages[:self.ptr] + self.values[:self.ptr]

    def get_batches(self, batch_size):
        indices = np.random.permutation(self.ptr)
        for start in range(0, self.ptr, batch_size):
            end = min(start + batch_size, self.ptr)
            idx = indices[start:end]
            yield (
                self.obs[idx],
                self.chains[idx],
                self.log_probs[idx],
                self.advantages[idx],
                self.returns[idx],
            )

    def reset(self):
        self.ptr = 0
