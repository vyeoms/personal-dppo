"""Behavior cloning pre-training for diffusion policies.

Collects demonstrations from the environment (or loads from file) and trains
the diffusion model to predict actions conditioned on observations using
the standard DDPM x0-prediction loss.

Usage:
    python train_bc.py
    python train_bc.py env.name=InvertedPendulum-v4 data.num_rollouts=50
    python train_bc.py data.demo_path=expert_demos.pt
"""

from pathlib import Path

import gymnasium as gym
import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from backbones.policy_mlp import PolicyMLP
from diffusion.ddpm import DDPM


def collect_demos(env_name, num_rollouts, seed=42):
    env = gym.make(env_name)
    all_obs, all_actions = [], []

    for ep in range(num_rollouts):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action = env.action_space.sample()
            all_obs.append(torch.from_numpy(obs))
            all_actions.append(torch.from_numpy(action))
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

    env.close()
    return torch.stack(all_obs).float(), torch.stack(all_actions).float()


@hydra.main(version_base=None, config_path="./config", config_name="base_config_bc")
def train(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.training.random_seed)

    # ---------- environment (for dims) ----------
    env = gym.make(cfg.env.name)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()

    OmegaConf.set_struct(cfg, False)
    cfg.backbone.init_kwargs.obs_dim = obs_dim
    cfg.backbone.init_kwargs.action_dim = action_dim
    OmegaConf.set_struct(cfg, True)

    print(OmegaConf.to_yaml(cfg))

    # ---------- data ----------
    demo_path = cfg.data.get("demo_path")
    if demo_path is not None:
        data = torch.load(demo_path, weights_only=True)
        obs_data, action_data = data["obs"].float(), data["actions"].float()
        print(f"Loaded {len(obs_data)} transitions from {demo_path}")
    else:
        print(f"Collecting {cfg.data.num_rollouts} random rollouts...")
        obs_data, action_data = collect_demos(
            cfg.env.name, cfg.data.num_rollouts, cfg.training.random_seed,
        )
        print(f"Collected {len(obs_data)} transitions")

    n_samples = len(obs_data)

    # ---------- model ----------
    backbone = PolicyMLP(**cfg.backbone.init_kwargs).to(device)
    model = DDPM(backbone, **cfg.diffusion.init_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    checkpoint_dir = Path(cfg.logging.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ---------- training ----------
    batch_size = cfg.training.batch_size
    gamma = cfg.training.min_snr_gamma

    for epoch in range(cfg.training.epochs):
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            obs_batch = obs_data[idx].to(device)
            action_batch = action_data[idx].to(device)

            t = torch.randint(0, model.T, (len(idx),), device=device)
            x_t, _ = model.q_sample(action_batch, t)
            x0_hat = model(x_t, t, labels=obs_batch)

            snr = model.alpha_bar[t] / (1.0 - model.alpha_bar[t])
            weight = (snr.clamp(max=gamma) / gamma).unsqueeze(-1)
            loss = (weight * (x0_hat - action_batch).pow(2)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        if epoch % cfg.logging.log_freq == 0:
            print(f"Epoch {epoch}/{cfg.training.epochs}  loss: {avg_loss:.6f}")

    # ---------- save ----------
    ckpt_path = checkpoint_dir / "bc_pretrained.pt"
    torch.save({"model": model.state_dict()}, ckpt_path)
    print(f"Saved BC checkpoint to {ckpt_path}")


if __name__ == "__main__":
    train()
