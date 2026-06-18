"""Standalone DPPO example on MuJoCo (no Hydra).

Usage:
    cd <project_root>
    python examples/mujoco_dppo.py
    python examples/mujoco_dppo.py --pretrained checkpoints/bc/bc_pretrained.pt

Requirements:
    pip install gymnasium[mujoco]
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import gymnasium as gym

from backbones.policy_mlp import PolicyMLP
from diffusion.ddpm import DDPM
from rl.agent import DiffusionAgent
from rl.buffer import RolloutBuffer
from rl.critic import Critic
from rl.dppo import dppo_update
from samplers.ddpm_sampler import ddpm_sample_with_log_prob, ddpm_evaluate_log_prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Path to BC pre-trained checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # ---- environment ----
    env = gym.make("HalfCheetah-v4")
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # ---- hyperparameters ----
    # DPPO-d needs conservative settings: chain log-probs have much larger
    # scale than single-step Gaussian policies, so use small lr / tight clip.
    num_denoising_steps = 20
    hidden_dim = 256
    num_layers = 4
    lr_actor = 3e-5
    lr_critic = 1e-4
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.1
    ppo_epochs = 5
    batch_size = 64
    max_grad_norm = 0.5
    target_kl = 1.0
    rollout_steps = 2048
    total_timesteps = 1_000_000

    # ---- model ----
    backbone = PolicyMLP(
        action_dim=action_dim, obs_dim=obs_dim,
        hidden_dim=hidden_dim, num_layers=num_layers,
    ).to(device)
    model = DDPM(
        backbone, num_steps=num_denoising_steps, schedule="linear",
    ).to(device)
    critic = Critic(obs_dim, hidden_dim=hidden_dim).to(device)

    if args.pretrained:
        ckpt = torch.load(args.pretrained, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded pre-trained model from {args.pretrained}")

    agent = DiffusionAgent(
        model=model, critic=critic,
        sample_fn=ddpm_sample_with_log_prob,
        evaluate_fn=ddpm_evaluate_log_prob,
        action_dim=action_dim,
        num_denoising_steps=num_denoising_steps,
        device=device,
        clip_actions=1.0,
    )

    optimizer_actor = torch.optim.Adam(model.parameters(), lr=lr_actor)
    optimizer_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    buffer = RolloutBuffer(rollout_steps, obs_dim, action_dim,
                           num_denoising_steps, device)

    # ---- training loop ----
    obs, _ = env.reset(seed=42)
    obs = torch.tensor(obs, dtype=torch.float32, device=device)
    episode_reward = 0.0
    episode_count = 0
    global_step = 0

    while global_step < total_timesteps:
        buffer.reset()
        model.eval()

        for _ in range(rollout_steps):
            action, log_prob, chain, value = agent.act(obs)

            next_obs, reward, terminated, truncated, info = env.step(
                action.cpu().numpy()
            )
            done = terminated or truncated
            buffer.store(obs, action, chain, log_prob, reward, value, done)

            obs = torch.tensor(next_obs, dtype=torch.float32, device=device)
            episode_reward += reward
            global_step += 1

            if done:
                episode_count += 1
                if episode_count % 10 == 0:
                    print(
                        f"Episode {episode_count} | "
                        f"reward: {episode_reward:.1f} | step: {global_step}"
                    )
                episode_reward = 0.0
                obs, _ = env.reset()
                obs = torch.tensor(obs, dtype=torch.float32, device=device)

        with torch.no_grad():
            last_value = critic(obs.unsqueeze(0)).squeeze()
        buffer.compute_gae(last_value, gamma, gae_lambda)

        model.train()
        metrics = dppo_update(
            agent, buffer, optimizer_actor, optimizer_critic,
            clip_eps=clip_eps, ppo_epochs=ppo_epochs,
            batch_size=batch_size, max_grad_norm=max_grad_norm,
            target_kl=target_kl,
        )
        print(
            f"[step {global_step}] "
            + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        )

    env.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
