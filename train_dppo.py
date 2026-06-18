from pathlib import Path

import gymnasium as gym
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
import wandb

from backbones.policy_mlp import PolicyMLP
from diffusion.ddpm import DDPM
from rl.agent import DiffusionAgent
from rl.buffer import RolloutBuffer
from rl.critic import Critic
from rl.dppo import dppo_update
from samplers.ddpm_sampler import ddpm_sample_with_log_prob, ddpm_evaluate_log_prob
from utils.misc_utils import noop


@hydra.main(version_base=None, config_path="./config", config_name="base_config_dppo")
def train(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.training.random_seed)

    # ---------- environment ----------
    env = gym.make(cfg.env.name)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    OmegaConf.set_struct(cfg, False)
    cfg.backbone.init_kwargs.obs_dim = obs_dim
    cfg.backbone.init_kwargs.action_dim = action_dim
    OmegaConf.set_struct(cfg, True)

    print(OmegaConf.to_yaml(cfg))

    # ---------- logging ----------
    if cfg.logging.wandb.track:
        wandb.init(project=cfg.logging.wandb.project, name=f"dppo_{cfg.env.name}")
        log_fn = wandb.log
    else:
        log_fn = noop

    checkpoint_dir = Path(cfg.logging.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ---------- model ----------
    backbone = PolicyMLP(**cfg.backbone.init_kwargs).to(device)
    model = DDPM(backbone, **cfg.diffusion.init_kwargs).to(device)
    critic = Critic(obs_dim, **cfg.critic).to(device)

    agent = DiffusionAgent(
        model=model,
        critic=critic,
        sample_fn=ddpm_sample_with_log_prob,
        evaluate_fn=ddpm_evaluate_log_prob,
        action_dim=action_dim,
        num_denoising_steps=cfg.sampler.num_denoising_steps,
        device=device,
        clip_actions=cfg.rl.clip_actions,
    )

    pretrained_path = cfg.training.get("pretrained_path")
    if pretrained_path is not None:
        ckpt = torch.load(pretrained_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded pre-trained model from {pretrained_path}")

    optimizer_actor = torch.optim.Adam(model.parameters(), lr=cfg.training.lr_actor)
    optimizer_critic = torch.optim.Adam(critic.parameters(), lr=cfg.training.lr_critic)

    buffer = RolloutBuffer(
        cfg.rl.rollout_steps, obs_dim, action_dim,
        cfg.sampler.num_denoising_steps, device,
    )

    # ---------- training loop ----------
    obs, _ = env.reset(seed=cfg.training.random_seed)
    obs = torch.tensor(obs, dtype=torch.float32, device=device)
    episode_reward = 0.0
    episode_count = 0
    global_step = 0

    while global_step < cfg.training.total_timesteps:
        buffer.reset()
        model.eval()

        for _step in range(cfg.rl.rollout_steps):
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
                log_fn({"episode_reward": episode_reward, "episode": episode_count},
                       step=global_step)
                print(
                    f"Episode {episode_count}  reward: {episode_reward:.1f}"
                    f"  step: {global_step}"
                )
                episode_reward = 0.0
                obs, _ = env.reset()
                obs = torch.tensor(obs, dtype=torch.float32, device=device)

        # GAE
        with torch.no_grad():
            last_value = critic(obs.unsqueeze(0)).squeeze()
        buffer.compute_gae(last_value, cfg.rl.gamma, cfg.rl.gae_lambda)

        # PPO update
        model.train()
        metrics = dppo_update(
            agent, buffer, optimizer_actor, optimizer_critic,
            clip_eps=cfg.rl.clip_eps,
            ppo_epochs=cfg.rl.ppo_epochs,
            batch_size=cfg.rl.batch_size,
            max_grad_norm=cfg.rl.max_grad_norm,
            target_kl=cfg.rl.get("target_kl", None),
        )
        log_fn(metrics, step=global_step)
        print(
            f"[step {global_step}] "
            + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        )

        # Checkpoint
        if (global_step // cfg.rl.rollout_steps) % cfg.logging.save_freq == 0:
            torch.save({
                'model': model.state_dict(),
                'critic': critic.state_dict(),
                'optimizer_actor': optimizer_actor.state_dict(),
                'optimizer_critic': optimizer_critic.state_dict(),
                'step': global_step,
            }, checkpoint_dir / f"dppo-{global_step}.pt")

    env.close()


if __name__ == "__main__":
    train()
