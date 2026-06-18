import torch


class DiffusionAgent:
    """Wraps a diffusion model + critic as an RL policy.

    Observations are passed to the diffusion model via the ``labels`` keyword,
    which the DDPM wrapper forwards positionally to the backbone (e.g.
    PolicyMLP receives it as ``obs``).
    """

    def __init__(
        self, model, critic, sample_fn, evaluate_fn,
        action_dim, num_denoising_steps, device, clip_actions=None,
    ):
        self.model = model
        self.critic = critic
        self.sample_fn = sample_fn
        self.evaluate_fn = evaluate_fn
        self.action_dim = action_dim
        self.num_denoising_steps = num_denoising_steps
        self.device = device
        self.clip_actions = clip_actions

    @torch.no_grad()
    def act(self, obs):
        """Generate an action via diffusion denoising.

        Args:
            obs: (obs_dim,) single observation tensor on device.

        Returns:
            action:   (action_dim,)
            log_prob: scalar
            chain:    (num_steps+1, action_dim)
            value:    scalar
        """
        obs_batch = obs.unsqueeze(0)
        noise = torch.randn(1, self.action_dim, device=self.device)

        samples, chain, log_prob = self.sample_fn(
            self.model, noise,
            num_steps=self.num_denoising_steps,
            device=self.device,
            labels=obs_batch,
        )

        action = samples.squeeze(0)
        if self.clip_actions is not None:
            action = action.clamp(-self.clip_actions, self.clip_actions)

        value = self.critic(obs_batch).squeeze(0)
        return action, log_prob.squeeze(0), chain.squeeze(0), value

    def evaluate(self, obs_batch, chains_batch):
        """Recompute log-probs and values with gradients (for PPO update).

        Args:
            obs_batch:    (batch, obs_dim)
            chains_batch: (batch, num_steps+1, action_dim)

        Returns:
            log_probs: (batch,)
            values:    (batch,)
        """
        log_probs = self.evaluate_fn(
            self.model, chains_batch,
            num_steps=self.num_denoising_steps,
            device=self.device,
            labels=obs_batch,
        )
        values = self.critic(obs_batch)
        return log_probs, values

    def actor_parameters(self):
        return self.model.parameters()

    def critic_parameters(self):
        return self.critic.parameters()
