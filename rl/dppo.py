import torch
import torch.nn.functional as F


def dppo_update(
    agent, buffer, optimizer_actor, optimizer_critic,
    clip_eps=0.1, ppo_epochs=5, batch_size=64, max_grad_norm=0.5,
    target_kl=None,
):
    """DPPO-d: PPO update treating the full denoising chain as a single action.

    Args:
        target_kl: If set, stop actor updates early when the approximate KL
                   divergence between old and new policy exceeds this threshold.
                   Recommended for DPPO since chain log-probs have larger scale
                   than single-step Gaussian policies.
    """
    metrics = {k: 0.0 for k in [
        'policy_loss', 'value_loss', 'approx_kl', 'clip_fraction',
    ]}
    num_updates = 0
    early_stopped = False

    for _epoch in range(ppo_epochs):
        if early_stopped:
            break

        for obs, chains, old_log_probs, advantages, returns in buffer.get_batches(batch_size):
            adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            new_log_probs, values = agent.evaluate(obs, chains)

            # ---- actor ----
            log_ratio = new_log_probs - old_log_probs
            ratio = log_ratio.exp()

            with torch.no_grad():
                approx_kl = (-log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()

            if target_kl is not None and approx_kl > 1.5 * target_kl:
                early_stopped = True
                break

            policy_loss = -torch.min(
                ratio * adv,
                ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv,
            ).mean()

            optimizer_actor.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor_parameters(), max_grad_norm)
            optimizer_actor.step()

            # ---- critic ----
            value_loss = F.mse_loss(values, returns)

            optimizer_critic.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.critic_parameters(), max_grad_norm)
            optimizer_critic.step()

            metrics['policy_loss'] += policy_loss.item()
            metrics['value_loss'] += value_loss.item()
            metrics['approx_kl'] += approx_kl
            metrics['clip_fraction'] += clip_frac
            num_updates += 1

    return {k: v / max(num_updates, 1) for k, v in metrics.items()}
