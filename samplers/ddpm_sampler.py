import math

import torch

from utils.misc_utils import append_dims


@torch.no_grad()
def ddpm_sampler(
    ddpm_model,
    noise=None,
    num_steps=1000,
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    **model_kwargs
) -> torch.Tensor:
    x = noise
    for i in reversed(range(num_steps)):
        t = torch.full((x.shape[0],), i, device=device, dtype=torch.long)
        x0_hat = ddpm_model(x, t, **model_kwargs)
        eps_hat = ddpm_model._predict_eps(x, t, x0_hat)

        mean = ddpm_model.sqrt_recip_alphas[i] * (
            x - ddpm_model.betas[i] / ddpm_model.sqrt_one_minus_alpha_bar[i] * eps_hat
        )

        if i > 0:
            x = mean + ddpm_model.posterior_variance[i].sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x


@torch.no_grad()
def ddpm_sample_with_log_prob(
    ddpm_model,
    noise,
    num_steps=1000,
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    **model_kwargs
):
    """DDPM sampling that returns the full denoising chain and log-probabilities.

    Returns:
        samples: (batch, *data_shape) final denoised output
        chain:   (batch, num_steps+1, *data_shape) full chain from x_T to x_0
        log_prob: (batch,) log-probability of the generated chain
    """
    x = noise
    chain = [x]
    d = x.shape[1:].numel()

    # Prior: log N(x_T; 0, I)
    log_prob = -0.5 * x.pow(2).flatten(1).sum(-1) - 0.5 * d * math.log(2 * math.pi)

    for i in reversed(range(num_steps)):
        t = torch.full((x.shape[0],), i, device=device, dtype=torch.long)
        x0_hat = ddpm_model(x, t, **model_kwargs)
        eps_hat = ddpm_model._predict_eps(x, t, x0_hat)

        mean = ddpm_model.sqrt_recip_alphas[i] * (
            x - ddpm_model.betas[i] / ddpm_model.sqrt_one_minus_alpha_bar[i] * eps_hat
        )

        if i > 0:
            var = ddpm_model.posterior_variance[i]
            eps = torch.randn_like(x)
            x = mean + var.sqrt() * eps
            log_prob = log_prob + (
                -0.5 * eps.pow(2).flatten(1).sum(-1)
                - 0.5 * d * math.log(2 * math.pi * var.item())
            )
        else:
            x = mean

        chain.append(x)

    chain = torch.stack(chain, dim=1)  # (batch, num_steps+1, *data_shape)
    return x, chain, log_prob


def ddpm_evaluate_log_prob(
    ddpm_model,
    chain,
    num_steps=1000,
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    **model_kwargs
):
    """Recompute log-probability of a stored denoising chain under current model weights.

    Gradients flow through the model parameters (for policy gradient) but not
    through the chain itself.

    Args:
        chain: (batch, num_steps+1, *data_shape) stored chain, chain[:,0]=x_T, chain[:,-1]=x_0
    """
    d = chain[:, 0].shape[1:].numel()

    x_T = chain[:, 0].detach()
    log_prob = -0.5 * x_T.pow(2).flatten(1).sum(-1) - 0.5 * d * math.log(2 * math.pi)

    for idx in range(num_steps):
        i = num_steps - 1 - idx
        x_t = chain[:, idx].detach()
        x_prev = chain[:, idx + 1].detach()
        t = torch.full((x_t.shape[0],), i, device=device, dtype=torch.long)

        x0_hat = ddpm_model(x_t, t, **model_kwargs)
        eps_hat = ddpm_model._predict_eps(x_t, t, x0_hat)
        mean = ddpm_model.sqrt_recip_alphas[i] * (
            x_t - ddpm_model.betas[i] / ddpm_model.sqrt_one_minus_alpha_bar[i] * eps_hat
        )

        if i > 0:
            var = ddpm_model.posterior_variance[i]
            log_prob = log_prob + (
                -0.5 * (x_prev - mean).pow(2).flatten(1).sum(-1) / var
                - 0.5 * d * math.log(2 * math.pi * var.item())
            )

    return log_prob
