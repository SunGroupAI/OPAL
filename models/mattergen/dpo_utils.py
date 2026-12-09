"""Small, testable reductions used by diffusion-DPO training."""

import numpy as np
import torch
import torch.nn.functional as F


def weighted_pair_mean(pair_loss: torch.Tensor, pair_weights=None) -> torch.Tensor:
    """Reduce per-pair losses with detached, sum-normalized weights."""
    pair_loss = pair_loss.reshape(-1)
    if pair_weights is None:
        return pair_loss.mean()

    pair_weights = pair_weights.to(
        device=pair_loss.device,
        dtype=pair_loss.dtype,
    ).detach().reshape(-1)
    if pair_weights.numel() != pair_loss.numel():
        raise ValueError("pair_weights and pair_loss must have the same number of elements")
    if not torch.isfinite(pair_weights).all() or (pair_weights < 0).any():
        raise ValueError("pair_weights must be finite and non-negative")
    denominator = pair_weights.sum().clamp_min(torch.finfo(pair_loss.dtype).eps)
    return (pair_loss * pair_weights).sum() / denominator


def dpo_pair_loss(
    implicit_winner: torch.Tensor,
    implicit_loser: torch.Tensor,
    beta: float,
    pair_weights=None,
) -> torch.Tensor:
    """Compute weighted DPO loss from winner and loser implicit rewards."""
    implicit_winner = implicit_winner.reshape(-1)
    implicit_loser = implicit_loser.reshape(-1)
    if implicit_winner.numel() != implicit_loser.numel():
        raise ValueError("winner and loser rewards must have the same number of elements")
    if beta <= 0:
        raise ValueError("beta must be positive")
    pair_loss = -F.logsigmoid(beta * (implicit_winner - implicit_loser))
    return weighted_pair_mean(pair_loss, pair_weights)


def param_kl(agent, prior, eps: float = 1e-12):
    """Parameter-space KL between agent and prior weights.

    Treats each tensor of the prior as the mean of an isotropic Gaussian whose
    variance is the tensor's own mean-square value, so the KL is

        KL = sum_t  ||theta_agent_t - theta_prior_t||^2 / (2 * E[theta_prior_t^2])

    It is timestep-free and independent of the sampled noise batch: it measures
    how far the agent's weight distribution has moved, not how far its
    predictions on a particular batch have moved.
    """
    prior_sd = dict(prior.state_dict())
    total = None
    for name, param in agent.named_parameters():
        reference = prior_sd.get(name)
        if reference is None or not param.is_floating_point():
            continue
        delta = param.float() - reference.float()
        variance = reference.float().pow(2).mean().clamp_min(eps)
        term = 0.5 * delta.pow(2).sum() / variance
        total = term if total is None else total + term
    if total is None:
        raise RuntimeError("param_kl found no shared floating-point parameters")
    return total


@torch.no_grad()
def param_drift_relative(agent, prior, eps: float = 1e-12) -> float:
    """Relative L2 drift ||dtheta|| / ||theta_prior|| over all shared tensors."""
    prior_sd = dict(prior.state_dict())
    num = 0.0
    den = 0.0
    for name, param in agent.named_parameters():
        reference = prior_sd.get(name)
        if reference is None or not param.is_floating_point():
            continue
        num += float((param.float() - reference.float()).pow(2).sum())
        den += float(reference.float().pow(2).sum())
    return float(np.sqrt(num / max(den, eps)))
