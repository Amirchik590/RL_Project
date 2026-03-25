from __future__ import annotations

import torch


def compute_advantages(
    rewards: torch.Tensor,
    *,
    baseline: str = "mean",
    normalize: bool = True,
) -> torch.Tensor:
    if baseline == "mean":
        advantages = rewards - rewards.mean()
    else:
        advantages = rewards
    if normalize and advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
    return advantages


def reinforce_loss(logprob_sums: torch.Tensor, rewards: torch.Tensor, *, baseline: str = "mean", normalize: bool = True) -> torch.Tensor:
    advantages = compute_advantages(rewards, baseline=baseline, normalize=normalize)
    return -(advantages.detach() * logprob_sums).mean()
