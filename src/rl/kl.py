from __future__ import annotations

import torch


def approximate_token_kl(
    policy_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    token_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    diff = (policy_logprobs - reference_logprobs) * token_mask
    token_count = token_mask.sum(dim=-1).clamp(min=1.0)
    per_sequence_mean = diff.sum(dim=-1) / token_count
    return per_sequence_mean, diff
