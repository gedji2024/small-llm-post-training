"""The two training losses, written out in PyTorch. Shapes: B = answers in the batch, T = tokens."""
from __future__ import annotations

import torch


def answer_logprobs(logits: torch.Tensor, answers: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum of log p(token | previous tokens) over the answer tokens. Returns shape (B,).

    logits: (B, T, vocabulary), where position t is the prediction made just before answer token t.
    answers, mask: (B, T); mask is 0 on padding.
    """
    logp = torch.log_softmax(logits.float(), dim=-1)
    return (logp.gather(-1, answers.unsqueeze(-1)).squeeze(-1) * mask).sum(-1)


def sft_loss(seq_logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood per answer token (cross-entropy)."""
    return -seq_logp.sum() / mask.sum()


def leave_one_out_advantage(rewards: torch.Tensor) -> torch.Tensor:
    """rewards: (prompts, K). The baseline of each answer is the mean reward of the K-1 others."""
    k = rewards.shape[1]
    baseline = (rewards.sum(1, keepdim=True) - rewards) / (k - 1)
    return rewards - baseline


def reinforce_loss(seq_logp: torch.Tensor, advantage: torch.Tensor, n_samples: int) -> torch.Tensor:
    """REINFORCE: its gradient estimates minus the gradient of the expected reward.

    The advantage is a constant (no gradient). `n_samples` counts all sampled answers, including
    those with advantage 0 that were left out of the batch because they add nothing.
    """
    return -(advantage.detach() * seq_logp).sum() / n_samples
