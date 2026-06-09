from __future__ import annotations

from typing import Dict, Sequence

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.gamma = float(gamma)
        self.reduction = reduction
        self.register_buffer("alpha", alpha.detach().clone() if alpha is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce).clamp_min(1e-8)
        loss = (1.0 - pt).pow(self.gamma) * ce
        if self.alpha is not None:
            loss = loss * self.alpha[target]

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss


class ClassBalancedFocalLoss(FocalLoss):
    def __init__(
        self,
        class_counts: dict[int, int],
        beta: float = 0.9999,
        gamma: float = 2.0,
        reduction: str = "mean",
        device: torch.device | None = None,
    ):
        counts = torch.tensor(
            [max(int(class_counts.get(0, 0)), 1), max(int(class_counts.get(1, 0)), 1)],
            dtype=torch.float32,
            device=device,
        )
        beta_t = torch.tensor(float(beta), dtype=torch.float32, device=device)
        effective_num = 1.0 - beta_t.pow(counts)
        weights = (1.0 - beta_t) / effective_num.clamp_min(1e-8)
        weights = weights / weights.sum() * len(counts)
        super().__init__(gamma=gamma, alpha=weights, reduction=reduction)


def _counts_to_tensor(
    class_counts: Dict[int, int],
    device: torch.device | None,
) -> torch.Tensor:
    return torch.tensor(
        [max(int(class_counts.get(0, 0)), 1), max(int(class_counts.get(1, 0)), 1)],
        dtype=torch.float32,
        device=device,
    )


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin loss.

    Reference: Cao et al., "Learning Imbalanced Datasets with Label-Distribution-Aware
    Margin Loss", NeurIPS 2019.

    The per-class margin is ``C / n_j ** 0.25`` and is normalized so the largest
    margin equals ``max_m``. The cross-entropy is then computed on logits with the
    target-class margin subtracted, optionally with an inverse-temperature ``s``
    that sharpens the softmax (paper uses 30 for cosine classifiers; 1.0 is a
    safe default for plain linear heads).

    The ``weight`` argument is multiplied into the cross-entropy and is the
    standard hook used by Deferred Re-Weighting (DRW). At the start of training
    weight is None (no reweighting); after the DRW switch epoch the trainer sets
    weight to the class-balanced weights.
    """

    def __init__(
        self,
        class_counts: Dict[int, int],
        max_m: float = 0.5,
        s: float = 1.0,
        reduction: str = "mean",
        device: torch.device | None = None,
    ):
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        counts = _counts_to_tensor(class_counts, device)
        m_list = 1.0 / torch.sqrt(torch.sqrt(counts))
        m_list = m_list * (max_m / m_list.max())
        self.register_buffer("m_list", m_list)
        self.s = float(s)
        self.reduction = reduction
        self.weight: torch.Tensor | None = None

    def set_weight(self, weight: torch.Tensor | None) -> None:
        if weight is None:
            self.weight = None
        else:
            self.weight = weight.detach().to(self.m_list.device)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        index = torch.zeros_like(logits, dtype=torch.bool)
        index.scatter_(1, target.unsqueeze(1), True)
        batch_m = self.m_list[target].unsqueeze(1)
        logits_m = logits - batch_m * index.float()
        return F.cross_entropy(
            self.s * logits_m,
            target,
            weight=self.weight,
            reduction=self.reduction,
        )


def class_balanced_weights(
    class_counts: Dict[int, int],
    beta: float = 0.9999,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Class-balanced weights from Cui et al., CVPR 2019."""

    counts = _counts_to_tensor(class_counts, device)
    beta_t = torch.tensor(float(beta), dtype=torch.float32, device=device)
    effective_num = 1.0 - beta_t.pow(counts)
    weights = (1.0 - beta_t) / effective_num.clamp_min(1e-8)
    weights = weights / weights.sum() * counts.numel()
    return weights


def logit_adjustment_offsets(
    class_counts: Dict[int, int],
    tau: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return ``tau * log(prior)`` to be subtracted from logits at inference.

    Reference: Menon et al., "Long-tail learning via logit adjustment", ICLR 2021.
    Subtracting ``tau * log p(y)`` from the logits at test time is equivalent to
    a Bayes-optimal correction under the balanced error rate when the model has
    been trained with the standard cross-entropy plus the same offset added at
    train time.
    """

    counts = _counts_to_tensor(class_counts, device)
    prior = counts / counts.sum()
    return float(tau) * torch.log(prior.clamp_min(1e-12))


class LogitAdjustedCE(nn.Module):
    """Cross-entropy with the logit-adjustment offset added during training."""

    def __init__(
        self,
        class_counts: Dict[int, int],
        tau: float = 1.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
        device: torch.device | None = None,
    ):
        super().__init__()
        offsets = logit_adjustment_offsets(class_counts, tau=tau, device=device)
        self.register_buffer("offsets", offsets)
        self.weight = weight.detach().clone() if weight is not None else None
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        adjusted = logits + self.offsets.to(logits.device).unsqueeze(0)
        return F.cross_entropy(
            adjusted,
            target,
            weight=self.weight.to(logits.device) if self.weight is not None else None,
            reduction=self.reduction,
        )
