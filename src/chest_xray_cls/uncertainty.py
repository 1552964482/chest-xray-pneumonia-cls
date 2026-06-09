"""Uncertainty estimation via TTA, MC-Dropout, and deep ensembles.

Each helper returns ``probs`` of shape ``(N, C)`` plus optional per-sample
uncertainty estimates derived from the predictive distribution.

Predictive entropy and mutual information follow the standard Bayesian deep
learning formulation:

- ``H(y|x) = - sum_c mean_t p_t(y=c|x) log mean_t p_t(y=c|x)``
- ``BALD(x) = H(y|x) - mean_t H(y|x, theta_t)``

where ``mean_t`` is the average over draws (TTA, MC-Dropout, or ensemble
members) and ``H(y|x, theta_t)`` is the per-sample entropy of each draw.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Forward helpers
# ---------------------------------------------------------------------------

def _enable_dropout(model: nn.Module) -> None:
    """Switch dropout layers to train() mode while keeping BN in eval()."""
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            module.train()


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> np.ndarray:
    """Standard deterministic forward pass, returns softmax probs (N, C)."""
    model.eval()
    out: List[np.ndarray] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
        out.append(F.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def mc_dropout_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_samples: int = 20,
    use_amp: bool = False,
) -> np.ndarray:
    """Repeat forward passes with dropout active. Returns (T, N, C).

    Note: this is only useful when the architecture contains Dropout layers.
    For dropout-free backbones like vanilla ResNet18, prefer
    :func:`tta_probs` to obtain non-degenerate samples.
    """
    model.eval()
    _enable_dropout(model)

    samples: List[np.ndarray] = []
    for _ in range(n_samples):
        out: List[np.ndarray] = []
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
            out.append(F.softmax(logits.float(), dim=1).cpu().numpy())
        samples.append(np.concatenate(out, axis=0))

    model.eval()  # restore
    return np.stack(samples, axis=0)


@torch.no_grad()
def tta_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> np.ndarray:
    """Test-time augmentation. Returns (T, N, C) for T deterministic variants.

    Variants applied to the *batch* of images already on device:

    - identity
    - horizontal flip
    - small rotations: -10, +10 degrees
    - small translation: 5% along x

    All transforms are reversible / symmetric for chest X-rays. The resulting
    samples give an empirical input-perturbation distribution that we treat
    as a model-aware uncertainty source on top of the deterministic forward.
    """
    import torchvision.transforms.functional as TF

    model.eval()
    variants = [
        ("identity", lambda x: x),
        ("hflip", lambda x: TF.hflip(x)),
        ("rot+10", lambda x: TF.rotate(x, 10)),
        ("rot-10", lambda x: TF.rotate(x, -10)),
        ("translate", lambda x: TF.affine(x, angle=0, translate=[int(0.05 * x.shape[-1]), 0],
                                          scale=1.0, shear=[0.0, 0.0])),
    ]

    samples: List[np.ndarray] = []
    for _, transform in variants:
        out: List[np.ndarray] = []
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            images_v = transform(images)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images_v)
            out.append(F.softmax(logits.float(), dim=1).cpu().numpy())
        samples.append(np.concatenate(out, axis=0))

    return np.stack(samples, axis=0)


# ---------------------------------------------------------------------------
# Aggregation across samples
# ---------------------------------------------------------------------------

def aggregate_samples(probs_per_sample: np.ndarray, eps: float = 1e-12) -> dict:
    """Aggregate (T, N, C) -> dict of arrays.

    Returns:
        ``mean`` : (N, C) mean predictive distribution
        ``predictive_entropy`` : (N,) total uncertainty
        ``mutual_information`` : (N,) epistemic uncertainty (BALD)
        ``aleatoric_entropy`` : (N,) expected per-sample entropy
        ``variance`` : (N,) variance of the positive-class probability
    """
    if probs_per_sample.ndim != 3:
        raise ValueError(
            f"probs_per_sample must be (T, N, C), got shape {probs_per_sample.shape}"
        )

    mean = probs_per_sample.mean(axis=0)
    pred_entropy = -np.sum(mean * np.log(np.clip(mean, eps, 1.0)), axis=1)

    per_sample_ent = -np.sum(
        probs_per_sample * np.log(np.clip(probs_per_sample, eps, 1.0)),
        axis=2,
    )
    aleatoric = per_sample_ent.mean(axis=0)
    mutual_info = pred_entropy - aleatoric

    if probs_per_sample.shape[2] == 2:
        variance = probs_per_sample[:, :, 1].var(axis=0)
    else:
        variance = probs_per_sample.var(axis=0).mean(axis=1)

    return {
        "mean": mean,
        "predictive_entropy": pred_entropy,
        "aleatoric_entropy": aleatoric,
        "mutual_information": mutual_info,
        "variance": variance,
    }


def aggregate_ensemble(
    member_probs: Sequence[np.ndarray],
) -> dict:
    """Aggregate a deep ensemble. ``member_probs`` is a sequence of (N, C) arrays."""
    stacked = np.stack(list(member_probs), axis=0)  # (M, N, C)
    return aggregate_samples(stacked)


# ---------------------------------------------------------------------------
# Convenience: compute confidence (max prob) for a deterministic single model
# ---------------------------------------------------------------------------

def softmax_confidence(probs: np.ndarray) -> np.ndarray:
    """Maximum softmax probability per sample, shape (N,)."""
    return probs.max(axis=1)


def binary_entropy(probs_pos: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-sample entropy from the positive-class probability (binary case)."""
    p = np.clip(probs_pos, eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
