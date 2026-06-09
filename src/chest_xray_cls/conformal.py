"""Split conformal prediction with the APS / RAPS scoring rules.

References:
- Vovk, Gammerman, Shafer, "Algorithmic Learning in a Random World", 2005.
- Romano, Sesia, Candes, "Classification with Valid and Adaptive Coverage",
  NeurIPS 2020 (APS).
- Angelopoulos, Bates, "A Gentle Introduction to Conformal Prediction and
  Distribution-Free Uncertainty Quantification", 2021 (the practical guide
  this implementation is closest to).

Given a calibration set with known labels and a model that produces softmax
probabilities, split conformal returns prediction sets ``C(x)`` that satisfy
the marginal coverage guarantee::

    P(y in C(X)) >= 1 - alpha

for any data-generating distribution as long as calibration and test data
are exchangeable. The set size encodes uncertainty: ``|C(x)| = 1`` means the
model is confident; ``|C(x)| = K`` means it cannot rule out any class.

We implement two scoring rules:

- **APS** (Adaptive Prediction Sets): cumulative ranked-probability score.
  Tends to give more meaningful set sizes when class probabilities are well
  calibrated.
- **LAC / Threshold**: ``s(x, y) = 1 - p_y(x)``. Simpler, prefers single
  classes; included as a baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ConformalSplitResult:
    """Output of split-conformal calibration / prediction."""

    alpha: float
    qhat: float
    method: str
    sets: np.ndarray  # (N, C) bool
    set_sizes: np.ndarray  # (N,) int
    coverage: float
    avg_set_size: float
    set_size_distribution: dict


# ---------------------------------------------------------------------------
# Score functions
# ---------------------------------------------------------------------------

def _aps_scores(probs: np.ndarray, labels: np.ndarray | None,
                rng: np.random.Generator | None = None,
                randomized: bool = True) -> np.ndarray:
    """Compute APS non-conformity scores.

    For each sample, sort classes by probability descending; the score for
    the true label is the cumulative probability up to and including that
    class, optionally with a uniform tiebreaker on the last included
    class so the prediction set is randomized for tighter sizes.

    If ``labels`` is None, returns the *minimum* score across all classes
    (used at test time when computing prediction sets).
    """
    n, c = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_probs, axis=1)

    if labels is None:
        # Score-by-class (N, C): for each candidate label, find its rank and
        # use cumulative probability up to that rank.
        ranks = np.argsort(order, axis=1)  # ranks[i, c] = position of class c
        # cumulative probability up to and including the candidate class
        cum_at_rank = np.take_along_axis(cum, ranks, axis=1)
        if randomized:
            if rng is None:
                rng = np.random.default_rng(0)
            u = rng.uniform(size=(n, c))
            adjusted = cum_at_rank - u * np.take_along_axis(probs, np.arange(c)[None, :].repeat(n, 0), axis=1)
            return adjusted
        return cum_at_rank

    # labels provided: return per-sample scalar score for the true label
    label_rank = np.array([np.where(order[i] == labels[i])[0][0] for i in range(n)])
    label_prob = probs[np.arange(n), labels]
    cum_at_label = cum[np.arange(n), label_rank]
    if randomized:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.uniform(size=n)
        return cum_at_label - u * label_prob
    return cum_at_label


def _lac_scores(probs: np.ndarray, labels: np.ndarray | None) -> np.ndarray:
    if labels is None:
        return 1.0 - probs  # (N, C)
    return 1.0 - probs[np.arange(probs.shape[0]), labels]


# ---------------------------------------------------------------------------
# Calibration: pick qhat from the calibration set
# ---------------------------------------------------------------------------

def calibrate_qhat(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
    alpha: float,
    method: str = "aps",
    seed: int = 0,
) -> float:
    """Return the conformal threshold ``qhat`` so that test sets cover with
    probability at least ``1 - alpha``.

    The (1-alpha)(1+1/n) quantile correction is the standard finite-sample
    fix from the conformal prediction literature (Vovk).
    """
    if method == "aps":
        rng = np.random.default_rng(seed)
        scores = _aps_scores(calib_probs, calib_labels.astype(int), rng=rng)
    elif method == "lac":
        scores = _lac_scores(calib_probs, calib_labels.astype(int))
    else:
        raise ValueError(f"Unknown method: {method}")

    n = scores.shape[0]
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = float(min(level, 1.0))
    return float(np.quantile(scores, level, method="higher"))


# ---------------------------------------------------------------------------
# Prediction: build sets on test data
# ---------------------------------------------------------------------------

def _set_size_dict(sizes: np.ndarray, n_classes: int) -> dict:
    out = {}
    for k in range(n_classes + 1):
        out[str(k)] = int((sizes == k).sum())
    return out


def predict_sets(
    test_probs: np.ndarray,
    test_labels: np.ndarray | None,
    qhat: float,
    alpha: float,
    method: str = "aps",
    seed: int = 1,
) -> ConformalSplitResult:
    """Build prediction sets on test data given a calibrated qhat."""
    if method == "aps":
        rng = np.random.default_rng(seed)
        score_per_class = _aps_scores(test_probs, labels=None, rng=rng)
    elif method == "lac":
        score_per_class = _lac_scores(test_probs, labels=None)
    else:
        raise ValueError(f"Unknown method: {method}")

    sets = score_per_class <= qhat
    # Guarantee at least one element per set: include argmax if empty.
    empty = ~sets.any(axis=1)
    if empty.any():
        argmax = test_probs.argmax(axis=1)[empty]
        rows = np.where(empty)[0]
        sets[rows, argmax] = True

    sizes = sets.sum(axis=1)
    if test_labels is not None:
        coverage = float(sets[np.arange(sets.shape[0]), test_labels.astype(int)].mean())
    else:
        coverage = float("nan")

    return ConformalSplitResult(
        alpha=float(alpha),
        qhat=float(qhat),
        method=method,
        sets=sets.astype(bool),
        set_sizes=sizes.astype(int),
        coverage=coverage,
        avg_set_size=float(sizes.mean()),
        set_size_distribution=_set_size_dict(sizes, test_probs.shape[1]),
    )


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def split_conformal(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray | None = None,
    alpha: float = 0.1,
    method: str = "aps",
    seed: int = 0,
) -> ConformalSplitResult:
    qhat = calibrate_qhat(calib_probs, calib_labels, alpha=alpha, method=method, seed=seed)
    return predict_sets(test_probs, test_labels, qhat=qhat, alpha=alpha, method=method, seed=seed + 1)


def conformal_curve(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    alphas: Tuple[float, ...] = (0.01, 0.025, 0.05, 0.1, 0.15, 0.2),
    method: str = "aps",
    seed: int = 0,
) -> list[dict]:
    """Run conformal at several alpha levels for the coverage curve."""
    rows: list[dict] = []
    for a in alphas:
        res = split_conformal(
            calib_probs, calib_labels, test_probs, test_labels,
            alpha=a, method=method, seed=seed,
        )
        rows.append({
            "alpha": float(a),
            "target_coverage": float(1.0 - a),
            "empirical_coverage": float(res.coverage),
            "avg_set_size": float(res.avg_set_size),
            "qhat": float(res.qhat),
            "set_size_distribution": res.set_size_distribution,
        })
    return rows
