"""Selective classification utilities.

Selective classification (Geifman & El-Yaniv, NeurIPS 2017) lets the model
*abstain* on the lowest-confidence samples and only commit to predictions on
the highest-confidence ones. The trade-off between the abstention rate
(rejection ratio) and the accuracy on accepted samples is the
"risk-coverage curve". The ideal curve drops monotonically as we cover
fewer samples.

This module computes:

- per-coverage accuracy / AUC / F1 on accepted samples
- the area under the risk-coverage curve (AURC)
- the expected calibration error gain when restricting to high-confidence
  samples
- inversion utilities: "what threshold gets me 95% accuracy?"

Confidence scores can be any per-sample uncertainty proxy. Higher = more
uncertain by default; pass ``higher_better=True`` if your score is
"confidence" rather than uncertainty.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    if len(y_true) == 0:
        return {
            "n": 0, "acc": float("nan"), "f1": float("nan"),
            "auc": float("nan"), "ppv": float("nan"), "recall": float("nan"),
            "specificity": float("nan"),
        }

    y_pred = (y_prob >= threshold).astype(int)
    acc = float((y_pred == y_true).mean())
    if len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, y_prob))
    else:
        auc = float("nan")
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    ppv = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    return {
        "n": int(len(y_true)),
        "acc": acc, "auc": auc, "f1": f1,
        "ppv": ppv, "recall": recall, "specificity": spec,
    }


def coverage_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty: np.ndarray,
    threshold: float = 0.5,
    coverages: Sequence[float] = tuple(round(x, 3) for x in np.linspace(1.0, 0.5, 11)),
    higher_better: bool = False,
) -> list[dict]:
    """Compute metrics on the most confident ``coverage`` fraction of samples."""

    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    score = np.asarray(uncertainty).astype(float).ravel()
    if higher_better:
        score = -score
    order = np.argsort(score)  # ascending: lowest uncertainty first
    rows: list[dict] = []
    n_total = len(y_true)
    for cov in coverages:
        k = max(int(round(cov * n_total)), 1)
        idx = order[:k]
        m = _binary_metrics(y_true[idx], y_prob[idx], threshold=threshold)
        m["coverage"] = float(k / n_total)
        m["k"] = int(k)
        rows.append(m)
    return rows


def aurc(rows: list[dict], metric: str = "acc") -> float:
    """Area under the (coverage, 1 - metric) curve, lower is better.

    The metric column should already exist in ``rows``. Trapezoidal
    integration over coverage in [0, 1].
    """
    if not rows:
        return float("nan")
    sorted_rows = sorted(rows, key=lambda r: r["coverage"])
    xs = np.array([r["coverage"] for r in sorted_rows])
    ys = np.array([1.0 - float(r[metric]) for r in sorted_rows])
    if xs[0] > 0.0:
        xs = np.concatenate([[0.0], xs])
        ys = np.concatenate([[ys[0]], ys])
    if xs[-1] < 1.0:
        xs = np.concatenate([xs, [1.0]])
        ys = np.concatenate([ys, [ys[-1]]])
    return float(np.trapz(ys, xs))


def find_threshold_for_coverage(
    uncertainty: np.ndarray,
    target_coverage: float,
    higher_better: bool = False,
) -> float:
    """Return the uncertainty cutoff that retains ``target_coverage`` fraction."""
    score = np.asarray(uncertainty).astype(float)
    if higher_better:
        score = -score
    return float(np.quantile(score, float(target_coverage)))
