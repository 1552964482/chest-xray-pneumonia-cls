"""Decision Curve Analysis (Vickers & Elkin, Med Decis Making 2006).

DCA evaluates the **net benefit** of using a model to make a binary decision
across the full range of decision thresholds, expressed as a risk threshold
``p_t``.

For a given threshold ``p_t``::

    NB(model)        = TP/N - (FP/N) * p_t / (1 - p_t)
    NB(treat-all)    = pi    - (1 - pi) * p_t / (1 - p_t)
    NB(treat-none)   = 0

where ``pi`` is the prevalence and ``N`` the test set size. Predictions for
the model use ``p_hat >= p_t`` as the action. The net benefit of a model
should sit above both the treat-all and treat-none curves to be
clinically useful at that threshold.

We expose:

- ``decision_curve``: returns NB for the model, treat-all, and treat-none
  across a grid of thresholds.
- ``cost_sensitive_threshold``: picks the threshold minimising the expected
  loss given user-supplied (false-positive cost, false-negative cost).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def decision_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] = tuple(np.round(np.linspace(0.01, 0.50, 50), 4)),
) -> list[dict]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()

    n = len(y_true)
    pi = float(y_true.mean()) if n > 0 else float("nan")
    rows: list[dict] = []
    for pt in thresholds:
        pt = float(pt)
        if not (0.0 < pt < 1.0):
            continue
        pred = (y_prob >= pt).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        odds = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = pi - (1.0 - pi) * odds
        rows.append({
            "threshold": pt,
            "nb_model": float(nb_model),
            "nb_treat_all": float(nb_all),
            "nb_treat_none": 0.0,
            "tp": tp, "fp": fp,
        })
    return rows


def cost_sensitive_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
    thresholds: Sequence[float] = tuple(np.round(np.linspace(0.01, 0.99, 99), 4)),
) -> dict:
    """Pick the threshold minimising ``cost_fn * fn + cost_fp * fp``."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    best = None
    for t in thresholds:
        pred = (y_prob >= float(t)).astype(int)
        fn = int(((pred == 0) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        loss = float(cost_fn) * fn + float(cost_fp) * fp
        if best is None or loss < best["expected_loss"]:
            best = {
                "threshold": float(t),
                "expected_loss": loss,
                "fn": fn,
                "fp": fp,
                "cost_fp": float(cost_fp),
                "cost_fn": float(cost_fn),
            }
    return best or {}
