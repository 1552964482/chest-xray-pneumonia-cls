"""Uncertainty-driven audit prioritization.

Closes the loop between the uncertainty pipeline (`run_uncertainty_eval.py`)
and the existing LLM/VLM audit (`run_vlm_concept_pipeline.py`,
`llm_case_review.py`):

- "All-error audit" reviews every misclassified sample.
- "Uncertainty audit" reviews the **top-K most uncertain** samples ranked by
  ensemble predictive entropy (or, optionally, mutual information).

If the ranking is good, a small K already covers most of the actual errors.
We compute the audit-efficiency curve

    error_recall(k) = (# true errors in top-k by uncertainty) / (# true errors)

and report the K needed to cover 80%, 90%, 100% of errors. This is the
quantitative justification for "audit by uncertainty, not exhaustively".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-sample-csv",
                        default="outputs/uncertainty_eval/per_sample_uncertainty.csv")
    parser.add_argument("--output-dir", default="outputs/uncertainty_eval/audit")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for declaring an error.")
    parser.add_argument("--rank-by", default="ensemble_pred_entropy",
                        choices=["ensemble_pred_entropy", "ensemble_mutual_info",
                                 "ensemble_var", "softmax_entropy",
                                 "tta_pred_entropy", "tta_mutual_info"])
    parser.add_argument("--coverages", type=float, nargs="+",
                        default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.per_sample_csv)
    if args.rank_by not in df.columns:
        raise ValueError(
            f"rank-by column {args.rank_by} not found. "
            f"Available: {[c for c in df.columns if c not in ('path', 'label')]}"
        )

    y_true = df["label"].astype(int).to_numpy()
    p_pos = df["ensemble_prob_pos"].astype(float).to_numpy()
    pred = (p_pos >= args.threshold).astype(int)
    is_error = (pred != y_true).astype(int)

    n_total = len(df)
    n_errors = int(is_error.sum())
    print(f"[Info] n_total={n_total} n_errors={n_errors} "
          f"baseline_error_rate={n_errors / n_total:.4f}")

    score = df[args.rank_by].astype(float).to_numpy()
    order = np.argsort(-score)  # descending: most uncertain first

    rows: List[dict] = []
    for cov in args.coverages:
        k = max(int(round(cov * n_total)), 1)
        idx = order[:k]
        captured = int(is_error[idx].sum())
        precision = float(captured / max(k, 1))
        recall = float(captured / max(n_errors, 1))
        rows.append({
            "coverage": float(cov),
            "k": int(k),
            "captured_errors": captured,
            "audit_precision": precision,  # of K audited, fraction that are errors
            "error_recall": recall,        # of N errors, fraction caught in top-K
            "lift_vs_random": float(precision / max(n_errors / n_total, 1e-12)),
        })

    # Full curve at every k for plotting
    cumulative_errors = np.cumsum(is_error[order])
    ks = np.arange(1, n_total + 1)
    coverage_axis = ks / n_total
    error_recall_axis = cumulative_errors / max(n_errors, 1)

    # Random-audit reference (linear from (0,0) to (1,1))
    random_axis = coverage_axis.copy()

    plt.figure(figsize=(8, 5))
    plt.plot(coverage_axis, error_recall_axis, label=f"audit by {args.rank_by}", linewidth=2)
    plt.plot(coverage_axis, random_axis, linestyle="--", color="gray",
             label="random audit")
    plt.xlabel("Audit coverage (fraction of samples reviewed)")
    plt.ylabel("Error recall (fraction of errors caught)")
    plt.title("Uncertainty-Driven Audit Efficiency")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "audit_efficiency_curve.png", dpi=180)
    plt.close()

    # Also produce side-by-side comparison of multiple ranking signals
    candidates = [c for c in [
        "ensemble_pred_entropy", "ensemble_mutual_info",
        "ensemble_var", "softmax_entropy",
        "tta_pred_entropy", "tta_mutual_info",
    ] if c in df.columns]

    plt.figure(figsize=(8, 5))
    for c in candidates:
        s = df[c].astype(float).to_numpy()
        ord_c = np.argsort(-s)
        cum = np.cumsum(is_error[ord_c]) / max(n_errors, 1)
        plt.plot(coverage_axis, cum, linewidth=2, label=c)
    plt.plot(coverage_axis, random_axis, linestyle="--", color="gray", label="random")
    plt.xlabel("Audit coverage")
    plt.ylabel("Error recall")
    plt.title("Audit Efficiency by Uncertainty Signal")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "audit_efficiency_comparison.png", dpi=180)
    plt.close()

    # Find K to reach 80%, 90%, 100% error recall for the chosen rank
    targets = {}
    for tgt in (0.5, 0.8, 0.9, 1.0):
        hit = np.searchsorted(error_recall_axis, tgt - 1e-12)
        if hit >= len(coverage_axis):
            targets[f"recall_{tgt:.2f}"] = None
            continue
        targets[f"recall_{tgt:.2f}"] = {
            "k": int(ks[hit]),
            "coverage": float(coverage_axis[hit]),
            "actual_recall": float(error_recall_axis[hit]),
        }

    summary = {
        "rank_by": args.rank_by,
        "threshold": args.threshold,
        "n_total": int(n_total),
        "n_errors": int(n_errors),
        "baseline_error_rate": float(n_errors / n_total),
        "coverage_table": rows,
        "k_to_reach_recall": targets,
    }
    with (out_dir / "audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md = ["# Uncertainty-Driven Audit Efficiency", "",
          f"Rank by: `{args.rank_by}`",
          f"Threshold: {args.threshold}",
          f"Total: {n_total} | Errors: {n_errors} | "
          f"Baseline error rate: {n_errors/n_total:.4f}",
          "",
          "## Coverage table (top-K most uncertain)", "",
          "| Coverage | K | Captured Errors | Audit Precision | Error Recall | Lift vs Random |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(
            "| {cov:.2f} | {k} | {ce} | {ap:.3f} | {er:.3f} | {lv:.2f} |".format(
                cov=r["coverage"], k=r["k"], ce=r["captured_errors"],
                ap=r["audit_precision"], er=r["error_recall"],
                lv=r["lift_vs_random"],
            )
        )

    md.append("\n## K to reach error recall")
    md.append("\n| Target Recall | K | Coverage | Actual |")
    md.append("|---:|---:|---:|---:|")
    for k, v in targets.items():
        if v is None:
            md.append(f"| {k} | n/a | n/a | n/a |")
        else:
            md.append(f"| {k} | {v['k']} | {v['coverage']:.3f} | {v['actual_recall']:.3f} |")

    (out_dir / "audit_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n[Done] Audit efficiency analysis finished.")
    print(json.dumps(summary, indent=2))
    print(f"[Done] Outputs in {out_dir.resolve()}")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
