from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_advanced import (
    expected_calibration_error,
    metric_pack,
    plot_prob_hist,
    plot_reliability,
    plot_threshold_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Average probabilities from multiple evaluated checkpoints.")
    parser.add_argument("--val-csvs", nargs="+", required=True)
    parser.add_argument("--test-csvs", nargs="+", required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/dl_ensemble_eval")
    parser.add_argument("--threshold-mode", choices=["f1", "recall", "fixed"], default="f1")
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    return parser.parse_args()


def choose_threshold(y_true: np.ndarray, y_prob: np.ndarray, mode: str, target_recall: float, fixed_threshold: float) -> dict[str, Any]:
    if mode == "fixed":
        return metric_pack(y_true, y_prob, fixed_threshold)
    rows = [metric_pack(y_true, y_prob, float(t)) for t in np.linspace(0.01, 0.99, 99)]
    if mode == "f1":
        return max(rows, key=lambda row: (row["f1"], row["precision"], row["recall"]))
    feasible = [row for row in rows if row["recall"] >= target_recall]
    if feasible:
        return max(feasible, key=lambda row: (row["specificity"], row["f1"]))
    return max(rows, key=lambda row: (row["recall"], row["f1"]))


def load_and_average(csvs: list[str]) -> pd.DataFrame:
    frames = []
    for idx, path in enumerate(csvs):
        df = pd.read_csv(path, encoding="utf-8-sig").copy()
        required = {"sample_index", "label_id", "prob_pneumonia"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        keep = df[["sample_index", "label_id", "prob_pneumonia"]].copy()
        keep = keep.rename(columns={"prob_pneumonia": f"prob_{idx}"})
        frames.append(keep)

    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, on=["sample_index", "label_id"], how="inner")
    prob_cols = [col for col in out.columns if col.startswith("prob_")]
    out["prob_pneumonia"] = out[prob_cols].mean(axis=1)
    out["prob_std"] = out[prob_cols].std(axis=1)
    return out


def plot_model_disagreement(df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(7, 4.5))
    plt.hist(df["prob_std"].fillna(0), bins=25, alpha=0.8)
    plt.xlabel("Std. of model probabilities")
    plt.ylabel("Count")
    plt.title("Ensemble Disagreement")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    if len(args.val_csvs) != len(args.test_csvs):
        raise ValueError("--val-csvs and --test-csvs must have the same length.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_df = load_and_average(args.val_csvs)
    test_df = load_and_average(args.test_csvs)
    y_val = val_df["label_id"].astype(int).to_numpy()
    y_test = test_df["label_id"].astype(int).to_numpy()
    val_prob = val_df["prob_pneumonia"].to_numpy(dtype=float)
    test_prob = test_df["prob_pneumonia"].to_numpy(dtype=float)

    selected = choose_threshold(y_val, val_prob, args.threshold_mode, args.target_recall, args.fixed_threshold)
    metrics = metric_pack(y_test, test_prob, float(selected["threshold"]))
    ece, bins_df = expected_calibration_error(y_test, test_prob, args.bins)
    metrics["ece"] = ece

    test_df["pred"] = (test_prob >= float(selected["threshold"])).astype(int)
    test_df["error"] = (test_df["pred"] != test_df["label_id"].astype(int)).astype(int)
    val_df.to_csv(out_dir / "val_predictions_ensemble.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(out_dir / "test_predictions_ensemble.csv", index=False, encoding="utf-8-sig")
    bins_df.to_csv(out_dir / "calibration_bins_ensemble.csv", index=False, encoding="utf-8-sig")

    plot_reliability(bins_df, ece, "Ensemble Reliability", out_dir / "reliability_ensemble.png")
    plot_prob_hist(y_test, test_prob, "Ensemble Probability Distribution", out_dir / "prob_hist_ensemble.png")
    threshold_curve = plot_threshold_curves(y_test, test_prob, out_dir / "threshold_tradeoff_ensemble.png")
    threshold_curve.to_csv(out_dir / "threshold_curve_ensemble.csv", index=False, encoding="utf-8-sig")
    plot_model_disagreement(test_df, out_dir / "ensemble_disagreement.png")

    summary = {
        "val_csvs": args.val_csvs,
        "test_csvs": args.test_csvs,
        "selected_on_val": selected,
        "test_metrics": metrics,
    }
    (out_dir / "ensemble_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Ensemble Evaluation Summary",
        "",
        f"- models: `{len(args.test_csvs)}`",
        f"- selected threshold: `{selected['threshold']:.4f}`",
        "",
        "| AUC | AUPRC | F1 | Recall | Specificity | ECE | Brier |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {metrics['auc']:.4f} | {metrics['auprc']:.4f} | {metrics['f1']:.4f} | "
            f"{metrics['recall']:.4f} | {metrics['specificity']:.4f} | {metrics['ece']:.4f} | {metrics['brier']:.4f} |"
        ),
    ]
    (out_dir / "ensemble_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[Done] ensemble evaluation written")
    print(f"[Done] output: {out_dir}")


if __name__ == "__main__":
    main()
