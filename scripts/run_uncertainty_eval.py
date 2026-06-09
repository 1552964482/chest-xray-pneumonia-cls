"""End-to-end uncertainty + conformal + selective + DCA evaluation.

Combines:

1. Deep ensemble of LDAM+DRW seeds {42, 7, 13} (already trained under
   ``outputs/algo_followups/ldam_drw_multiseed/``).
2. MC-Dropout uncertainty for the seed=42 model (default).
3. Split conformal prediction (APS) calibrated on the validation manifest,
   evaluated on the test manifest.
4. Selective classification curves: coverage vs accuracy / AUC / F1.
5. Decision Curve Analysis (DCA) and a cost-sensitive threshold.

All inputs come from existing checkpoints; nothing is retrained here.

Outputs (under ``--output-dir``):

- ``uncertainty_summary.json``
- ``conformal_curve.json`` and ``conformal_curve.png``
- ``coverage_curve.json``, ``coverage_curve_acc.png``, ``coverage_curve_auc.png``
- ``decision_curve.png``, ``decision_curve.json``
- ``uncertainty_vs_correctness.png``
- ``set_size_distribution_alpha10.png``
- ``per_sample_uncertainty.csv``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chest_xray_cls.conformal import (
    conformal_curve,
    split_conformal,
)
from chest_xray_cls.data import build_dataset_from_frame, build_transforms
from chest_xray_cls.dca import cost_sensitive_threshold, decision_curve
from chest_xray_cls.model import build_model
from chest_xray_cls.protocol import load_protocol_frames
from chest_xray_cls.selective import aurc, coverage_curve
from chest_xray_cls.uncertainty import (
    aggregate_ensemble,
    aggregate_samples,
    binary_entropy,
    mc_dropout_probs,
    predict_probs,
    tta_probs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="protocols/patient_v1")
    parser.add_argument("--output-dir", default="outputs/uncertainty_eval")
    parser.add_argument("--ensemble-checkpoints", nargs="+", default=[
        "outputs/algo_followups/ldam_drw_multiseed/seed_42/best_model.pt",
        "outputs/algo_followups/ldam_drw_multiseed/seed_7/best_model.pt",
        "outputs/algo_followups/ldam_drw_multiseed/seed_13/best_model.pt",
    ])
    parser.add_argument("--mc-checkpoint", default=None,
                        help="Checkpoint to use for MC-Dropout. Defaults to the first ensemble checkpoint.")
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--use-mc-dropout", action="store_true",
                        help="Use MC-Dropout instead of TTA for the second uncertainty source. "
                             "Only meaningful for architectures that contain Dropout (ResNet18 does not).")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Conformal mis-coverage rate for the headline plot.")
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[0.01, 0.025, 0.05, 0.10, 0.15, 0.20])
    parser.add_argument("--cost-fn", type=float, default=5.0)
    parser.add_argument("--cost-fp", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold used for accuracy/F1 in coverage curves.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {})
    arch = args.get("arch", "resnet18")
    model = build_model(num_classes=2, pretrained=False, arch=arch)
    model.load_state_dict(ckpt.get("model_state_dict"))
    model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model, ckpt


def make_loader(frame: pd.DataFrame, transform, batch_size: int, num_workers: int) -> DataLoader:
    ds = build_dataset_from_frame(frame, transform)
    use_workers = num_workers > 0
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_coverage_curve(rows: list[dict], metric: str, out_path: Path, label: str) -> None:
    sorted_rows = sorted(rows, key=lambda r: r["coverage"])
    xs = np.array([r["coverage"] for r in sorted_rows])
    ys = np.array([float(r[metric]) for r in sorted_rows])
    plt.figure(figsize=(7, 5))
    plt.plot(xs, ys, marker="o", linewidth=2, label=label)
    plt.xlabel("Coverage (fraction of samples kept)")
    plt.ylabel(metric.upper())
    plt.title(f"Selective Classification: coverage vs {metric}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_conformal_curve(rows: list[dict], out_path: Path) -> None:
    target = np.array([r["target_coverage"] for r in rows])
    empirical = np.array([r["empirical_coverage"] for r in rows])
    sizes = np.array([r["avg_set_size"] for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(target, empirical, marker="o", linewidth=2, label="empirical")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="target")
    axes[0].set_xlabel("Target coverage = 1 - alpha")
    axes[0].set_ylabel("Empirical coverage")
    axes[0].set_title("Conformal calibration")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(target, sizes, marker="o", linewidth=2, color="C2")
    axes[1].set_xlabel("Target coverage = 1 - alpha")
    axes[1].set_ylabel("Average prediction set size")
    axes[1].set_title("Set-size vs coverage")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_set_size_distribution(rows: list[dict], alpha: float, n_classes: int, out_path: Path) -> None:
    target = next((r for r in rows if abs(r["alpha"] - alpha) < 1e-6), None)
    if target is None:
        return
    dist = target["set_size_distribution"]
    sizes = list(range(n_classes + 1))
    counts = [int(dist.get(str(k), 0)) for k in sizes]
    plt.figure(figsize=(6, 4))
    plt.bar([str(k) for k in sizes], counts, color="C0")
    plt.xlabel("Prediction set size")
    plt.ylabel("Number of test samples")
    plt.title(f"Conformal prediction-set sizes (alpha={alpha:g})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_decision_curve(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    th = np.array([r["threshold"] for r in rows])
    nb_m = np.array([r["nb_model"] for r in rows])
    nb_a = np.array([r["nb_treat_all"] for r in rows])
    plt.figure(figsize=(8, 5))
    plt.plot(th, nb_m, label="model", linewidth=2)
    plt.plot(th, nb_a, label="treat all", linewidth=2, linestyle="--")
    plt.axhline(0.0, color="gray", linewidth=1, linestyle=":", label="treat none")
    plt.xlabel("Risk threshold p_t")
    plt.ylabel("Net benefit")
    plt.title("Decision Curve Analysis (test set)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_uncertainty_vs_correctness(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty: np.ndarray,
    threshold: float,
    out_path: Path,
) -> None:
    pred = (y_prob >= threshold).astype(int)
    correct = pred == y_true
    plt.figure(figsize=(8, 5))
    plt.hist(uncertainty[correct], bins=40, alpha=0.7, label="correct", density=True)
    plt.hist(uncertainty[~correct], bins=40, alpha=0.7, label="error", density=True)
    plt.xlabel("Predictive entropy (ensemble)")
    plt.ylabel("Density")
    plt.title("Uncertainty distribution: correct vs error")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device: {device}")

    # --- Load data ---
    frames = load_protocol_frames(Path(args.data_root))
    if frames is None:
        raise RuntimeError("Uncertainty eval requires a manifest protocol directory.")
    val_df = frames["val"].copy().reset_index(drop=True)
    test_df = frames["test"].copy().reset_index(drop=True)

    _, eval_tf = build_transforms(image_size=args.image_size, aug_level="light", enable_hflip=False)
    val_loader = make_loader(val_df, eval_tf, args.batch_size, args.num_workers)
    test_loader = make_loader(test_df, eval_tf, args.batch_size, args.num_workers)

    y_val = val_df["label_id"].astype(int).to_numpy()
    y_test = test_df["label_id"].astype(int).to_numpy()

    # --- Deep ensemble ---
    print(f"[Info] ensemble checkpoints: {args.ensemble_checkpoints}")
    member_val_probs: List[np.ndarray] = []
    member_test_probs: List[np.ndarray] = []
    for ckpt_path in args.ensemble_checkpoints:
        p = Path(ckpt_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        model, _ = load_model(p, device)
        member_val_probs.append(predict_probs(model, val_loader, device))
        member_test_probs.append(predict_probs(model, test_loader, device))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    val_agg = aggregate_ensemble(member_val_probs)
    test_agg = aggregate_ensemble(member_test_probs)

    # --- MC-Dropout / TTA (single model) ---
    mc_path = Path(args.mc_checkpoint or args.ensemble_checkpoints[0])
    mc_model, _ = load_model(mc_path, device)
    if args.use_mc_dropout:
        print(f"[Info] MC-Dropout checkpoint: {mc_path}, samples={args.mc_samples}")
        secondary_samples = mc_dropout_probs(mc_model, test_loader, device, n_samples=args.mc_samples)
        secondary_label = "mc_dropout"
    else:
        print(f"[Info] TTA checkpoint: {mc_path} (5 deterministic variants)")
        secondary_samples = tta_probs(mc_model, test_loader, device)
        secondary_label = "tta"
    secondary_agg = aggregate_samples(secondary_samples)
    del mc_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Per-sample table ---
    p_test_pos = test_agg["mean"][:, 1]
    p_val_pos = val_agg["mean"][:, 1]

    per_sample = pd.DataFrame({
        "path": test_df["path"].values,
        "label": y_test,
        "ensemble_prob_pos": p_test_pos,
        "ensemble_pred_entropy": test_agg["predictive_entropy"],
        "ensemble_mutual_info": test_agg["mutual_information"],
        "ensemble_var": test_agg["variance"],
        f"{secondary_label}_pred_entropy": secondary_agg["predictive_entropy"],
        f"{secondary_label}_mutual_info": secondary_agg["mutual_information"],
        "softmax_entropy": binary_entropy(p_test_pos),
    })
    per_sample.to_csv(out_dir / "per_sample_uncertainty.csv", index=False)

    # --- Selective classification curves (uncertainty = ensemble pred entropy) ---
    cov_rows = coverage_curve(
        y_test,
        p_test_pos,
        uncertainty=test_agg["predictive_entropy"],
        threshold=args.threshold,
    )
    aurc_acc = aurc(cov_rows, metric="acc")
    aurc_auc = aurc(cov_rows, metric="auc")
    aurc_f1 = aurc(cov_rows, metric="f1")
    with (out_dir / "coverage_curve.json").open("w", encoding="utf-8") as f:
        json.dump({
            "rows": cov_rows,
            "uncertainty": "ensemble_predictive_entropy",
            "threshold": args.threshold,
            "aurc_acc": aurc_acc,
            "aurc_auc": aurc_auc,
            "aurc_f1": aurc_f1,
        }, f, indent=2)
    plot_coverage_curve(cov_rows, "acc", out_dir / "coverage_curve_acc.png", "ensemble entropy")
    plot_coverage_curve(cov_rows, "auc", out_dir / "coverage_curve_auc.png", "ensemble entropy")
    plot_coverage_curve(cov_rows, "f1", out_dir / "coverage_curve_f1.png", "ensemble entropy")

    # --- Coverage curve using TTA / MC-Dropout entropy (comparison) ---
    cov_rows_secondary = coverage_curve(
        y_test,
        p_test_pos,
        uncertainty=secondary_agg["predictive_entropy"],
        threshold=args.threshold,
    )
    with (out_dir / f"coverage_curve_{secondary_label}.json").open("w", encoding="utf-8") as f:
        json.dump({
            "rows": cov_rows_secondary,
            "uncertainty": f"{secondary_label}_predictive_entropy",
            "threshold": args.threshold,
        }, f, indent=2)
    plot_coverage_curve(
        cov_rows_secondary, "acc",
        out_dir / f"coverage_curve_acc_{secondary_label}.png",
        f"{secondary_label} entropy",
    )

    # --- Conformal prediction ---
    conf_rows = conformal_curve(
        calib_probs=val_agg["mean"],
        calib_labels=y_val,
        test_probs=test_agg["mean"],
        test_labels=y_test,
        alphas=tuple(args.alphas),
        method="aps",
        seed=args.seed,
    )
    with (out_dir / "conformal_curve.json").open("w", encoding="utf-8") as f:
        json.dump(conf_rows, f, indent=2)
    plot_conformal_curve(conf_rows, out_dir / "conformal_curve.png")
    plot_set_size_distribution(conf_rows, alpha=args.alpha, n_classes=2,
                               out_path=out_dir / "set_size_distribution.png")

    # Headline conformal at target alpha
    headline = split_conformal(
        calib_probs=val_agg["mean"],
        calib_labels=y_val,
        test_probs=test_agg["mean"],
        test_labels=y_test,
        alpha=args.alpha,
        method="aps",
        seed=args.seed,
    )

    # Compare against LAC for a richer story
    headline_lac = split_conformal(
        calib_probs=val_agg["mean"],
        calib_labels=y_val,
        test_probs=test_agg["mean"],
        test_labels=y_test,
        alpha=args.alpha,
        method="lac",
        seed=args.seed,
    )

    # --- DCA ---
    dca_rows = decision_curve(y_test, p_test_pos)
    with (out_dir / "decision_curve.json").open("w", encoding="utf-8") as f:
        json.dump(dca_rows, f, indent=2)
    plot_decision_curve(dca_rows, out_dir / "decision_curve.png")

    cost_thr = cost_sensitive_threshold(
        y_test, p_test_pos,
        cost_fp=args.cost_fp, cost_fn=args.cost_fn,
    )

    # --- Uncertainty vs correctness ---
    plot_uncertainty_vs_correctness(
        y_test, p_test_pos, test_agg["predictive_entropy"],
        threshold=args.threshold,
        out_path=out_dir / "uncertainty_vs_correctness.png",
    )

    # --- Final summary ---
    summary = {
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "ensemble_size": int(len(args.ensemble_checkpoints)),
        "secondary_method": secondary_label,
        "ensemble_test_auc": _safe_auc(y_test, p_test_pos),
        "ensemble_test_acc_at_threshold": float((((p_test_pos >= args.threshold).astype(int)) == y_test).mean()),
        "selective": {
            "aurc_acc": aurc_acc,
            "aurc_auc": aurc_auc,
            "aurc_f1": aurc_f1,
            "headline_full_coverage": cov_rows[0],
            "headline_at_90_coverage": next((r for r in cov_rows if abs(r["coverage"] - 0.9) < 1e-3), None),
            "headline_at_80_coverage": next((r for r in cov_rows if abs(r["coverage"] - 0.8) < 1e-3), None),
        },
        "conformal_aps": {
            "alpha": args.alpha,
            "qhat": headline.qhat,
            "empirical_coverage": headline.coverage,
            "avg_set_size": headline.avg_set_size,
            "set_size_distribution": headline.set_size_distribution,
        },
        "conformal_lac": {
            "alpha": args.alpha,
            "qhat": headline_lac.qhat,
            "empirical_coverage": headline_lac.coverage,
            "avg_set_size": headline_lac.avg_set_size,
            "set_size_distribution": headline_lac.set_size_distribution,
        },
        "cost_sensitive_threshold": cost_thr,
    }
    with (out_dir / "uncertainty_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[Done] Uncertainty / conformal / selective / DCA evaluation finished.")
    print(json.dumps(summary, indent=2))
    print(f"[Done] Outputs in {out_dir.resolve()}")


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
