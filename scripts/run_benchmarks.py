from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run comparison experiments and aggregate results (recommended: pass a manifest protocol dir)")
    p.add_argument("--python", type=str, default=sys.executable)
    p.add_argument("--data-root", type=str, default="archive/chest_xray")
    p.add_argument("--out-dir", type=str, default="outputs/benchmarks")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-batches", type=int, default=20)
    p.add_argument("--max-eval-batches", type=int, default=10)
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def run_one(cmd: list[str]) -> None:
    print("[Run]", " ".join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_metric_bars(rows: list[dict], out_dir: Path, group_key: str, metric: str, title: str, filename: str) -> None:
    labels = [r[group_key] for r in rows]
    vals = [float(r[metric]) for r in rows]

    x = np.arange(len(labels))
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(x, vals)
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel(metric)
    plt.title(title)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_script = Path("scripts/train.py")

    model_exps = [
        {"name": "resnet18", "arch": "resnet18", "aug": "medium"},
        {"name": "densenet121", "arch": "densenet121", "aug": "medium"},
        {"name": "efficientnet_b0", "arch": "efficientnet_b0", "aug": "medium"},
    ]

    aug_exps = [
        {"name": "aug_light", "arch": "resnet18", "aug": "light"},
        {"name": "aug_medium", "arch": "resnet18", "aug": "medium"},
        {"name": "aug_strong", "arch": "resnet18", "aug": "strong"},
    ]
    hflip_exps = [
        {"name": "hflip_on", "arch": "resnet18", "aug": "medium", "disable_hflip": False},
        {"name": "hflip_off", "arch": "resnet18", "aug": "medium", "disable_hflip": True},
    ]

    all_rows: list[dict] = []

    for group, exps in [("model", model_exps), ("augment", aug_exps), ("hflip", hflip_exps)]:
        for exp in exps:
            exp_out = out_dir / f"{group}_{exp['name']}"
            cmd = [
                args.python,
                str(train_script),
                "--data-root",
                args.data_root,
                "--output-dir",
                str(exp_out),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
                "--image-size",
                str(args.image_size),
                "--seed",
                str(args.seed),
                "--max-train-batches",
                str(args.max_train_batches),
                "--max-eval-batches",
                str(args.max_eval_batches),
                "--arch",
                exp["arch"],
                "--aug-level",
                exp["aug"],
            ]
            if args.require_cuda:
                cmd.append("--require-cuda")
            if exp.get("disable_hflip", False):
                cmd.append("--disable-hflip")
            if args.no_pretrained:
                cmd.append("--no-pretrained")
            run_one(cmd)

            summary = load_summary(exp_out / "summary.json")
            report = load_summary(exp_out / "classification_report.json")
            row = {
                "group": group,
                "name": exp["name"],
                "arch": exp["arch"],
                "aug_level": exp["aug"],
                "best_val_auc": float(summary.get("best_val_auc", float("nan"))),
                "test_loss": float(summary.get("test_loss", float("nan"))),
                "test_acc": float(summary.get("test_acc", float("nan"))),
                "test_auc": float(summary.get("test_auc", float("nan"))),
                "test_precision": float(report.get("PNEUMONIA", {}).get("precision", float("nan"))),
                "test_recall": float(report.get("PNEUMONIA", {}).get("recall", float("nan"))),
                "test_f1": float(report.get("PNEUMONIA", {}).get("f1-score", float("nan"))),
                "hflip_enabled": bool(not exp.get("disable_hflip", False)),
            }
            all_rows.append(row)

    csv_path = out_dir / "benchmark_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    model_rows = [r for r in all_rows if r["group"] == "model"]
    aug_rows = [r for r in all_rows if r["group"] == "augment"]
    hflip_rows = [r for r in all_rows if r["group"] == "hflip"]

    plot_metric_bars(model_rows, out_dir, "arch", "test_auc", "Model Comparison: Test AUC", "cmp_model_auc.png")
    plot_metric_bars(model_rows, out_dir, "arch", "test_acc", "Model Comparison: Test ACC", "cmp_model_acc.png")
    plot_metric_bars(model_rows, out_dir, "arch", "test_f1", "Model Comparison: Test F1", "cmp_model_f1.png")

    plot_metric_bars(aug_rows, out_dir, "aug_level", "test_auc", "Augmentation Comparison: Test AUC", "cmp_aug_auc.png")
    plot_metric_bars(aug_rows, out_dir, "aug_level", "test_acc", "Augmentation Comparison: Test ACC", "cmp_aug_acc.png")
    plot_metric_bars(aug_rows, out_dir, "aug_level", "test_f1", "Augmentation Comparison: Test F1", "cmp_aug_f1.png")

    plot_metric_bars(hflip_rows, out_dir, "name", "test_auc", "HorizontalFlip Ablation: Test AUC", "cmp_hflip_auc.png")
    plot_metric_bars(hflip_rows, out_dir, "name", "test_acc", "HorizontalFlip Ablation: Test ACC", "cmp_hflip_acc.png")
    plot_metric_bars(hflip_rows, out_dir, "name", "test_f1", "HorizontalFlip Ablation: Test F1", "cmp_hflip_f1.png")

    with (out_dir / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"rows": all_rows}, f, indent=2)

    print("[Done] benchmark finished")
    print(f"[Done] results: {csv_path}")


if __name__ == "__main__":
    main()
