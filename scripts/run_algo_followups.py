"""Run the three algorithm follow-up experiments in sequence.

1. **Multi-seed LDAM+DRW**: rerun the winning recipe with seeds {42, 7, 13}
   and aggregate mean and standard deviation. Mitigates the small test-set
   noise concern.

2. **Grouped CV with LDAM+DRW**: run patient-grouped 3-fold CV using the
   LDAM+DRW recipe so the result is directly comparable with the existing
   `outputs/protocol_v1/cv_grouped/` numbers (which use weighted_ce).

3. **SAM with longer schedule**: rerun `sam` and `sam_ema` for 24 epochs
   to test the "short-schedule failure" hypothesis from
   `outputs/algo_ablation/ALGO_ABLATION_REPORT.md`.

All experiments use the same `protocols/patient_v1` split for direct
comparability, and write under `outputs/algo_followups/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
CV_SCRIPT = ROOT / "scripts" / "cross_validate.py"


def _run(cmd: List[str], log_label: str) -> None:
    print(f"\n[FOLLOWUP] >>> {log_label}")
    print("[FOLLOWUP] cmd:", " ".join(cmd))
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTHONUNBUFFERED", "1")
    result = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{log_label} failed with exit code {result.returncode}")


# ---------------------------------------------------------------------------
# Experiment 1: multi-seed LDAM+DRW
# ---------------------------------------------------------------------------

def _ldam_drw_common_flags(args: argparse.Namespace, seed: int) -> List[str]:
    return [
        "--data-root", args.protocol_dir,
        "--arch", "resnet18",
        "--epochs", str(args.ldam_epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--aug-level", "medium",
        "--scheduler", "warmup_cosine",
        "--warmup-epochs", "2",
        "--freeze-epochs", "2",
        "--threshold-mode", "f1",
        "--lr-backbone", "1e-5",
        "--lr-head", "1e-4",
        "--loss", "ldam",
        "--ldam-max-m", str(args.ldam_max_m),
        "--ldam-s", str(args.ldam_s),
        "--drw-switch-epoch", str(max(args.ldam_epochs * 2 // 3, 2)),
        "--seed", str(seed),
        "--disable-hflip",
        "--require-cuda",
    ]


def run_multi_seed(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir) / "ldam_drw_multiseed"
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(TRAIN_SCRIPT), "--output-dir", str(seed_dir)]
        cmd.extend(_ldam_drw_common_flags(args, seed))
        if args.dry_run:
            print(f"[FOLLOWUP-DRY] seed {seed}: {' '.join(cmd)}")
            continue
        _run(cmd, f"ldam_drw seed={seed}")

    if args.dry_run:
        return out_dir

    rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        s_path = out_dir / f"seed_{seed}" / "summary.json"
        if not s_path.exists():
            print(f"[FOLLOWUP] missing {s_path}")
            continue
        with s_path.open(encoding="utf-8") as f:
            s = json.load(f)
        rows.append({
            "seed": seed,
            "best_val_auc": s.get("best_val_auc"),
            "test_auc": s.get("test_auc"),
            "test_auprc": s.get("test_auprc"),
            "test_f1": s.get("test_f1"),
            "test_recall": s.get("test_recall"),
            "test_specificity": s.get("test_specificity"),
            "test_precision": s.get("test_precision"),
            "selected_threshold": s.get("selected_threshold"),
        })

    if not rows:
        return out_dir

    csv_path = out_dir / "multiseed_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metric_keys = ["best_val_auc", "test_auc", "test_auprc", "test_f1",
                   "test_recall", "test_specificity", "test_precision"]
    agg: Dict[str, Dict[str, float]] = {}
    for k in metric_keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if not vals:
            continue
        agg[k] = {
            "mean": statistics.fmean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals),
            "max": max(vals),
            "n": len(vals),
        }
    with (out_dir / "multiseed_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"per_seed": rows, "aggregate": agg}, f, indent=2)

    md = ["# Multi-Seed LDAM+DRW Summary", "",
          f"Seeds: {args.seeds}",
          f"Epochs: {args.ldam_epochs}, DRW switch at epoch {max(args.ldam_epochs * 2 // 3, 2)}",
          "", "## Per-seed", "",
          "| Seed | AUC | AUPRC | F1 | Recall | Specificity | Threshold |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(
            "| {seed} | {auc:.4f} | {auprc:.4f} | {f1:.4f} | {rec:.4f} | {sp:.4f} | {th:.4f} |".format(
                seed=r["seed"],
                auc=float(r["test_auc"]),
                auprc=float(r["test_auprc"]),
                f1=float(r["test_f1"]),
                rec=float(r["test_recall"]),
                sp=float(r["test_specificity"]),
                th=float(r["selected_threshold"]),
            )
        )

    md.extend(["", "## Aggregate (mean +/- std)", "",
               "| Metric | Mean | Std | Min | Max |",
               "|---|---:|---:|---:|---:|"])
    for k, v in agg.items():
        md.append(
            "| {k} | {m:.4f} | {s:.4f} | {mn:.4f} | {mx:.4f} |".format(
                k=k, m=v["mean"], s=v["std"], mn=v["min"], mx=v["max"]
            )
        )
    (out_dir / "multiseed_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    return out_dir


# ---------------------------------------------------------------------------
# Experiment 2: grouped CV with LDAM+DRW
# ---------------------------------------------------------------------------

def run_grouped_cv(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir) / "cv_grouped_ldam_drw"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(CV_SCRIPT),
        "--data-root", args.protocol_dir,
        "--output-dir", str(out_dir),
        "--folds", str(args.cv_folds),
        "--epochs", str(args.cv_epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--aug-level", "medium",
        "--lr", "1e-4",
        "--seed", "42",
        "--disable-hflip",
        "--require-cuda",
        "--loss", "ldam",
        "--ldam-max-m", str(args.ldam_max_m),
        "--ldam-s", str(args.ldam_s),
        "--drw-switch-epoch", str(max(args.cv_epochs * 2 // 3, 2)),
    ]
    if args.dry_run:
        print(f"[FOLLOWUP-DRY] cv_grouped_ldam_drw: {' '.join(cmd)}")
    else:
        _run(cmd, "cv_grouped_ldam_drw")
    return out_dir


# ---------------------------------------------------------------------------
# Experiment 3: SAM with longer schedule
# ---------------------------------------------------------------------------

def _sam_long_common_flags(args: argparse.Namespace, recipe: str) -> List[str]:
    flags = [
        "--data-root", args.protocol_dir,
        "--arch", "resnet18",
        "--epochs", str(args.sam_long_epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--aug-level", "medium",
        "--scheduler", "warmup_cosine",
        "--warmup-epochs", "3",
        "--freeze-epochs", "2",
        "--threshold-mode", "f1",
        "--lr-backbone", "1e-5",
        "--lr-head", "1e-4",
        "--loss", "focal",
        "--focal-gamma", "2.0",
        "--seed", "42",
        "--disable-hflip",
        "--require-cuda",
        "--use-sam",
        "--sam-rho", str(args.sam_rho),
    ]
    if recipe == "sam_ema_long":
        flags.extend(["--use-ema", "--ema-decay", "0.99"])
    return flags


def run_sam_long(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir) / "sam_longschedule"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for recipe in ["sam_long", "sam_ema_long"]:
        recipe_dir = out_dir / recipe
        recipe_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(TRAIN_SCRIPT), "--output-dir", str(recipe_dir)]
        cmd.extend(_sam_long_common_flags(args, recipe))
        if args.dry_run:
            print(f"[FOLLOWUP-DRY] {recipe}: {' '.join(cmd)}")
            continue
        _run(cmd, recipe)

        s_path = recipe_dir / "summary.json"
        if not s_path.exists():
            continue
        with s_path.open(encoding="utf-8") as f:
            s = json.load(f)
        rows.append({
            "recipe": recipe,
            "epochs": args.sam_long_epochs,
            "best_val_auc": s.get("best_val_auc"),
            "test_auc": s.get("test_auc"),
            "test_auprc": s.get("test_auprc"),
            "test_f1": s.get("test_f1"),
            "test_recall": s.get("test_recall"),
            "test_specificity": s.get("test_specificity"),
            "selected_threshold": s.get("selected_threshold"),
        })

    if rows and not args.dry_run:
        csv_path = out_dir / "sam_long_summary.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with (out_dir / "sam_long_summary.json").open("w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)

        md = ["# SAM with Longer Schedule", "",
              f"Epochs: {args.sam_long_epochs} (vs 12 in main ablation)",
              "", "| Recipe | AUC | AUPRC | F1 | Recall | Specificity | Threshold |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            md.append(
                "| {recipe} | {auc:.4f} | {auprc:.4f} | {f1:.4f} | {rec:.4f} | {sp:.4f} | {th:.4f} |".format(
                    recipe=r["recipe"],
                    auc=float(r["test_auc"]),
                    auprc=float(r["test_auprc"]),
                    f1=float(r["test_f1"]),
                    rec=float(r["test_recall"]),
                    sp=float(r["test_specificity"]),
                    th=float(r["selected_threshold"]),
                )
            )
        (out_dir / "sam_long_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    return out_dir


# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------

def write_combined_report(args: argparse.Namespace) -> None:
    if args.dry_run:
        return
    out_dir = Path(args.output_dir)
    md = ["# Algorithm Follow-Up Experiments", "",
          "This document combines the three follow-up experiments motivated by",
          "the algorithm ablation in `outputs/algo_ablation/ALGO_ABLATION_REPORT.md`.",
          "", "## 1. Multi-Seed LDAM+DRW", "",
          "See `ldam_drw_multiseed/multiseed_summary.md`.",
          "", "## 2. Grouped CV with LDAM+DRW", "",
          "See `cv_grouped_ldam_drw/cv_summary.json`.",
          "", "## 3. SAM with Longer Schedule", "",
          "See `sam_longschedule/sam_long_summary.md`.",
          ]
    (out_dir / "FOLLOWUPS_INDEX.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-dir", default="protocols/patient_v1")
    parser.add_argument("--output-dir", default="outputs/algo_followups")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13])
    parser.add_argument("--ldam-epochs", type=int, default=12)
    parser.add_argument("--ldam-max-m", type=float, default=0.5)
    parser.add_argument("--ldam-s", type=float, default=1.0)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--cv-epochs", type=int, default=12)
    parser.add_argument("--sam-long-epochs", type=int, default=24)
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--skip", default="",
                        help="Comma-separated experiments to skip: multiseed,cv,sam_long")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    if "multiseed" not in skip:
        run_multi_seed(args)
    if "cv" not in skip:
        run_grouped_cv(args)
    if "sam_long" not in skip:
        run_sam_long(args)

    write_combined_report(args)
    if not args.dry_run:
        print(f"\n[FOLLOWUP] all done. Outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
