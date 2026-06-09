"""Run the algorithm-level ablation suite.

Compares the following recipes on the same patient-aware protocol:

- baseline_focal:        Optimized ResNet18 with focal loss (current main result)
- sam:                   baseline + Sharpness-Aware Minimization
- ema:                   baseline + Exponential Moving Average
- sam_ema:               baseline + SAM + EMA
- ldam_drw:              LDAM loss with Deferred Re-Weighting
- logit_adjust:          Logit-adjusted cross-entropy (train) + balanced inference
- sam_ema_ldam_drw:      Full stack (SAM + EMA + LDAM + DRW)

Each recipe writes its summary to ``<output-dir>/<recipe>/summary.json`` and the
script aggregates them into ``<output-dir>/algo_ablation_summary.csv`` and
``<output-dir>/algo_ablation_summary.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"


def _common_flags(args: argparse.Namespace) -> List[str]:
    flags: List[str] = [
        "--data-root", args.protocol_dir,
        "--arch", args.arch,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--aug-level", args.aug_level,
        "--scheduler", args.scheduler,
        "--warmup-epochs", str(args.warmup_epochs),
        "--freeze-epochs", str(args.freeze_epochs),
        "--threshold-mode", args.threshold_mode,
        "--seed", str(args.seed),
    ]
    if args.disable_hflip:
        flags.append("--disable-hflip")
    if args.require_cuda:
        flags.append("--require-cuda")
    if args.lr_backbone > 0:
        flags.extend(["--lr-backbone", str(args.lr_backbone)])
    if args.lr_head > 0:
        flags.extend(["--lr-head", str(args.lr_head)])
    if args.lr > 0:
        flags.extend(["--lr", str(args.lr)])
    return flags


def _recipe_flags(name: str, args: argparse.Namespace) -> List[str]:
    if name == "baseline_focal":
        return ["--loss", "focal", "--focal-gamma", "2.0"]
    if name == "sam":
        return ["--loss", "focal", "--focal-gamma", "2.0",
                "--use-sam", "--sam-rho", str(args.sam_rho)]
    if name == "ema":
        return ["--loss", "focal", "--focal-gamma", "2.0",
                "--use-ema", "--ema-decay", str(args.ema_decay)]
    if name == "sam_ema":
        return ["--loss", "focal", "--focal-gamma", "2.0",
                "--use-sam", "--sam-rho", str(args.sam_rho),
                "--use-ema", "--ema-decay", str(args.ema_decay)]
    if name == "ldam_drw":
        return ["--loss", "ldam",
                "--ldam-max-m", str(args.ldam_max_m),
                "--ldam-s", str(args.ldam_s),
                "--drw-switch-epoch", str(max(args.epochs * 2 // 3, 2))]
    if name == "logit_adjust":
        return ["--loss", "logit_adjusted",
                "--logit-adjust-tau", str(args.logit_adjust_tau),
                "--logit-adjust-test"]
    if name == "sam_ema_ldam_drw":
        return ["--loss", "ldam",
                "--ldam-max-m", str(args.ldam_max_m),
                "--ldam-s", str(args.ldam_s),
                "--drw-switch-epoch", str(max(args.epochs * 2 // 3, 2)),
                "--use-sam", "--sam-rho", str(args.sam_rho),
                "--use-ema", "--ema-decay", str(args.ema_decay)]
    raise ValueError(f"Unknown recipe: {name}")


def run_recipe(name: str, args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [
        sys.executable, str(TRAIN_SCRIPT),
        "--output-dir", str(out_dir),
    ]
    cmd.extend(_common_flags(args))
    cmd.extend(_recipe_flags(name, args))

    print(f"\n[ALGO-ABLATION] >>> {name}")
    print("[ALGO-ABLATION] cmd:", " ".join(cmd))
    if args.dry_run:
        return out_dir

    import os
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTHONUNBUFFERED", "1")
    result = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if result.returncode != 0:
        raise RuntimeError(f"recipe {name} failed with code {result.returncode}")
    return out_dir


def collect_summary(recipe_dirs: Dict[str, Path], out_dir: Path) -> None:
    rows: List[Dict[str, object]] = []
    for name, d in recipe_dirs.items():
        s_path = d / "summary.json"
        if not s_path.exists():
            print(f"[ALGO-ABLATION] missing {s_path}, skip")
            continue
        with s_path.open(encoding="utf-8") as f:
            s = json.load(f)
        rows.append({
            "recipe": name,
            "best_val_auc": s.get("best_val_auc"),
            "test_auc": s.get("test_auc"),
            "test_auprc": s.get("test_auprc"),
            "test_f1": s.get("test_f1"),
            "test_recall": s.get("test_recall"),
            "test_specificity": s.get("test_specificity"),
            "test_precision": s.get("test_precision"),
            "selected_threshold": s.get("selected_threshold"),
            "loss": s.get("loss"),
            "use_sam": s.get("use_sam"),
            "use_ema": s.get("use_ema"),
            "drw_switch_epoch": s.get("drw_switch_epoch"),
            "logit_adjust_test": s.get("logit_adjust_test"),
        })

    if not rows:
        return

    csv_path = out_dir / "algo_ablation_summary.csv"
    md_path = out_dir / "algo_ablation_summary.md"
    json_path = out_dir / "algo_ablation_summary.json"

    fields = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for r in rows:
            f.write(",".join(_csv_cell(r[k]) for k in fields) + "\n")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    md_lines: List[str] = ["# Algorithm Ablation Summary", ""]
    md_lines.append("| Recipe | AUC | AUPRC | F1 | Recall | Specificity | Threshold |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        md_lines.append(
            "| {recipe} | {auc} | {auprc} | {f1} | {rec} | {sp} | {th} |".format(
                recipe=r["recipe"],
                auc=_fmt(r["test_auc"]),
                auprc=_fmt(r["test_auprc"]),
                f1=_fmt(r["test_f1"]),
                rec=_fmt(r["test_recall"]),
                sp=_fmt(r["test_specificity"]),
                th=_fmt(r["selected_threshold"]),
            )
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def _csv_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-dir", default="protocols/patient_v1")
    parser.add_argument("--output-dir", default="outputs/algo_ablation")
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--aug-level", default="medium")
    parser.add_argument("--scheduler", default="warmup_cosine")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--threshold-mode", default="f1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0,
                        help="Override base lr; 0 keeps train.py default.")
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--disable-hflip", action="store_true", default=True)
    parser.add_argument("--enable-hflip", action="store_true",
                        help="If set, override --disable-hflip default to False.")
    parser.add_argument("--require-cuda", action="store_true", default=True)
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ldam-max-m", type=float, default=0.5)
    parser.add_argument("--ldam-s", type=float, default=1.0)
    parser.add_argument("--logit-adjust-tau", type=float, default=1.0)
    parser.add_argument(
        "--recipes",
        default="baseline_focal,sam,ema,sam_ema,ldam_drw,logit_adjust,sam_ema_ldam_drw",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.enable_hflip:
        args.disable_hflip = False
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
    recipe_dirs: Dict[str, Path] = {}
    for r in recipes:
        recipe_dirs[r] = run_recipe(r, args)

    if not args.dry_run:
        collect_summary(recipe_dirs, out_dir)
        print(f"\n[ALGO-ABLATION] summary written under {out_dir}")


if __name__ == "__main__":
    main()
