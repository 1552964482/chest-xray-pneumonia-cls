from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run protocol comparison between the original folder split and patient-aware protocol."
    )
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--source-data-root", type=str, default="archive/chest_xray")
    parser.add_argument("--protocol-data-root", type=str, default="protocols/patient_v1")
    parser.add_argument("--out-dir", type=str, default="outputs/protocol_v1/protocol_compare")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "densenet121", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aug-level", type=str, default="medium", choices=["light", "medium", "strong"])
    parser.add_argument("--threshold-mode", type=str, default="f1", choices=["f1", "recall", "fixed"])
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--gradcam-per-group", type=int, default=2)
    parser.add_argument("--disable-hflip", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    return parser.parse_args()


def run_one(cmd: list[str]) -> None:
    print("[Run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_train_cmd(args: argparse.Namespace, data_root: str, output_dir: Path) -> list[str]:
    cmd = [
        args.python,
        "scripts/train.py",
        "--data-root",
        data_root,
        "--output-dir",
        str(output_dir),
        "--arch",
        args.arch,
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
        "--aug-level",
        args.aug_level,
        "--threshold-mode",
        args.threshold_mode,
        "--target-recall",
        str(args.target_recall),
        "--fixed-threshold",
        str(args.fixed_threshold),
        "--gradcam-per-group",
        str(args.gradcam_per_group),
    ]
    if args.disable_hflip:
        cmd.append("--disable-hflip")
    if args.require_cuda:
        cmd.append("--require-cuda")
    if args.no_pretrained:
        cmd.append("--no-pretrained")
    if args.max_train_batches > 0:
        cmd += ["--max-train-batches", str(args.max_train_batches)]
    if args.max_eval_batches > 0:
        cmd += ["--max-eval-batches", str(args.max_eval_batches)]
    return cmd


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        {
            "protocol_name": "source_split",
            "data_root": args.source_data_root,
            "notes": "Original folder-based split. Risk: source split may contain patient/group overlap.",
        },
        {
            "protocol_name": "patient_v1",
            "data_root": args.protocol_data_root,
            "notes": "Patient-aware manifest protocol with zero cross-split group overlap.",
        },
    ]

    rows: list[dict[str, Any]] = []
    for exp in experiments:
        exp_out = out_dir / exp["protocol_name"]
        cmd = build_train_cmd(args, exp["data_root"], exp_out)
        run_one(cmd)

        summary = load_json(exp_out / "summary.json")
        threshold_metrics = load_json(exp_out / "threshold_metrics.json")
        selected_pack = threshold_metrics.get("test_at_selected", {})
        row = {
            "protocol_name": exp["protocol_name"],
            "data_root": exp["data_root"],
            "notes": exp["notes"],
            "best_val_auc": float(summary.get("best_val_auc", float("nan"))),
            "test_auc": float(summary.get("test_auc", float("nan"))),
            "test_auprc": float(summary.get("test_auprc", float("nan"))),
            "test_acc": float(summary.get("test_acc", float("nan"))),
            "test_precision": float(summary.get("test_precision", float("nan"))),
            "test_recall": float(summary.get("test_recall", float("nan"))),
            "test_f1": float(summary.get("test_f1", float("nan"))),
            "test_specificity": float(summary.get("test_specificity", float("nan"))),
            "selected_threshold": float(summary.get("selected_threshold", float("nan"))),
            "threshold_mode": summary.get("threshold_mode"),
            "selected_test_acc": float(selected_pack.get("acc", float("nan"))),
            "selected_test_precision": float(selected_pack.get("precision", float("nan"))),
            "selected_test_recall": float(selected_pack.get("recall", float("nan"))),
            "selected_test_f1": float(selected_pack.get("f1", float("nan"))),
            "selected_test_specificity": float(selected_pack.get("specificity", float("nan"))),
            "output_dir": str(exp_out),
        }
        rows.append(row)

    if len(rows) == 2:
        baseline = rows[0]
        patient = rows[1]
        comparison = {
            "source_split": baseline,
            "patient_v1": patient,
            "delta_patient_minus_source": {
                "test_auc": float(patient["test_auc"]) - float(baseline["test_auc"]),
                "test_auprc": float(patient["test_auprc"]) - float(baseline["test_auprc"]),
                "test_acc": float(patient["test_acc"]) - float(baseline["test_acc"]),
                "test_precision": float(patient["test_precision"]) - float(baseline["test_precision"]),
                "test_recall": float(patient["test_recall"]) - float(baseline["test_recall"]),
                "test_f1": float(patient["test_f1"]) - float(baseline["test_f1"]),
                "test_specificity": float(patient["test_specificity"]) - float(baseline["test_specificity"]),
            },
        }
    else:
        comparison = {"rows": rows}

    with (out_dir / "protocol_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    with (out_dir / "protocol_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "protocol_comparison.md"
    md_lines = [
        "# Protocol Comparison",
        "",
        "This comparison keeps model configuration fixed and only changes the evaluation protocol.",
        "",
        "| Protocol | Test AUC | Test AUPRC | Test F1 | Test Recall | Test Specificity | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            "| {protocol_name} | {test_auc:.4f} | {test_auprc:.4f} | {test_f1:.4f} | {test_recall:.4f} | {test_specificity:.4f} | {selected_threshold:.4f} |".format(
                **row
            )
        )
    md_lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- `source_split` may benefit from patient/group leakage or unstable validation selection.",
            "- `patient_v1` should be treated as the formal protocol.",
        ]
    )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("[Done] protocol comparison finished")
    print(f"[Done] results: {out_dir}")


if __name__ == "__main__":
    main()
