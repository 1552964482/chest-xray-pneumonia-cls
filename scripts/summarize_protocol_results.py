from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize official patient-aware experiment outputs.")
    parser.add_argument("--outputs-root", type=str, default="outputs/protocol_v1")
    parser.add_argument("--out-name", type=str, default="official_summary")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    root = Path(args.outputs_root)
    summary: dict[str, Any] = {
        "outputs_root": str(root),
        "sections": {},
    }

    section_specs = {
        "main_train": root / "main_resnet18" / "summary.json",
        "main_thresholds": root / "main_resnet18" / "threshold_metrics.json",
        "cv_grouped": root / "cv_grouped" / "cv_summary.json",
        "ablation": root / "ablation_main" / "ablation_summary.json",
        "benchmarks": root / "benchmarks_main" / "benchmark_summary.json",
        "protocol_comparison": root / "protocol_compare" / "protocol_comparison.json",
        "case_review": root / "main_resnet18" / "case_review" / "case_level_error_summary.json",
        "tuning": root / "tuning_full" / "best_config.json",
    }

    for name, path in section_specs.items():
        payload = load_json(path)
        summary["sections"][name] = {
            "path": str(path),
            "exists": payload is not None,
            "payload": payload,
        }

    out_json = root / f"{args.out_name}.json"
    out_md = root / f"{args.out_name}.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Official Protocol Summary",
        "",
        f"- outputs root: `{root}`",
        "",
    ]

    main_train = summary["sections"]["main_train"]["payload"]
    if main_train:
        lines.extend(
            [
                "## Main Train",
                "",
                f"- best_val_auc: `{main_train.get('best_val_auc')}`",
                f"- test_auc: `{main_train.get('test_auc')}`",
                f"- test_auprc: `{main_train.get('test_auprc')}`",
                f"- test_f1: `{main_train.get('test_f1')}`",
                f"- test_recall: `{main_train.get('test_recall')}`",
                f"- test_specificity: `{main_train.get('test_specificity')}`",
                "",
            ]
        )

    protocol_compare = summary["sections"]["protocol_comparison"]["payload"]
    if protocol_compare:
        delta = protocol_compare.get("delta_patient_minus_source", {})
        lines.extend(
            [
                "## Protocol Comparison",
                "",
                f"- delta_patient_minus_source.test_auc: `{delta.get('test_auc')}`",
                f"- delta_patient_minus_source.test_f1: `{delta.get('test_f1')}`",
                f"- delta_patient_minus_source.test_specificity: `{delta.get('test_specificity')}`",
                "",
            ]
        )

    cv_summary = summary["sections"]["cv_grouped"]["payload"]
    if cv_summary:
        test_metrics = cv_summary.get("test", {})
        lines.extend(
            [
                "## Grouped CV",
                "",
                f"- test_auc_mean: `{test_metrics.get('test_auc_mean')}`",
                f"- test_auc_std: `{test_metrics.get('test_auc_std')}`",
                f"- test_f1_mean: `{test_metrics.get('test_f1_mean')}`",
                f"- test_f1_std: `{test_metrics.get('test_f1_std')}`",
                "",
            ]
        )

    ablation = summary["sections"]["ablation"]["payload"]
    if ablation:
        lines.extend(
            [
                "## Ablation",
                "",
                f"- rows: `{len(ablation.get('rows', []))}`",
                "",
            ]
        )

    benchmarks = summary["sections"]["benchmarks"]["payload"]
    if benchmarks:
        lines.extend(
            [
                "## Benchmarks",
                "",
                f"- rows: `{len(benchmarks.get('rows', []))}`",
                "",
            ]
        )

    case_review = summary["sections"]["case_review"]["payload"]
    if case_review:
        lines.extend(
            [
                "## Case Review",
                "",
                f"- n_selected_errors: `{case_review.get('n_selected_errors')}`",
                f"- n_selected_error_groups: `{case_review.get('n_selected_error_groups')}`",
                f"- n_repeated_error_groups: `{case_review.get('n_repeated_error_groups')}`",
                "",
            ]
        )

    tuning = summary["sections"]["tuning"]["payload"]
    if tuning:
        best_trial = tuning.get("best_trial", {})
        lines.extend(
            [
                "## Tuning",
                "",
                f"- objective: `{tuning.get('objective')}`",
                f"- best_trial: `{best_trial.get('trial')}`",
                f"- best_val_auc: `{best_trial.get('best_val_auc')}`",
                f"- test_auc: `{best_trial.get('test_auc')}`",
                f"- test_f1: `{best_trial.get('test_f1')}`",
                f"- aug_level: `{best_trial.get('aug_level')}`",
                f"- hflip: `{best_trial.get('hflip')}`",
                f"- batch_size: `{best_trial.get('batch_size')}`",
                f"- lr: `{best_trial.get('lr')}`",
                f"- weight_decay: `{best_trial.get('weight_decay')}`",
                "",
            ]
        )

    missing = [name for name, section in summary["sections"].items() if not section["exists"]]
    if missing:
        lines.extend(
            [
                "## Missing Sections",
                "",
            ]
        )
        lines.extend([f"- `{name}`" for name in missing])
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("[Done] summary written")
    print(f"[Done] json: {out_json}")
    print(f"[Done] md: {out_md}")


if __name__ == "__main__":
    main()
