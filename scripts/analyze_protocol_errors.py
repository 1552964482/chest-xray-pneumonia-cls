from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chest_xray_cls.data import build_dataset_from_frame, build_transforms  # noqa: E402
from chest_xray_cls.model import build_model  # noqa: E402
from chest_xray_cls.protocol import load_protocol_frames  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate case-level and group-level error analysis for a protocol run.")
    parser.add_argument("--data-root", type=str, default="protocols/patient_v1")
    parser.add_argument("--checkpoint", type=str, default="outputs/protocol_v1/main_resnet18/best_model.pt")
    parser.add_argument("--threshold-metrics", type=str, default="outputs/protocol_v1/main_resnet18/threshold_metrics.json")
    parser.add_argument("--gradcam-index", type=str, default="outputs/protocol_v1/main_resnet18/gradcam/gradcam_index.json")
    parser.add_argument("--output-dir", type=str, default="outputs/protocol_v1/main_resnet18/case_review")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    use_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )


@torch.no_grad()
def infer_probs(model, loader, device: torch.device) -> list[float]:
    model.eval()
    probs: list[float] = []
    for images, _labels in loader:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        logits = model(images)
        batch_probs = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(batch_probs.detach().cpu().numpy().tolist())
    return probs


def pred_type(true_label: int, pred_label: int) -> str:
    if true_label == 1 and pred_label == 1:
        return "TP"
    if true_label == 0 and pred_label == 1:
        return "FP"
    if true_label == 1 and pred_label == 0:
        return "FN"
    return "TN"


def merge_gradcam_flags(df: pd.DataFrame, gradcam_index: dict[str, Any]) -> pd.DataFrame:
    gradcam_rows: list[dict[str, Any]] = []
    for kind in ("tp", "fp", "fn"):
        for item in gradcam_index.get(kind, []):
            gradcam_rows.append(
                {
                    "sample_index": int(item["index"]),
                    "gradcam_bucket": kind.upper(),
                    "gradcam_file": item["file"],
                }
            )
    if not gradcam_rows:
        df["gradcam_bucket"] = ""
        df["gradcam_file"] = ""
        return df
    gradcam_df = pd.DataFrame(gradcam_rows)
    return df.merge(gradcam_df, how="left", on="sample_index").fillna({"gradcam_bucket": "", "gradcam_file": ""})


def format_case_table(df: pd.DataFrame, cols: list[str], limit: int) -> list[str]:
    if df.empty:
        return ["- None"]
    table = df.loc[:, cols].head(limit).copy()
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in table.itertuples(index=False):
        values = [str(getattr(row, col)) for col in cols]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    protocol_frames = load_protocol_frames(Path(args.data_root))
    if protocol_frames is None:
        raise RuntimeError("This script requires a manifest protocol directory.")
    test_df = protocol_frames["test"].copy().reset_index(drop=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    class_names = ckpt.get("class_names", ["NORMAL", "PNEUMONIA"])
    arch = ckpt_args.get("arch", "resnet18")
    image_size = int(ckpt_args.get("image_size", 224))
    disable_hflip = bool(ckpt_args.get("disable_hflip", False))

    _train_tf, eval_tf = build_transforms(
        image_size=image_size,
        aug_level=str(ckpt_args.get("aug_level", "medium")),
        enable_hflip=not disable_hflip,
    )
    dataset = build_dataset_from_frame(test_df, eval_tf)
    loader = make_loader(dataset, args.batch_size, args.num_workers)

    device = choose_device()
    model = build_model(
        num_classes=len(class_names),
        pretrained=False,
        arch=arch,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model_state_dict"])

    probs = infer_probs(model, loader, device)
    threshold_metrics = json.loads(Path(args.threshold_metrics).read_text(encoding="utf-8"))
    selected_threshold = float(threshold_metrics["val_selected"]["threshold"])
    default_threshold = 0.5

    result_df = test_df.copy().reset_index(drop=True)
    result_df.insert(0, "sample_index", range(len(result_df)))
    result_df["filename"] = result_df["path"].map(lambda x: Path(x).name)
    result_df["prob_pneumonia"] = probs
    result_df["pred_default"] = (result_df["prob_pneumonia"] >= default_threshold).astype(int)
    result_df["pred_selected"] = (result_df["prob_pneumonia"] >= selected_threshold).astype(int)
    result_df["error_default"] = (result_df["pred_default"] != result_df["label_id"]).astype(int)
    result_df["error_selected"] = (result_df["pred_selected"] != result_df["label_id"]).astype(int)
    result_df["type_default"] = [pred_type(t, p) for t, p in zip(result_df["label_id"], result_df["pred_default"])]
    result_df["type_selected"] = [pred_type(t, p) for t, p in zip(result_df["label_id"], result_df["pred_selected"])]
    result_df["distance_to_selected_threshold"] = (result_df["prob_pneumonia"] - selected_threshold).round(6)
    result_df["distance_to_default_threshold"] = (result_df["prob_pneumonia"] - default_threshold).round(6)

    gradcam_index = {}
    gradcam_path = Path(args.gradcam_index)
    if gradcam_path.exists():
        gradcam_index = json.loads(gradcam_path.read_text(encoding="utf-8"))
        result_df = merge_gradcam_flags(result_df, gradcam_index)
    else:
        result_df["gradcam_bucket"] = ""
        result_df["gradcam_file"] = ""

    predictions_csv = out_dir / "test_predictions.csv"
    result_df.to_csv(predictions_csv, index=False, encoding="utf-8-sig")

    error_selected_df = result_df[result_df["error_selected"] == 1].copy()
    error_default_df = result_df[result_df["error_default"] == 1].copy()
    error_selected_df.to_csv(out_dir / "error_cases_selected.csv", index=False, encoding="utf-8-sig")
    error_default_df.to_csv(out_dir / "error_cases_default.csv", index=False, encoding="utf-8-sig")

    top_fp = error_selected_df[error_selected_df["type_selected"] == "FP"].sort_values(
        ["prob_pneumonia", "sample_index"], ascending=[False, True]
    )
    top_fn = error_selected_df[error_selected_df["type_selected"] == "FN"].sort_values(
        ["prob_pneumonia", "sample_index"], ascending=[True, True]
    )
    top_fp.to_csv(out_dir / "top_false_positives.csv", index=False, encoding="utf-8-sig")
    top_fn.to_csv(out_dir / "top_false_negatives.csv", index=False, encoding="utf-8-sig")

    group_summary = (
        result_df.groupby(["group_id", "label"], as_index=False)
        .agg(
            n_images=("sample_index", "size"),
            n_error_default=("error_default", "sum"),
            n_error_selected=("error_selected", "sum"),
            n_fp_selected=("type_selected", lambda s: int((s == "FP").sum())),
            n_fn_selected=("type_selected", lambda s: int((s == "FN").sum())),
            mean_prob_pneumonia=("prob_pneumonia", "mean"),
            max_prob_pneumonia=("prob_pneumonia", "max"),
            min_prob_pneumonia=("prob_pneumonia", "min"),
            sample_files=("filename", lambda s: "; ".join(list(s[:3]))),
        )
        .sort_values(["n_error_selected", "n_images", "group_id"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    group_summary.to_csv(out_dir / "error_groups_summary.csv", index=False, encoding="utf-8-sig")

    repeated_error_groups = group_summary[group_summary["n_error_selected"] > 1].copy()
    repeated_error_groups.to_csv(out_dir / "repeated_error_groups.csv", index=False, encoding="utf-8-sig")

    cm_default = threshold_metrics["test_at_0.5"]
    cm_selected = threshold_metrics["test_at_selected"]
    delta_fp = int(cm_selected["fp"]) - int(cm_default["fp"])
    delta_fn = int(cm_selected["fn"]) - int(cm_default["fn"])

    report_lines = [
        "# Patient-Level Error Review",
        "",
        f"- protocol: `{args.data_root}`",
        f"- checkpoint: `{args.checkpoint}`",
        f"- model: `{arch}`",
        f"- selected threshold: `{selected_threshold:.3f}`",
        f"- default threshold: `{default_threshold:.3f}`",
        "",
        "## Threshold Tradeoff",
        "",
        f"- At `0.5`: TN={cm_default['tn']}, FP={cm_default['fp']}, FN={cm_default['fn']}, TP={cm_default['tp']}",
        f"- At `{selected_threshold:.3f}`: TN={cm_selected['tn']}, FP={cm_selected['fp']}, FN={cm_selected['fn']}, TP={cm_selected['tp']}",
        f"- Threshold change effect: FP `{delta_fp:+d}`, FN `{delta_fn:+d}`",
        "",
        "## Error Counts",
        "",
        f"- Misclassified samples at selected threshold: `{len(error_selected_df)}` / `{len(result_df)}`",
        f"- Misclassified groups at selected threshold: `{int((group_summary['n_error_selected'] > 0).sum())}`",
        f"- Repeated-error groups (`n_error_selected > 1`): `{len(repeated_error_groups)}`",
        "",
        "## Top False Positives",
        "",
    ]
    report_lines.extend(
        format_case_table(
            top_fp.assign(prob_pneumonia=top_fp["prob_pneumonia"].round(4)),
            ["sample_index", "group_id", "filename", "prob_pneumonia", "gradcam_file"],
            args.top_k,
        )
    )
    report_lines.extend(
        [
            "",
            "## Top False Negatives",
            "",
        ]
    )
    report_lines.extend(
        format_case_table(
            top_fn.assign(prob_pneumonia=top_fn["prob_pneumonia"].round(4)),
            ["sample_index", "group_id", "filename", "prob_pneumonia", "gradcam_file"],
            args.top_k,
        )
    )
    report_lines.extend(
        [
            "",
            "## Repeated Error Groups",
            "",
        ]
    )
    report_lines.extend(
        format_case_table(
            repeated_error_groups.assign(
                mean_prob_pneumonia=repeated_error_groups["mean_prob_pneumonia"].round(4),
                max_prob_pneumonia=repeated_error_groups["max_prob_pneumonia"].round(4),
            ),
            ["group_id", "label", "n_images", "n_error_selected", "mean_prob_pneumonia", "sample_files"],
            args.top_k,
        )
    )
    report_lines.extend(
        [
            "",
            "## Qualitative Notes",
            "",
            "- False positives in the current run often align with upper mediastinum, clavicle, shoulder marker, or projection-related regions rather than a compact lung lesion.",
            "- False negatives tend to concentrate attention around the cardiac silhouette or central lower thorax, suggesting subtle peripheral infiltrates may be underweighted.",
            "- The selected threshold is very aggressive (`0.01`), which substantially reduces false negatives but introduces additional false positives.",
            "",
            "## Output Files",
            "",
            f"- `{predictions_csv.name}`: full per-sample predictions",
            "- `error_cases_selected.csv`: errors at the selected threshold",
            "- `error_cases_default.csv`: errors at threshold 0.5",
            "- `error_groups_summary.csv`: group-level summary",
            "- `repeated_error_groups.csv`: groups with more than one selected-threshold error",
        ]
    )
    (out_dir / "case_level_error_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary = {
        "protocol": args.data_root,
        "checkpoint": args.checkpoint,
        "model": arch,
        "selected_threshold": selected_threshold,
        "default_threshold": default_threshold,
        "n_test_samples": int(len(result_df)),
        "n_selected_errors": int(len(error_selected_df)),
        "n_default_errors": int(len(error_default_df)),
        "n_selected_error_groups": int((group_summary["n_error_selected"] > 0).sum()),
        "n_repeated_error_groups": int(len(repeated_error_groups)),
        "top_fp_groups": top_fp["group_id"].head(args.top_k).tolist(),
        "top_fn_groups": top_fn["group_id"].head(args.top_k).tolist(),
    }
    with (out_dir / "case_level_error_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[Done] case-level error analysis written")
    print(f"[Done] output: {out_dir}")


if __name__ == "__main__":
    main()
