from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chest_xray_cls.data import build_dataset_from_frame, build_transforms  # noqa: E402
from chest_xray_cls.model import build_model  # noqa: E402
from chest_xray_cls.protocol import load_protocol_frames  # noqa: E402
from chest_xray_cls.train import choose_threshold  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Advanced evaluation: calibration, TTA, and visual diagnostics.")
    parser.add_argument("--data-root", type=str, default="protocols/patient_v1")
    parser.add_argument("--checkpoint", type=str, default="outputs/protocol_v1/main_resnet18/best_model.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/dl_advanced_eval")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold-mode", choices=["f1", "recall", "fixed"], default="f1")
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--max-eval-batches", type=int, default=0)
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


def metric_pack(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true.tolist())) > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, y_prob)) if len(set(y_true.tolist())) > 1 else float("nan"),
        "acc": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int) -> Tuple[float, pd.DataFrame]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, float]] = []
    ece = 0.0
    n = len(y_true)
    for idx in range(bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            acc = conf = 0.0
        else:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (count / max(n, 1)) * abs(acc - conf)
        rows.append(
            {
                "bin_left": float(lo),
                "bin_right": float(hi),
                "count": count,
                "mean_confidence": conf,
                "fraction_positive": acc,
                "abs_gap": abs(acc - conf),
            }
        )
    return float(ece), pd.DataFrame(rows)


class TTATransform:
    def __init__(self, image_size: int, variant: str):
        self.image_size = int(image_size)
        self.variant = variant
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, image: Image.Image) -> torch.Tensor:
        image = transforms.Grayscale(num_output_channels=3)(image)
        image = transforms.Resize((self.image_size, self.image_size))(image)
        if self.variant == "bright_up":
            image = TF.adjust_brightness(image, 1.05)
        elif self.variant == "bright_down":
            image = TF.adjust_brightness(image, 0.95)
        elif self.variant == "contrast_up":
            image = TF.adjust_contrast(image, 1.05)
        elif self.variant == "contrast_down":
            image = TF.adjust_contrast(image, 0.95)
        elif self.variant == "rotate_pos":
            image = TF.rotate(image, 3, fill=0)
        elif self.variant == "rotate_neg":
            image = TF.rotate(image, -3, fill=0)
        tensor = self.to_tensor(image)
        return self.norm(tensor)


@torch.no_grad()
def infer_logits(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 0) -> np.ndarray:
    model.eval()
    logits_out: list[np.ndarray] = []
    for batch_idx, (images, _labels) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        logits = model(images)
        logits_out.append(logits.detach().cpu().numpy())
    return np.concatenate(logits_out, axis=0)


def infer_frame_logits_tta(
    model: nn.Module,
    frame: pd.DataFrame,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    max_batches: int = 0,
) -> np.ndarray:
    variants = ["base", "bright_up", "bright_down", "contrast_up", "contrast_down", "rotate_pos", "rotate_neg"]
    variant_logits: list[np.ndarray] = []
    for variant in variants:
        dataset = build_dataset_from_frame(frame, TTATransform(image_size=image_size, variant=variant))
        loader = make_loader(dataset, batch_size=batch_size, num_workers=num_workers)
        variant_logits.append(infer_logits(model, loader, device=device, max_batches=max_batches))
    return np.mean(np.stack(variant_logits, axis=0), axis=0)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 80) -> float:
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    temperature = torch.ones(1, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=max_iter, line_search_fn="strong_wolfe")
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(logits_t / temperature.clamp_min(1e-3), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.detach().clamp_min(1e-3).item())


def probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(float(temperature), 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs[:, 1]


def save_predictions(frame: pd.DataFrame, y_prob: np.ndarray, out_path: Path, threshold: float) -> None:
    out = frame.copy().reset_index(drop=True)
    out.insert(0, "sample_index", range(len(out)))
    out["filename"] = out["path"].map(lambda p: Path(str(p)).name)
    out["prob_pneumonia"] = y_prob
    out["pred"] = (y_prob >= threshold).astype(int)
    out["error"] = (out["pred"] != out["label_id"].astype(int)).astype(int)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def plot_reliability(bins_df: pd.DataFrame, ece: float, title: str, out_path: Path) -> None:
    centers = (bins_df["bin_left"] + bins_df["bin_right"]) / 2
    width = 1.0 / len(bins_df)
    plt.figure(figsize=(6, 6))
    plt.bar(centers, bins_df["fraction_positive"], width=width * 0.9, alpha=0.75, label="Observed")
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title(f"{title}\nECE={ece:.4f}")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_reliability_comparison(raw_df: pd.DataFrame, cal_df: pd.DataFrame, out_path: Path) -> None:
    centers = (raw_df["bin_left"] + raw_df["bin_right"]) / 2
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect")
    plt.plot(centers, raw_df["fraction_positive"], marker="o", label="Raw")
    plt.plot(centers, cal_df["fraction_positive"], marker="s", label="Calibrated")
    plt.xlabel("Probability bin")
    plt.ylabel("Observed positive rate")
    plt.title("Reliability Comparison")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_prob_hist(y_true: np.ndarray, y_prob: np.ndarray, title: str, out_path: Path) -> None:
    plt.figure(figsize=(7, 4.5))
    plt.hist(y_prob[y_true == 0], bins=30, alpha=0.65, label="NORMAL")
    plt.hist(y_prob[y_true == 1], bins=30, alpha=0.65, label="PNEUMONIA")
    plt.xlabel("Predicted pneumonia probability")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_threshold_curves(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for threshold in np.linspace(0.0, 1.0, 101):
        if threshold <= 0.0:
            threshold = 1e-6
        if threshold >= 1.0:
            threshold = 1 - 1e-6
        pack = metric_pack(y_true, y_prob, float(threshold))
        rows.append(pack)
    df = pd.DataFrame(rows)
    plt.figure(figsize=(8, 5))
    plt.plot(df["threshold"], df["recall"], label="Recall")
    plt.plot(df["threshold"], df["specificity"], label="Specificity")
    plt.plot(df["threshold"], df["f1"], label="F1")
    plt.xlabel("Threshold")
    plt.ylabel("Metric")
    plt.title("Threshold Tradeoff")
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    return df


def write_summary(
    raw_metrics: Dict[str, Any],
    cal_metrics: Dict[str, Any],
    temperature: float,
    out_path: Path,
    tta_enabled: bool,
) -> None:
    lines = [
        "# Advanced Evaluation Summary",
        "",
        f"- TTA enabled: `{tta_enabled}`",
        f"- temperature: `{temperature:.4f}`",
        "",
        "| Method | AUC | AUPRC | F1 | Recall | Specificity | ECE | Brier | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in [("raw", raw_metrics), ("calibrated", cal_metrics)]:
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{metrics['auc']:.4f}",
                    f"{metrics['auprc']:.4f}",
                    f"{metrics['f1']:.4f}",
                    f"{metrics['recall']:.4f}",
                    f"{metrics['specificity']:.4f}",
                    f"{metrics['ece']:.4f}",
                    f"{metrics['brier']:.4f}",
                    f"{metrics['threshold']:.4f}",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Visual Outputs",
            "",
            "- `reliability_raw.png`",
            "- `reliability_calibrated.png`",
            "- `reliability_comparison.png`",
            "- `prob_hist_raw.png`",
            "- `prob_hist_calibrated.png`",
            "- `threshold_tradeoff_raw.png`",
            "- `threshold_tradeoff_calibrated.png`",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = load_protocol_frames(Path(args.data_root))
    if frames is None:
        raise RuntimeError("evaluate_advanced.py requires a manifest protocol directory.")
    val_df = frames["val"].copy().reset_index(drop=True)
    test_df = frames["test"].copy().reset_index(drop=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    class_names = ckpt.get("class_names", ["NORMAL", "PNEUMONIA"])
    arch = ckpt_args.get("arch", "resnet18")
    image_size = int(ckpt_args.get("image_size", 224))
    aug_level = str(ckpt_args.get("aug_level", "medium"))
    disable_hflip = bool(ckpt_args.get("disable_hflip", False))

    _train_tf, eval_tf = build_transforms(
        image_size=image_size,
        aug_level=aug_level,
        enable_hflip=not disable_hflip,
    )

    device = choose_device()
    model = build_model(num_classes=len(class_names), pretrained=False, arch=arch).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model_state_dict"])

    if args.tta:
        val_logits = infer_frame_logits_tta(
            model, val_df, image_size, args.batch_size, args.num_workers, device, args.max_eval_batches
        )
        test_logits = infer_frame_logits_tta(
            model, test_df, image_size, args.batch_size, args.num_workers, device, args.max_eval_batches
        )
    else:
        val_loader = make_loader(build_dataset_from_frame(val_df, eval_tf), args.batch_size, args.num_workers)
        test_loader = make_loader(build_dataset_from_frame(test_df, eval_tf), args.batch_size, args.num_workers)
        val_logits = infer_logits(model, val_loader, device, max_batches=args.max_eval_batches)
        test_logits = infer_logits(model, test_loader, device, max_batches=args.max_eval_batches)

    y_val = val_df["label_id"].astype(int).to_numpy()[: len(val_logits)]
    y_test = test_df["label_id"].astype(int).to_numpy()[: len(test_logits)]

    raw_val_prob = probs_from_logits(val_logits, temperature=1.0)
    raw_test_prob = probs_from_logits(test_logits, temperature=1.0)
    selected_raw = choose_threshold(y_val, raw_val_prob, args.threshold_mode, args.target_recall, args.fixed_threshold)

    temperature = fit_temperature(val_logits, y_val)
    cal_val_prob = probs_from_logits(val_logits, temperature=temperature)
    cal_test_prob = probs_from_logits(test_logits, temperature=temperature)
    selected_cal = choose_threshold(y_val, cal_val_prob, args.threshold_mode, args.target_recall, args.fixed_threshold)

    raw_metrics = metric_pack(y_test, raw_test_prob, float(selected_raw["threshold"]))
    cal_metrics = metric_pack(y_test, cal_test_prob, float(selected_cal["threshold"]))

    raw_ece, raw_bins = expected_calibration_error(y_test, raw_test_prob, args.bins)
    cal_ece, cal_bins = expected_calibration_error(y_test, cal_test_prob, args.bins)
    raw_metrics["ece"] = raw_ece
    cal_metrics["ece"] = cal_ece

    raw_bins.to_csv(out_dir / "calibration_bins_raw.csv", index=False, encoding="utf-8-sig")
    cal_bins.to_csv(out_dir / "calibration_bins_calibrated.csv", index=False, encoding="utf-8-sig")
    raw_thresholds = plot_threshold_curves(y_test, raw_test_prob, out_dir / "threshold_tradeoff_raw.png")
    cal_thresholds = plot_threshold_curves(y_test, cal_test_prob, out_dir / "threshold_tradeoff_calibrated.png")
    raw_thresholds.to_csv(out_dir / "threshold_curve_raw.csv", index=False, encoding="utf-8-sig")
    cal_thresholds.to_csv(out_dir / "threshold_curve_calibrated.csv", index=False, encoding="utf-8-sig")

    plot_reliability(raw_bins, raw_ece, "Raw Reliability", out_dir / "reliability_raw.png")
    plot_reliability(cal_bins, cal_ece, "Calibrated Reliability", out_dir / "reliability_calibrated.png")
    plot_reliability_comparison(raw_bins, cal_bins, out_dir / "reliability_comparison.png")
    plot_prob_hist(y_test, raw_test_prob, "Raw Probability Distribution", out_dir / "prob_hist_raw.png")
    plot_prob_hist(y_test, cal_test_prob, "Calibrated Probability Distribution", out_dir / "prob_hist_calibrated.png")

    save_predictions(test_df, raw_test_prob, out_dir / "test_predictions_raw.csv", float(selected_raw["threshold"]))
    save_predictions(test_df, cal_test_prob, out_dir / "test_predictions_calibrated.csv", float(selected_cal["threshold"]))
    save_predictions(val_df, raw_val_prob, out_dir / "val_predictions_raw.csv", float(selected_raw["threshold"]))
    save_predictions(val_df, cal_val_prob, out_dir / "val_predictions_calibrated.csv", float(selected_cal["threshold"]))

    summary = {
        "checkpoint": str(args.checkpoint),
        "arch": arch,
        "tta": bool(args.tta),
        "temperature": temperature,
        "raw": raw_metrics,
        "calibrated": cal_metrics,
        "selected_raw_on_val": selected_raw,
        "selected_calibrated_on_val": selected_cal,
    }
    (out_dir / "advanced_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(raw_metrics, cal_metrics, temperature, out_dir / "advanced_eval_summary.md", args.tta)

    print("[Done] advanced evaluation written")
    print(f"[Done] output: {out_dir}")


if __name__ == "__main__":
    main()
