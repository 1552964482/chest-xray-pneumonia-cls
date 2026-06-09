from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim import AdamW
from torch.utils.data import DataLoader

from chest_xray_cls.data import (
    build_dataset_from_frame,
    build_transforms,
    make_cv_frames,
)
from chest_xray_cls.ema import ModelEMA
from chest_xray_cls.losses import (
    LDAMLoss,
    LogitAdjustedCE,
    class_balanced_weights,
    logit_adjustment_offsets,
)
from chest_xray_cls.model import build_model
from chest_xray_cls.sam import SAM
from chest_xray_cls.train import evaluate, set_seed, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Group-aware K-fold cross validation for chest X-ray classification")
    parser.add_argument("--data-root", type=str, default="archive/chest_xray")
    parser.add_argument("--output-dir", type=str, default="outputs/cv3")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet50", "densenet121", "efficientnet_b0", "convnext_tiny"])
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--aug-level", type=str, default="medium", choices=["light", "medium", "strong"])
    parser.add_argument("--disable-hflip", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    # Algorithm-level options (mirror train.py)
    parser.add_argument("--loss", type=str, default="weighted_ce",
                        choices=["weighted_ce", "ldam", "logit_adjusted"])
    parser.add_argument("--ldam-max-m", type=float, default=0.5)
    parser.add_argument("--ldam-s", type=float, default=1.0)
    parser.add_argument("--drw-switch-epoch", type=int, default=0)
    parser.add_argument("--cb-beta", type=float, default=0.9999)
    parser.add_argument("--logit-adjust-tau", type=float, default=1.0)
    parser.add_argument("--logit-adjust-test", action="store_true")
    parser.add_argument("--use-sam", action="store_true")
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--sam-adaptive", action="store_true")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-warmup-gamma", type=float, default=1.0)
    return parser.parse_args()


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_prf(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}


def safe_specificity(y_true: List[int], y_pred: List[int]) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    return float(tn / max(tn + fp, 1))


def build_loader(dataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    use_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )


def aggregate_metrics(rows: List[Dict[str, float]], prefix: str) -> Dict[str, float]:
    keys = [
        f"{prefix}_loss",
        f"{prefix}_acc",
        f"{prefix}_auc",
        f"{prefix}_precision",
        f"{prefix}_recall",
        f"{prefix}_f1",
        f"{prefix}_specificity",
    ]
    out: Dict[str, float] = {}
    for key in keys:
        vals = np.array([float(r[key]) for r in rows], dtype=np.float64)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def _build_optimizer(model: nn.Module, args: argparse.Namespace):
    if args.use_sam:
        return SAM(
            model.parameters(),
            base_optimizer_cls=AdamW,
            rho=float(args.sam_rho),
            adaptive=bool(args.sam_adaptive),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    return AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def _build_criterion(
    args: argparse.Namespace,
    class_weights: torch.Tensor,
    class_counts: Dict[int, int],
    device: torch.device,
) -> nn.Module:
    if args.loss == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if args.loss == "ldam":
        return LDAMLoss(
            class_counts=class_counts,
            max_m=args.ldam_max_m,
            s=args.ldam_s,
            device=device,
        )
    if args.loss == "logit_adjusted":
        return LogitAdjustedCE(
            class_counts=class_counts,
            tau=args.logit_adjust_tau,
            weight=class_weights,
            device=device,
        )
    raise ValueError(f"Unsupported loss: {args.loss}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device()
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA is required but not available.")
    use_amp = bool(args.amp and (not args.no_amp) and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"[Info] device: {device}")
    print(
        f"[Info] folds={args.folds} epochs={args.epochs} aug_level={args.aug_level} "
        f"arch={args.arch} amp={use_amp} loss={args.loss} sam={args.use_sam} ema={args.use_ema} "
        f"drw_switch_epoch={args.drw_switch_epoch}"
    )

    train_pool_df, test_df = make_cv_frames(args.data_root)
    class_names = ["NORMAL", "PNEUMONIA"]
    labels = train_pool_df["label_id"].astype(int).to_numpy()
    groups = train_pool_df["group_id"].astype(str).to_numpy()

    print(f"[Info] train_pool={len(train_pool_df)} test={len(test_df)} unique_groups={train_pool_df['group_id'].nunique()}")

    train_tf, eval_tf = build_transforms(
        image_size=args.image_size,
        aug_level=args.aug_level,
        enable_hflip=not args.disable_hflip,
    )
    test_dataset = build_dataset_from_frame(test_df, eval_tf)
    test_loader = build_loader(test_dataset, args.batch_size, args.num_workers, shuffle=False)

    splitter = StratifiedGroupKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.seed,
    )

    fold_rows: List[Dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(train_pool_df, labels, groups), start=1):
        print(f"\n[Fold {fold_idx}/{args.folds}] train={len(tr_idx)} val={len(va_idx)}")
        fold_dir = out_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        tr_frame = train_pool_df.iloc[tr_idx].copy().reset_index(drop=True)
        va_frame = train_pool_df.iloc[va_idx].copy().reset_index(drop=True)

        tr_dataset = build_dataset_from_frame(tr_frame, train_tf)
        va_dataset = build_dataset_from_frame(va_frame, eval_tf)
        tr_loader = build_loader(tr_dataset, args.batch_size, args.num_workers, shuffle=True)
        va_loader = build_loader(va_dataset, args.batch_size, args.num_workers, shuffle=False)

        n0 = int((tr_frame["label_id"] == 0).sum())
        n1 = int((tr_frame["label_id"] == 1).sum())
        total = n0 + n1
        class_weights = torch.tensor(
            [total / (2.0 * max(n0, 1)), total / (2.0 * max(n1, 1))],
            dtype=torch.float32,
            device=device,
        )
        class_counts = {0: n0, 1: n1}

        model = build_model(
            num_classes=len(class_names),
            pretrained=not args.no_pretrained,
            arch=args.arch,
        ).to(device)
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)

        criterion = _build_criterion(args, class_weights, class_counts, device)
        optimizer = _build_optimizer(model, args)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        ema = None
        if args.use_ema:
            ema = ModelEMA(
                model,
                decay=float(args.ema_decay),
                warmup_gamma=float(args.ema_warmup_gamma),
                device=device,
            )

        eval_logit_offset = None
        if args.logit_adjust_test:
            eval_logit_offset = logit_adjustment_offsets(
                class_counts,
                tau=args.logit_adjust_tau,
                device=device,
            )

        drw_active = False

        best_val_auc = -1.0
        best_ckpt = fold_dir / "best_model.pt"
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": []}

        for epoch in range(1, args.epochs + 1):
            print(f"  [Epoch {epoch}/{args.epochs}]")

            if (
                args.loss == "ldam"
                and args.drw_switch_epoch > 0
                and not drw_active
                and epoch >= args.drw_switch_epoch
            ):
                cb_w = class_balanced_weights(class_counts, beta=args.cb_beta, device=device)
                criterion.set_weight(cb_w)  # type: ignore[attr-defined]
                drw_active = True
                print(f"    [Info] DRW engaged at epoch {epoch}")

            tr_loss, tr_acc = train_one_epoch(
                model,
                tr_loader,
                optimizer,
                criterion,
                device,
                use_amp,
                scaler,
                use_sam=bool(args.use_sam),
                ema=ema,
            )
            eval_target = ema.module if ema is not None else model
            va_metrics = evaluate(
                eval_target,
                va_loader,
                criterion,
                device,
                use_amp,
                logit_offset=eval_logit_offset,
            )

            history["train_loss"].append(float(tr_loss))
            history["train_acc"].append(float(tr_acc))
            history["val_loss"].append(float(va_metrics["loss"]))
            history["val_acc"].append(float(va_metrics["acc"]))
            history["val_auc"].append(float(va_metrics["auc"]))

            print(
                "    "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                f"val_loss={va_metrics['loss']:.4f} val_acc={va_metrics['acc']:.4f} val_auc={va_metrics['auc']:.4f}"
            )

            if float(va_metrics["auc"]) > best_val_auc:
                best_val_auc = float(va_metrics["auc"])
                payload = {
                    "model_state_dict": (
                        ema.module.state_dict() if ema is not None else model.state_dict()
                    ),
                    "raw_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "args": vars(args),
                    "fold": fold_idx,
                    "is_ema": ema is not None,
                }
                if ema is not None:
                    payload["ema_state"] = ema.state_dict()
                torch.save(payload, best_ckpt)

        with (fold_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("raw_state_dict", ckpt["model_state_dict"]))
        eval_model: nn.Module = model
        if ema is not None and "ema_state" in ckpt:
            ema.load_state_dict(ckpt["ema_state"])
            eval_model = ema.module
        elif ckpt.get("is_ema") and ema is None:
            model.load_state_dict(ckpt["model_state_dict"])
            eval_model = model

        best_va = evaluate(
            eval_model, va_loader, criterion, device, use_amp,
            logit_offset=eval_logit_offset,
        )
        best_te = evaluate(
            eval_model, test_loader, criterion, device, use_amp,
            logit_offset=eval_logit_offset,
        )
        va_prf = safe_prf(best_va["y_true"], best_va["y_pred"])
        te_prf = safe_prf(best_te["y_true"], best_te["y_pred"])
        va_spec = safe_specificity(best_va["y_true"], best_va["y_pred"])
        te_spec = safe_specificity(best_te["y_true"], best_te["y_pred"])

        row = {
            "fold": fold_idx,
            "val_loss": float(best_va["loss"]),
            "val_acc": float(best_va["acc"]),
            "val_auc": float(best_va["auc"]),
            "val_precision": va_prf["precision"],
            "val_recall": va_prf["recall"],
            "val_f1": va_prf["f1"],
            "val_specificity": va_spec,
            "test_loss": float(best_te["loss"]),
            "test_acc": float(best_te["acc"]),
            "test_auc": float(best_te["auc"]),
            "test_precision": te_prf["precision"],
            "test_recall": te_prf["recall"],
            "test_f1": te_prf["f1"],
            "test_specificity": te_spec,
        }
        fold_rows.append(row)

        with (fold_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(row, f, indent=2)

    csv_path = out_dir / "cv_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    summary = {
        "args": vars(args),
        "strategy": "stratified_group_kfold",
        "group_key": "group_id",
        "n_folds": args.folds,
        "train_pool_groups": int(train_pool_df["group_id"].nunique()),
        "test_groups": int(test_df["group_id"].nunique()),
        "val": aggregate_metrics(fold_rows, "val"),
        "test": aggregate_metrics(fold_rows, "test"),
    }

    with (out_dir / "cv_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[Done] Cross-validation finished.")
    print(json.dumps(summary, indent=2))
    print(f"[Done] Outputs: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
