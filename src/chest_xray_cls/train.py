from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.optim import AdamW
from tqdm import tqdm

from chest_xray_cls.data import class_counts_from_dataset, make_datasets_with_aug, make_loaders
from chest_xray_cls.ema import ModelEMA
from chest_xray_cls.losses import (
    ClassBalancedFocalLoss,
    FocalLoss,
    LDAMLoss,
    LogitAdjustedCE,
    class_balanced_weights,
    logit_adjustment_offsets,
)
from chest_xray_cls.model import build_model
from chest_xray_cls.sam import SAM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline on Chest X-Ray pneumonia dataset")
    parser.add_argument("--data-root", type=str, default="archive/chest_xray")
    parser.add_argument("--output-dir", type=str, default="outputs/baseline")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet50", "densenet121", "efficientnet_b0", "convnext_tiny", "simple_cnn"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=0.0)
    parser.add_argument("--lr-head", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", type=str, default="weighted_ce", choices=["weighted_ce", "focal", "cb_focal", "ldam", "logit_adjusted"])
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--cb-beta", type=float, default=0.9999)
    parser.add_argument("--ldam-max-m", type=float, default=0.5,
                        help="Maximum margin for LDAM loss; ignored for other losses.")
    parser.add_argument("--ldam-s", type=float, default=1.0,
                        help="Inverse temperature multiplier for LDAM logits.")
    parser.add_argument("--drw-switch-epoch", type=int, default=0,
                        help="Epoch (1-based) at which deferred re-weighting kicks in. 0 disables DRW.")
    parser.add_argument("--logit-adjust-tau", type=float, default=1.0,
                        help="Scaling factor for the logit-adjustment offset.")
    parser.add_argument("--logit-adjust-test", action="store_true",
                        help="Subtract tau*log(prior) from test/val logits to obtain balanced predictions.")
    parser.add_argument("--scheduler", type=str, default="fixed", choices=["fixed", "cosine", "warmup_cosine", "onecycle"])
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--aug-level", type=str, default="medium", choices=["light", "medium", "strong"])
    parser.add_argument("--disable-hflip", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--threshold-mode", type=str, default="f1", choices=["f1", "recall", "fixed"])
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--fixed-threshold", type=float, default=0.5)
    parser.add_argument("--gradcam-per-group", type=int, default=3)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    # Sharpness-Aware Minimization
    parser.add_argument("--use-sam", action="store_true",
                        help="Wrap the optimizer with Sharpness-Aware Minimization.")
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--sam-adaptive", action="store_true")
    # Exponential Moving Average
    parser.add_argument("--use-ema", action="store_true",
                        help="Maintain an EMA of the weights and evaluate with it.")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-warmup-gamma", type=float, default=1.0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_head_parameter(name: str) -> bool:
    return name.startswith("fc.") or name.startswith("classifier.")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = bool(trainable or _is_head_parameter(name))


def build_optimizer(model: nn.Module, args: argparse.Namespace):
    lr_backbone = float(args.lr_backbone) if args.lr_backbone > 0 else float(args.lr)
    lr_head = float(args.lr_head) if args.lr_head > 0 else float(args.lr)

    use_groups = args.lr_backbone > 0 or args.lr_head > 0
    if use_groups:
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if _is_head_parameter(name):
                head_params.append(param)
            else:
                backbone_params.append(param)
        param_groups = [
            {"params": backbone_params, "lr": lr_backbone, "name": "backbone"},
            {"params": head_params, "lr": lr_head, "name": "head"},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr": float(args.lr)}]

    if getattr(args, "use_sam", False):
        return SAM(
            param_groups,
            base_optimizer_cls=AdamW,
            rho=float(args.sam_rho),
            adaptive=bool(args.sam_adaptive),
            weight_decay=args.weight_decay,
        )

    if use_groups:
        return AdamW(param_groups, weight_decay=args.weight_decay)
    return AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def build_criterion(
    loss_name: str,
    class_weights: torch.Tensor,
    class_counts: Dict[int, int],
    gamma: float,
    beta: float,
    device: torch.device,
    *,
    ldam_max_m: float = 0.5,
    ldam_s: float = 1.0,
    logit_adjust_tau: float = 1.0,
) -> nn.Module:
    if loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss_name == "focal":
        return FocalLoss(gamma=gamma, alpha=class_weights)
    if loss_name == "cb_focal":
        return ClassBalancedFocalLoss(
            class_counts=class_counts,
            beta=beta,
            gamma=gamma,
            device=device,
        )
    if loss_name == "ldam":
        return LDAMLoss(
            class_counts=class_counts,
            max_m=ldam_max_m,
            s=ldam_s,
            device=device,
        )
    if loss_name == "logit_adjusted":
        return LogitAdjustedCE(
            class_counts=class_counts,
            tau=logit_adjust_tau,
            weight=class_weights,
            device=device,
        )
    raise ValueError(f"Unsupported loss: {loss_name}")


def build_scheduler(optimizer, args: argparse.Namespace):
    if args.scheduler == "fixed":
        return None

    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
            eta_min=args.min_lr,
        )

    if args.scheduler == "onecycle":
        max_lrs = [group["lr"] for group in optimizer.param_groups]
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            epochs=max(args.epochs, 1),
            steps_per_epoch=1,
            pct_start=0.2,
        )

    if args.scheduler == "warmup_cosine":
        warmup_epochs = max(int(args.warmup_epochs), 0)
        total_epochs = max(int(args.epochs), 1)
        min_lrs = [args.min_lr / max(float(group["lr"]), 1e-12) for group in optimizer.param_groups]

        def lr_lambda(epoch_idx: int) -> float:
            epoch = epoch_idx + 1
            if warmup_epochs > 0 and epoch <= warmup_epochs:
                return max(epoch / float(warmup_epochs), 1e-3)
            progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
            return max(cosine, min(min_lrs))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    raise ValueError(f"Unsupported scheduler: {args.scheduler}")


def current_lrs(optimizer) -> List[float]:
    return [float(group["lr"]) for group in optimizer.param_groups]


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
    *,
    logit_offset: torch.Tensor | None = None,
) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    total = 0
    correct = 0

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        if logit_offset is not None:
            logits = logits - logit_offset.to(logits.device).unsqueeze(0)

        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (preds == labels).sum().item()

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan")

    return {
        "loss": avg_loss,
        "acc": acc,
        "auc": auc,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    use_amp: bool,
    scaler,
    max_batches: int = 0,
    *,
    use_sam: bool = False,
    ema: ModelEMA | None = None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0

    if use_sam and use_amp:
        # SAM needs accurate gradients on the perturbed weights, so we disable
        # AMP for SAM steps. AdamW + SAM in fp32 is still fast enough on a 4060.
        use_amp = False

    pbar = tqdm(loader, desc="train", leave=False, ascii=True, dynamic_ncols=True)
    for batch_idx, (images, labels) in enumerate(pbar):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        if use_sam:
            # First forward / backward at the current weights.
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.first_step(zero_grad=True)

            # Second forward / backward at the perturbed weights.
            logits_perturbed = model(images)
            loss_perturbed = criterion(logits_perturbed, labels)
            loss_perturbed.backward()
            optimizer.second_step(zero_grad=True)
        else:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if ema is not None:
            ema.update(model)

        preds = torch.argmax(logits, dim=1)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (preds == labels).sum().item()

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total, 1), correct / max(total, 1)


def save_curves(history: Dict[str, List[float]], out_dir: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    single_point = len(epochs) == 1

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train_loss", marker="o", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="val_loss", marker="o", linewidth=2)
    if single_point:
        plt.xlim(0.5, 1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="train_acc", marker="o", linewidth=2)
    plt.plot(epochs, history["val_acc"], label="val_acc", marker="o", linewidth=2)
    if single_point:
        plt.xlim(0.5, 1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "acc_curve.png", dpi=180)
    plt.close()

    if history.get("lr"):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history["lr"], label="lr", marker="o", linewidth=2)
        if single_point:
            plt.xlim(0.5, 1.5)
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "lr_curve.png", dpi=180)
        plt.close()


def _pred_from_threshold(y_prob: np.ndarray, threshold: float) -> np.ndarray:
    return (y_prob >= threshold).astype(np.int64)


def _metric_pack(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = _pred_from_threshold(y_prob, threshold)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / max(tn + fp, 1)
    npv = tn / max(tn + fn, 1)
    ppv = tp / max(tp + fp, 1)
    return {
        "threshold": float(threshold),
        "acc": float((y_pred == y_true).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "ppv": float(ppv),
        "npv": float(npv),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mode: str,
    target_recall: float,
    fixed_threshold: float,
) -> Dict[str, float]:
    if mode == "fixed":
        return _metric_pack(y_true, y_prob, fixed_threshold)

    grid = np.linspace(0.01, 0.99, 99)
    candidates = [_metric_pack(y_true, y_prob, float(t)) for t in grid]

    if mode == "f1":
        return max(candidates, key=lambda x: (x["f1"], x["precision"], x["recall"]))

    feasible = [c for c in candidates if c["recall"] >= target_recall]
    if feasible:
        return max(feasible, key=lambda x: (x["f1"], x["precision"]))
    return max(candidates, key=lambda x: (x["recall"], x["f1"]))


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    out_path: Path,
    title: str,
) -> None:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    disp.plot(cmap="Blues", values_format="d")
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_roc_pr_curves(y_true: np.ndarray, y_prob: np.ndarray, out_dir: Path) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    if len(np.unique(y_true)) <= 1:
        return scores

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, label=f"AUPRC = {auprc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Test)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve.png", dpi=180)
    plt.close()

    scores["test_auc"] = float(auc)
    scores["test_auprc"] = float(auprc)
    return scores


def _get_gradcam_target_layer(model: nn.Module, arch: str):
    arch = arch.lower()
    if arch in {"resnet18", "resnet50"}:
        return model.layer4
    if arch == "densenet121":
        return model.features
    if arch == "efficientnet_b0":
        return model.features[-1]
    if arch == "convnext_tiny":
        return model.features[-1]
    if arch == "simple_cnn":
        return model.features[-3]
    raise ValueError(f"Unsupported arch for Grad-CAM: {arch}")


def _denorm_image(image_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=image_tensor.dtype, device=image_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=image_tensor.dtype, device=image_tensor.device).view(3, 1, 1)
    img = image_tensor * std + mean
    img = img.clamp(0, 1).detach().cpu().numpy().transpose(1, 2, 0)
    return img


def _overlay_cam(img: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = plt.get_cmap("jet")(cam)[..., :3]
    overlay = 0.45 * heat + 0.55 * img
    return np.clip(overlay, 0, 1)


def _select_error_groups(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    per_group: int,
) -> Dict[str, List[int]]:
    groups = {
        "tp": np.where((y_true == 1) & (y_pred == 1))[0].tolist(),
        "fp": np.where((y_true == 0) & (y_pred == 1))[0].tolist(),
        "fn": np.where((y_true == 1) & (y_pred == 0))[0].tolist(),
    }
    return {k: v[:per_group] for k, v in groups.items()}


@torch.no_grad()
def _collect_images_by_indices(loader, wanted: List[int], max_batches: int = 0) -> Dict[int, Tuple[torch.Tensor, int]]:
    wanted_set = set(wanted)
    out: Dict[int, Tuple[torch.Tensor, int]] = {}
    global_idx = 0
    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        for j in range(images.size(0)):
            if global_idx in wanted_set:
                out[global_idx] = (images[j].clone(), int(labels[j].item()))
            global_idx += 1
        if len(out) == len(wanted_set):
            break
    return out


def save_gradcam_examples(
    model: nn.Module,
    loader,
    device: torch.device,
    arch: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    out_dir: Path,
    per_group: int,
    max_batches: int = 0,
) -> None:
    gradcam_dir = out_dir / "gradcam"
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    selection = _select_error_groups(y_true, y_pred, per_group=per_group)
    selected_indices: List[int] = sorted(
        selection["tp"] + selection["fp"] + selection["fn"]
    )
    if not selected_indices:
        with (gradcam_dir / "gradcam_index.json").open("w", encoding="utf-8") as f:
            json.dump({"message": "No TP/FP/FN samples found in evaluated split."}, f, indent=2)
        return

    samples = _collect_images_by_indices(loader, selected_indices, max_batches=max_batches)
    target_layer = _get_gradcam_target_layer(model, arch)

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_, __, output):
        activations.append(output)

    def bwd_hook(_, grad_input, grad_output):
        del grad_input
        gradients.append(grad_output[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    manifest = {"tp": [], "fp": [], "fn": []}
    try:
        for group_name, group_indices in selection.items():
            for idx in group_indices:
                image_cpu, true_label = samples[idx]
                image = image_cpu.unsqueeze(0).to(device)
                if device.type == "cuda":
                    image = image.to(memory_format=torch.channels_last)
                pred_label = int(y_pred[idx])

                activations.clear()
                gradients.clear()
                logits = model(image)
                score = logits[:, pred_label].sum()
                model.zero_grad(set_to_none=True)
                score.backward()
                if not activations or not gradients:
                    continue

                act = activations[-1]
                grad = gradients[-1]
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
                cam = F.interpolate(
                    cam,
                    size=(image.shape[-2], image.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
                cam = cam.squeeze().detach()
                cam = cam - cam.min()
                cam = cam / (cam.max() + 1e-8)
                cam_np = cam.cpu().numpy()

                base = _denorm_image(image_cpu)
                overlay = _overlay_cam(base, cam_np)

                plt.figure(figsize=(8, 4))
                plt.subplot(1, 2, 1)
                plt.imshow(base)
                plt.axis("off")
                plt.title("Input")
                plt.subplot(1, 2, 2)
                plt.imshow(overlay)
                plt.axis("off")
                plt.title("Grad-CAM")
                plt.suptitle(
                    f"{group_name.upper()} idx={idx} true={true_label} pred={pred_label} prob={y_prob[idx]:.3f}"
                )
                plt.tight_layout()
                out_file = gradcam_dir / f"{group_name}_{idx}.png"
                plt.savefig(out_file, dpi=180)
                plt.close()

                manifest[group_name].append(
                    {
                        "index": int(idx),
                        "true": int(true_label),
                        "pred": int(pred_label),
                        "prob": float(y_prob[idx]),
                        "file": out_file.name,
                    }
                )
    except RuntimeError as e:
        with (gradcam_dir / "gradcam_index.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "message": "Grad-CAM generation failed for this model.",
                    "arch": arch,
                    "error": str(e),
                },
                f,
                indent=2,
            )
    finally:
        h1.remove()
        h2.remove()

    if (gradcam_dir / "gradcam_index.json").exists():
        return
    with (gradcam_dir / "gradcam_index.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def save_error_analysis(
    out_dir: Path,
    threshold_metrics: Dict[str, object],
    class_names: List[str],
) -> None:
    gradcam_index_path = out_dir / "gradcam" / "gradcam_index.json"
    if not gradcam_index_path.exists():
        return

    with gradcam_index_path.open("r", encoding="utf-8") as f:
        gradcam_index = json.load(f)

    if "error" in gradcam_index:
        analysis = {
            "status": "gradcam_failed",
            "message": gradcam_index.get("message", ""),
            "error": gradcam_index.get("error", ""),
        }
        with (out_dir / "error_analysis.json").open("w", encoding="utf-8") as af:
            json.dump(analysis, af, indent=2)
        with (out_dir / "error_analysis.md").open("w", encoding="utf-8") as mf:
            mf.write("# Error Analysis\n\n")
            mf.write("- Grad-CAM generation failed for this model/run.\n")
            mf.write(f"- Error: `{analysis['error']}`\n")
        return

    fn_samples = gradcam_index.get("fn", [])
    fp_samples = gradcam_index.get("fp", [])
    tp_samples = gradcam_index.get("tp", [])

    analysis = {
        "status": "ok",
        "class_names": class_names,
        "selected_threshold": float(threshold_metrics.get("val_selected", {}).get("threshold", 0.5)),
        "test_confusion_at_selected": threshold_metrics.get("test_at_selected", {}),
        "gradcam_examples": {
            "tp_count": len(tp_samples),
            "fp_count": len(fp_samples),
            "fn_count": len(fn_samples),
            "tp": tp_samples,
            "fp": fp_samples,
            "fn": fn_samples,
        },
        "clinical_discussion": {
            "fp_possible_causes": [
                "肺纹理增粗、重叠阴影或体位差异被模型当作病灶模式",
                "曝光/对比度异常导致非病灶区域高响应",
            ],
            "fn_possible_causes": [
                "早期或轻度病灶信号弱，模型响应不足",
                "病灶范围小或边界不清晰，特征被背景淹没",
            ],
        },
    }
    with (out_dir / "error_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    with (out_dir / "error_analysis.md").open("w", encoding="utf-8") as f:
        f.write("# 错误分析（Grad-CAM）\n\n")
        f.write(f"- 选用阈值（val）：`{analysis['selected_threshold']:.3f}`\n")
        cm = analysis["test_confusion_at_selected"]
        if cm:
            f.write(
                f"- Test混淆矩阵：TN={cm.get('tn')}, FP={cm.get('fp')}, FN={cm.get('fn')}, TP={cm.get('tp')}\n"
            )
        f.write(f"- Grad-CAM样例：TP={len(tp_samples)}, FP={len(fp_samples)}, FN={len(fn_samples)}\n\n")
        f.write("## FP 可能原因\n\n")
        for item in analysis["clinical_discussion"]["fp_possible_causes"]:
            f.write(f"- {item}\n")
        f.write("\n## FN 可能原因\n\n")
        for item in analysis["clinical_discussion"]["fn_possible_causes"]:
            f.write(f"- {item}\n")


def save_test_artifacts(
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    out_dir: Path,
    class_names: List[str],
    threshold_mode: str,
    target_recall: float,
    fixed_threshold: float,
) -> Dict[str, float]:
    y_true_val = np.array(val_metrics["y_true"], dtype=np.int64)
    y_prob_val = np.array(val_metrics["y_prob"], dtype=np.float32)
    y_true_test = np.array(test_metrics["y_true"], dtype=np.int64)
    y_prob_test = np.array(test_metrics["y_prob"], dtype=np.float32)

    selected = choose_threshold(
        y_true=y_true_val,
        y_prob=y_prob_val,
        mode=threshold_mode,
        target_recall=target_recall,
        fixed_threshold=fixed_threshold,
    )
    t_opt = float(selected["threshold"])

    default_pack = _metric_pack(y_true_test, y_prob_test, threshold=0.5)
    tuned_pack = _metric_pack(y_true_test, y_prob_test, threshold=t_opt)
    y_pred_default = _pred_from_threshold(y_prob_test, threshold=0.5)
    y_pred_tuned = _pred_from_threshold(y_prob_test, threshold=t_opt)

    roc_pr_scores = save_roc_pr_curves(y_true_test, y_prob_test, out_dir)

    save_confusion_matrix(
        y_true_test,
        y_pred_default,
        class_names,
        out_dir / "confusion_matrix_default.png",
        "Confusion Matrix (Threshold=0.5)",
    )
    save_confusion_matrix(
        y_true_test,
        y_pred_tuned,
        class_names,
        out_dir / "confusion_matrix_optimized.png",
        f"Confusion Matrix (Threshold={t_opt:.3f})",
    )
    # Keep compatibility with previous automation.
    save_confusion_matrix(
        y_true_test,
        y_pred_tuned,
        class_names,
        out_dir / "confusion_matrix.png",
        f"Confusion Matrix (Threshold={t_opt:.3f})",
    )

    labels = list(range(len(class_names)))
    report_default = classification_report(
        y_true_test,
        y_pred_default,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_tuned = classification_report(
        y_true_test,
        y_pred_tuned,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    with (out_dir / "classification_report_default.json").open("w", encoding="utf-8") as f:
        json.dump(report_default, f, indent=2)
    with (out_dir / "classification_report_optimized.json").open("w", encoding="utf-8") as f:
        json.dump(report_tuned, f, indent=2)
    with (out_dir / "classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(report_tuned, f, indent=2)

    threshold_compare = {
        "selection_mode": threshold_mode,
        "target_recall": float(target_recall),
        "fixed_threshold": float(fixed_threshold),
        "val_selected": selected,
        "test_at_0.5": default_pack,
        "test_at_selected": tuned_pack,
    }
    with (out_dir / "threshold_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(threshold_compare, f, indent=2)

    out = {
        "selected_threshold": t_opt,
        "test_acc": tuned_pack["acc"],
        "test_precision": tuned_pack["precision"],
        "test_ppv": tuned_pack["ppv"],
        "test_npv": tuned_pack["npv"],
        "test_recall": tuned_pack["recall"],
        "test_f1": tuned_pack["f1"],
        "test_specificity": tuned_pack["specificity"],
    }
    out.update(roc_pr_scores)
    return out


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
    print(f"[Info] amp: {use_amp}")

    train_set, val_set, test_set = make_datasets_with_aug(
        args.data_root,
        image_size=args.image_size,
        aug_level=args.aug_level,
        enable_hflip=not args.disable_hflip,
    )
    loaders = make_loaders(
        train_set,
        val_set,
        test_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    class_names = train_set.classes
    print(f"[Info] classes: {class_names}")
    print(
        f"[Info] dataset size train={len(train_set)} val={len(val_set)} test={len(test_set)}"
    )
    print(f"[Info] aug_level: {args.aug_level}")
    print(f"[Info] hflip: {not args.disable_hflip}")
    print(f"[Info] arch: {args.arch}")
    print(f"[Info] loss: {args.loss}")
    print(f"[Info] scheduler: {args.scheduler}")
    print(f"[Info] freeze_epochs: {args.freeze_epochs}")

    counts = class_counts_from_dataset(train_set)
    total = counts[0] + counts[1]
    w0 = total / (2.0 * max(counts[0], 1))
    w1 = total / (2.0 * max(counts[1], 1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
    print(f"[Info] train class counts: {counts}, class_weights={class_weights.tolist()}")

    model = build_model(
        num_classes=len(class_names),
        pretrained=not args.no_pretrained,
        arch=args.arch,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    if args.freeze_epochs > 0:
        set_backbone_trainable(model, trainable=False)
        print("[Info] backbone frozen for staged fine-tuning")
    criterion = build_criterion(
        loss_name=args.loss,
        class_weights=class_weights,
        class_counts=counts,
        gamma=args.focal_gamma,
        beta=args.cb_beta,
        device=device,
        ldam_max_m=args.ldam_max_m,
        ldam_s=args.ldam_s,
        logit_adjust_tau=args.logit_adjust_tau,
    )
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ema = None
    if args.use_ema:
        ema = ModelEMA(
            model,
            decay=float(args.ema_decay),
            warmup_gamma=float(args.ema_warmup_gamma),
            device=device,
        )
        print(f"[Info] EMA enabled: decay={args.ema_decay}")
    if args.use_sam:
        print(f"[Info] SAM enabled: rho={args.sam_rho} adaptive={args.sam_adaptive}")

    drw_active = False
    drw_switch = int(args.drw_switch_epoch)
    if args.loss == "ldam" and drw_switch > 0:
        print(f"[Info] DRW will engage at epoch {drw_switch}")

    eval_logit_offset = None
    if args.logit_adjust_test:
        eval_logit_offset = logit_adjustment_offsets(
            counts,
            tau=args.logit_adjust_tau,
            device=device,
        )
        print(f"[Info] eval logit-adjust offset: {eval_logit_offset.tolist()}")

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
        "lr": [],
    }

    best_auc = -1.0
    best_ckpt = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"\n[Epoch {epoch}/{args.epochs}]")
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, trainable=True)
            print("[Info] backbone unfrozen")

        if (
            args.loss == "ldam"
            and drw_switch > 0
            and not drw_active
            and epoch >= drw_switch
        ):
            cb_w = class_balanced_weights(counts, beta=args.cb_beta, device=device)
            criterion.set_weight(cb_w)  # type: ignore[attr-defined]
            drw_active = True
            print(f"[Info] DRW engaged at epoch {epoch}, weights={cb_w.tolist()}")

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            scaler=scaler,
            max_batches=args.max_train_batches,
            use_sam=bool(args.use_sam),
            ema=ema,
        )
        eval_target = ema.module if ema is not None else model
        val_metrics = evaluate(
            eval_target,
            loaders["val"],
            criterion,
            device,
            use_amp,
            max_batches=args.max_eval_batches,
            logit_offset=eval_logit_offset,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_auc"].append(val_metrics["auc"])
        history["lr"].append(current_lrs(optimizer)[-1])

        print(
            "[Val] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} lr={history['lr'][-1]:.3g}"
        )

        val_auc_for_select = float(val_metrics["auc"])
        if np.isnan(val_auc_for_select):
            val_auc_for_select = -1.0

        if val_auc_for_select > best_auc:
            best_auc = val_auc_for_select
            payload = {
                "model_state_dict": (ema.module.state_dict() if ema is not None else model.state_dict()),
                "raw_state_dict": model.state_dict(),
                "class_names": class_names,
                "args": vars(args),
                "is_ema": ema is not None,
            }
            if ema is not None:
                payload["ema_state"] = ema.state_dict()
            torch.save(payload, best_ckpt)
            print(f"[Info] best checkpoint updated: {best_ckpt}")

        if scheduler is not None:
            scheduler.step()

    # Safety fallback: ensure checkpoint exists even if all val AUC values are NaN.
    if not best_ckpt.exists():
        torch.save(
            {
                "model_state_dict": (ema.module.state_dict() if ema is not None else model.state_dict()),
                "raw_state_dict": model.state_dict(),
                "class_names": class_names,
                "args": vars(args),
                "is_ema": ema is not None,
            },
            best_ckpt,
        )
        print(f"[Warn] best checkpoint missing, saved final model to: {best_ckpt}")

    save_curves(history, out_dir)
    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("raw_state_dict", ckpt["model_state_dict"]))
    eval_model: nn.Module = model
    if ema is not None and "ema_state" in ckpt:
        ema.load_state_dict(ckpt["ema_state"])
        eval_model = ema.module
    elif ckpt.get("is_ema") and ema is None:
        # Old EMA-trained checkpoint loaded without rebuilding EMA: model now
        # already holds the EMA weights via the model_state_dict path. Fall
        # back to that branch for clarity.
        model.load_state_dict(ckpt["model_state_dict"])
        eval_model = model

    val_metrics = evaluate(
        eval_model,
        loaders["val"],
        criterion,
        device,
        use_amp,
        max_batches=args.max_eval_batches,
        logit_offset=eval_logit_offset,
    )
    test_metrics = evaluate(
        eval_model,
        loaders["test"],
        criterion,
        device,
        use_amp,
        max_batches=args.max_eval_batches,
        logit_offset=eval_logit_offset,
    )
    artifact_metrics = save_test_artifacts(
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        out_dir=out_dir,
        class_names=class_names,
        threshold_mode=args.threshold_mode,
        target_recall=args.target_recall,
        fixed_threshold=args.fixed_threshold,
    )

    y_true_test = np.array(test_metrics["y_true"], dtype=np.int64)
    y_prob_test = np.array(test_metrics["y_prob"], dtype=np.float32)
    y_pred_test = _pred_from_threshold(y_prob_test, artifact_metrics["selected_threshold"])
    save_gradcam_examples(
        model=eval_model,
        loader=loaders["test"],
        device=device,
        arch=args.arch,
        y_true=y_true_test,
        y_pred=y_pred_test,
        y_prob=y_prob_test,
        out_dir=out_dir,
        per_group=args.gradcam_per_group,
        max_batches=args.max_eval_batches,
    )
    with (out_dir / "threshold_metrics.json").open("r", encoding="utf-8") as f:
        threshold_metrics = json.load(f)
    save_error_analysis(
        out_dir=out_dir,
        threshold_metrics=threshold_metrics,
        class_names=class_names,
    )

    summary = {
        "best_val_auc": best_auc,
        "test_loss": test_metrics["loss"],
        "test_acc": artifact_metrics["test_acc"],
        "test_auc": artifact_metrics.get("test_auc", test_metrics["auc"]),
        "test_auprc": artifact_metrics.get("test_auprc", float("nan")),
        "test_precision": artifact_metrics["test_precision"],
        "test_ppv": artifact_metrics["test_ppv"],
        "test_npv": artifact_metrics["test_npv"],
        "test_recall": artifact_metrics["test_recall"],
        "test_f1": artifact_metrics["test_f1"],
        "test_specificity": artifact_metrics["test_specificity"],
        "selected_threshold": artifact_metrics["selected_threshold"],
        "threshold_mode": args.threshold_mode,
        "target_recall": args.target_recall,
        "hflip_enabled": not args.disable_hflip,
        "loss": args.loss,
        "scheduler": args.scheduler,
        "freeze_epochs": args.freeze_epochs,
        "lr_backbone": args.lr_backbone,
        "lr_head": args.lr_head,
        "use_sam": bool(args.use_sam),
        "sam_rho": float(args.sam_rho) if args.use_sam else None,
        "sam_adaptive": bool(args.sam_adaptive) if args.use_sam else None,
        "use_ema": bool(args.use_ema),
        "ema_decay": float(args.ema_decay) if args.use_ema else None,
        "drw_switch_epoch": int(args.drw_switch_epoch) if args.loss == "ldam" else 0,
        "ldam_max_m": float(args.ldam_max_m) if args.loss == "ldam" else None,
        "ldam_s": float(args.ldam_s) if args.loss == "ldam" else None,
        "logit_adjust_tau": float(args.logit_adjust_tau) if args.loss == "logit_adjusted" or args.logit_adjust_test else None,
        "logit_adjust_test": bool(args.logit_adjust_test),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[Done] Training finished.")
    print(json.dumps(summary, indent=2))
    print(f"[Done] Artifacts saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
