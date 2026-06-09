from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


VALID_STAGES = ("prepare", "train", "cv", "ablation", "benchmarks", "tune")


def parse_stages(raw: str) -> list[str]:
    stages = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not stages:
        raise ValueError("At least one stage must be provided.")
    invalid = [stage for stage in stages if stage not in VALID_STAGES]
    if invalid:
        raise ValueError(f"Unsupported stages: {', '.join(invalid)}")
    return stages


def run_cmd(cmd: list[str]) -> None:
    print("[Run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def append_common_train_flags(cmd: list[str], args: argparse.Namespace) -> list[str]:
    cmd += [
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--image-size",
        str(args.image_size),
        "--seed",
        str(args.seed),
    ]
    if args.require_cuda:
        cmd.append("--require-cuda")
    if args.no_pretrained:
        cmd.append("--no-pretrained")
    return cmd


def maybe_append_max_batches(cmd: list[str], args: argparse.Namespace) -> list[str]:
    if args.max_train_batches > 0:
        cmd += ["--max-train-batches", str(args.max_train_batches)]
    if args.max_eval_batches > 0:
        cmd += ["--max-eval-batches", str(args.max_eval_batches)]
    return cmd


def protocol_manifest_exists(protocol_dir: Path) -> bool:
    return (protocol_dir / "manifest_train.csv").exists()


def prepare_stage(args: argparse.Namespace) -> None:
    cmd = [
        args.python,
        "scripts/prepare_protocol.py",
        "--src-root",
        args.src_root,
        "--out-dir",
        args.protocol_dir,
        "--val-ratio",
        str(args.val_ratio),
        "--test-ratio",
        str(args.test_ratio),
        "--seed",
        str(args.seed),
        "--search-seeds",
        str(args.search_seeds),
    ]
    run_cmd(cmd)


def train_stage(args: argparse.Namespace, outputs_root: Path) -> None:
    cmd = [
        args.python,
        "scripts/train.py",
        "--data-root",
        args.protocol_dir,
        "--output-dir",
        str(outputs_root / f"main_{args.arch}"),
        "--arch",
        args.arch,
        "--epochs",
        str(args.train_epochs),
        "--aug-level",
        args.aug_level,
        "--threshold-mode",
        args.threshold_mode,
        "--gradcam-per-group",
        str(args.gradcam_per_group),
    ]
    cmd = append_common_train_flags(cmd, args)
    cmd = maybe_append_max_batches(cmd, args)
    if args.disable_hflip:
        cmd.append("--disable-hflip")
    run_cmd(cmd)


def cv_stage(args: argparse.Namespace, outputs_root: Path) -> None:
    cmd = [
        args.python,
        "scripts/cross_validate.py",
        "--data-root",
        args.protocol_dir,
        "--output-dir",
        str(outputs_root / "cv_grouped"),
        "--arch",
        args.arch,
        "--folds",
        str(args.cv_folds),
        "--epochs",
        str(args.cv_epochs),
        "--aug-level",
        args.aug_level,
    ]
    cmd = append_common_train_flags(cmd, args)
    if args.disable_hflip:
        cmd.append("--disable-hflip")
    run_cmd(cmd)


def ablation_stage(args: argparse.Namespace, outputs_root: Path) -> None:
    cmd = [
        args.python,
        "scripts/run_ablation.py",
        "--data-root",
        args.protocol_dir,
        "--out-dir",
        str(outputs_root / "ablation_main"),
        "--arch",
        args.arch,
        "--epochs",
        str(args.ablation_epochs),
    ]
    cmd = append_common_train_flags(cmd, args)
    run_cmd(cmd)


def benchmark_stage(args: argparse.Namespace, outputs_root: Path) -> None:
    cmd = [
        args.python,
        "scripts/run_benchmarks.py",
        "--data-root",
        args.protocol_dir,
        "--out-dir",
        str(outputs_root / "benchmarks_main"),
        "--epochs",
        str(args.benchmark_epochs),
    ]
    cmd = append_common_train_flags(cmd, args)
    cmd = maybe_append_max_batches(cmd, args)
    run_cmd(cmd)


def tune_stage(args: argparse.Namespace, outputs_root: Path) -> None:
    cmd = [
        args.python,
        "scripts/tune_hparams.py",
        "--data-root",
        args.protocol_dir,
        "--out-dir",
        str(outputs_root / "tuning_full"),
        "--arch",
        args.arch,
        "--epochs",
        str(args.tune_epochs),
        "--batch-sizes",
        args.tune_batch_sizes,
        "--lrs",
        args.tune_lrs,
        "--weight-decays",
        args.tune_weight_decays,
        "--aug-levels",
        args.tune_aug_levels,
        "--hflip-options",
        args.tune_hflip_options,
        "--objective",
        args.tune_objective,
        "--max-trials",
        str(args.tune_max_trials),
    ]
    if args.require_cuda:
        cmd.append("--require-cuda")
    if args.no_pretrained:
        cmd.append("--no-pretrained")
    if args.max_train_batches > 0:
        cmd += ["--max-train-batches", str(args.max_train_batches)]
    if args.max_eval_batches > 0:
        cmd += ["--max-eval-batches", str(args.max_eval_batches)]
    if args.tune_shuffle:
        cmd.append("--shuffle")
    run_cmd(cmd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the official patient-aware experiment suite.")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--src-root", type=str, default="archive/chest_xray")
    parser.add_argument("--protocol-dir", type=str, default="protocols/patient_v1")
    parser.add_argument("--outputs-root", type=str, default="outputs/protocol_v1")
    parser.add_argument("--stages", type=str, default="prepare,train,cv,ablation,benchmarks")
    parser.add_argument("--val-ratio", type=float, default=0.12)
    parser.add_argument("--test-ratio", type=float, default=0.11)
    parser.add_argument("--search-seeds", type=int, default=8)

    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "densenet121", "efficientnet_b0"])
    parser.add_argument("--aug-level", type=str, default="medium", choices=["light", "medium", "strong"])
    parser.add_argument("--threshold-mode", type=str, default="f1", choices=["f1", "recall", "fixed"])
    parser.add_argument("--gradcam-per-group", type=int, default=3)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--train-epochs", type=int, default=8)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--cv-epochs", type=int, default=6)
    parser.add_argument("--ablation-epochs", type=int, default=3)
    parser.add_argument("--benchmark-epochs", type=int, default=2)
    parser.add_argument("--tune-epochs", type=int, default=3)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)

    parser.add_argument("--disable-hflip", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")

    parser.add_argument("--tune-lrs", type=str, default="3e-4,1e-4,5e-4")
    parser.add_argument("--tune-weight-decays", type=str, default="1e-4,5e-5")
    parser.add_argument("--tune-batch-sizes", type=str, default="32,64")
    parser.add_argument("--tune-aug-levels", type=str, default="medium,strong")
    parser.add_argument("--tune-hflip-options", type=str, default="on,off")
    parser.add_argument("--tune-objective", type=str, default="best_val_auc")
    parser.add_argument("--tune-max-trials", type=int, default=0)
    parser.add_argument("--tune-shuffle", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = parse_stages(args.stages)
    protocol_dir = Path(args.protocol_dir)
    outputs_root = Path(args.outputs_root)
    outputs_root.mkdir(parents=True, exist_ok=True)

    if "prepare" in stages or not protocol_manifest_exists(protocol_dir):
        prepare_stage(args)
    else:
        print(f"[Info] Reusing existing protocol: {protocol_dir}")

    for stage in stages:
        if stage == "prepare":
            continue
        if stage == "train":
            train_stage(args, outputs_root)
        elif stage == "cv":
            cv_stage(args, outputs_root)
        elif stage == "ablation":
            ablation_stage(args, outputs_root)
        elif stage == "benchmarks":
            benchmark_stage(args, outputs_root)
        elif stage == "tune":
            tune_stage(args, outputs_root)

    print("[Done] protocol suite finished")
    print(f"[Done] protocol: {args.protocol_dir}")
    print(f"[Done] outputs: {args.outputs_root}")


if __name__ == "__main__":
    main()
