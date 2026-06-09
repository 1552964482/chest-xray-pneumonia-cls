from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from chest_xray_cls.constants import CLASSES, LABEL_TO_ID, SPLITS, VALID_EXTS
from chest_xray_cls.protocol import extract_patient_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Data mining pipeline for chest X-ray datasets")
    parser.add_argument("--data-root", type=str, default="archive/chest_xray")
    parser.add_argument("--out-dir", type=str, default="outputs/data_mining")
    return parser.parse_args()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def scan_dataset(data_root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split in SPLITS:
        for label in CLASSES:
            folder = data_root / split / label
            if not folder.exists():
                continue
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                ext = path.suffix.lower()
                is_valid_ext = ext in VALID_EXTS
                row: Dict[str, object] = {
                    "path": str(path.resolve()),
                    "relative_path": path.relative_to(data_root).as_posix(),
                    "split": split,
                    "label": label,
                    "label_id": LABEL_TO_ID[label],
                    "filename": path.name,
                    "patient_id": extract_patient_id(path.name),
                    "group_id": extract_patient_id(path.name),
                    "ext": ext,
                    "is_valid_ext": is_valid_ext,
                    "size_bytes": path.stat().st_size,
                    "width": None,
                    "height": None,
                    "mode": None,
                    "sha1": None,
                    "is_readable": False,
                    "error": "",
                }
                if is_valid_ext:
                    try:
                        with Image.open(path) as img:
                            row["width"], row["height"] = img.size
                            row["mode"] = img.mode
                        row["sha1"] = sha1_file(path)
                        row["is_readable"] = True
                    except (UnidentifiedImageError, OSError, ValueError) as exc:
                        row["error"] = str(exc)
                rows.append(row)
    return pd.DataFrame(rows)


def plot_class_dist(df_clean: pd.DataFrame, out_dir: Path) -> None:
    grouped = df_clean.groupby(["split", "label"]).size().reset_index(name="count")
    pivot = grouped.pivot(index="split", columns="label", values="count").fillna(0).reindex(SPLITS)
    ax = pivot.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Class Distribution by Split")
    ax.set_xlabel("Split")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=180)
    plt.close()


def plot_class_dist_stacked(df_clean: pd.DataFrame, out_dir: Path) -> None:
    grouped = df_clean.groupby(["split", "label"]).size().reset_index(name="count")
    pivot = grouped.pivot(index="split", columns="label", values="count").fillna(0).reindex(SPLITS)
    ax = pivot.plot(kind="bar", stacked=True, figsize=(8, 5), color=["#4C78A8", "#E45756"])
    ax.set_title("Class Distribution by Split (Stacked)")
    ax.set_xlabel("Split")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution_stacked.png", dpi=180)
    plt.close()


def plot_overall_class_pie(df_clean: pd.DataFrame, out_dir: Path) -> None:
    counts = df_clean["label"].value_counts().reindex(CLASSES).fillna(0)
    plt.figure(figsize=(6, 6))
    plt.pie(
        counts.values,
        labels=counts.index.tolist(),
        autopct="%1.1f%%",
        startangle=90,
        colors=["#4C78A8", "#E45756"],
    )
    plt.title("Overall Class Proportion")
    plt.tight_layout()
    plt.savefig(out_dir / "overall_class_pie.png", dpi=180)
    plt.close()


def plot_resolution(df_clean: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(df_clean["width"], df_clean["height"], s=5, alpha=0.3)
    plt.title("Image Resolution Scatter")
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.tight_layout()
    plt.savefig(out_dir / "resolution_scatter.png", dpi=180)
    plt.close()


def plot_resolution_hist(df_clean: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(df_clean["width"], bins=40, color="#4C78A8", alpha=0.85)
    plt.title("Width Distribution")
    plt.xlabel("Width")
    plt.ylabel("Count")
    plt.subplot(1, 2, 2)
    plt.hist(df_clean["height"], bins=40, color="#E45756", alpha=0.85)
    plt.title("Height Distribution")
    plt.xlabel("Height")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "resolution_hist.png", dpi=180)
    plt.close()


def plot_aspect_ratio_hist(df_clean: pd.DataFrame, out_dir: Path) -> None:
    ratio = df_clean["width"] / df_clean["height"]
    plt.figure(figsize=(7, 4.5))
    plt.hist(ratio, bins=50, color="#72B7B2", alpha=0.9)
    plt.title("Aspect Ratio Distribution (width/height)")
    plt.xlabel("Aspect Ratio")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "aspect_ratio_hist.png", dpi=180)
    plt.close()


def plot_filesize_hist(df_clean: pd.DataFrame, out_dir: Path) -> None:
    size_kb = df_clean["size_bytes"] / 1024.0
    plt.figure(figsize=(7, 4.5))
    plt.hist(size_kb, bins=50, color="#54A24B", alpha=0.9)
    plt.title("File Size Distribution")
    plt.xlabel("Size (KB)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "filesize_hist.png", dpi=180)
    plt.close()


def plot_sample_montage(df_clean: pd.DataFrame, out_dir: Path, per_class: int = 8) -> None:
    sampled_rows: List[pd.DataFrame] = []
    for label in CLASSES:
        subset = df_clean[df_clean["label"] == label]
        n = min(per_class, len(subset))
        if n > 0:
            sampled_rows.append(subset.sample(n=n, random_state=42))
    if not sampled_rows:
        return

    sampled = pd.concat(sampled_rows, ignore_index=True)
    n = len(sampled)
    cols = min(4, n)
    rows = int(math.ceil(n / cols))
    plt.figure(figsize=(cols * 3, rows * 3))

    for i, row in sampled.iterrows():
        image = Image.open(Path(row["path"])).convert("L")
        plt.subplot(rows, cols, i + 1)
        plt.imshow(np.array(image), cmap="gray")
        plt.title(f"{row['label']} | {row['split']}", fontsize=8)
        plt.axis("off")

    plt.suptitle("Random Sample Montage", y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / "sample_montage.png", dpi=180)
    plt.close()


def plot_two_class_examples(df_clean: pd.DataFrame, out_dir: Path, n_each: int = 4) -> None:
    sampled_rows: List[pd.DataFrame] = []
    for label in CLASSES:
        subset = df_clean[df_clean["label"] == label]
        if subset.empty:
            continue
        sampled_rows.append(subset.sample(min(n_each, len(subset)), random_state=7))
    if not sampled_rows:
        return

    sampled = pd.concat(sampled_rows, ignore_index=True)
    cols = n_each
    rows = len(sampled_rows)
    plt.figure(figsize=(cols * 3, rows * 3))

    for i, row in sampled.reset_index(drop=True).iterrows():
        image = Image.open(Path(row["path"])).convert("L")
        plt.subplot(rows, cols, i + 1)
        plt.imshow(np.array(image), cmap="gray")
        plt.title(row["label"], fontsize=9)
        plt.axis("off")

    plt.suptitle("Normal vs Pneumonia Examples", y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / "normal_pneumonia_examples.png", dpi=180)
    plt.close()


def plot_augmentation_preview(df_clean: pd.DataFrame, out_dir: Path) -> None:
    if df_clean.empty:
        return

    row = df_clean.sample(1, random_state=21).iloc[0]
    image = Image.open(Path(row["path"])).convert("RGB")
    aug = transforms.Compose(
        [
            transforms.RandomAffine(degrees=30, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            transforms.RandomHorizontalFlip(p=1.0),
        ]
    )

    plt.figure(figsize=(12, 8))
    plt.subplot(2, 3, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    for i in range(2, 7):
        aug_image = aug(image)
        plt.subplot(2, 3, i)
        plt.imshow(aug_image)
        plt.title(f"Augmented #{i - 1}")
        plt.axis("off")

    plt.suptitle("Data Augmentation Preview", y=0.99)
    plt.tight_layout()
    plt.savefig(out_dir / "augmentation_preview.png", dpi=180)
    plt.close()


def build_group_overlap_report(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_groups = (
        df_clean[["split", "group_id"]]
        .drop_duplicates()
        .groupby("group_id")["split"]
        .agg(lambda values: sorted(set(values)))
        .reset_index(name="splits")
    )
    cross_split_groups = unique_groups[unique_groups["splits"].apply(lambda values: len(values) > 1)].copy()
    if cross_split_groups.empty:
        detail = pd.DataFrame(columns=df_clean.columns)
    else:
        detail = (
            df_clean[df_clean["group_id"].isin(cross_split_groups["group_id"])]
            .sort_values(["group_id", "split", "path"])
            .reset_index(drop=True)
        )
    return cross_split_groups, detail


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = scan_dataset(data_root)
    if df.empty:
        raise RuntimeError(f"No files found under {data_root}")

    df.to_csv(out_dir / "manifest_full.csv", index=False)

    invalid_ext_df = df[~df["is_valid_ext"]].copy()
    unreadable_df = df[(df["is_valid_ext"]) & (~df["is_readable"])].copy()
    clean_df = df[(df["is_valid_ext"]) & (df["is_readable"])].copy()
    clean_df.to_csv(out_dir / "manifest_clean.csv", index=False)
    clean_df.to_csv(out_dir / "manifest_clean_with_label_id.csv", index=False)

    invalid_ext_df.to_csv(out_dir / "invalid_extension_files.csv", index=False)
    unreadable_df.to_csv(out_dir / "unreadable_images.csv", index=False)

    clean_by_split: Dict[str, int] = {}
    for split in SPLITS:
        split_df = clean_df[clean_df["split"] == split].copy()
        split_df.to_csv(out_dir / f"manifest_{split}.csv", index=False)
        clean_by_split[split] = len(split_df)

    sha_groups = (
        clean_df.groupby("sha1")
        .agg(count=("path", "count"), splits=("split", lambda values: sorted(set(values))))
        .reset_index()
    )
    duplicate_sha = sha_groups[sha_groups["count"] > 1].copy()
    duplicate_sha.to_csv(out_dir / "duplicate_sha_groups.csv", index=False)

    cross_split_sha = duplicate_sha[duplicate_sha["splits"].apply(lambda values: len(values) > 1)].copy()
    cross_split_sha.to_csv(out_dir / "cross_split_duplicate_sha_groups.csv", index=False)
    if cross_split_sha.empty:
        pd.DataFrame(columns=clean_df.columns).to_csv(out_dir / "cross_split_duplicate_files.csv", index=False)
    else:
        clean_df[clean_df["sha1"].isin(cross_split_sha["sha1"])].sort_values(["sha1", "split", "path"]).to_csv(
            out_dir / "cross_split_duplicate_files.csv",
            index=False,
        )

    cross_split_groups, cross_split_group_details = build_group_overlap_report(clean_df)
    cross_split_groups.to_csv(out_dir / "cross_split_group_overlap_summary.csv", index=False)
    cross_split_group_details.to_csv(out_dir / "cross_split_group_overlap_files.csv", index=False)

    plot_class_dist(clean_df, out_dir)
    plot_class_dist_stacked(clean_df, out_dir)
    plot_overall_class_pie(clean_df, out_dir)
    plot_resolution(clean_df, out_dir)
    plot_resolution_hist(clean_df, out_dir)
    plot_aspect_ratio_hist(clean_df, out_dir)
    plot_filesize_hist(clean_df, out_dir)
    plot_sample_montage(clean_df, out_dir, per_class=8)
    plot_two_class_examples(clean_df, out_dir, n_each=4)
    plot_augmentation_preview(clean_df, out_dir)

    counts = clean_df.groupby(["split", "label"]).size().to_dict()
    resolution_stats = {
        "width_min": int(clean_df["width"].min()),
        "width_median": float(clean_df["width"].median()),
        "width_max": int(clean_df["width"].max()),
        "height_min": int(clean_df["height"].min()),
        "height_median": float(clean_df["height"].median()),
        "height_max": int(clean_df["height"].max()),
    }
    mode_dist = Counter(clean_df["mode"].tolist())

    report = {
        "data_root": str(data_root.as_posix()),
        "total_files": int(len(df)),
        "valid_image_files": int(len(clean_df)),
        "invalid_extension_files": int(len(invalid_ext_df)),
        "unreadable_images": int(len(unreadable_df)),
        "clean_files_by_split": clean_by_split,
        "class_counts": {f"{key[0]}::{key[1]}": int(value) for key, value in counts.items()},
        "class_imbalance_train_ratio_pneumonia_over_normal": float(
            counts.get(("train", "PNEUMONIA"), 0) / max(counts.get(("train", "NORMAL"), 1), 1)
        ),
        "resolution_stats": resolution_stats,
        "mode_distribution": dict(mode_dist),
        "duplicate_sha_groups": int(len(duplicate_sha)),
        "cross_split_duplicate_sha_groups": int(len(cross_split_sha)),
        "unique_groups": int(clean_df["group_id"].nunique()),
        "cross_split_group_overlap_groups": int(len(cross_split_groups)),
    }

    with (out_dir / "data_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    lines = [
        "# Data Mining Pipeline Report",
        "",
        "## 1) Business Understanding",
        "目标：完成胸部 X 光肺炎识别的数据审计与建模前分析，并为后续 patient-aware 评估协议提供依据。",
        "",
        "## 2) Data Understanding",
        f"- 数据根目录：`{data_root.as_posix()}`",
        f"- 总文件数：`{len(df)}`",
        f"- 可用图像数：`{len(clean_df)}`",
        f"- 训练集类别不平衡比（PNEUMONIA/NORMAL）：`{report['class_imbalance_train_ratio_pneumonia_over_normal']:.3f}`",
        f"- 组标识（group_id）数量：`{report['unique_groups']}`",
        "",
        "## 3) Data Preparation",
        "- 过滤非法扩展名，只保留 `.jpeg/.jpg/.png`。",
        "- 使用 Pillow 校验图像可读性，并提取尺寸、模式、文件大小等元数据。",
        "- 计算 SHA1，检查精确重复样本及跨 split 重复。",
        "- 从文件名中提取 `patient/group id`，检查跨 split 的 patient-level overlap。",
        "- 导出 manifest 文件，供后续训练与协议构建复用。",
        "",
        "## 4) Key Findings",
        f"- 精确重复 SHA1 组：`{len(duplicate_sha)}`",
        f"- 跨 split SHA1 重复组：`{len(cross_split_sha)}`",
        f"- 跨 split group overlap：`{len(cross_split_groups)}`",
        "- 结论：除了图像级重复，还需要关注 patient/group 级别的跨划分重叠，这会直接影响评估可信度。",
        "",
        "## 5) Outputs",
        "- `manifest_full.csv`, `manifest_clean.csv`, `manifest_train.csv`, `manifest_val.csv`, `manifest_test.csv`",
        "- `duplicate_sha_groups.csv`, `cross_split_duplicate_sha_groups.csv`",
        "- `cross_split_group_overlap_summary.csv`, `cross_split_group_overlap_files.csv`",
        "- 各类分布图、尺寸图、样本图和增强预览图",
        "",
        "## 6) Next Steps",
        "- 优先使用 patient-aware protocol，而不是直接沿用原始目录划分。",
        "- 训练、交叉验证和调参都应建立在统一 protocol 上。",
    ]
    (out_dir / "DATA_MINING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print("[Done] Data mining pipeline completed.")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Done] Outputs: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
