from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from chest_xray_cls.constants import CLASSES, LABEL_TO_ID, SPLITS, VALID_EXTS


PATIENT_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = (
    ("person", re.compile(r"person(?P<id>\d+)_", re.IGNORECASE)),
    ("normal2_im", re.compile(r"normal2-im-(?P<id>\d+)-", re.IGNORECASE)),
    ("im", re.compile(r"im-(?P<id>\d+)-", re.IGNORECASE)),
)


def extract_patient_id(filename: str) -> str:
    stem = Path(filename).stem
    for prefix, pattern in PATIENT_PATTERNS:
        match = pattern.search(stem)
        if match:
            return f"{prefix}-{match.group('id')}"
    return f"file-{stem.lower()}"


def scan_image_tree(data_root: Path, splits: Iterable[str] = SPLITS) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split in splits:
        for label in CLASSES:
            folder = data_root / split / label
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in VALID_EXTS:
                    continue
                patient_id = extract_patient_id(path.name)
                rows.append(
                    {
                        "path": str(path.resolve()),
                        "relative_path": path.relative_to(data_root).as_posix(),
                        "split": split,
                        "label": label,
                        "label_id": LABEL_TO_ID[label],
                        "patient_id": patient_id,
                        "group_id": patient_id,
                        "filename": path.name,
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["split", "label", "path"]).reset_index(drop=True)


def load_protocol_frames(root: Path) -> Dict[str, pd.DataFrame] | None:
    manifest_paths = {split: root / f"manifest_{split}.csv" for split in SPLITS}
    if not all(path.exists() for path in manifest_paths.values()):
        return None

    frames: Dict[str, pd.DataFrame] = {}
    for split, csv_path in manifest_paths.items():
        frame = pd.read_csv(csv_path)
        if frame.empty:
            frame = pd.DataFrame(columns=["path", "split", "label", "label_id", "patient_id", "group_id"])
        if "label_id" not in frame.columns:
            frame["label_id"] = frame["label"].map(LABEL_TO_ID).astype(int)
        if "patient_id" not in frame.columns:
            frame["patient_id"] = frame["path"].map(lambda p: extract_patient_id(Path(str(p)).name))
        if "group_id" not in frame.columns:
            frame["group_id"] = frame["patient_id"]
        if "split" not in frame.columns:
            frame["split"] = split
        frames[split] = frame.copy()
    return frames


def _candidate_n_splits(target_ratio: float, n_groups: int) -> List[int]:
    inv = max(2.0, 1.0 / max(target_ratio, 1e-6))
    raw = {
        int(math.floor(inv)),
        int(round(inv)),
        int(math.ceil(inv)),
        int(math.floor(inv)) - 1,
        int(math.ceil(inv)) + 1,
    }
    cleaned = sorted({max(2, min(n_groups, v)) for v in raw if v >= 2})
    return [v for v in cleaned if v <= n_groups]


def _holdout_score(frame: pd.DataFrame, holdout_idx: Sequence[int], target_ratio: float) -> float:
    holdout = frame.iloc[list(holdout_idx)]
    target_size = len(frame) * target_ratio
    size_err = abs(len(holdout) - target_size) / max(target_size, 1.0)

    class_err = 0.0
    for label in CLASSES:
        full_count = float((frame["label"] == label).sum())
        target_count = full_count * target_ratio
        actual_count = float((holdout["label"] == label).sum())
        class_err += abs(actual_count - target_count) / max(target_count, 1.0)

    return size_err + 0.5 * class_err


def split_group_stratified_holdout(
    frame: pd.DataFrame,
    target_ratio: float,
    seed: int,
    search_seeds: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if frame.empty:
        raise ValueError("Cannot split an empty frame.")

    groups = frame["group_id"].astype(str).to_numpy()
    labels = frame["label_id"].astype(int).to_numpy()
    n_groups = int(pd.Series(groups).nunique())
    if n_groups < 2:
        raise ValueError("Need at least two unique groups to build a holdout split.")

    best_score = float("inf")
    best_split: tuple[Sequence[int], Sequence[int]] | None = None
    best_meta: Dict[str, object] = {}

    for candidate_seed in range(seed, seed + search_seeds):
        for n_splits in _candidate_n_splits(target_ratio=target_ratio, n_groups=n_groups):
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=candidate_seed,
            )
            for fold_id, (train_idx, holdout_idx) in enumerate(splitter.split(frame, labels, groups), start=1):
                score = _holdout_score(frame, holdout_idx=holdout_idx, target_ratio=target_ratio)
                if score < best_score:
                    best_score = score
                    best_split = (train_idx, holdout_idx)
                    best_meta = {
                        "seed": candidate_seed,
                        "n_splits": n_splits,
                        "fold_id": fold_id,
                        "score": score,
                    }

    if best_split is None:
        raise RuntimeError("Failed to find a valid group-stratified holdout split.")

    train_idx, holdout_idx = best_split
    train_df = frame.iloc[list(train_idx)].copy().reset_index(drop=True)
    holdout_df = frame.iloc[list(holdout_idx)].copy().reset_index(drop=True)
    return train_df, holdout_df, best_meta


def _split_summary(frame: pd.DataFrame) -> Dict[str, object]:
    counts = frame.groupby("label").size().reindex(CLASSES, fill_value=0)
    return {
        "n_samples": int(len(frame)),
        "n_groups": int(frame["group_id"].nunique()),
        "label_counts": {label: int(counts[label]) for label in CLASSES},
    }


def _group_overlap(frames: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    split_names = list(frames.keys())
    for idx, split_a in enumerate(split_names):
        groups_a = set(frames[split_a]["group_id"].astype(str).tolist())
        for split_b in split_names[idx + 1 :]:
            groups_b = set(frames[split_b]["group_id"].astype(str).tolist())
            overlap = sorted(groups_a & groups_b)
            out[f"{split_a}__{split_b}"] = {
                "count": len(overlap),
                "examples": overlap[:20],
            }
    return out


def save_protocol(
    protocol_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    metadata: Dict[str, object],
) -> None:
    protocol_dir.mkdir(parents=True, exist_ok=True)
    for split, frame in {"train": train_df, "val": val_df, "test": test_df}.items():
        ordered = frame.sort_values(["label", "path"]).reset_index(drop=True)
        ordered.to_csv(protocol_dir / f"manifest_{split}.csv", index=False)
    with (protocol_dir / "split_info.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def build_patient_aware_protocol(
    src_root: Path,
    out_dir: Path,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    search_seeds: int,
) -> Dict[str, object]:
    full_df = scan_image_tree(src_root)
    if full_df.empty:
        raise RuntimeError(f"No valid images found under {src_root}")

    full_df["source_split"] = full_df["split"]
    source_overlap = _group_overlap(
        {
            split: full_df[full_df["split"] == split].copy().reset_index(drop=True)
            for split in SPLITS
        }
    )

    train_pool_df, test_df, test_meta = split_group_stratified_holdout(
        frame=full_df,
        target_ratio=test_ratio,
        seed=seed,
        search_seeds=search_seeds,
    )
    relative_val_ratio = val_ratio / max(1.0 - test_ratio, 1e-6)
    train_df, val_df, val_meta = split_group_stratified_holdout(
        frame=train_pool_df,
        target_ratio=relative_val_ratio,
        seed=seed + 101,
        search_seeds=search_seeds,
    )

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    protocol_frames = {"train": train_df, "val": val_df, "test": test_df}
    metadata = {
        "src_root": str(src_root.resolve()),
        "protocol_dir": str(out_dir.resolve()),
        "strategy": "patient_aware_manifest_protocol",
        "group_key": "group_id",
        "group_key_note": "filename-derived patient/series identifier",
        "seed": seed,
        "search_seeds": search_seeds,
        "target_ratios": {
            "val_overall": float(val_ratio),
            "test_overall": float(test_ratio),
        },
        "selected_splitters": {
            "test": test_meta,
            "val": val_meta,
        },
        "source_dataset": {
            "n_samples": int(len(full_df)),
            "n_groups": int(full_df["group_id"].nunique()),
            "label_counts": {
                label: int((full_df["label"] == label).sum()) for label in CLASSES
            },
            "group_overlap_by_source_split": source_overlap,
        },
        "protocol_splits": {split: _split_summary(frame) for split, frame in protocol_frames.items()},
        "protocol_group_overlap": _group_overlap(protocol_frames),
    }
    save_protocol(out_dir, train_df=train_df, val_df=val_df, test_df=test_df, metadata=metadata)
    return metadata


def parse_prepare_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a patient-aware manifest protocol from chest X-ray folders")
    parser.add_argument("--src-root", type=str, default="archive/chest_xray")
    parser.add_argument("--out-dir", type=str, default="protocols/patient_v1")
    parser.add_argument("--val-ratio", type=float, default=0.12, help="Target validation ratio over the full dataset")
    parser.add_argument("--test-ratio", type=float, default=0.11, help="Target test ratio over the full dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-seeds", type=int, default=8, help="Number of random seeds to probe when choosing grouped splits")
    return parser.parse_args()


def prepare_protocol_main() -> None:
    args = parse_prepare_args()
    metadata = build_patient_aware_protocol(
        src_root=Path(args.src_root),
        out_dir=Path(args.out_dir),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        search_seeds=args.search_seeds,
    )
    print("[Done] patient-aware protocol prepared")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))

