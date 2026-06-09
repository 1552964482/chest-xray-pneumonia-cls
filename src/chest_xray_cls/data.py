from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from chest_xray_cls.constants import CLASSES, LABEL_TO_ID, SPLITS, VALID_EXTS
from chest_xray_cls.protocol import load_protocol_frames, scan_image_tree


def _is_valid_image(path: str) -> bool:
    return Path(path).suffix.lower() in VALID_EXTS


def build_transforms(
    image_size: int = 224,
    aug_level: str = "medium",
    enable_hflip: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    if aug_level not in {"light", "medium", "strong"}:
        raise ValueError(f"Unsupported aug_level: {aug_level}")

    if aug_level == "light":
        aug_ops = [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(degrees=5),
        ]
    elif aug_level == "medium":
        aug_ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(degrees=8),
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        ]
    else:
        aug_ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomRotation(degrees=12),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
        ]

    if enable_hflip:
        aug_ops.insert(1, transforms.RandomHorizontalFlip(p=0.5))

    train_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            *aug_ops,
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(
                p=0.15 if aug_level != "light" else 0.05,
                scale=(0.01, 0.05),
                ratio=(0.5, 2.0),
            ),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return train_tf, eval_tf


class ManifestImageDataset(Dataset):
    classes = list(CLASSES)
    class_to_idx = LABEL_TO_ID.copy()

    def __init__(self, frame: pd.DataFrame, transform):
        if frame.empty:
            raise ValueError("ManifestImageDataset requires a non-empty frame.")
        self.frame = frame.reset_index(drop=True).copy()
        if "label_id" not in self.frame.columns:
            self.frame["label_id"] = self.frame["label"].map(LABEL_TO_ID).astype(int)
        self.transform = transform
        self.samples = [
            (str(row.path), int(row.label_id))
            for row in self.frame.itertuples(index=False)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_dataset_from_frame(frame: pd.DataFrame, transform) -> ManifestImageDataset:
    return ManifestImageDataset(frame=frame, transform=transform)


def _load_frames_from_root(root: Path) -> Dict[str, pd.DataFrame]:
    protocol_frames = load_protocol_frames(root)
    if protocol_frames is not None:
        return protocol_frames

    scanned = scan_image_tree(root)
    if scanned.empty:
        raise RuntimeError(f"No valid image files found under {root}")

    frames: Dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        frame = scanned[scanned["split"] == split].copy().reset_index(drop=True)
        if frame.empty:
            raise RuntimeError(f"Missing split '{split}' under {root}")
        frames[split] = frame
    return frames


def make_datasets_with_aug(
    data_root: str,
    image_size: int = 224,
    aug_level: str = "medium",
    enable_hflip: bool = True,
):
    root = Path(data_root)
    train_tf, eval_tf = build_transforms(
        image_size=image_size,
        aug_level=aug_level,
        enable_hflip=enable_hflip,
    )

    protocol_frames = load_protocol_frames(root)
    if protocol_frames is not None:
        return (
            build_dataset_from_frame(protocol_frames["train"], train_tf),
            build_dataset_from_frame(protocol_frames["val"], eval_tf),
            build_dataset_from_frame(protocol_frames["test"], eval_tf),
        )

    train_set = datasets.ImageFolder(root / "train", transform=train_tf, is_valid_file=_is_valid_image)
    val_set = datasets.ImageFolder(root / "val", transform=eval_tf, is_valid_file=_is_valid_image)
    test_set = datasets.ImageFolder(root / "test", transform=eval_tf, is_valid_file=_is_valid_image)
    return train_set, val_set, test_set


def make_cv_frames(data_root: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(data_root)
    protocol_frames = load_protocol_frames(root)
    if protocol_frames is not None:
        pool = pd.concat(
            [protocol_frames["train"], protocol_frames["val"]],
            ignore_index=True,
        )
        pool["split"] = "train_pool"
        test_df = protocol_frames["test"].copy().reset_index(drop=True)
        return pool.reset_index(drop=True), test_df

    scanned = scan_image_tree(root, splits=("train", "test"))
    if scanned.empty:
        raise RuntimeError(f"No valid image files found under {root}")
    train_df = scanned[scanned["split"] == "train"].copy().reset_index(drop=True)
    test_df = scanned[scanned["split"] == "test"].copy().reset_index(drop=True)
    return train_df, test_df


def make_loaders(
    train_set,
    val_set,
    test_set,
    batch_size: int,
    num_workers: int,
) -> Dict[str, DataLoader]:
    use_workers = num_workers > 0
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )
    return {"train": train_loader, "val": val_loader, "test": test_loader}


def class_counts_from_dataset(dataset) -> Dict[int, int]:
    counts: Dict[int, int] = {0: 0, 1: 0}
    for _, label in dataset.samples:
        counts[int(label)] += 1
    return counts
