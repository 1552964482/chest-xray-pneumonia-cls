from __future__ import annotations

CLASSES = ("NORMAL", "PNEUMONIA")
SPLITS = ("train", "val", "test")
VALID_EXTS = {".jpeg", ".jpg", ".png"}

LABEL_TO_ID = {label: idx for idx, label in enumerate(CLASSES)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
