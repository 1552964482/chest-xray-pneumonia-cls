from __future__ import annotations

import argparse
import shutil
from pathlib import Path


DEFAULT_SOURCE_DIRS = [
    "outputs/data_mining",
    "outputs/baseline",
    "outputs/baseline/export",
    "outputs/cv3",
    "outputs/benchmarks_pretrained",
    "outputs/advanced_resnet18",
    "outputs/advanced_resplit_resnet18",
    "outputs/benchmarks_plus2",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect all visualization images into one folder")
    p.add_argument("--dest-dir", type=str, default="outputs/final_package/visualizations_all")
    p.add_argument("--source-dir", action="append", default=[])
    p.add_argument("--ext", action="append", default=[".png", ".jpg", ".jpeg"])
    return p.parse_args()


def safe_name(src: Path) -> str:
    parts = list(src.parts)
    if "outputs" in parts:
        idx = parts.index("outputs")
        parts = parts[idx:]
    stem = "__".join(parts)
    return stem


def main() -> None:
    args = parse_args()
    dest = Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext}

    src_dirs = args.source_dir if args.source_dir else DEFAULT_SOURCE_DIRS

    copied = 0
    skipped = 0
    for d in src_dirs:
        root = Path(d)
        if not root.exists():
            skipped += 1
            continue

        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in exts:
                continue
            out_name = safe_name(p)
            shutil.copy2(p, dest / out_name)
            copied += 1

    print(f"[Done] copied={copied} skipped_missing_dirs={skipped}")
    print(f"[Done] visualizations dir: {dest.resolve()}")


if __name__ == "__main__":
    main()
