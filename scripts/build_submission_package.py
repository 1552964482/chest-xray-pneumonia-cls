from __future__ import annotations

import csv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_BASE = ROOT / "submission_package_20260512"

COPY_DIRS = [
    ("archive/chest_xray", "archive/chest_xray"),
    ("configs", "configs"),
    ("protocols/patient_v1", "protocols/patient_v1"),
    ("src", "src"),
    ("scripts", "scripts"),
]

COPY_FILES = [
    ".env.example",
    ".gitignore",
    "README.md",
    "FINAL_REPORT_MAINLINE.md",
    "PROJECT_REPLAN.md",
    "EXPERIMENT_REDESIGN_PROTOCOL_V1.md",
    "WORK_SUMMARY.md",
    "requirements.txt",
]

KEY_OUTPUT_DIRS = [
    ("outputs/optimized_resnet18", "outputs/optimized_resnet18"),
    ("outputs/dl_advanced_eval/optimized_resnet18_raw", "outputs/dl_advanced_eval/optimized_resnet18_raw"),
    ("outputs/dl_advanced_eval/optimized_resnet18_tta", "outputs/dl_advanced_eval/optimized_resnet18_tta"),
    ("outputs/vlm_concept_pipeline_blind_pilot", "outputs/vlm_concept_pipeline_blind_pilot"),
    ("outputs/llm_case_review_mimo_v25_image", "outputs/llm_case_review_mimo_v25_image"),
    ("outputs/llm_concepts", "outputs/llm_concepts"),
    ("outputs/protocol_v1/benchmarks_main", "outputs/protocol_v1/benchmarks_main"),
    ("outputs/protocol_v1/protocol_compare", "outputs/protocol_v1/protocol_compare"),
    ("outputs/protocol_v1/cv_grouped", "outputs/protocol_v1/cv_grouped"),
    ("outputs/protocol_v1/ablation_main", "outputs/protocol_v1/ablation_main"),
    ("outputs/protocol_v1/main_resnet18/case_review", "outputs/protocol_v1/main_resnet18/case_review"),
]

KEY_OUTPUT_FILES = [
    ("outputs/protocol_v1/official_summary.md", "outputs/protocol_v1/official_summary.md"),
    ("outputs/protocol_v1/PROTOCOL_V1_RESULTS_REPORT.md", "outputs/protocol_v1/PROTOCOL_V1_RESULTS_REPORT.md"),
]

PRESENTATION_DIRS = [
    ("presentation_work/assets", "presentation_work/assets"),
    ("presentation_work/previews_restructured", "presentation_work/previews_restructured"),
]

PRESENTATION_FILES = [
    ("presentation_work/create_final_ppt.py", "presentation_work/create_final_ppt.py"),
    ("presentation_work/create_restructured_ppt.py", "presentation_work/create_restructured_ppt.py"),
]


def unique_package_dir(base: Path) -> Path:
    if not base.exists():
        return base
    for idx in range(1, 100):
        candidate = base.with_name(f"{base.name}_{idx}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Too many package directories already exist.")


def ignore_generated(_path: str, names: list[str]) -> set[str]:
    ignored = set()
    for name in names:
        if name in {".env", ".git", ".codex_deps", "__pycache__", ".pytest_cache"}:
            ignored.add(name)
        if name.endswith((".pyc", ".pyo")):
            ignored.add(name)
        if name.startswith("~$"):
            ignored.add(name)
    return ignored


def copy_dir(src_rel: str, dst_rel: str, package_dir: Path) -> None:
    src = ROOT / src_rel
    dst = package_dir / dst_rel
    if not src.exists():
        print(f"skip missing dir: {src_rel}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=ignore_generated)
    print(f"copied dir: {src_rel}")


def copy_file(src_rel: str, dst_rel: str, package_dir: Path) -> None:
    src = ROOT / src_rel
    dst = package_dir / dst_rel
    if not src.exists():
        print(f"skip missing file: {src_rel}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"copied file: {src_rel}")


def copy_pptx_outputs(package_dir: Path) -> None:
    output_dir = ROOT / "presentation_work" / "output"
    dst_dir = package_dir / "presentation_work" / "output"
    if not output_dir.exists():
        print("skip missing dir: presentation_work/output")
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for pptx in output_dir.glob("*.pptx"):
        if pptx.name.startswith("~$"):
            continue
        shutil.copy2(pptx, dst_dir / pptx.name)
        print(f"copied pptx: {pptx.name}")


def make_manifests_portable(package_dir: Path) -> None:
    protocol_dir = package_dir / "protocols" / "patient_v1"
    for manifest in protocol_dir.glob("manifest_*.csv"):
        with manifest.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fieldnames = reader.fieldnames or []
        if "path" not in fieldnames or "relative_path" not in fieldnames:
            continue
        for row in rows:
            rel = row["relative_path"].replace("\\", "/")
            row["path"] = f"archive/chest_xray/{rel}"
        with manifest.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"rewrote portable manifest paths: {manifest.relative_to(package_dir)}")


def write_package_readme(package_dir: Path) -> None:
    text = """# 知识发现作业提交包

本文件夹整理了本项目实际用到的代码、数据、协议、关键实验结果和答辩 PPT。

## 目录说明

- `archive/chest_xray/`：完整胸片数据。
- `protocols/patient_v1/`：正式 patient-aware train/val/test manifest。包内 manifest 已改为相对路径，建议从本文件夹根目录运行命令。
- `src/`、`scripts/`、`configs/`：训练、评估、校准、Grad-CAM、LLM/VLM 审计相关代码。
- `outputs/optimized_resnet18/`：20 epoch GPU 优化训练的 ResNet18 主模型结果与 checkpoint。
- `outputs/dl_advanced_eval/`：概率校准与 TTA 评估结果。
- `outputs/vlm_concept_pipeline_blind_pilot/`：blind concept scoring 与语义冲突审计 pilot 结果。
- `outputs/llm_case_review_mimo_v25_image/`、`outputs/llm_concepts/`：大模型错误审计和概念分析结果。
- `outputs/protocol_v1/`：backbone benchmark、协议对比、交叉验证和消融相关汇总。
- `presentation_work/output/`：最终 PPT。
- `presentation_work/previews_restructured/`：PPT 渲染预览图。
- `FINAL_REPORT_MAINLINE.md`：最终汇报主线与结果说明。

## 隐私与 API

`.env` 没有放入提交包，避免泄露 API key。需要重新跑 LLM/VLM 相关脚本时，请复制 `.env.example` 为 `.env`，再填入有效 API 信息。

## 主模型复现实验

从本文件夹根目录运行：

```powershell
python scripts\\train.py --data-root protocols\\patient_v1 --output-dir outputs\\reproduce_optimized_resnet18 --arch resnet18 --epochs 20 --batch-size 64 --num-workers 0 --loss focal --focal-gamma 2.0 --scheduler warmup_cosine --warmup-epochs 2 --freeze-epochs 2 --lr-backbone 1e-5 --lr-head 1e-4 --disable-hflip --require-cuda
```

## 高级评估复现

```powershell
python scripts\\evaluate_advanced.py --data-root protocols\\patient_v1 --checkpoint outputs\\optimized_resnet18\\best_model.pt --output-dir outputs\\dl_advanced_eval\\optimized_resnet18_raw --batch-size 64 --num-workers 0
python scripts\\evaluate_advanced.py --data-root protocols\\patient_v1 --checkpoint outputs\\optimized_resnet18\\best_model.pt --output-dir outputs\\dl_advanced_eval\\optimized_resnet18_tta --batch-size 64 --num-workers 0 --tta
```

## 大模型概念审计复现

```powershell
python scripts\\run_vlm_concept_pipeline.py --output-dir outputs\\vlm_concept_pipeline_blind_pilot --max-images 24 --max-audit-cases 4
```

注意：该步骤需要 `.env` 中配置可用的大模型 API。
"""
    (package_dir / "README_PACKAGE.md").write_text(text, encoding="utf-8")


def main() -> None:
    package_dir = unique_package_dir(PACKAGE_BASE)
    package_dir.mkdir(parents=True)
    print(f"creating package: {package_dir}")

    for src_rel, dst_rel in COPY_DIRS:
        copy_dir(src_rel, dst_rel, package_dir)

    for src_rel in COPY_FILES:
        copy_file(src_rel, src_rel, package_dir)

    for src_rel, dst_rel in KEY_OUTPUT_DIRS:
        copy_dir(src_rel, dst_rel, package_dir)

    for src_rel, dst_rel in KEY_OUTPUT_FILES:
        copy_file(src_rel, dst_rel, package_dir)

    for src_rel, dst_rel in PRESENTATION_DIRS:
        copy_dir(src_rel, dst_rel, package_dir)

    for src_rel, dst_rel in PRESENTATION_FILES:
        copy_file(src_rel, dst_rel, package_dir)

    copy_pptx_outputs(package_dir)
    make_manifests_portable(package_dir)
    write_package_readme(package_dir)

    print(f"done: {package_dir}")


if __name__ == "__main__":
    main()
