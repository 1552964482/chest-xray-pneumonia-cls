# Chest X-Ray Pneumonia Classification

This project has been refactored around a single principle:

**treat data protocol as a first-class artifact.**

Instead of coupling every experiment to ad hoc folder splits, the project now supports
patient-aware manifest protocols that can be reused across training, cross-validation,
benchmarking, and reporting.

## 1. Project Layout

```text
.
|-- archive/chest_xray/              # original dataset
|-- configs/
|-- outputs/
|-- protocols/                       # recommended location for manifest protocols
|-- scripts/
|   |-- prepare_protocol.py          # build patient-aware train/val/test manifests
|   |-- train.py
|   |-- cross_validate.py
|   |-- data_pipeline.py
|   |-- run_protocol_suite.py        # official protocol runner for formal experiments
|   |-- run_benchmarks.py
|   |-- tune_hparams.py
|   `-- run.ps1
|-- src/chest_xray_cls/
|   |-- constants.py
|   |-- protocol.py                  # manifest protocol + grouped split logic
|   |-- data.py                      # datasets/loaders for folder or manifest mode
|   |-- data_pipeline.py
|   |-- model.py
|   |-- train.py
|   `-- cv.py
|-- requirements.txt
`-- README.md
```

## 2. Why The Refactor

The original project mixed together:

- raw folder splits
- rebuilt validation folders
- experiment-specific outputs
- inconsistent evaluation protocols

That made later experiments hard to compare.

The new structure separates:

- `raw data`
- `protocol manifests`
- `training / CV / benchmark code`
- `result artifacts`

This lets every experiment point to the same protocol directory and keeps metrics comparable.

## 3. Recommended Workflow

### Step 1: Audit the raw dataset

```powershell
python scripts/data_pipeline.py --data-root archive/chest_xray --out-dir outputs/data_mining
```

This produces:

- `manifest_full.csv`
- `duplicate_sha_groups.csv`
- `cross_split_duplicate_sha_groups.csv`
- `cross_split_group_overlap_summary.csv`
- EDA figures under `outputs/data_mining/`

The important addition is `group overlap` analysis, not just file-level duplicate checks.

### Step 2: Build a patient-aware protocol

```powershell
python scripts/prepare_protocol.py --src-root archive/chest_xray --out-dir protocols/patient_v1 --val-ratio 0.12 --test-ratio 0.11 --seed 42
```

Outputs:

- `protocols/patient_v1/manifest_train.csv`
- `protocols/patient_v1/manifest_val.csv`
- `protocols/patient_v1/manifest_test.csv`
- `protocols/patient_v1/split_info.json`

Notes:

- The protocol is built from the full dataset, not by trusting the original split layout.
- Group integrity is preserved using filename-derived patient/series ids.
- Training and CV can consume the protocol directory directly.

### Step 3: Train on the protocol

```powershell
python scripts/train.py --data-root protocols/patient_v1 --output-dir outputs/main_resnet18 --arch resnet18 --aug-level medium --disable-hflip --epochs 8 --batch-size 64 --num-workers 4 --threshold-mode f1 --require-cuda
```

Outputs:

- `summary.json`
- `threshold_metrics.json`
- `loss_curve.png`
- `acc_curve.png`
- `roc_curve.png`
- `pr_curve.png`
- `confusion_matrix_default.png`
- `confusion_matrix_optimized.png`
- `gradcam/`
- `error_analysis.md`

### Step 4: Group-aware cross validation

```powershell
python scripts/cross_validate.py --data-root protocols/patient_v1 --output-dir outputs/cv_grouped --folds 3 --epochs 6 --batch-size 64 --num-workers 4 --aug-level medium --disable-hflip --require-cuda
```

Outputs:

- `cv_results.csv`
- `cv_summary.json`
- `fold_*/summary.json`

This CV now uses `StratifiedGroupKFold`, so fold boundaries respect patient/series groups.

## 4. Formal Suite Runner

If you want one entry point for the official pipeline, use:

```powershell
python scripts/run_protocol_suite.py --protocol-dir protocols/patient_v1 --outputs-root outputs/protocol_v1 --disable-hflip --require-cuda
```

Default stages:

- `prepare`
- `train`
- `cv`
- `ablation`
- `benchmarks`

You can also run a subset:

```powershell
python scripts/run_protocol_suite.py --stages train,cv --protocol-dir protocols/patient_v1 --outputs-root outputs/protocol_v1 --disable-hflip --require-cuda
```

Main outputs will be written under:

- `outputs/protocol_v1/main_resnet18`
- `outputs/protocol_v1/cv_grouped`
- `outputs/protocol_v1/ablation_main`
- `outputs/protocol_v1/benchmarks_main`

## 5. Data Input Modes

`train.py` and `cross_validate.py` support two modes:

### Folder mode

Point `--data-root` to a directory with:

- `train/`
- `val/`
- `test/`

### Protocol mode

Point `--data-root` to a directory with:

- `manifest_train.csv`
- `manifest_val.csv`
- `manifest_test.csv`

Protocol mode is the recommended mode for all formal experiments.

## 6. One-click PowerShell Entry

Basic training:

```powershell
.\scripts\run.ps1 -DataRoot protocols\patient_v1 -OutDir outputs\baseline -Epochs 8 -BatchSize 64 -NumWorkers 4 -Arch resnet18 -AugLevel medium
```

Tuning:

```powershell
.\scripts\run.ps1 -Tune -DataRoot protocols\patient_v1 -OutDir outputs\tuning_full -Arch resnet18 -Epochs 3 -Lrs "3e-4,1e-4,5e-4" -WeightDecays "1e-4,5e-5" -BatchSizes "32,64" -AugLevels "medium,strong" -HflipOptions "on,off" -Objective best_val_auc
```

## 7. Core Design Decisions

- `protocol.py` owns split logic and manifest IO.
- `data.py` owns dataset/loading logic and works for both folder mode and protocol mode.
- `cv.py` uses grouped CV instead of ordinary sample-level K-fold.
- `data_pipeline.py` reports both SHA1 duplicates and group-level overlap.
- `rebuild_val_split.py` is kept as a backward-compatible wrapper to the new protocol builder.

## 8. Environment

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Check CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 9. Large Model Extension

The project now includes an OpenAI-compatible large-model client for MIMO.
Runtime credentials are loaded from `.env` and are ignored by Git.
For image-based analysis, use an image-capable model such as `mimo-v2.5`
or `mimo-v2-omni`; `mimo-v2.5-pro` is text-only on the tested endpoint.

Prepare local credentials:

```powershell
Copy-Item .env.example .env
# Then edit .env with the actual API key.
```

Generate a large-model case-level error review from the existing protocol results:

```powershell
python scripts/llm_case_review.py --dry-run
python scripts/llm_case_review.py
```

If the configured model supports image input, include Grad-CAM images:

```powershell
python scripts/llm_case_review.py --include-images
```

Score interpretable medical image concepts for selected error cases:

```powershell
python scripts/run_llm_concepts.py --dry-run
python scripts/run_llm_concepts.py
```

Run the exploratory blind-audit loop:

```powershell
python scripts/run_vlm_concept_pipeline.py --output-dir outputs/vlm_concept_pipeline_blind_pilot --max-images 24 --max-audit-cases 4
```

This creates an LLM-generated concept bank, VLM concept scores, a concept
bottleneck model, a CNN-VLM fusion model, semantic conflict mining, and a
small LLM conflict audit. Concept scoring is blind by default: the scoring
prompt does not include labels, file paths, CNN probabilities, or CNN error
flags. The concept bottleneck and fusion results are exploratory and should be
reported as appendix evidence; the final classifier remains the optimized CNN.

Main outputs:

- `outputs/llm_case_review/`
- `outputs/llm_concepts/`
- `outputs/vlm_concept_pipeline_blind_pilot/`
- `FINAL_REPORT_MAINLINE.md`

This extension is intended for data-mining interpretation and presentation support,
not clinical diagnosis.

## 10. Deep Learning Optimization

Training now supports the main optimization variants used in the report:

- stronger backbones: `resnet50`, `convnext_tiny`
- loss variants: `weighted_ce`, `focal`, `cb_focal`, `ldam`, `logit_adjusted`
- schedulers: `fixed`, `cosine`, `warmup_cosine`, `onecycle`
- staged fine-tuning: `--freeze-epochs`
- discriminative learning rates: `--lr-backbone`, `--lr-head`
- Sharpness-Aware Minimization: `--use-sam --sam-rho`
- Model EMA: `--use-ema --ema-decay`
- Deferred Re-Weighting for LDAM: `--drw-switch-epoch`
- test-time logit adjustment: `--logit-adjust-test --logit-adjust-tau`
- calibration and visual diagnostics
- TTA and probability-averaging ensemble

Example optimized single-model run:

```powershell
python scripts/train.py --data-root protocols/patient_v1 --output-dir outputs/optimized_resnet18 --arch resnet18 --epochs 20 --batch-size 64 --num-workers 4 --loss focal --focal-gamma 2.0 --scheduler warmup_cosine --warmup-epochs 2 --freeze-epochs 2 --lr-backbone 1e-5 --lr-head 1e-4 --disable-hflip --require-cuda
```

Generate calibration, threshold, and probability-distribution figures from an existing checkpoint:

```powershell
python scripts/evaluate_advanced.py --data-root protocols/patient_v1 --checkpoint outputs/protocol_v1/main_resnet18/best_model.pt --output-dir outputs/dl_advanced_eval/resnet18_raw
python scripts/evaluate_advanced.py --data-root protocols/patient_v1 --checkpoint outputs/protocol_v1/main_resnet18/best_model.pt --output-dir outputs/dl_advanced_eval/resnet18_tta --tta
```

Average multiple model prediction CSVs:

```powershell
python scripts/ensemble_predictions.py --val-csvs outputs/dl_advanced_eval/resnet18_raw/val_predictions_raw.csv outputs/dl_advanced_eval/densenet121_raw/val_predictions_raw.csv outputs/dl_advanced_eval/efficientnet_b0_raw/val_predictions_raw.csv --test-csvs outputs/dl_advanced_eval/resnet18_raw/test_predictions_raw.csv outputs/dl_advanced_eval/densenet121_raw/test_predictions_raw.csv outputs/dl_advanced_eval/efficientnet_b0_raw/test_predictions_raw.csv --output-dir outputs/dl_advanced_eval/ensemble_raw
```

### Algorithm Ablation Suite

To compare the algorithmic upgrades (SAM, EMA, LDAM+DRW, logit adjustment) on
the same patient-aware split, run:

```powershell
python scripts/run_algo_ablation.py --protocol-dir protocols/patient_v1 --output-dir outputs/algo_ablation --epochs 12 --batch-size 64 --num-workers 4 --require-cuda
```

This produces `outputs/algo_ablation/algo_ablation_summary.{csv,md,json}` and
`outputs/algo_ablation/<recipe>/summary.json`. See `ALGORITHM_NOTES.md` for the
details and references behind each recipe.

### Algorithm Follow-Up Experiments

To validate the winning recipe (LDAM+DRW) with multi-seed, grouped CV, and
to test the SAM "short-schedule failure" hypothesis on a longer budget,
run:

```powershell
python scripts/run_algo_followups.py --output-dir outputs/algo_followups
```

This launches:

- 3-seed LDAM+DRW under `outputs/algo_followups/ldam_drw_multiseed/`
- Grouped 3-fold CV with LDAM+DRW under `outputs/algo_followups/cv_grouped_ldam_drw/`
- 24-epoch SAM and SAM+EMA under `outputs/algo_followups/sam_longschedule/`

Aggregate report: `outputs/algo_followups/FOLLOWUPS_INDEX.md`.

### Uncertainty, Conformal Prediction, and Audit Prioritization

For the non-accuracy story line (selective classification, conformal
prediction with finite-sample coverage guarantees, decision curve
analysis, and uncertainty-driven LLM audit), run:

```powershell
python scripts/run_uncertainty_eval.py --output-dir outputs/uncertainty_eval
python scripts/run_uncertainty_audit.py
```

`run_uncertainty_eval.py` consumes the three LDAM+DRW seed checkpoints
as a deep ensemble, runs 5-variant test-time augmentation as a second
uncertainty source, calibrates conformal prediction sets on the
validation manifest, evaluates them on the test manifest, computes
selective-classification curves, and produces a Decision Curve
Analysis. `run_uncertainty_audit.py` then ranks the test set by
uncertainty and reports how quickly an LLM/VLM audit covers the
errors. See `outputs/uncertainty_eval/UNCERTAINTY_REPORT.md`.

### Single-File HTML Report

To build a self-contained HTML report that embeds the JSON summaries and
key figures (PNGs base64-inlined), run:

```powershell
python scripts/build_html_report.py --output outputs/REPORT.html
```

The output is a ~1.5 MB single file you can email or open offline.

### LaTeX 课程论文（双栏中文模板）

`latex_report/` 已经按课程提供的 LaTeX 中文模板填好正文（引言/文献综述/实现方法/代码实现/实验分析/总结），并复制了 13 张关键图。

```powershell
cd latex_report
xelatex -interaction=nonstopmode report.tex
xelatex -interaction=nonstopmode report.tex   # 第二遍生成交叉引用
```

需要 XeLaTeX（CTEX + fontspec）。详见 `latex_report/README.md`。

Key generated figures:

- `reliability_raw.png`
- `reliability_calibrated.png`
- `reliability_comparison.png`
- `prob_hist_raw.png`
- `prob_hist_calibrated.png`
- `threshold_tradeoff_raw.png`
- `threshold_tradeoff_calibrated.png`
- `ensemble_disagreement.png`

## 11. Migration Note

Old experiment folders under `outputs/` are preserved, but they may not all follow the new protocol.

For any new experiment, the recommended order is:

1. `data_pipeline.py`
2. `prepare_protocol.py`
3. `train.py` / `cross_validate.py` / `run_benchmarks.py`

If a result is not based on the same protocol directory, it should not be compared directly as a final conclusion.
