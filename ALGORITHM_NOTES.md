# Algorithm Notes

This document explains the algorithm-level contributions added on top of the
`protocol_v1` baseline. Earlier iterations of this project were strong in
engineering rigor (patient-aware split, grouped CV, calibration, error
analysis, LLM/VLM audit) but used only off-the-shelf training tricks. The
upgrades below give the project a defensible algorithmic story.

## 1. Sharpness-Aware Minimization (SAM)

Reference: Foret et al., *Sharpness-Aware Minimization for Efficiently
Improving Generalization*, ICLR 2021.

Standard SGD/AdamW updates may converge to sharp minima that generalize
poorly on small medical datasets. SAM solves the min-max problem

```
min_w max_{||eps|| <= rho} L(w + eps)
```

by approximating the inner maximization with a single ascent step along the
gradient direction. Each training step therefore performs:

1. Forward / backward at `w` to obtain `g(w)`.
2. Perturb to `w + rho * g(w) / ||g(w)||`.
3. Forward / backward at the perturbed point to obtain `g(w + eps)`.
4. Apply the base optimizer (AdamW) using `g(w + eps)` after restoring `w`.

Implementation: `src/chest_xray_cls/sam.py` (`SAM`).

CLI: `--use-sam --sam-rho 0.05 [--sam-adaptive]`.

Notes:
- AMP is disabled inside the SAM step because the perturbation needs accurate
  fp32 gradients.
- `--sam-adaptive` enables ASAM (Kwon et al., ICML 2021), which scales the
  perturbation by the per-parameter weight magnitude.

## 2. Model Exponential Moving Average (EMA)

EMA keeps a shadow copy of the weights updated as

```
w_ema = decay * w_ema + (1 - decay) * w
```

with a warmup schedule `decay_t = min(decay, 1 - (1 + t)^(-gamma))` so the EMA
does not lag too much during the first few hundred steps. We evaluate (and
checkpoint by val AUC) using the EMA weights, while training continues on the
raw weights. Empirically this stabilizes the validation curve and adds a small
but consistent generalization improvement.

Implementation: `src/chest_xray_cls/ema.py` (`ModelEMA`).

CLI: `--use-ema --ema-decay 0.999 [--ema-warmup-gamma 1.0]`.

The best checkpoint payload now contains both the EMA weights
(`model_state_dict`) and the raw weights (`raw_state_dict`) so downstream
scripts that need to resume training can recover the trainer state.

## 3. LDAM Loss + Deferred Re-Weighting (DRW)

Reference: Cao et al., *Learning Imbalanced Datasets with
Label-Distribution-Aware Margin Loss*, NeurIPS 2019.

The chest X-ray training set is imbalanced (NORMAL : PNEUMONIA ~ 1 : 2.7).
LDAM enforces a per-class margin in the logit space:

```
margin_j = C * n_j^{-1/4}
```

normalized so the largest margin equals `max_m`. The loss is then the standard
cross-entropy applied to logits with the target-class margin subtracted, which
encourages the classifier to leave a larger gap for minority classes.

DRW (Deferred Re-Weighting) postpones the use of class-balanced weights until
after the network has learned a good representation. We start with no class
weights, then at `--drw-switch-epoch` we engage the class-balanced weights
from Cui et al., CVPR 2019:

```
w_j = (1 - beta) / (1 - beta^{n_j})
```

This typically lifts the recall on the minority class while preserving the
specificity on the majority class.

Implementation: `src/chest_xray_cls/losses.py` (`LDAMLoss`,
`class_balanced_weights`). The trainer engages DRW automatically once the
configured switch epoch is reached.

CLI: `--loss ldam --ldam-max-m 0.5 --ldam-s 1.0 --drw-switch-epoch 8`.

## 4. Logit Adjustment

Reference: Menon et al., *Long-tail learning via logit adjustment*, ICLR
2021.

Logit Adjustment is a Bayes-optimal correction under the balanced error rate.
At training time, the loss is

```
L = CE(logits + tau * log p(y), y)
```

and at inference time the offset can be subtracted from the logits to obtain
balanced predictions. We expose both:

- `--loss logit_adjusted --logit-adjust-tau 1.0` adds the offset during training.
- `--logit-adjust-test` subtracts `tau * log p(y)` from the logits during
  validation and test, which is the most principled way to debias the
  threshold for an imbalanced test set.

Implementation: `src/chest_xray_cls/losses.py` (`LogitAdjustedCE`,
`logit_adjustment_offsets`).

## 5. Algorithm Ablation Suite

`scripts/run_algo_ablation.py` runs the following recipes back-to-back on the
same `protocols/patient_v1` split, with all engineering hyperparameters held
constant:

| Recipe | Loss | Optimizer | EMA | DRW | Test-time logit adj. |
|---|---|---|---|---|---|
| `baseline_focal` | focal | AdamW | no | n/a | no |
| `sam` | focal | SAM(AdamW) | no | n/a | no |
| `ema` | focal | AdamW | yes | n/a | no |
| `sam_ema` | focal | SAM(AdamW) | yes | n/a | no |
| `ldam_drw` | LDAM | AdamW | no | yes | no |
| `logit_adjust` | logit-adjusted CE | AdamW | no | n/a | yes |
| `sam_ema_ldam_drw` | LDAM | SAM(AdamW) | yes | yes | no |

Run:

```powershell
python scripts/run_algo_ablation.py `
    --protocol-dir protocols/patient_v1 `
    --output-dir outputs/algo_ablation `
    --epochs 12 --batch-size 64 --num-workers 4 `
    --require-cuda
```

Outputs:

- `outputs/algo_ablation/<recipe>/summary.json` per-recipe metrics.
- `outputs/algo_ablation/algo_ablation_summary.csv` and `.md` aggregate table.

## 6. How To Read The Results

When reporting, compare the `sam`, `ema`, `sam_ema` rows against
`baseline_focal` to isolate optimizer-level contributions, and compare
`ldam_drw`, `logit_adjust` against `baseline_focal` to isolate
imbalance-handling contributions. The `sam_ema_ldam_drw` row shows the
combined effect; if it is not strictly better than the best single
intervention, that itself is an interpretable finding.

The patient-aware test set has only ~640 samples, so single-decimal AUC
differences are within noise. We recommend rerunning the top two or three
recipes with multiple seeds (or grouped CV via
`scripts/cross_validate.py`) before treating any improvement as final.

## 7. Empirical Result on protocols/patient_v1

Run config: ResNet18, 12 epochs, freeze 2, warmup-cosine, lr_backbone=1e-5,
lr_head=1e-4, no hflip, medium aug, AMP, seed 42.

| Recipe | AUC | F1 | Specificity |
|---|---:|---:|---:|
| baseline_focal | 0.9927 | 0.9800 | 0.9200 |
| sam | 0.9910 | 0.9735 | 0.9143 |
| ema | 0.9872 | 0.9669 | 0.9200 |
| sam_ema | 0.9876 | 0.9660 | 0.9029 |
| **ldam_drw** | **0.9946** | **0.9841** | **0.9486** |
| logit_adjust | 0.9949 | 0.9809 | 0.9429 |
| sam_ema_ldam_drw | 0.9906 | 0.9712 | 0.9314 |

Headline: LDAM + DRW lifts test specificity from 0.9200 to 0.9486 while
also improving AUC and F1. Logit-adjusted CE is a close runner-up. SAM
and EMA do not help in the short-schedule regime; see
`outputs/algo_ablation/ALGO_ABLATION_REPORT.md` for the full analysis.

## 8. Follow-Up Stability Experiments

The above ablation is single-seed. Three follow-up experiments validate
the LDAM+DRW result and probe the SAM/EMA negatives:

- **Multi-seed LDAM+DRW** (seeds 42, 7, 13): test AUC = 0.9948 +/- 0.0003,
  specificity = 0.9448 +/- 0.0066. The improvement holds across seeds.
- **Grouped 3-fold CV with LDAM+DRW**: test AUC = 0.9957 +/- 0.0004,
  cutting the AUC std to ~1/4 of the old weighted-CE CV
  (0.9952 +/- 0.0016).
- **SAM with 24-epoch budget**: test AUC = 0.9951 (sam_long), 0.9948
  (sam_ema_long with decay=0.99). SAM recovers and slightly beats
  baseline once given enough budget; EMA also works once decay is tuned
  to step count. Confirms the "short-schedule failure" hypothesis.

Runner: `python scripts/run_algo_followups.py --output-dir outputs/algo_followups`

Full table of recommended final numbers:
`outputs/algo_followups/FOLLOWUPS_INDEX.md`.
