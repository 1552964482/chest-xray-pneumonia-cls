from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chest_xray_cls.llm_client import (  # noqa: E402
    LLMClient,
    LLMClientError,
    image_content_item,
    parse_json_content,
)


DEFAULT_CONCEPTS = [
    {
        "name": "normal_lung_field",
        "category": "normal",
        "meaning": "Clear bilateral lung fields without obvious abnormal opacity.",
    },
    {
        "name": "pneumonia_pattern",
        "category": "pneumonia",
        "meaning": "Overall visual pattern compatible with pneumonia on chest X-ray.",
    },
    {
        "name": "focal_opacity",
        "category": "pneumonia",
        "meaning": "Localized patchy or focal airspace opacity.",
    },
    {
        "name": "diffuse_infiltrate",
        "category": "pneumonia",
        "meaning": "Diffuse interstitial or airspace infiltrate pattern.",
    },
    {
        "name": "consolidation",
        "category": "pneumonia",
        "meaning": "Consolidation-like high-density lung-region finding.",
    },
    {
        "name": "low_quality_or_artifact",
        "category": "quality",
        "meaning": "Image quality issues, positioning, exposure, motion, or artifacts.",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an LLM/VLM concept-bank, concept-bottleneck, fusion, and conflict-audit pipeline."
    )
    parser.add_argument("--manifest", type=str, default="protocols/patient_v1/manifest_test.csv")
    parser.add_argument(
        "--cnn-predictions",
        type=str,
        default="outputs/dl_advanced_eval/optimized_resnet18_raw/test_predictions_raw.csv",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/vlm_concept_pipeline")
    parser.add_argument("--max-images", type=int, default=24)
    parser.add_argument("--max-audit-cases", type=int, default=4)
    parser.add_argument("--cnn-threshold", type=float, default=0.34)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=1400)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--reuse-scores", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument(
        "--include-scoring-metadata",
        action="store_true",
        help="Include labels/CNN outputs in the concept-scoring prompt. Off by default for blind scoring.",
    )
    parser.add_argument("--no-json-mode", action="store_true")
    return parser.parse_args()


def _chat_json_with_fallback(
    client: LLMClient,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    timeout: int,
    json_mode: bool,
) -> Any:
    try:
        text = client.chat_text(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            json_mode=json_mode,
        )
    except LLMClientError as exc:
        if json_mode and "response_format" in str(exc):
            text = client.chat_text(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                json_mode=False,
            )
        else:
            raise

    try:
        return parse_json_content(text)
    except LLMClientError:
        return {"raw_text": text}


def build_concept_bank(
    client: LLMClient,
    out_dir: Path,
    *,
    temperature: float,
    max_tokens: int,
    timeout: int,
    json_mode: bool,
) -> dict[str, Any]:
    concept_names = [item["name"] for item in DEFAULT_CONCEPTS]
    prompt = {
        "task": "Create a concise radiology concept bank for interpretable pneumonia knowledge discovery.",
        "constraints": [
            "Keep the provided concept names unchanged.",
            "Do not provide patient diagnosis or clinical advice.",
            "Each concept will be scored from 0 to 5 by a multimodal model.",
            "Return JSON only.",
        ],
        "concept_names": concept_names,
        "required_schema": {
            "concept_bank_name": "string",
            "concepts": [
                {
                    "name": "one provided concept name",
                    "category": "pneumonia|normal|quality",
                    "short_definition": "string",
                    "high_score_means": "string",
                    "report_use": "string",
                }
            ],
        },
    }
    messages = [
        {
            "role": "system",
            "content": "You construct auxiliary medical-imaging concept banks for data-mining research, not clinical diagnosis.",
        },
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]

    try:
        result = _chat_json_with_fallback(
            client,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            json_mode=json_mode,
        )
    except LLMClientError as exc:
        result = {"concept_bank_name": "fallback_pneumonia_concepts", "error": str(exc), "concepts": []}

    concepts = result.get("concepts") if isinstance(result, dict) else None
    valid_names = {item["name"] for item in DEFAULT_CONCEPTS}
    if not isinstance(concepts, list) or {item.get("name") for item in concepts if isinstance(item, dict)} != valid_names:
        result = {
            "concept_bank_name": "fallback_pneumonia_concepts",
            "concepts": [
                {
                    "name": item["name"],
                    "category": item["category"],
                    "short_definition": item["meaning"],
                    "high_score_means": f"Stronger visual support for {item['name']}.",
                    "report_use": "Auxiliary concept evidence for model interpretation and knowledge discovery.",
                }
                for item in DEFAULT_CONCEPTS
            ],
        }

    (out_dir / "concept_bank.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _load_manifest_and_predictions(args: argparse.Namespace) -> pd.DataFrame:
    manifest = pd.read_csv(ROOT / args.manifest, encoding="utf-8-sig")
    manifest = manifest.copy()
    if "sample_index" not in manifest.columns:
        manifest.insert(0, "sample_index", range(len(manifest)))

    preds = pd.read_csv(ROOT / args.cnn_predictions, encoding="utf-8-sig")
    keep = ["sample_index", "prob_pneumonia", "pred", "error"]
    preds = preds[[col for col in keep if col in preds.columns]].copy()
    rows = manifest.merge(preds, on="sample_index", how="left")
    rows["prob_pneumonia"] = pd.to_numeric(rows.get("prob_pneumonia"), errors="coerce")
    rows["error"] = pd.to_numeric(rows.get("error"), errors="coerce").fillna(0).astype(int)
    return rows


def _spread_sample(group: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(group) <= n:
        return group
    ordered = group.copy()
    if "prob_pneumonia" in ordered.columns and ordered["prob_pneumonia"].notna().any():
        ordered = ordered.sort_values("prob_pneumonia").reset_index(drop=True)
    else:
        ordered = ordered.sort_values("sample_index").reset_index(drop=True)
    positions = np.linspace(0, len(ordered) - 1, n).round().astype(int)
    return ordered.iloc[positions].drop_duplicates("sample_index")


def select_rows(rows: pd.DataFrame, max_images: int) -> pd.DataFrame:
    if max_images <= 0 or max_images >= len(rows):
        return rows.reset_index(drop=True)

    per_label = max(1, max_images // max(2, rows["label_id"].nunique()))
    selected: list[pd.DataFrame] = []
    for _, group in rows.groupby("label_id", sort=True):
        errors = group[group["error"] == 1].sort_values("sample_index")
        budget = per_label
        if not errors.empty:
            take_errors = errors.head(max(1, min(len(errors), budget // 3)))
            selected.append(take_errors)
            budget -= len(take_errors)
            group = group[~group["sample_index"].isin(take_errors["sample_index"])]
        if budget > 0:
            selected.append(_spread_sample(group, budget))

    sampled = pd.concat(selected, ignore_index=True).drop_duplicates("sample_index")
    if len(sampled) < max_images:
        remaining = rows[~rows["sample_index"].isin(sampled["sample_index"])]
        sampled = pd.concat([sampled, _spread_sample(remaining, max_images - len(sampled))], ignore_index=True)
    return sampled.head(max_images).sort_values(["label_id", "sample_index"]).reset_index(drop=True)


def _prompt_for_score(
    row: pd.Series,
    concept_bank: dict[str, Any],
    *,
    metadata_only: bool,
    include_scoring_metadata: bool,
) -> str:
    payload = {
        "sample_index": int(row["sample_index"]),
        "blind_scoring": not include_scoring_metadata,
        "image_available": not metadata_only,
        "metadata_only": metadata_only,
        "concept_bank": concept_bank,
    }
    if include_scoring_metadata:
        payload.update(
            {
                "relative_path": str(row.get("relative_path", "")),
                "true_label_for_research": str(row.get("label", "")),
                "cnn_prob_pneumonia": _safe_float(row.get("prob_pneumonia")),
                "cnn_pred": _safe_int(row.get("pred")),
                "cnn_error": _safe_int(row.get("error")),
            }
        )
    return (
        "Score this chest X-ray for an interpretable data-mining project. "
        "The scores are auxiliary model evidence, not clinical diagnosis. "
        "In blind-scoring mode, do not infer or rely on file paths, labels, CNN probabilities, "
        "or model error metadata; score only from image appearance and the concept definitions. "
        "For each concept, return an integer or half-integer from 0 to 5. "
        "0 means no clear visual support; 5 means strong visual support. "
        "Use only the image evidence and supplied metadata. Return JSON only.\n\n"
        "Required JSON schema:\n"
        "{\n"
        '  "sample_index": 0,\n'
        '  "concept_scores": {"normal_lung_field": 0, "pneumonia_pattern": 0, "focal_opacity": 0, "diffuse_infiltrate": 0, "consolidation": 0, "low_quality_or_artifact": 0},\n'
        '  "predicted_label_by_concepts": "NORMAL|PNEUMONIA|UNCERTAIN",\n'
        '  "visual_evidence": ["short evidence item"],\n'
        '  "uncertainty": "low|medium|high",\n'
        '  "quality_flags": ["short flag"],\n'
        '  "explanation_for_report": "one concise sentence"\n'
        "}\n\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _messages_for_score(
    row: pd.Series,
    concept_bank: dict[str, Any],
    *,
    metadata_only: bool,
    include_scoring_metadata: bool,
) -> list[dict[str, Any]]:
    prompt = _prompt_for_score(
        row,
        concept_bank,
        metadata_only=metadata_only,
        include_scoring_metadata=include_scoring_metadata,
    )
    if metadata_only:
        content: Any = prompt
    else:
        content = [
            {"type": "text", "text": prompt},
            image_content_item(Path(str(row["path"])), detail="low"),
        ]
    return [
        {
            "role": "system",
            "content": "You are a cautious multimodal radiology-data-mining assistant. Do not give clinical advice.",
        },
        {"role": "user", "content": content},
    ]


def _safe_float(value: Any) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_score(row: pd.Series, result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        result = {"raw_text": str(result)}
    scores = result.get("concept_scores") if isinstance(result.get("concept_scores"), dict) else {}
    flat: dict[str, Any] = {
        "sample_index": int(row["sample_index"]),
        "path": str(row.get("path", "")),
        "relative_path": str(row.get("relative_path", "")),
        "split": str(row.get("split", "")),
        "label": str(row.get("label", "")),
        "label_id": int(row["label_id"]),
        "patient_id": str(row.get("patient_id", "")),
        "group_id": str(row.get("group_id", "")),
        "filename": str(row.get("filename", "")),
        "cnn_prob_pneumonia": _safe_float(row.get("prob_pneumonia")),
        "cnn_pred": _safe_int(row.get("pred")),
        "cnn_error": _safe_int(row.get("error")),
        "predicted_label_by_concepts": str(result.get("predicted_label_by_concepts", "")),
        "uncertainty": str(result.get("uncertainty", "")),
        "visual_evidence": "; ".join(map(str, result.get("visual_evidence", [])))
        if isinstance(result.get("visual_evidence"), list)
        else str(result.get("visual_evidence", "")),
        "quality_flags": "; ".join(map(str, result.get("quality_flags", [])))
        if isinstance(result.get("quality_flags"), list)
        else str(result.get("quality_flags", "")),
        "explanation_for_report": str(result.get("explanation_for_report", result.get("raw_text", ""))),
    }
    for item in DEFAULT_CONCEPTS:
        name = item["name"]
        flat[f"score_{name}"] = _safe_float(scores.get(name))
    return flat


def _prompt_for_disk(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = json.loads(json.dumps(messages, ensure_ascii=False))
    for message in cleaned:
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "image_url":
                    item["image_url"]["url"] = "<base64 image omitted>"
    return cleaned


def score_concepts(
    client: LLMClient,
    rows: pd.DataFrame,
    concept_bank: dict[str, Any],
    out_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    csv_path = out_dir / "concept_scores.csv"
    if args.reuse_scores and csv_path.exists():
        return pd.read_csv(csv_path, encoding="utf-8-sig")

    raw_path = out_dir / "concept_scores.jsonl"
    records: list[dict[str, Any]] = []
    json_mode = not args.no_json_mode

    first_messages = _messages_for_score(
        rows.iloc[0],
        concept_bank,
        metadata_only=args.metadata_only,
        include_scoring_metadata=args.include_scoring_metadata,
    )
    (out_dir / "first_blind_scoring_prompt.json").write_text(
        json.dumps(_prompt_for_disk(first_messages), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with raw_path.open("w", encoding="utf-8") as raw_file:
        for i, row in rows.iterrows():
            try:
                result = _chat_json_with_fallback(
                    client,
                    _messages_for_score(
                        row,
                        concept_bank,
                        metadata_only=args.metadata_only,
                        include_scoring_metadata=args.include_scoring_metadata,
                    ),
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    json_mode=json_mode,
                )
            except LLMClientError as exc:
                result = {"sample_index": int(row["sample_index"]), "error": str(exc)}
            raw_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            record = _normalize_score(row, result)
            records.append(record)
            print(f"[concept] {i + 1}/{len(rows)} sample_index={row['sample_index']}")

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


def concept_feature_columns(df: pd.DataFrame) -> list[str]:
    return [f"score_{item['name']}" for item in DEFAULT_CONCEPTS if f"score_{item['name']}" in df.columns]


def _select_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.01, 0.99, 99):
        pred = (prob >= threshold).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold


def _metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else None,
        "auprc": float(average_precision_score(y_true, prob)) if len(np.unique(y_true)) > 1 else None,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _model_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=42),
            ),
        ]
    )


def _cross_validated_prob(X: pd.DataFrame, y: np.ndarray, model: Pipeline) -> np.ndarray:
    min_class = int(pd.Series(y).value_counts().min())
    if min_class >= 2 and len(y) >= 6:
        folds = min(5, min_class)
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]
    fitted = clone(model).fit(X, y)
    return fitted.predict_proba(X)[:, 1]


def _fit_coefficients(X: pd.DataFrame, y: np.ndarray, model: Pipeline) -> pd.DataFrame:
    fitted = clone(model).fit(X, y)
    coefs = fitted.named_steps["model"].coef_[0]
    return (
        pd.DataFrame({"feature": list(X.columns), "coefficient": coefs, "abs_coefficient": np.abs(coefs)})
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )


def run_models(scores: pd.DataFrame, out_dir: Path, cnn_threshold: float) -> dict[str, Any]:
    feature_cols = concept_feature_columns(scores)
    df = scores.copy()
    for col in feature_cols + ["cnn_prob_pneumonia"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=feature_cols + ["label_id"]).reset_index(drop=True)
    y = df["label_id"].astype(int).to_numpy()

    model = _model_pipeline()
    concept_X = df[feature_cols].astype(float)
    concept_prob = _cross_validated_prob(concept_X, y, model)
    concept_threshold = _select_threshold(y, concept_prob)
    concept_metrics = _metrics(y, concept_prob, concept_threshold)
    concept_coeffs = _fit_coefficients(concept_X, y, model)
    concept_coeffs.to_csv(out_dir / "concept_bottleneck_coefficients.csv", index=False, encoding="utf-8-sig")

    cnn_prob = pd.to_numeric(df["cnn_prob_pneumonia"], errors="coerce").fillna(0.5).to_numpy()
    cnn_metrics = _metrics(y, cnn_prob, cnn_threshold)

    fusion_cols = ["cnn_prob_pneumonia"] + feature_cols
    fusion_X = df[fusion_cols].astype(float)
    fusion_prob = _cross_validated_prob(fusion_X, y, model)
    fusion_threshold = _select_threshold(y, fusion_prob)
    fusion_metrics = _metrics(y, fusion_prob, fusion_threshold)
    fusion_coeffs = _fit_coefficients(fusion_X, y, model)
    fusion_coeffs.to_csv(out_dir / "fusion_coefficients.csv", index=False, encoding="utf-8-sig")

    prediction_df = df.copy()
    prediction_df["concept_prob_pneumonia_cv"] = concept_prob
    prediction_df["fusion_prob_pneumonia_cv"] = fusion_prob
    prediction_df["concept_pred_cv"] = (concept_prob >= concept_threshold).astype(int)
    prediction_df["fusion_pred_cv"] = (fusion_prob >= fusion_threshold).astype(int)
    prediction_df.to_csv(out_dir / "concept_model_predictions.csv", index=False, encoding="utf-8-sig")

    metrics = {
        "note": "Concept bottleneck and fusion metrics use stratified cross-validated probabilities on the scored pilot set. Concept scores are generated blind by default: the scoring prompt excludes labels, paths, CNN probabilities, and CNN error flags unless --include-scoring-metadata is used.",
        "cnn_only_on_scored_set": cnn_metrics,
        "concept_bottleneck_cv": concept_metrics,
        "cnn_vlm_fusion_cv": fusion_metrics,
        "feature_columns": feature_cols,
    }
    (out_dir / "concept_model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_model_summary(metrics, out_dir)
    make_visuals(df, concept_coeffs, fusion_coeffs, metrics, out_dir)
    write_conflicts(prediction_df, feature_cols, out_dir)
    return metrics


def make_visuals(
    df: pd.DataFrame,
    concept_coeffs: pd.DataFrame,
    fusion_coeffs: pd.DataFrame,
    metrics: dict[str, Any],
    out_dir: Path,
) -> None:
    label_map = {0: "NORMAL", 1: "PNEUMONIA"}
    feature_cols = concept_feature_columns(df)

    mean_scores = df.groupby("label_id")[feature_cols].mean(numeric_only=True)
    mean_scores.index = [label_map.get(int(idx), str(idx)) for idx in mean_scores.index]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(mean_scores.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=5)
    ax.set_yticks(range(len(mean_scores.index)))
    ax.set_yticklabels(mean_scores.index)
    ax.set_xticks(range(len(feature_cols)))
    ax.set_xticklabels([col.replace("score_", "") for col in feature_cols], rotation=35, ha="right")
    ax.set_title("VLM Concept Scores by True Label")
    for y_pos in range(mean_scores.shape[0]):
        for x_pos in range(mean_scores.shape[1]):
            ax.text(x_pos, y_pos, f"{mean_scores.iloc[y_pos, x_pos]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(im, ax=ax, label="Mean score")
    fig.tight_layout()
    fig.savefig(out_dir / "concept_score_heatmap.png", dpi=180)
    plt.close(fig)

    _barh(concept_coeffs, out_dir / "concept_importance.png", "Concept Bottleneck Coefficients")
    _barh(fusion_coeffs, out_dir / "fusion_importance.png", "CNN + VLM Fusion Coefficients")

    rows = []
    for name, item in metrics.items():
        if isinstance(item, dict) and "f1" in item:
            rows.append(
                {
                    "method": name,
                    "auc": item["auc"],
                    "f1": item["f1"],
                    "recall": item["recall"],
                    "specificity": item["specificity"],
                }
            )
    metric_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(metric_df))
    width = 0.2
    for offset, metric in enumerate(["auc", "f1", "recall", "specificity"]):
        values = metric_df[metric].astype(float).to_numpy()
        ax.bar(x + (offset - 1.5) * width, values, width=width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_df["method"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Scored-set Model Comparison")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=180)
    plt.close(fig)


def _barh(coeffs: pd.DataFrame, path: Path, title: str) -> None:
    plot_df = coeffs.sort_values("coefficient")
    colors = ["#3b82f6" if value >= 0 else "#ef4444" for value in plot_df["coefficient"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(plot_df["feature"], plot_df["coefficient"], color=colors)
    ax.axvline(0, color="#111827", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_model_summary(metrics: dict[str, Any], out_dir: Path) -> None:
    lines = ["# VLM Concept Modeling Summary", ""]
    lines.append(metrics["note"])
    lines.append("")
    lines.append("| Method | AUC | F1 | Recall | Specificity | Threshold |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    names = [
        ("cnn_only_on_scored_set", "Optimized ResNet18"),
        ("concept_bottleneck_cv", "VLM Concept Bottleneck"),
        ("cnn_vlm_fusion_cv", "CNN-VLM Fusion"),
    ]
    for key, label in names:
        item = metrics[key]
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    _fmt(item["auc"]),
                    _fmt(item["f1"]),
                    _fmt(item["recall"]),
                    _fmt(item["specificity"]),
                    _fmt(item["threshold"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Report Interpretation",
            "",
            "- The concept bottleneck converts multimodal concept scores into an interpretable classifier.",
            "- The fusion model tests whether LLM/VLM-derived semantic features add information beyond the CNN probability.",
            "- These pilot metrics are for the scored subset; use the full scored train/val/test set for final claims.",
        ]
    )
    (out_dir / "concept_model_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{float(value):.4f}"


def write_conflicts(df: pd.DataFrame, feature_cols: list[str], out_dir: Path) -> pd.DataFrame:
    score_cols = {col.replace("score_", ""): col for col in feature_cols}
    normal = pd.to_numeric(df[score_cols["normal_lung_field"]], errors="coerce").fillna(0)
    pathology_cols = [
        score_cols["pneumonia_pattern"],
        score_cols["focal_opacity"],
        score_cols["diffuse_infiltrate"],
        score_cols["consolidation"],
    ]
    pathology = df[pathology_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(0)
    artifact = pd.to_numeric(df[score_cols["low_quality_or_artifact"]], errors="coerce").fillna(0)
    cnn_prob = pd.to_numeric(df["cnn_prob_pneumonia"], errors="coerce").fillna(0.5)

    conflict_types: list[str] = []
    severity: list[float] = []
    for i in range(len(df)):
        types = []
        sev = 0.0
        if cnn_prob.iloc[i] >= 0.7 and normal.iloc[i] >= 3.5 and pathology.iloc[i] <= 1.5:
            types.append("cnn_high_pneumonia_but_vlm_normal")
            sev += 3.0
        if cnn_prob.iloc[i] <= 0.3 and pathology.iloc[i] >= 3.0:
            types.append("cnn_low_pneumonia_but_vlm_pathology")
            sev += 3.0
        if int(df.iloc[i].get("cnn_error", 0)) == 1:
            types.append("cnn_error")
            sev += 2.0
        if artifact.iloc[i] >= 3.0:
            types.append("quality_or_artifact_risk")
            sev += 1.0
        if abs(cnn_prob.iloc[i] - 0.34) <= 0.08:
            types.append("threshold_boundary")
            sev += 1.0
        if not types:
            types.append("no_major_conflict")
        conflict_types.append(";".join(types))
        severity.append(sev)

    out = df.copy()
    out["vlm_normal_score"] = normal
    out["vlm_pathology_mean_score"] = pathology
    out["vlm_artifact_score"] = artifact
    out["semantic_conflict_type"] = conflict_types
    out["conflict_severity"] = severity
    out = out.sort_values(["conflict_severity", "sample_index"], ascending=[False, True])
    out.to_csv(out_dir / "semantic_conflict_cases.csv", index=False, encoding="utf-8-sig")

    counts = (
        out.assign(semantic_conflict_type=out["semantic_conflict_type"].str.split(";"))
        .explode("semantic_conflict_type")
        .groupby("semantic_conflict_type")
        .size()
        .sort_values(ascending=False)
        .reset_index(name="count")
    )
    counts.to_csv(out_dir / "semantic_conflict_counts.csv", index=False, encoding="utf-8-sig")
    return out


def run_audit(
    client: LLMClient,
    out_dir: Path,
    args: argparse.Namespace,
) -> None:
    conflict_path = out_dir / "semantic_conflict_cases.csv"
    if args.skip_audit or args.max_audit_cases <= 0 or not conflict_path.exists():
        return
    conflicts = pd.read_csv(conflict_path, encoding="utf-8-sig")
    conflicts = conflicts[conflicts["semantic_conflict_type"] != "no_major_conflict"].head(args.max_audit_cases)
    if conflicts.empty:
        return

    raw_path = out_dir / "llm_conflict_audit.jsonl"
    records: list[dict[str, Any]] = []
    json_mode = not args.no_json_mode
    with raw_path.open("w", encoding="utf-8") as raw_file:
        for i, row in conflicts.iterrows():
            result = _audit_one(client, row, args, json_mode=json_mode)
            raw_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            flat = {
                "sample_index": int(row["sample_index"]),
                "relative_path": str(row.get("relative_path", "")),
                "label": str(row.get("label", "")),
                "cnn_prob_pneumonia": _safe_float(row.get("cnn_prob_pneumonia")),
                "semantic_conflict_type": str(row.get("semantic_conflict_type", "")),
                "audit_conflict_type": str(result.get("audit_conflict_type", "")),
                "possible_reason": str(result.get("possible_reason", "")),
                "evidence": "; ".join(map(str, result.get("evidence", [])))
                if isinstance(result.get("evidence"), list)
                else str(result.get("evidence", "")),
                "suggested_model_action": str(result.get("suggested_model_action", "")),
                "needs_manual_review": str(result.get("needs_manual_review", "")),
            }
            records.append(flat)
            print(f"[audit] {len(records)}/{len(conflicts)} sample_index={row['sample_index']}")

    audit_df = pd.DataFrame(records)
    audit_df.to_csv(out_dir / "llm_conflict_audit.csv", index=False, encoding="utf-8-sig")
    lines = ["# LLM Semantic Conflict Audit", ""]
    for _, row in audit_df.iterrows():
        lines.extend(
            [
                f"## sample_index={row['sample_index']}",
                "",
                f"- label: `{row['label']}`",
                f"- cnn_prob_pneumonia: `{row['cnn_prob_pneumonia']}`",
                f"- conflict: `{row['semantic_conflict_type']}`",
                f"- audit type: `{row['audit_conflict_type']}`",
                f"- possible reason: {row['possible_reason']}",
                f"- evidence: {row['evidence']}",
                f"- suggested action: {row['suggested_model_action']}",
                f"- needs manual review: `{row['needs_manual_review']}`",
                "",
            ]
        )
    (out_dir / "llm_conflict_audit.md").write_text("\n".join(lines), encoding="utf-8")


def _audit_one(client: LLMClient, row: pd.Series, args: argparse.Namespace, *, json_mode: bool) -> dict[str, Any]:
    payload = {
        "sample_index": int(row["sample_index"]),
        "relative_path": str(row.get("relative_path", "")),
        "label_for_research": str(row.get("label", "")),
        "cnn_prob_pneumonia": _safe_float(row.get("cnn_prob_pneumonia")),
        "cnn_error": _safe_int(row.get("cnn_error")),
        "semantic_conflict_type": str(row.get("semantic_conflict_type", "")),
        "concept_scores": {
            item["name"]: _safe_float(row.get(f"score_{item['name']}")) for item in DEFAULT_CONCEPTS
        },
        "required_output": {
            "audit_conflict_type": "string",
            "possible_reason": "string",
            "evidence": ["string"],
            "suggested_model_action": "string",
            "needs_manual_review": True,
        },
    }
    prompt = (
        "Audit this model disagreement case for a chest-X-ray data-mining project. "
        "Do not make a clinical diagnosis. Focus on model behavior, concept conflict, "
        "possible artifact/confounder, and next modeling action. Return JSON only.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    if args.metadata_only:
        content: Any = prompt
    else:
        content = [{"type": "text", "text": prompt}, image_content_item(Path(str(row["path"])), detail="low")]
    messages = [
        {"role": "system", "content": "You audit AI model behavior for research, not patient care."},
        {"role": "user", "content": content},
    ]
    try:
        result = _chat_json_with_fallback(
            client,
            messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            json_mode=json_mode,
        )
    except LLMClientError as exc:
        result = {"error": str(exc)}
    return result if isinstance(result, dict) else {"raw_text": str(result)}


def main() -> None:
    args = parse_args()
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    client = LLMClient.from_env(ROOT / ".env")
    json_mode = not args.no_json_mode
    concept_bank = build_concept_bank(
        client,
        out_dir,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        json_mode=json_mode,
    )

    rows = _load_manifest_and_predictions(args)
    selected = select_rows(rows, args.max_images)
    selected.to_csv(out_dir / "selected_samples.csv", index=False, encoding="utf-8-sig")
    scores = score_concepts(client, selected, concept_bank, out_dir, args)
    run_models(scores, out_dir, cnn_threshold=args.cnn_threshold)
    run_audit(client, out_dir, args)
    print(f"[Done] VLM concept pipeline outputs written: {out_dir}")


if __name__ == "__main__":
    main()
