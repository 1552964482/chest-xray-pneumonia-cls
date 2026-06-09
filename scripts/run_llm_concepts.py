from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chest_xray_cls.llm_client import LLMClient, LLMClientError, image_content_item, parse_json_content  # noqa: E402


CONCEPTS: dict[str, str] = {
    "normal_lung_field": "双肺野整体清晰、无明显异常阴影的程度",
    "pneumonia_pattern": "与肺炎相关影像模式的整体可疑程度",
    "focal_opacity": "局灶性高密度阴影或片状阴影的程度",
    "diffuse_infiltrate": "弥漫性浸润/纹理增粗模式的程度",
    "consolidation": "实变样表现的程度",
    "low_quality_or_artifact": "曝光、体位、遮挡、伪影等质量问题的程度",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use a multimodal large model to score interpretable chest-X-ray concepts."
    )
    parser.add_argument("--manifest", type=str, default="protocols/patient_v1/manifest_test.csv")
    parser.add_argument(
        "--case-review-csv",
        type=str,
        default="outputs/protocol_v1/main_resnet18/case_review/error_cases_selected.csv",
    )
    parser.add_argument("--sample-mode", choices=["errors", "test", "all"], default="errors")
    parser.add_argument("--output-dir", type=str, default="outputs/llm_concepts")
    parser.add_argument("--max-images", type=int, default=12, help="0 means process all selected rows.")
    parser.add_argument("--metadata-only", action="store_true", help="Do not send image data to the API.")
    parser.add_argument("--dry-run", action="store_true", help="Write the first prompt without calling the API.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--no-json-mode", action="store_true", help="Disable OpenAI response_format=json_object.")
    return parser.parse_args()


def _clean(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return round(value, 6)
    return value


def _load_rows(args: argparse.Namespace) -> pd.DataFrame:
    if args.sample_mode == "errors":
        path = Path(args.case_review_csv)
        if not path.exists():
            raise FileNotFoundError(f"Missing case-review CSV: {path}")
        rows = pd.read_csv(path, encoding="utf-8-sig")
    else:
        path = Path(args.manifest)
        if not path.exists():
            raise FileNotFoundError(f"Missing manifest CSV: {path}")
        rows = pd.read_csv(path, encoding="utf-8-sig")
        rows.insert(0, "sample_index", range(len(rows)))
        rows["type_selected"] = ""
        rows["prob_pneumonia"] = ""

    rows = rows.copy().reset_index(drop=True)
    if "filename" not in rows.columns:
        rows["filename"] = rows["path"].map(lambda p: Path(str(p)).name)
    if "type_selected" not in rows.columns:
        rows["type_selected"] = ""
    if "prob_pneumonia" not in rows.columns:
        rows["prob_pneumonia"] = ""

    if args.sample_mode == "errors":
        fp = rows[rows["type_selected"] == "FP"].sort_values(
            ["prob_pneumonia", "sample_index"], ascending=[False, True]
        )
        fn = rows[rows["type_selected"] == "FN"].sort_values(
            ["prob_pneumonia", "sample_index"], ascending=[True, True]
        )
        rows = pd.concat([fp, fn], ignore_index=True).drop_duplicates("sample_index")
    elif args.sample_mode == "test":
        per_label = max(1, math.ceil(max(args.max_images, 2) / 2)) if args.max_images else None
        if per_label:
            rows = (
                rows.sort_values(["label", "sample_index"])
                .groupby("label", group_keys=False)
                .head(per_label)
                .reset_index(drop=True)
            )

    if args.max_images > 0:
        rows = rows.head(args.max_images)
    return rows.reset_index(drop=True)


def _row_payload(row: pd.Series) -> dict[str, Any]:
    return {
        "sample_index": int(row["sample_index"]),
        "filename": str(row.get("filename", "")),
        "relative_path": str(row.get("relative_path", "")),
        "true_label": str(row.get("label", "")),
        "true_label_id": int(row["label_id"]) if str(row.get("label_id", "")).strip() != "" else "",
        "model_error_type": str(row.get("type_selected", "")),
        "model_prob_pneumonia": _clean(row.get("prob_pneumonia", "")),
        "patient_or_group_id": str(row.get("group_id", row.get("patient_id", ""))),
    }


def _build_prompt(row: pd.Series, metadata_only: bool) -> str:
    payload = _row_payload(row)
    concepts = [{"name": name, "meaning": meaning, "score_range": "0-5"} for name, meaning in CONCEPTS.items()]
    mode_note = (
        "本次不发送图片。你只能生成元数据层面的占位分析，不得声称观察到了影像征象。"
        if metadata_only
        else "本次会发送一张胸片图片。请基于图片进行概念打分，但输出只用于课程数据挖掘实验，不作为临床诊断。"
    )
    request = {
        "mode_note": mode_note,
        "sample_metadata": payload,
        "concepts": concepts,
    }
    return (
        "你是医学影像多模态数据挖掘助手。请为胸部 X 光图片生成可解释医学概念分数。\n"
        "要求：\n"
        "1. 每个概念分数为 0 到 5，0 表示未见明显支持，5 表示高度支持。\n"
        "2. 不输出临床诊断，只输出用于模型解释和知识发现的概念证据。\n"
        "3. 如果图片质量或视野限制明显，要提高 low_quality_or_artifact 分数并说明。\n"
        "4. 输出必须是 JSON，不要输出 Markdown；根 JSON 必须是 object，不能是 array。\n"
        "JSON schema:\n"
        "{\n"
        '  "sample_index": 1,\n'
        '  "concept_scores": {"normal_lung_field": 0, "pneumonia_pattern": 0, "focal_opacity": 0, "diffuse_infiltrate": 0, "consolidation": 0, "low_quality_or_artifact": 0},\n'
        '  "predicted_label_by_concepts": "NORMAL|PNEUMONIA|UNCERTAIN",\n'
        '  "visual_evidence": ["..."],\n'
        '  "uncertainty": "low|medium|high",\n'
        '  "quality_flags": ["..."],\n'
        '  "explanation_for_report": "..."\n'
        "}\n\n"
        f"输入数据：\n{json.dumps(request, ensure_ascii=False, indent=2)}"
    )


def _messages_for_row(row: pd.Series, metadata_only: bool) -> list[dict[str, Any]]:
    prompt = _build_prompt(row, metadata_only=metadata_only)
    system = "你是谨慎的医学影像数据挖掘助手。不要给出临床诊断。"
    if metadata_only:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

    image_path = Path(str(row["path"]))
    content = [
        {"type": "text", "text": prompt},
        image_content_item(image_path, detail="low"),
    ]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]


def _prompt_for_disk(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = json.loads(json.dumps(messages, ensure_ascii=False))
    for message in cleaned:
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "image_url":
                    item["image_url"]["url"] = "<base64 image omitted>"
    return cleaned


def _flatten_result(row: pd.Series, result: dict[str, Any]) -> dict[str, Any]:
    scores = result.get("concept_scores", {}) if isinstance(result, dict) else {}
    flat = _row_payload(row)
    flat["predicted_label_by_concepts"] = result.get("predicted_label_by_concepts", "")
    flat["uncertainty"] = result.get("uncertainty", "")
    flat["visual_evidence"] = "; ".join(result.get("visual_evidence", []))
    flat["quality_flags"] = "; ".join(result.get("quality_flags", []))
    flat["explanation_for_report"] = result.get("explanation_for_report", "")
    for concept in CONCEPTS:
        flat[f"score_{concept}"] = scores.get(concept, "")
    return flat


def _normalize_result(row: pd.Series, result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        if len(result) == 1 and isinstance(result[0], dict):
            return result[0]
        if all(isinstance(item, str) for item in result):
            return {
                "sample_index": int(row["sample_index"]),
                "concept_scores": {name: "" for name in CONCEPTS},
                "predicted_label_by_concepts": "UNCERTAIN",
                "visual_evidence": result,
                "uncertainty": "high",
                "quality_flags": [],
                "explanation_for_report": "模型返回了 JSON 数组，脚本已将文本项保存为 visual_evidence。",
            }
    return {
        "sample_index": int(row["sample_index"]),
        "concept_scores": {name: "" for name in CONCEPTS},
        "predicted_label_by_concepts": "UNCERTAIN",
        "visual_evidence": [str(result)],
        "uncertainty": "high",
        "quality_flags": [],
        "explanation_for_report": "模型返回了非标准 JSON 结构，脚本已降级保存。",
    }


def _call_llm_result(
    client: LLMClient,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    timeout: int,
    json_mode: bool,
) -> Any:
    text = client.chat_text(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        json_mode=json_mode,
    )
    try:
        return parse_json_content(text)
    except LLMClientError:
        return text


def _write_summary(flat_rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not flat_rows:
        (out_dir / "llm_concept_summary.md").write_text("# LLM Concept Summary\n\n- No successful rows.\n", encoding="utf-8")
        return

    df = pd.DataFrame(flat_rows)
    score_cols = [f"score_{name}" for name in CONCEPTS]
    for col in score_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    lines = ["# LLM Concept Summary", ""]
    lines.append(f"- processed samples: `{len(df)}`")
    lines.append("")

    for group_col in ["true_label", "model_error_type", "predicted_label_by_concepts"]:
        if group_col not in df.columns or df[group_col].replace("", pd.NA).dropna().empty:
            continue
        grouped = df.groupby(group_col)[score_cols].mean(numeric_only=True).round(3)
        lines.extend([f"## Mean Concept Scores by {group_col}", ""])
        columns = [group_col] + list(grouped.columns)
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join(["---"] * len(columns)) + "|")
        for index_value, values in grouped.iterrows():
            row_values = [str(index_value)] + [str(values[col]) for col in grouped.columns]
            lines.append("| " + " | ".join(row_values) + " |")
        lines.append("")

    lines.extend(["## Report Use", ""])
    lines.append("- These scores provide an interpretable concept layer between raw images and the final NORMAL/PNEUMONIA classifier.")
    lines.append("- Compare FP/FN concept profiles to explain which visual concepts may confuse the supervised CNN.")
    lines.append("- Treat all concept outputs as auxiliary model evidence, not clinical labels.")
    (out_dir / "llm_concept_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(args)
    if rows.empty:
        raise RuntimeError("No rows selected for concept scoring.")

    first_messages = _messages_for_row(rows.iloc[0], metadata_only=args.metadata_only)
    (out_dir / "llm_concept_first_prompt.json").write_text(
        json.dumps(_prompt_for_disk(first_messages), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.dry_run:
        print(f"[Dry run] first prompt written: {out_dir / 'llm_concept_first_prompt.json'}")
        return

    client = LLMClient.from_env(ROOT / ".env")
    json_mode = not args.no_json_mode
    raw_path = out_dir / "llm_concept_scores.jsonl"
    flat_rows: list[dict[str, Any]] = []

    with raw_path.open("w", encoding="utf-8") as raw_file:
        for i, row in rows.iterrows():
            messages = _messages_for_row(row, metadata_only=args.metadata_only)
            try:
                result = _call_llm_result(
                    client,
                    messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    json_mode=json_mode,
                )
            except LLMClientError as exc:
                if json_mode and "response_format" in str(exc):
                    result = _call_llm_result(
                        client,
                        messages,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                        json_mode=False,
                    )
                else:
                    result = {
                        "sample_index": int(row["sample_index"]),
                        "error": str(exc),
                    }

            if not (isinstance(result, dict) and "error" in result):
                result = _normalize_result(row, result)
            raw_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            if isinstance(result, dict) and "error" not in result:
                flat_rows.append(_flatten_result(row, result))
            print(f"[{i + 1}/{len(rows)}] sample_index={row['sample_index']}")

    csv_path = out_dir / "llm_concept_scores.csv"
    if flat_rows:
        pd.DataFrame(flat_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    else:
        columns = list(_row_payload(rows.iloc[0]).keys()) + [
            "predicted_label_by_concepts",
            "uncertainty",
            "visual_evidence",
            "quality_flags",
            "explanation_for_report",
        ] + [f"score_{name}" for name in CONCEPTS]
        pd.DataFrame(columns=columns).to_csv(csv_path, index=False, encoding="utf-8-sig")
    _write_summary(flat_rows, out_dir)
    print(f"[Done] LLM concept outputs written: {out_dir}")


if __name__ == "__main__":
    main()
