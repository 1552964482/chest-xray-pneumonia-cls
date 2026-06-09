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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use the configured large-model API to turn model errors into a case-level knowledge report."
    )
    parser.add_argument("--run-dir", type=str, default="outputs/protocol_v1/main_resnet18")
    parser.add_argument("--case-review-dir", type=str, default="outputs/protocol_v1/main_resnet18/case_review")
    parser.add_argument("--output-dir", type=str, default="outputs/llm_case_review")
    parser.add_argument("--max-cases", type=int, default=12)
    parser.add_argument("--include-images", action="store_true", help="Send Grad-CAM PNGs to a multimodal model.")
    parser.add_argument("--dry-run", action="store_true", help="Write the prompt without calling the API.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=3000)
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


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _select_cases(errors: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    if errors.empty:
        return errors

    errors = errors.copy()
    errors["gradcam_file"] = errors.get("gradcam_file", "").fillna("").astype(str)
    errors["type_selected"] = errors["type_selected"].astype(str)

    ranked_parts = []
    with_gradcam = errors[errors["gradcam_file"] != ""]
    if not with_gradcam.empty:
        ranked_parts.append(with_gradcam)

    fp = errors[errors["type_selected"] == "FP"].sort_values(
        ["prob_pneumonia", "sample_index"], ascending=[False, True]
    )
    fn = errors[errors["type_selected"] == "FN"].sort_values(
        ["prob_pneumonia", "sample_index"], ascending=[True, True]
    )
    ranked_parts.extend([fp, fn, errors.sort_values("sample_index")])

    selected: list[pd.Series] = []
    seen: set[int] = set()
    for part in ranked_parts:
        for _, row in part.iterrows():
            sample_index = int(row["sample_index"])
            if sample_index in seen:
                continue
            selected.append(row)
            seen.add(sample_index)
            if len(selected) >= max_cases:
                return pd.DataFrame(selected)
    return pd.DataFrame(selected)


def _case_records(selected: pd.DataFrame, run_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    gradcam_dir = run_dir / "gradcam"
    for _, row in selected.iterrows():
        gradcam_file = str(_clean(row.get("gradcam_file", "")))
        gradcam_path = gradcam_dir / gradcam_file if gradcam_file else None
        records.append(
            {
                "sample_index": int(row["sample_index"]),
                "true_label": str(row["label"]),
                "true_label_id": int(row["label_id"]),
                "selected_error_type": str(row["type_selected"]),
                "default_threshold_type": str(row.get("type_default", "")),
                "prob_pneumonia": _clean(float(row["prob_pneumonia"])),
                "distance_to_selected_threshold": _clean(row.get("distance_to_selected_threshold", "")),
                "distance_to_default_threshold": _clean(row.get("distance_to_default_threshold", "")),
                "group_id": str(row.get("group_id", "")),
                "patient_id": str(row.get("patient_id", "")),
                "filename": str(row.get("filename", "")),
                "relative_path": str(row.get("relative_path", "")),
                "source_split": str(row.get("source_split", "")),
                "gradcam_file": gradcam_file,
                "gradcam_path": str(gradcam_path) if gradcam_path and gradcam_path.exists() else "",
            }
        )
    return records


def _build_prompt(
    *,
    summary: dict[str, Any],
    threshold_metrics: dict[str, Any],
    error_analysis: dict[str, Any],
    case_records: list[dict[str, Any]],
    include_images: bool,
) -> str:
    mode_note = (
        "本次请求附带 Grad-CAM 图片。可以谨慎结合图片中的模型关注区域进行归因，但不能声称作出了临床诊断。"
        if include_images
        else "本次请求不附带图片，只能基于模型输出、阈值、病例索引和已有错误分析文本归因；不得编造具体影像征象。"
    )
    payload = {
        "task": "胸片肺炎分类模型的病例级错误知识发现",
        "mode_note": mode_note,
        "case_level_summary": summary,
        "threshold_metrics": threshold_metrics,
        "existing_error_analysis": error_analysis,
        "selected_cases": case_records,
    }
    return (
        "你是医学影像数据挖掘项目的研究助理。请根据下面的模型结果，生成可用于课程汇报的错误归因知识库。\n"
        "要求：\n"
        "1. 只分析模型错误和数据挖掘现象，不给真实患者临床诊断。\n"
        "2. 区分 FP 与 FN 的可能机制。\n"
        "3. 明确哪些结论来自元数据/阈值，哪些结论需要人工复核。\n"
        "4. 输出必须是 JSON，不要输出 Markdown；根 JSON 必须是 object，不能是 array。\n"
        "JSON schema:\n"
        "{\n"
        '  "executive_summary": ["..."],\n'
        '  "threshold_insight": "...",\n'
        '  "error_taxonomy": [\n'
        '    {"category": "...", "applies_to": ["FP"], "evidence": "...", "case_indices": [1, 2], "presentation_message": "..."}\n'
        "  ],\n"
        '  "case_reviews": [\n'
        '    {"sample_index": 1, "error_type": "FP", "likely_causes": ["..."], "evidence_from_metadata": "...", "needs_human_review": true, "confidence": "low|medium|high"}\n'
        "  ],\n"
        '  "presentation_bullets": ["..."],\n'
        '  "limitations": ["..."]\n'
        "}\n\n"
        f"输入数据：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _build_messages(prompt: str, case_records: list[dict[str, Any]], include_images: bool) -> list[dict[str, Any]]:
    system = (
        "你是严谨的医学影像数据挖掘助教。你帮助总结算法错误模式，但不提供医疗诊断。"
    )
    if not include_images:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for case in case_records:
        gradcam_path = case.get("gradcam_path")
        if not gradcam_path:
            continue
        path = Path(str(gradcam_path))
        if not path.exists():
            continue
        content.append(
            {
                "type": "text",
                "text": (
                    f"Grad-CAM image for sample_index={case['sample_index']}, "
                    f"error_type={case['selected_error_type']}, filename={case['filename']}"
                ),
            }
        )
        content.append(image_content_item(path, detail="low"))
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


def _write_markdown(report: dict[str, Any], out_path: Path) -> None:
    lines = ["# 大模型病例级错误归因", ""]
    lines.append("## 总体结论")
    lines.append("")
    for item in report.get("executive_summary", []):
        lines.append(f"- {item}")
    lines.extend(["", "## 阈值影响", "", str(report.get("threshold_insight", "")), ""])

    lines.extend(["## 错误类型知识库", ""])
    taxonomy = report.get("error_taxonomy", [])
    if taxonomy:
        lines.append("| category | applies_to | evidence | case_indices |")
        lines.append("|---|---|---|---|")
        for item in taxonomy:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(item.get("category", "")),
                        ", ".join(item.get("applies_to", [])),
                        str(item.get("evidence", "")),
                        ", ".join(map(str, item.get("case_indices", []))),
                    ]
                )
                + " |"
            )
    else:
        lines.append("- No taxonomy returned.")

    lines.extend(["", "## 病例归因", ""])
    cases = report.get("case_reviews", [])
    if cases:
        lines.append("| sample_index | error_type | likely_causes | confidence | human_review |")
        lines.append("|---|---|---|---|---|")
        for item in cases:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(item.get("sample_index", "")),
                        str(item.get("error_type", "")),
                        "; ".join(item.get("likely_causes", [])),
                        str(item.get("confidence", "")),
                        str(item.get("needs_human_review", "")),
                    ]
                )
                + " |"
            )
    else:
        lines.append("- No case reviews returned.")

    lines.extend(["", "## 汇报可用表述", ""])
    for item in report.get("presentation_bullets", []):
        lines.append(f"- {item}")

    lines.extend(["", "## 局限性", ""])
    for item in report.get("limitations", []):
        lines.append(f"- {item}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _normalize_report(report: Any) -> dict[str, Any]:
    if isinstance(report, dict):
        return report
    if isinstance(report, list):
        if len(report) == 1 and isinstance(report[0], dict):
            return report[0]
        if all(isinstance(item, str) for item in report):
            return {
                "executive_summary": report,
                "threshold_insight": "",
                "error_taxonomy": [],
                "case_reviews": [],
                "presentation_bullets": report,
                "limitations": ["模型未严格遵循结构化 schema，本报告由 JSON 数组自动规范化生成。"],
            }
        if all(isinstance(item, dict) for item in report):
            return {
                "executive_summary": [],
                "threshold_insight": "",
                "error_taxonomy": [],
                "case_reviews": report,
                "presentation_bullets": [],
                "limitations": ["模型返回了 JSON 数组，脚本将其解释为病例级记录列表。"],
            }
    return {
        "executive_summary": [str(report)],
        "threshold_insight": "",
        "error_taxonomy": [],
        "case_reviews": [],
        "presentation_bullets": [],
        "limitations": ["模型返回了非标准 JSON 结构，脚本已降级保存。"],
    }


def _call_llm_report(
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


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    case_review_dir = Path(args.case_review_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    errors_path = case_review_dir / "error_cases_selected.csv"
    if not errors_path.exists():
        raise FileNotFoundError(f"Missing case-review CSV: {errors_path}")

    errors = pd.read_csv(errors_path, encoding="utf-8-sig")
    selected = _select_cases(errors, max_cases=args.max_cases)
    case_records = _case_records(selected, run_dir=run_dir)

    prompt = _build_prompt(
        summary=_read_json(case_review_dir / "case_level_error_summary.json"),
        threshold_metrics=_read_json(run_dir / "threshold_metrics.json"),
        error_analysis=_read_json(run_dir / "error_analysis.json"),
        case_records=case_records,
        include_images=args.include_images,
    )
    messages = _build_messages(prompt, case_records=case_records, include_images=args.include_images)

    (out_dir / "llm_case_review_prompt.json").write_text(
        json.dumps(_prompt_for_disk(messages), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.dry_run:
        print(f"[Dry run] prompt written: {out_dir / 'llm_case_review_prompt.json'}")
        return

    client = LLMClient.from_env(ROOT / ".env")
    json_mode = not args.no_json_mode
    try:
        report = _call_llm_report(
            client,
            messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            json_mode=json_mode,
        )
    except LLMClientError as exc:
        if json_mode and "response_format" in str(exc):
            report = _call_llm_report(
                client,
                messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                json_mode=False,
            )
        else:
            raise

    report = _normalize_report(report)

    (out_dir / "llm_case_review.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_markdown(report, out_dir / "llm_case_review.md")
    print(f"[Done] LLM case review written: {out_dir}")


if __name__ == "__main__":
    main()
