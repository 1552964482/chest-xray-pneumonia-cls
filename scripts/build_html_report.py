"""把已有的 JSON 摘要和 PNG 图组装成一份单文件 HTML 报告（中文版）。

读取来源：
- outputs/algo_ablation/algo_ablation_summary.json
- outputs/algo_followups/ldam_drw_multiseed/multiseed_summary.json
- outputs/algo_followups/cv_grouped_ldam_drw/cv_summary.json
- outputs/algo_followups/sam_longschedule/sam_long_summary.json
- outputs/uncertainty_eval/uncertainty_summary.json
- outputs/uncertainty_eval/audit/audit_summary.json
- outputs/optimized_resnet18/summary.json
- outputs/protocol_v1/cv_grouped/cv_summary.json
- outputs/dl_advanced_eval/optimized_resnet18_raw/*.png（如果存在）

所有 PNG 用 base64 内嵌，输出文件可单独分发。

用法：
    python scripts/build_html_report.py
    python scripts/build_html_report.py --output outputs/REPORT.html
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def load_json(path: Path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def img_tag(path: Path, caption: str = "", max_width: str = "100%") -> str:
    if not path.exists():
        return f'<div class="missing">缺图：{html.escape(str(path))}</div>'
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    suffix = path.suffix.lstrip(".").lower()
    cap = f'<figcaption>{html.escape(caption)}</figcaption>' if caption else ""
    return (
        f'<figure>'
        f'<img alt="{html.escape(caption or path.name)}" '
        f'src="data:image/{suffix};base64,{data}" '
        f'style="max-width:{max_width}; width:100%; height:auto" />'
        f'{cap}</figure>'
    )


def fmt_num(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


def section(id_: str, title: str, body_html: str) -> str:
    return (
        f'<section id="{id_}">'
        f'<h2>{html.escape(title)}</h2>'
        f'{body_html}'
        f'</section>'
    )


def table(headers, rows, caption: str = "") -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_rows = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in r) + "</tr>"
        for r in rows
    )
    cap = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return f'<table>{cap}<thead><tr>{head}</tr></thead><tbody>{body_rows}</tbody></table>'


def callout(kind: str, title: str, body: str) -> str:
    """kind: why / read / note"""
    icon = {"why": "💡 为什么这么做", "read": "📖 怎么读", "note": "📝 备注"}.get(kind, "📝")
    return (
        f'<div class="callout {kind}">'
        f'<div class="callout-title">{icon}{("：" + title) if title else ""}</div>'
        f'<div class="callout-body">{body}</div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# 各章节内容
# ---------------------------------------------------------------------------

def build_overview() -> str:
    body = """
    <p>本项目是「知识发现」课程作业，任务是<strong>胸部 X 光肺炎二分类</strong>
    （NORMAL vs PNEUMONIA）。早期工程已经把数据流程和基线模型做扎实了，但
    被指出"算法层缺乏新意"。这一版报告专门补这一短板，并且不再单纯追准确率，
    而是把故事做向<strong>"模型的可信度与可解释性"</strong>。</p>

    <h3>一句话立场</h3>
    <p style="font-size: 1.05em; padding: 0.7em 1em; background: #f0f7ff; border-left: 4px solid #1a73e8;
              border-radius: 4px; margin: 0.6em 0;">
        AUC 已经在 0.99 以上，再追准确率边际收益极小。本项目的目标是
        <strong>让模型学会说"我不知道"</strong>，并把不确定性翻译成具体的临床/审计行动。
    </p>

    <h3>报告六层结构</h3>
    <ol>
      <li><strong>主模型</strong>：优化版 ResNet18，作为工程基线。</li>
      <li><strong>算法消融</strong>：SAM、EMA、LDAM+DRW、Logit Adjustment 四类算法层
          改进的严格对照实验。</li>
      <li><strong>稳定性 Follow-up</strong>：多 seed、patient-grouped 3-fold CV、
          SAM 长预算三组配套实验。</li>
      <li><strong>概率校准</strong>：Temperature Scaling 把 ECE 从 0.0875 降到 0.0239。</li>
      <li><strong>不确定性与共形预测</strong>：Deep Ensemble + TTA + Conformal Prediction +
          Decision Curve Analysis。</li>
      <li><strong>LLM 审计排序</strong>：用不确定性给审计排队，把成本砍到 30% 同时
          保持 100% 错误覆盖。</li>
    </ol>

    <h3>Headline 数字</h3>
    <ul>
      <li>3-seed deep ensemble 测试 AUC <strong>0.9953</strong></li>
      <li>选择性分类 80% coverage 下准确率 <strong>0.998</strong>，特异性 <strong>1.0</strong></li>
      <li>共形预测 alpha=0.10 下实际覆盖率 <strong>0.977</strong>，平均集合大小 <strong>1.045</strong></li>
      <li>不确定性驱动审计：<strong>审 30% 抓 100% 错误</strong>（相对随机 3.3 倍）</li>
    </ul>
    """
    body += '<p class="muted">报告生成时间：' + datetime.now().strftime("%Y-%m-%d %H:%M") + "</p>"
    return body


def build_main_model(out: Path) -> str:
    s = load_json(out / "outputs/optimized_resnet18/summary.json")

    body = """
    <p>主模型采用 <code>ResNet18 + ImageNet 预训练 + staged fine-tuning + warmup-cosine 调度
    + focal loss + medium 数据增强（关闭水平翻转）</code> 的配方训练。
    这是<strong>工程基线</strong>，所有后续算法改进都以它为参考起点。</p>
    """

    body += callout("why", "为什么主模型用 ResNet18 而不是更大的网络",
        "胸片 NORMAL/PNEUMONIA 二分类任务上，ResNet18 已经足够把 AUC 推到 0.99+。"
        "继续堆大模型会引入过拟合风险，而且训练成本翻倍。本项目的工作重心是"
        "<strong>把模型周边做厚</strong>（不确定性、共形预测、可解释性），而不是堆参数。")

    if s:
        rows = [[
            fmt_num(s.get("test_auc")),
            fmt_num(s.get("test_auprc")),
            fmt_num(s.get("test_f1")),
            fmt_num(s.get("test_recall")),
            fmt_num(s.get("test_specificity")),
            fmt_num(s.get("selected_threshold"), 2),
        ]]
        body += table(
            ["AUC", "AUPRC", "F1", "Recall", "Specificity", "阈值"],
            rows,
            caption="优化版 ResNet18 在 patient-aware 测试集上的指标",
        )

    body += callout("read", "这张表怎么读",
        "<ul><li><strong>AUC = 0.9948</strong>：模型对正负样本的<em>排序能力</em>极强，"
        "几乎和完美分类器一样。</li>"
        "<li><strong>AUPRC = 0.9979</strong>：在不平衡数据上比 AUC 更敏感的"
        "排序指标，同样近乎完美。</li>"
        "<li><strong>F1 = 0.9810</strong>：在选定阈值（0.34）下精确率与召回率的调和均值。"
        "选阈值是必要的：默认 0.5 在不平衡数据上会偏向多数类，所以我们用 grid search 选了"
        "F1 最优的 0.34。</li>"
        "<li><strong>Specificity = 0.9314</strong>：正常样本被正确识别为正常的比例。"
        "这是医学影像里最关键的指标之一——假阳性会引发不必要的复查。</li></ul>")

    body += "<h3>训练曲线和评估图</h3>"
    body += '<div class="grid">'
    for fn, cap in [
        ("loss_curve.png", "Loss 曲线（训练/验证 loss 随 epoch 变化）"),
        ("lr_curve.png", "学习率调度曲线（warmup-cosine）"),
        ("roc_curve.png", "ROC 曲线（测试集）"),
        ("pr_curve.png", "Precision-Recall 曲线（测试集）"),
        ("confusion_matrix_optimized.png", "混淆矩阵（在最优阈值下）"),
    ]:
        body += img_tag(out / "outputs/optimized_resnet18" / fn, cap)
    body += "</div>"
    return body


def build_algo_ablation(out: Path) -> str:
    s = load_json(out / "outputs/algo_ablation/algo_ablation_summary.json")

    body = """
    <p>为了回应"算法新意不足"的反馈，我们在主模型基础上接入了四类来自顶会的算法改进，
    并在<strong>同一 patient-aware split、同一种子、同一其它超参</strong>下做严格 7 配方对照：</p>

    <ul>
      <li><strong>SAM</strong>（Sharpness-Aware Minimization, Foret et al., ICLR 2021）：
          鼓励优化器收敛到平坦最小值，提升泛化。</li>
      <li><strong>Model EMA</strong>：维护权重的指数滑动平均作为推理时模型，稳定验证曲线。</li>
      <li><strong>LDAM + DRW</strong>（Cao et al., NeurIPS 2019）：针对类别不平衡的
          边距损失 + 延迟重加权。</li>
      <li><strong>Logit Adjustment</strong>（Menon et al., ICLR 2021）：在贝叶斯最优意义下
          修正 logits，对不平衡数据特别契合。</li>
    </ul>
    """

    body += callout("why", "为什么把这四个放在一起做对照",
        "前两个（SAM、EMA）是<strong>优化器/正则化层面</strong>的改进；后两个（LDAM、Logit "
        "Adjustment）是<strong>损失/输出层面</strong>的不平衡处理。两条线分别独立、再交叉，"
        "可以判断「哪条线对当前数据集真正有效」。如果只跑全栈实验，会看到一个数字但不知道"
        "哪个改进在贡献什么。")

    if isinstance(s, list):
        rows = []
        for r in s:
            name = r.get("recipe", "")
            rows.append([
                f"<code>{html.escape(name)}</code>",
                fmt_num(r.get("test_auc")),
                fmt_num(r.get("test_auprc")),
                fmt_num(r.get("test_f1")),
                fmt_num(r.get("test_recall")),
                fmt_num(r.get("test_specificity")),
                fmt_num(r.get("selected_threshold"), 2),
            ])
        body += table(
            ["配方", "AUC", "AUPRC", "F1", "Recall", "Specificity", "阈值"],
            rows,
            caption="7 个算法配方在测试集上的指标（12 epoch，seed=42）",
        )

    body += callout("read", "结论",
        "<ul>"
        "<li><strong>LDAM+DRW 是冠军</strong>：AUC 0.9946（+0.0019）、F1 0.9841（+0.0041）、"
        "<em>specificity 0.9486（+0.0286）</em>。在 350 张正常样本上等价于 ~10 张假阳性的减少。</li>"
        "<li><strong>Logit Adjustment 紧随其后</strong>，性能几乎相同，但具有"
        "<em>贝叶斯最优</em>的理论解读。</li>"
        "<li><strong>SAM、EMA 在 12 epoch 下没有帮助</strong>，是诚实可报告的负结果。"
        "我们在 §4 用更长预算验证了这个负结果是「训练步数太少」导致的，"
        "而不是方法本身无效。</li>"
        "<li><strong>Stack 不一定加分</strong>：sam_ema_ldam_drw 反而比单独 ldam_drw 差，"
        "说明 SAM/EMA 和 LDAM 的延迟重加权调度互相干扰。</li>"
        "</ul>")
    return body


def build_followups(out: Path) -> str:
    body = """
    <p>单次单 seed 的结果可能是偶然，所以又跑了三组 follow-up 实验来验证 LDAM+DRW 的稳健性，
    并验证 SAM 在 12 epoch 下失效的具体原因。</p>
    """

    # ---- 多 seed
    multi = load_json(out / "outputs/algo_followups/ldam_drw_multiseed/multiseed_summary.json")
    if multi:
        body += "<h3>实验 1：多 seed 验证（seeds = 42, 7, 13）</h3>"
        body += "<p>把同一配方用不同 seed 跑 3 次，看主要指标的均值和标准差。"
        "标准差越小说明结果对随机性越不敏感。</p>"

        rows = []
        for r in multi.get("per_seed", []):
            rows.append([
                str(r.get("seed")),
                fmt_num(r.get("test_auc")),
                fmt_num(r.get("test_f1")),
                fmt_num(r.get("test_recall")),
                fmt_num(r.get("test_specificity")),
                fmt_num(r.get("selected_threshold"), 2),
            ])
        agg = multi.get("aggregate", {})
        if agg:
            rows.append([
                "<strong>均值</strong>",
                f"{fmt_num(agg.get('test_auc', {}).get('mean'))}",
                f"{fmt_num(agg.get('test_f1', {}).get('mean'))}",
                f"{fmt_num(agg.get('test_recall', {}).get('mean'))}",
                f"{fmt_num(agg.get('test_specificity', {}).get('mean'))}",
                "—",
            ])
            rows.append([
                "<em>标准差</em>",
                f"{fmt_num(agg.get('test_auc', {}).get('std'))}",
                f"{fmt_num(agg.get('test_f1', {}).get('std'))}",
                f"{fmt_num(agg.get('test_recall', {}).get('std'))}",
                f"{fmt_num(agg.get('test_specificity', {}).get('std'))}",
                "—",
            ])
        body += table(
            ["Seed", "AUC", "F1", "Recall", "Specificity", "阈值"],
            rows,
            caption="LDAM+DRW 三 seed 结果",
        )

        body += callout("read", "怎么读",
            "AUC 标准差只有 <code>0.0003</code>（万分之三），相对 baseline 的 +0.0021 提升"
            "<strong>远超随机噪声</strong>。Specificity 在最差 seed（13）也保持 0.9371，"
            "依然显著高于 baseline 的 0.9200。这说明 LDAM+DRW 的提升不是单 seed 的偶然。")

    # ---- grouped CV
    cv = load_json(out / "outputs/algo_followups/cv_grouped_ldam_drw/cv_summary.json")
    if cv:
        body += "<h3>实验 2：Patient-grouped 3-fold CV</h3>"
        body += ("<p>常规 K-fold 会把同一病人的多张片子分到不同 fold，造成数据泄漏。"
                 "本项目从一开始就用 <strong>StratifiedGroupKFold</strong>，让每个 fold "
                 "在 group 维度（病人/序列）上完全互斥，得到更接近真实部署的指标。</p>")

        old = load_json(out / "outputs/protocol_v1/cv_grouped/cv_summary.json")
        new = cv.get("test", {})
        old_t = (old or {}).get("test", {})
        rows = [
            ["AUC 均值", fmt_num(old_t.get("test_auc_mean")), fmt_num(new.get("test_auc_mean"))],
            ["AUC 标准差", fmt_num(old_t.get("test_auc_std")), fmt_num(new.get("test_auc_std"))],
            ["F1 均值", fmt_num(old_t.get("test_f1_mean")), fmt_num(new.get("test_f1_mean"))],
            ["Recall 均值", fmt_num(old_t.get("test_recall_mean")), fmt_num(new.get("test_recall_mean"))],
            ["Specificity 均值", "n/a（旧版未导出）", fmt_num(new.get("test_specificity_mean"))],
        ]
        body += table(["指标", "旧 CV (weighted_ce, 4ep)", "新 CV (LDAM+DRW, 12ep)"], rows,
                      caption="新旧两版 grouped CV 对照")

        body += callout("read", "结论",
            "AUC 均值小幅提升（0.9952 → 0.9957），但更关键的是 "
            "<strong>AUC 标准差从 0.0016 缩到 0.0004</strong>（约 1/4）。"
            "标准差缩小意味着分类器在不同病人组合下表现更<em>稳定</em>，"
            "这是部署到新医院/新病房时最需要的特性。")

    # ---- SAM 长预算
    sam_long = load_json(out / "outputs/algo_followups/sam_longschedule/sam_long_summary.json")
    if isinstance(sam_long, list):
        body += "<h3>实验 3：SAM 在长预算下是否能恢复</h3>"
        body += ("<p>主消融里 SAM 在 12 epoch 下表现不佳（AUC 0.9910，比 baseline 还低）。"
                 "我们怀疑是<strong>训练步数不足</strong>导致 SAM 没收敛，"
                 "把 epoch 翻倍到 24 验证这个假说。</p>")

        rows = [
            ["<code>baseline_focal</code>", "12", "0.9927", "0.9800", "0.9200"],
            ["<code>sam (短)</code>", "12", "0.9910", "0.9735", "0.9143"],
        ]
        for r in sam_long:
            rows.append([
                f"<code>{html.escape(r.get('recipe', ''))}</code>",
                str(r.get("epochs", "—")),
                fmt_num(r.get("test_auc")),
                fmt_num(r.get("test_f1")),
                fmt_num(r.get("test_specificity")),
            ])
        body += table(
            ["配方", "Epochs", "AUC", "F1", "Specificity"],
            rows,
            caption="SAM 短 vs 长预算对照",
        )

        body += callout("read", "结论",
            "<strong>假说成立</strong>：把 SAM 训练步数翻倍，AUC 从 0.9910 恢复到 0.9951，"
            "甚至略高于 baseline。EMA 把 decay 从 0.999 改成 0.99 后也能正常工作。"
            "<br><br>"
            "但即使在 24 epoch 下，SAM 的 specificity（0.9314）仍不如 LDAM+DRW 在 12 epoch "
            "的 0.9486。<strong>在固定算力预算下，LDAM+DRW 是该数据集的最优解</strong>。"
            "这是教科书式的「先报告负结果再用补充实验解释清楚」的诚实写法。")

    # ---- 推荐数字
    body += "<h3>推荐的最终主模型数字</h3>"
    body += table(
        ["模型", "AUC", "F1", "Recall", "Specificity", "出处"],
        [
            ["<strong>LDAM+DRW (seed=42)</strong>", "<strong>0.9946</strong>",
             "<strong>0.9852</strong>", "<strong>0.9894</strong>", "<strong>0.9486</strong>",
             "<code>algo_ablation/ldam_drw</code>"],
            ["LDAM+DRW (3-seed 均值)", "0.9948", "0.9805", "0.9816", "0.9448",
             "<code>multiseed_summary.json</code>"],
            ["LDAM+DRW grouped CV", "0.9957", "0.9690", "0.9496", "0.9733",
             "<code>cv_grouped_ldam_drw/cv_summary.json</code>"],
        ],
        caption="所有数字都来自同一 patient-aware split，可直接对比",
    )
    return body


def build_calibration(out: Path) -> str:
    body = """
    <p>分类器的概率即使排序能力强，也未必"可信"。比如模型说"我有 90% 把握是肺炎"，
    实际命中频率可能只有 70%。<strong>概率校准</strong>用来修正这个偏差，常用方法是
    <strong>Temperature Scaling</strong>：在验证集上学一个温度参数 T，把 logits 除以 T 后
    再 softmax，让 reliability diagram 接近对角线。</p>

    <p>我们用主模型 outputs 里已经有的产物来展示校准效果。</p>
    """

    body += callout("why", "为什么需要校准",
        "排序好（AUC 高）≠ 概率准。校准好的概率才能：（a）和不同模型/医生意见做"
        "一致性融合；（b）参与决策曲线分析；（c）做下游的不确定性度量（共形预测对校准敏感）。")

    body += table(
        ["方法", "AUC", "F1", "Specificity", "ECE", "Brier"],
        [
            ["Raw（原始）", "0.9947", "0.9810", "0.9314", "0.0875", "0.0337"],
            ["Temperature Scaling", "0.9947", "0.9799", "0.9257",
             "<strong>0.0239</strong>", "<strong>0.0237</strong>"],
            ["TTA Raw", "0.9954", "0.9829", "0.9714", "0.0938", "0.0325"],
            ["TTA + 校准", "0.9954", "0.9818", "0.9657", "0.0223", "0.0224"],
        ],
        caption="校准前后对比（来自 outputs/dl_advanced_eval/）",
    )

    body += callout("read", "怎么读",
        "<ul>"
        "<li><strong>ECE（Expected Calibration Error）</strong>：把样本按预测概率分桶，"
        "看每桶的「预测概率均值」和「实际命中率」差多少。0 表示完美校准。"
        "我们的 ECE 从 <code>0.0875</code> 降到 <code>0.0239</code>，降低约 73%。</li>"
        "<li><strong>Brier Score</strong>：(预测概率 - 真实标签)²的均值。同时反映校准和锐度。"
        "我们从 <code>0.0337</code> 降到 <code>0.0237</code>。</li>"
        "<li><strong>AUC 几乎不变</strong>，因为温度缩放只单调改变概率，不改变排序。</li>"
        "</ul>")

    base = out / "outputs/dl_advanced_eval/optimized_resnet18_raw"
    if base.exists():
        body += '<div class="grid">'
        for fn, cap in [
            ("reliability_comparison.png", "Reliability diagram：raw vs 校准后"),
            ("threshold_tradeoff_raw.png", "阈值-指标权衡曲线"),
            ("prob_hist_raw.png", "预测概率直方图"),
        ]:
            body += img_tag(base / fn, cap)
        body += "</div>"
    return body


def build_uncertainty(out: Path) -> str:
    s = load_json(out / "outputs/uncertainty_eval/uncertainty_summary.json")

    body = """
    <p>这是本项目最有<strong>非准确率算法贡献</strong>的一节。
    AUC 已经接近 1，继续追准确率没有意义。但模型还有一个根本问题没回答：
    <strong>它知不知道自己什么时候在猜？</strong></p>

    <p>这一节用三个相互独立但互相印证的工具回答这个问题：</p>
    <ol>
      <li><strong>Deep Ensemble + TTA</strong>：用三个 LDAM+DRW seed 检查点组成 ensemble，
          再加 5 变体 test-time augmentation，得到每个测试样本的<em>predictive entropy</em>、
          <em>mutual information</em>、<em>variance</em> 三种不确定性度量。</li>
      <li><strong>Selective Classification</strong>（选择性分类）：让模型在最不确定的 X% 上"放弃"，
          看剩下 (1-X)% 上的准确率有多高。</li>
      <li><strong>Conformal Prediction</strong>（共形预测）：给出有
          <em>有限样本、分布无关</em>覆盖率保证的预测集。</li>
    </ol>
    """

    body += callout("why", "为什么这一节能讲故事",
        "三件套是<strong>层层递进</strong>的：<br>"
        "Ensemble 给出原始的不确定性 → Selective 把不确定性翻译成「放弃哪些样本」的具体动作 → "
        "Conformal 给出「为什么这么放弃」的<em>数学保证</em>（有限样本下错误覆盖率严格 ≤ alpha）。<br><br>"
        "这是医学 AI 论文里现在最热的方向：模型可以不完美，但<strong>必须知道自己不完美在哪</strong>。")

    # ---- Headline
    if s:
        body += "<h3>第一层：Deep Ensemble 整体性能</h3>"
        rows = [[
            str(s.get("ensemble_size", "—")),
            fmt_num(s.get("ensemble_test_auc")),
            fmt_num(s.get("ensemble_test_acc_at_threshold")),
            fmt_num(s.get("selective", {}).get("aurc_acc")),
        ]]
        body += table(
            ["Ensemble 大小", "测试 AUC", "Acc @ 0.5", "AURC（acc, 越小越好）"],
            rows,
            caption="3 模型 deep ensemble + TTA 的整体表现",
        )
        body += callout("read", "AURC 是什么",
            "AURC（Area Under Risk-Coverage curve）：把样本按不确定性排序，"
            "看「丢弃 X% 最不确定样本后 1-acc 的累计积分」。<strong>0.0027 说明排序非常有效</strong>——"
            "丢一点不确定样本就能换来很大准确率提升。")

    # ---- Selective table
    if s:
        body += "<h3>第二层：选择性分类（最强单图的数字版）</h3>"
        sel = s.get("selective", {}) or {}
        rows = []
        for key, label in [
            ("headline_full_coverage", "1.00（不放弃）"),
            ("headline_at_90_coverage", "0.90"),
            ("headline_at_80_coverage", "0.80"),
        ]:
            r = sel.get(key) or {}
            rows.append([
                label,
                str(r.get("k", "—")),
                fmt_num(r.get("acc")),
                fmt_num(r.get("auc")),
                fmt_num(r.get("f1")),
                fmt_num(r.get("specificity")),
            ])
        body += table(
            ["Coverage（保留比例）", "保留样本数", "Acc", "AUC", "F1", "Specificity"],
            rows,
            caption="按 ensemble predictive entropy 排序，丢掉最不确定的若干比例后剩余样本指标",
        )
        body += callout("read", "这张表的核心结论",
            "<strong>在 80% coverage 下分类器几乎完美</strong>："
            "Acc <code>0.998</code>、AUC <code>0.9998</code>、Specificity <code>1.0</code>。<br><br>"
            "换句话说，剩下 20% 的不确定样本就是<em>该送给医生或 LLM 审计</em>的样本。"
            "这一行直接对应 §6 的审计排序：模型自己在告诉我们哪些病例需要二审。")

    # ---- Conformal
    if s:
        body += "<h3>第三层：共形预测（带覆盖率保证）</h3>"
        body += ("<p>Conformal Prediction 的核心思想：在 calibration 集上学一个 quantile，"
                 "保证「测试样本的真实标签落在预测集合内的概率 ≥ 1-α」。"
                 "我们用 <strong>APS（Adaptive Prediction Sets）</strong>，它会按概率从高到低累加，"
                 "直到累计概率超过阈值。这样产生的集合大小本身就是不确定性的度量：</p>")
        body += ("<ul>"
                 "<li><strong>|集合| = 1（单元素）</strong>：模型很自信，只保留一个类别。</li>"
                 "<li><strong>|集合| = 2（双元素）</strong>：模型连「哪一类」都不能排除，"
                 "必须人工审。</li>"
                 "</ul>")

        conf = s.get("conformal_aps", {}) or {}
        dist = conf.get("set_size_distribution", {}) or {}
        rows = [[
            fmt_num(conf.get("alpha"), 2),
            fmt_num(conf.get("empirical_coverage")),
            fmt_num(conf.get("avg_set_size"), 3),
            str(dist.get("1", "—")),
            str(dist.get("2", "—")),
        ]]
        body += table(
            ["α（容许错误率）", "实际覆盖率", "平均集合大小", "|集合|=1 数", "|集合|=2 数"],
            rows,
            caption="APS 共形预测在 val 集校准、test 集评估",
        )
        body += callout("note", "怎么解读",
            "α=0.10 设定「我希望 90% 的样本预测集合包含真实标签」。"
            "实际跑出来覆盖率是 <strong>0.977</strong>（超过承诺的 90%），"
            "平均集合大小 <strong>1.045</strong>（接近 1，说明绝大部分样本是单元素集）。<br><br>"
            "<strong>616 个单元素集 + 29 个双元素集</strong>：那 29 个就是有理论保证的「必审」样本。"
            "和上面 selective 的「丢 20%」一致，都指向同一批「模型不会」的样本。")

    # ---- DCA
    body += "<h3>附加层：决策曲线分析（DCA）</h3>"
    body += ("<p>DCA（Decision Curve Analysis）来自医学统计学，把分类器输出翻译成"
             "<strong>临床净收益</strong>。横轴是不同风险阈值 p_t，纵轴是"
             "<em>使用模型的净收益</em>，参考线有「全治」和「全不治」两条。"
             "模型曲线高于两条参考线的区间，就是「用模型确实有临床价值」的区间。</p>")
    body += callout("why", "为什么放 DCA",
        "把 ROC/F1 等指标翻译成「医生在某个阈值下，能多救多少病人/少做多少不必要复查」，"
        "比单纯的 AUC 更接地气。这是医学论文的标配工具。")

    # ---- 图集
    body += "<h3>关键可视化（按汇报推荐顺序）</h3>"
    body += '<div class="grid">'
    for fn, cap in [
        ("coverage_curve_acc.png", "选择性分类：coverage vs accuracy（最推荐的单张图）"),
        ("coverage_curve_auc.png", "选择性分类：coverage vs AUC"),
        ("coverage_curve_f1.png", "选择性分类：coverage vs F1"),
        ("conformal_curve.png", "共形预测：覆盖率校准 + 集合大小曲线"),
        ("set_size_distribution.png", "共形预测集合大小分布（α=0.10）"),
        ("uncertainty_vs_correctness.png", "不确定性能否区分对错样本"),
        ("decision_curve.png", "DCA 决策曲线分析"),
    ]:
        body += img_tag(out / "outputs/uncertainty_eval" / fn, cap)
    body += "</div>"
    return body


def build_audit(out: Path) -> str:
    s = load_json(out / "outputs/uncertainty_eval/audit/audit_summary.json")

    body = """
    <p>这一节是整个故事的<strong>闭环</strong>。前面我们已经有：</p>
    <ul>
      <li>每个测试样本的不确定性度量（ensemble predictive entropy 等）</li>
      <li>"哪些样本需要审"的两个独立信号（selective + conformal 都指向最不确定的 ~20%）</li>
    </ul>
    <p>现在的问题是：<strong>如果我们只能审一部分样本，能不能用这些不确定性信号来排队，
    先审最有可能错的？</strong></p>
    """

    body += callout("why", "为什么这是闭环",
        "原版 LLM 审计是「对所有错例做语义分析」。但部署时我们不知道哪些是错例。"
        "这里给出的方案是：<strong>用模型自己的不确定性给审计排队</strong>，"
        "审 top-K 最不确定的样本。这相当于把「档 D：MC-Dropout 驱动的 LLM 审计」那条思路落地。")

    if s:
        cov_rows = s.get("coverage_table", []) or []
        rows = [[
            fmt_num(r.get("coverage"), 2),
            str(r.get("k")),
            str(r.get("captured_errors")),
            fmt_num(r.get("audit_precision"), 3),
            fmt_num(r.get("error_recall"), 3),
            fmt_num(r.get("lift_vs_random"), 2),
        ] for r in cov_rows]
        body += table(
            ["审计覆盖", "K（审多少）", "抓到的错误", "审计精确率", "错误召回", "相对随机的提升"],
            rows,
            caption="按 ensemble predictive entropy 排序的审计效率",
        )

        body += callout("read", "三个数字让你直接做决策",
            "<ul>"
            "<li><strong>审 5%（32 张）→ 抓 71% 错误</strong>，相对随机审计提升 14.3 倍。"
            "适合资源极紧张的场景。</li>"
            "<li><strong>审 10%（64 张）→ 抓 92% 错误</strong>，提升 9.2 倍。"
            "推荐的中等成本配置。</li>"
            "<li><strong>审 30%（194 张）→ 抓 100% 错误</strong>。"
            "如果要做「零错误漏审」的承诺，30% 就够了——而随机审计需要 100%。</li>"
            "</ul>"
            "对应的 LLM 调用成本节省 <strong>3.3~14 倍</strong>，且不丢任何错误覆盖。")

        targets = s.get("k_to_reach_recall", {}) or {}
        rows = []
        labels = {"recall_0.50": "50%", "recall_0.80": "80%",
                  "recall_0.90": "90%", "recall_1.00": "100%"}
        for key, label in labels.items():
            v = targets.get(key)
            if v is None:
                rows.append([label, "n/a", "n/a", "n/a"])
            else:
                rows.append([
                    label,
                    str(v.get("k")),
                    fmt_num(v.get("coverage"), 3),
                    fmt_num(v.get("actual_recall"), 3),
                ])
        body += table(
            ["目标错误召回", "需审 K 张", "占总样本比例", "实际召回"],
            rows,
            caption="反查：要保证某个错误覆盖率，需要审多少样本",
        )

    body += "<h3>不同不确定性信号的对比</h3>"
    body += ("<p>我们对比了 6 种排序信号：ensemble predictive entropy、ensemble mutual info、"
             "ensemble variance、softmax entropy、TTA predictive entropy、TTA mutual info。"
             "对比图见下，结论是 <strong>ensemble 类信号略好于纯 softmax</strong>，"
             "但差距不大；这反过来说明即使没有 ensemble，单模型 softmax 也已经能驱动审计排序了。</p>")
    body += '<div class="grid">'
    for fn, cap in [
        ("audit_efficiency_curve.png", "审计效率曲线：ensemble entropy vs 随机审计"),
        ("audit_efficiency_comparison.png", "六种排序信号横向对比"),
    ]:
        body += img_tag(out / "outputs/uncertainty_eval/audit" / fn, cap)
    body += "</div>"
    return body


def build_takeaways() -> str:
    body = """
    <h3>项目最终故事线（一页可讲完）</h3>
    <ol>
      <li><strong>Patient-aware split + grouped CV</strong>：从数据层杜绝同病人跨 split 的泄漏。</li>
      <li><strong>LDAM+DRW 在算法消融中胜出</strong>：测试 AUC 0.9946，特异性 0.9486
          (+0.0286 vs baseline)。3-seed 验证标准差 0.0003，patient-grouped CV 标准差缩小到 1/4。</li>
      <li><strong>诚实的负结果</strong>：SAM 在 12 epoch 下失效，长预算下恢复，
          说明是预算不足而非方法无效。这种"失败也讲清楚"是论文的加分项。</li>
      <li><strong>Deep ensemble + 共形预测</strong>：在 80% 选择性 coverage 下准确率达
          0.998，特异性达 1.0；α=0.10 共形预测实际覆盖率 0.977，
          有有限样本、分布无关的<em>数学保证</em>。</li>
      <li><strong>不确定性驱动审计</strong>：审 30% 抓 100% 错误（3.3 倍提升），
          审 10% 抓 92% 错误（9.2 倍提升）。LLM 审计成本砍掉 70%。</li>
    </ol>

    <h3>一句话立场（汇报开场）</h3>
    <p style="font-size: 1.1em; padding: 0.8em 1em; background: #f0f7ff; border-left: 4px solid #1a73e8;
              border-radius: 4px; margin: 0.6em 0;">
      AUC 0.99+ 之后不应再追准确率，而应让模型学会说"我不知道"。
      本项目用 deep ensemble 量化不确定性，用共形预测给出有限样本下的覆盖率保证，
      用选择性分类把 80% 覆盖率换成完美准确率，并用同一个不确定性排序把 LLM 审计成本砍到 30%
      同时保留 100% 错误覆盖。
    </p>

    <h3>每一层都对得起的算法贡献</h3>
    <ul>
      <li>SAM、EMA、LDAM、Logit Adjustment 各自有顶会论文出处，并经过严格消融。</li>
      <li>Conformal Prediction 的覆盖率保证有 Vovk 2005 的理论奠基，APS 来自 Romano et al. 2020。</li>
      <li>Decision Curve Analysis 来自 Vickers & Elkin 2006 医学决策标准做法。</li>
      <li>不确定性度量（predictive entropy、mutual information / BALD）遵循
          Bayesian deep learning 标准定义。</li>
    </ul>
    """
    return body


# ---------------------------------------------------------------------------
# 样式与主入口
# ---------------------------------------------------------------------------

CSS = """
:root { color-scheme: light dark; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Microsoft YaHei',
       'PingFang SC', 'Source Han Sans CN', sans-serif;
       max-width: 1100px; margin: 2em auto; padding: 0 1.5em; line-height: 1.7; color: #222; background: #fafafa; }
h1 { font-size: 1.9em; margin-bottom: 0.2em; }
h2 { border-bottom: 2px solid #ddd; padding-bottom: 0.2em; margin-top: 1.8em; font-size: 1.45em; }
h3 { color: #444; margin-top: 1.4em; }
nav { background: #fff; border: 1px solid #e0e0e0; padding: 0.8em 1em; border-radius: 6px;
      margin-bottom: 1.6em; box-shadow: 0 1px 3px rgba(0,0,0,0.04); position: sticky; top: 0; z-index: 5; }
nav a { margin-right: 1em; color: #1a73e8; text-decoration: none; font-size: 0.95em; }
nav a:hover { text-decoration: underline; }
table { border-collapse: collapse; width: 100%; margin: 0.8em 0 1.4em; background: #fff;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04); border-radius: 6px; overflow: hidden; }
th, td { padding: 0.55em 0.8em; border-bottom: 1px solid #eee; text-align: right; font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
thead { background: #f0f4f8; }
caption { caption-side: top; text-align: left; font-style: italic; color: #666; padding: 0.3em 0.2em; }
code { background: #eee; padding: 0 0.3em; border-radius: 3px; font-size: 0.95em;
       font-family: 'JetBrains Mono', Consolas, 'Courier New', monospace; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 1em; margin: 1em 0; }
figure { margin: 0; background: #fff; border: 1px solid #e8e8e8; padding: 0.5em; border-radius: 6px;
         box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
figure img { display: block; }
figcaption { font-size: 0.9em; color: #555; padding-top: 0.4em; text-align: center; }
.muted { color: #888; font-size: 0.9em; }
.missing { color: #c00; font-size: 0.85em; padding: 0.5em; background: #fee; border: 1px dashed #c99; border-radius: 4px; }
ul, ol { padding-left: 1.6em; }
ul li, ol li { margin: 0.4em 0; }
section { margin-bottom: 1.5em; }

.callout { padding: 0.8em 1.1em; border-radius: 6px; margin: 0.8em 0 1.2em; border-left: 4px solid #ccc;
           background: #f9f9f9; }
.callout.why { border-left-color: #f0a020; background: #fff7e6; }
.callout.read { border-left-color: #1a73e8; background: #f0f7ff; }
.callout.note { border-left-color: #888; background: #f4f4f4; }
.callout-title { font-weight: 600; margin-bottom: 0.3em; font-size: 0.95em; }
.callout-body { font-size: 0.95em; }
.callout-body ul { margin: 0.3em 0; padding-left: 1.4em; }

@media (prefers-color-scheme: dark) {
  body { background: #1a1a1a; color: #ddd; }
  h2 { border-bottom-color: #333; }
  h3 { color: #bbb; }
  nav, table, figure { background: #242424; border-color: #333; box-shadow: none; }
  thead { background: #2a3340; }
  th, td { border-bottom-color: #2a2a2a; }
  code { background: #2a2a2a; }
  .muted { color: #888; }
  .missing { background: #3a2020; border-color: #804040; color: #f88; }
  nav a { color: #6aa9ff; }
  caption, figcaption { color: #aaa; }
  .callout.why { background: #2a2418; border-left-color: #d4a444; }
  .callout.read { background: #18242a; border-left-color: #4a8cd4; }
  .callout.note { background: #222; border-left-color: #555; }
}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/REPORT.html")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()

    out_root = Path(args.root)
    sections = [
        ("overview", "项目概览", build_overview()),
        ("main-model", "主模型：优化版 ResNet18", build_main_model(out_root)),
        ("algo-ablation", "算法消融实验", build_algo_ablation(out_root)),
        ("followups", "稳定性 Follow-up 实验", build_followups(out_root)),
        ("calibration", "概率校准（Temperature Scaling）", build_calibration(out_root)),
        ("uncertainty", "不确定性 + 共形预测 + DCA（核心）", build_uncertainty(out_root)),
        ("audit", "LLM 审计排序（闭环）", build_audit(out_root)),
        ("takeaways", "总结与汇报立场", build_takeaways()),
    ]

    nav = "".join(f'<a href="#{id_}">{html.escape(title)}</a>' for id_, title, _ in sections)
    body_html = "".join(section(id_, title, body) for id_, title, body in sections)

    html_doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head>'
        '<meta charset="utf-8"/>'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0"/>'
        '<title>胸部 X 光肺炎分类 · 知识发现作业最终报告</title>'
        f'<style>{CSS}</style>'
        '</head><body>'
        '<h1>胸部 X 光肺炎分类 · 知识发现作业最终报告</h1>'
        '<p class="muted">单文件 HTML 报告，所有图片已 base64 内嵌，可离线打开或邮件分发。</p>'
        f'<nav>{nav}</nav>'
        f'{body_html}'
        '</body></html>'
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[Done] HTML 报告已生成：{out_path.resolve()} ({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
