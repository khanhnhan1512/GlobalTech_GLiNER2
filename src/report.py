"""
report.py - Vietnamese Markdown report generation.

Generates a structured Vietnamese-language report comparing Phase 1 (baseline)
and Phase 3 (fine-tuned) evaluation results, including:
  - Executive summary (tóm tắt điều hành)
  - Dataset description table
  - Per-threshold result tables for both phases
  - Per-entity-type comparison table with delta indicators
  - Fine-tuning configuration summary
  - Data normalisation audit summary
  - Recommendations (kiến nghị)
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DELTA_UP = "▲"
_DELTA_DOWN = "▼"
_DELTA_SAME = "━"


def _delta_str(before: float, after: float, decimals: int = 3) -> str:
    diff = after - before
    if diff > 0.001:
        return f"{_DELTA_UP} +{diff:.{decimals}f}"
    elif diff < -0.001:
        return f"{_DELTA_DOWN} {diff:.{decimals}f}"
    else:
        return f"{_DELTA_SAME} {diff:+.{decimals}f}"


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}"


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Report section builders
# ---------------------------------------------------------------------------

def _header(title: str, author: str, model_name: str) -> str:
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    return f"""# {title}

| Thông tin | Giá trị |
|-----------|---------|
| **Ngày tạo** | {now} |
| **Tác giả** | {author} |
| **Mô hình cơ sở** | `{model_name}` |
| **Ngôn ngữ dữ liệu** | Tiếng Việt |
| **Phương pháp đánh giá** | Khớp chính xác (span + nhãn thực thể, không phân biệt hoa/thường) |

---
"""


def _section_dataset(
    test_path: str,
    num_test: int,
    train_company_path: str,
    train_synthetic_paths: List[str],
    num_merged: int,
    unknown_labels: Dict[str, int],
) -> str:
    syn_files = "\n".join(f"  - `{os.path.basename(p)}`" for p in train_synthetic_paths)
    unknown_block = ""
    if unknown_labels:
        rows = "\n".join(
            f"| `{lbl}` | {cnt} |"
            for lbl, cnt in sorted(unknown_labels.items(), key=lambda x: -x[1])
        )
        unknown_block = f"""
### Nhãn không ánh xạ được (UNKNOWN)

| Nhãn gốc | Số lần xuất hiện |
|----------|-----------------|
{rows}

> **Cảnh báo:** Các nhãn trên không có trong `LABEL_MAP` và đã bị loại bỏ khỏi tập huấn luyện.
> Hãy cập nhật `LABEL_MAP` trong `config.py` để bao phủ thêm.
"""

    return f"""## 1. Mô tả Dữ liệu

### Tập kiểm thử (Test Set)
- **Tệp:** `{os.path.basename(test_path)}`
- **Số mẫu:** {num_test}

### Tập huấn luyện (Training Set)
- **Dữ liệu công ty:** `{os.path.basename(train_company_path)}`
- **Dữ liệu tổng hợp:**
{syn_files}
- **Tổng số mẫu sau hợp nhất:** {num_merged}

{unknown_block}
---
"""


def _section_entity_types(entity_types: List[str], descriptions: Dict[str, str]) -> str:
    rows = "\n".join(
        f"| `{etype}` | {descriptions.get(etype, '')} |"
        for etype in entity_types
    )
    return f"""## 2. Lược đồ Thực thể

| Nhãn | Mô tả |
|------|-------|
{rows}

---
"""


def _threshold_table(threshold_results: List[Dict[str, Any]], best_threshold: float) -> str:
    rows = []
    for r in threshold_results:
        marker = " ◄" if r["threshold"] == best_threshold else ""
        rows.append(
            f"| {r['threshold']:.2f} "
            f"| {_fmt(r['micro_precision'])} "
            f"| {_fmt(r['micro_recall'])} "
            f"| **{_fmt(r['micro_f1'])}** "
            f"| {_fmt(r['macro_f1'])}{marker} |"
        )
    return (
        "| Ngưỡng | Precision | Recall | micro-F1 | macro-F1 |\n"
        "|--------|-----------|--------|----------|----------|\n"
        + "\n".join(rows)
    )


def _section_phase(
    phase_label: str,
    phase_num: int,
    result: Dict[str, Any],
) -> str:
    best = result.get("best_result", {})
    best_thresh = result.get("best_threshold", 0.5)
    num_examples = result.get("num_examples", 0)

    table = _threshold_table(result.get("all_threshold_results", []), best_thresh)

    # Per-type breakdown
    per_type = best.get("per_type", [])
    type_rows = "\n".join(
        f"| `{m['entity_type']}` "
        f"| {m['tp']} | {m['fp']} | {m['fn']} "
        f"| {_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} |"
        for m in sorted(per_type, key=lambda x: -x["f1"])
    )

    return f"""## {phase_num}. {phase_label}

- **Số mẫu kiểm thử:** {num_examples}
- **Ngưỡng tốt nhất (micro-F1):** `{best_thresh:.2f}`
- **micro-F1 tốt nhất:** `{_fmt(best.get('micro_f1', 0))}`
- **macro-F1 tốt nhất:** `{_fmt(best.get('macro_f1', 0))}`

### Kết quả theo ngưỡng

{table}

### Chi tiết theo loại thực thể (ngưỡng = {best_thresh:.2f})

| Nhãn | TP | FP | FN | Precision | Recall | F1 |
|------|----|----|-----|-----------|--------|----|
{type_rows}

---
"""


def _section_comparison(
    phase1: Dict[str, Any],
    phase3: Dict[str, Any],
) -> str:
    best1 = phase1.get("best_result", {})
    best3 = phase3.get("best_result", {})

    # Global metrics
    p1_micro = best1.get("micro_f1", 0.0)
    p3_micro = best3.get("micro_f1", 0.0)
    p1_macro = best1.get("macro_f1", 0.0)
    p3_macro = best3.get("macro_f1", 0.0)
    p1_prec = best1.get("micro_precision", 0.0)
    p3_prec = best3.get("micro_precision", 0.0)
    p1_rec = best1.get("micro_recall", 0.0)
    p3_rec = best3.get("micro_recall", 0.0)

    global_table = f"""| Chỉ số | Phase 1 (Baseline) | Phase 3 (Fine-tuned) | Delta |
|--------|-------------------|---------------------|-------|
| micro-Precision | {_fmt(p1_prec)} | {_fmt(p3_prec)} | {_delta_str(p1_prec, p3_prec)} |
| micro-Recall | {_fmt(p1_rec)} | {_fmt(p3_rec)} | {_delta_str(p1_rec, p3_rec)} |
| **micro-F1** | **{_fmt(p1_micro)}** | **{_fmt(p3_micro)}** | **{_delta_str(p1_micro, p3_micro)}** |
| macro-F1 | {_fmt(p1_macro)} | {_fmt(p3_macro)} | {_delta_str(p1_macro, p3_macro)} |"""

    # Per-type comparison
    type1 = {m["entity_type"]: m for m in best1.get("per_type", [])}
    type3 = {m["entity_type"]: m for m in best3.get("per_type", [])}
    all_types = sorted(set(list(type1.keys()) + list(type3.keys())))

    type_rows = []
    for etype in all_types:
        f1_1 = type1.get(etype, {}).get("f1", 0.0)
        f1_3 = type3.get(etype, {}).get("f1", 0.0)
        p_1 = type1.get(etype, {}).get("precision", 0.0)
        p_3 = type3.get(etype, {}).get("precision", 0.0)
        r_1 = type1.get(etype, {}).get("recall", 0.0)
        r_3 = type3.get(etype, {}).get("recall", 0.0)
        type_rows.append(
            f"| `{etype}` "
            f"| {_fmt(f1_1)} | {_fmt(f1_3)} | {_delta_str(f1_1, f1_3)} |"
        )

    type_table = (
        "| Nhãn | F1 (Phase 1) | F1 (Phase 3) | Delta |\n"
        "|------|-------------|-------------|-------|\n"
        + "\n".join(type_rows)
    )

    # Identify winners and losers
    improved = [(e, type1.get(e,{}).get("f1",0), type3.get(e,{}).get("f1",0))
                for e in all_types if type3.get(e,{}).get("f1",0) > type1.get(e,{}).get("f1",0) + 0.001]
    degraded = [(e, type1.get(e,{}).get("f1",0), type3.get(e,{}).get("f1",0))
                for e in all_types if type3.get(e,{}).get("f1",0) < type1.get(e,{}).get("f1",0) - 0.001]

    improved_str = "\n".join(
        f"  - `{e}`: {_fmt(b)} → {_fmt(a)} ({_delta_str(b, a)})"
        for e, b, a in sorted(improved, key=lambda x: -(x[2]-x[1]))
    ) or "  - (Không có)"

    degraded_str = "\n".join(
        f"  - `{e}`: {_fmt(b)} → {_fmt(a)} ({_delta_str(b, a)})"
        for e, b, a in sorted(degraded, key=lambda x: (x[2]-x[1]))
    ) or "  - (Không có)"

    return f"""## 5. So sánh Phase 1 vs Phase 3

### Chỉ số tổng hợp

{global_table}

### So sánh F1 theo loại thực thể

{type_table}

### Phân tích

**Nhãn được cải thiện:**
{improved_str}

**Nhãn bị giảm hiệu suất:**
{degraded_str}

---
"""


def _section_training_config(cfg_dict: Dict[str, Any]) -> str:
    rows = "\n".join(
        f"| `{k}` | `{v}` |"
        for k, v in cfg_dict.items()
    )
    mode_note = ""
    finetune_mode = cfg_dict.get("finetune_mode", "")
    if "Full" in finetune_mode:
        mode_note = "\n> **Chú ý:** Chế độ Full Fine-tune — toàn bộ tham số mô hình được huấn luyện. Kết quả lưu tại `finetuned_model/`.\n"
    elif "LoRA" in finetune_mode:
        mode_note = "\n> **Chú ý:** Chế độ LoRA — chỉ các adapter được huấn luyện. Kết quả lưu tại `lora_adapter/best/`.\n"

    return f"""## 6. Cấu hình Huấn luyện
{mode_note}
| Tham số | Giá trị |
|---------|---------|
{rows}

---
"""


def _section_normalise_audit(
    num_source: int,
    num_merged: int,
    dropped: int,
    unknown_labels: Dict[str, int],
    mapping_counts: Dict[str, Dict[str, int]],
) -> str:
    mapping_rows = []
    for src, targets in sorted(mapping_counts.items()):
        for tgt, cnt in targets.items():
            mapping_rows.append(f"| `{src}` | `{tgt}` | {cnt} |")

    mapping_table = (
        "| Nhãn gốc | Nhãn chuẩn | Số lần |\n"
        "|----------|-----------|--------|\n"
        + ("\n".join(mapping_rows) if mapping_rows else "| (không có) | | |")
    )

    return f"""## 7. Báo cáo Chuẩn hoá Dữ liệu

| Thống kê | Giá trị |
|----------|---------|
| Tổng mẫu nguồn | {num_source} |
| Tổng mẫu sau hợp nhất | {num_merged} |
| Mẫu bị loại | {dropped} |
| Nhãn không ánh xạ được | {len(unknown_labels)} |

### Bảng ánh xạ nhãn

{mapping_table}

---
"""


def _section_recommendations(
    p1_micro: float,
    p3_micro: float,
    unknown_labels: Dict[str, int],
    num_merged: int,
) -> str:
    delta = p3_micro - p1_micro
    if delta > 0.05:
        overall = "Fine-tuning mang lại cải thiện đáng kể. Mô hình đã sẵn sàng cho kiểm thử thực tế."
    elif delta > 0:
        overall = "Fine-tuning mang lại cải thiện nhỏ. Cần thêm dữ liệu hoặc điều chỉnh siêu tham số."
    else:
        overall = "Fine-tuning chưa cải thiện hiệu suất. Xem xét lại chất lượng dữ liệu tổng hợp và cấu hình LoRA."

    unknown_rec = ""
    if unknown_labels:
        lbls = ", ".join(f"`{l}`" for l in list(unknown_labels.keys())[:5])
        unknown_rec = f"- **Cập nhật LABEL_MAP:** Bổ sung ánh xạ cho {len(unknown_labels)} nhãn chưa được xử lý: {lbls}."

    data_rec = ""
    if num_merged < 200:
        data_rec = f"- **Tăng dữ liệu huấn luyện:** Tập hiện tại chỉ có {num_merged} mẫu — nên đặt mục tiêu ≥ 500 mẫu cho fine-tuning ổn định."

    return f"""## 8. Kiến nghị

{overall}

### Các bước tiếp theo được đề xuất

{unknown_rec}
{data_rec}
- **Kiểm tra định tính:** Phân tích các mẫu sai (FP/FN) ở ngưỡng tốt nhất để xác định lỗi hệ thống.
- **Điều chỉnh ngưỡng theo nhãn:** Xem xét ngưỡng riêng cho từng nhãn thay vì ngưỡng chung.
- **Mở rộng tập kiểm thử:** Tập `test_company.jsonl` hiện tại còn nhỏ; độ lệch chuẩn của F1 có thể cao.
- **Huấn luyện nhiều epoch hơn** nếu loss validation vẫn giảm khi kết thúc.

---
"""


def _footer() -> str:
    return """---
*Báo cáo được tạo tự động bởi pipeline GLiNER2 Vietnamese NER.*
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_report(
    phase1_path: str,
    phase3_path: str,
    output_path: str,
    cfg: Any,  # PipelineConfig
    normalise_result: Optional[Any] = None,  # NormaliseResult
    descriptions: Optional[Dict[str, str]] = None,
) -> str:
    """Generate a Vietnamese Markdown report comparing Phase 1 and Phase 3.

    Parameters
    ----------
    phase1_path      : path to phase1_results.json
    phase3_path      : path to phase3_results.json
    output_path      : path to write the report markdown
    cfg              : PipelineConfig instance
    normalise_result : NormaliseResult from data_normalize.normalise_and_merge()
    descriptions     : dict of entity_type → description (defaults to STANDARD_DESCRIPTIONS)

    Returns
    -------
    The generated markdown string.
    """
    from config import CANONICAL_LABELS, STANDARD_DESCRIPTIONS

    if descriptions is None:
        descriptions = STANDARD_DESCRIPTIONS

    phase1 = _load_json(phase1_path)
    phase3 = _load_json(phase3_path)

    if phase1 is None:
        raise FileNotFoundError(f"Phase 1 results not found: {phase1_path}")
    if phase3 is None:
        raise FileNotFoundError(f"Phase 3 results not found: {phase3_path}")

    # Normalise audit data
    if normalise_result is not None:
        num_source = normalise_result.total_source_examples
        num_merged = normalise_result.total_merged_examples
        dropped = normalise_result.dropped_examples
        unknown_labels = normalise_result.unknown_labels
        mapping_counts = normalise_result.label_mapping_counts
    else:
        num_source = num_merged = dropped = 0
        unknown_labels = {}
        mapping_counts = {}

    # Training config dict for display — LoRA params only shown when LoRA is used
    training_cfg_display = {
        "finetune_mode": "LoRA (adapter-only)" if cfg.use_lora else "Full (all parameters)",
    }
    if cfg.use_lora:
        training_cfg_display.update({
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "lora_target_modules": ", ".join(cfg.lora_target_modules),
        })
    training_cfg_display.update({
        "num_epochs": cfg.num_epochs,
        "batch_size_train": cfg.batch_size_train,
        "encoder_lr": cfg.encoder_lr,
        "task_lr": cfg.task_lr,
        "fp16": cfg.fp16,
        "warmup_ratio": cfg.warmup_ratio,
        "scheduler_type": cfg.scheduler_type,
        "early_stopping": cfg.early_stopping,
        "early_stopping_patience": cfg.early_stopping_patience,
        "val_ratio": cfg.val_ratio,
    })

    p1_best = phase1.get("best_result", {})
    p3_best = phase3.get("best_result", {})

    sections = [
        _header(cfg.report_title, cfg.author, cfg.model_name),
        _section_dataset(
            test_path=cfg.test_path,
            num_test=phase1.get("num_examples", 0),
            train_company_path=cfg.train_company_path,
            train_synthetic_paths=cfg.train_synthetic_paths,
            num_merged=num_merged,
            unknown_labels=unknown_labels,
        ),
        _section_entity_types(CANONICAL_LABELS, descriptions),
        _section_phase(
            "Phase 1: Đánh giá Baseline (Mô hình Gốc)",
            phase_num=3,
            result=phase1,
        ),
        _section_phase(
            "Phase 3: Đánh giá sau Fine-tuning",
            phase_num=4,
            result=phase3,
        ),
        _section_comparison(phase1, phase3),
        _section_training_config(training_cfg_display),
        _section_normalise_audit(num_source, num_merged, dropped, unknown_labels, mapping_counts),
        _section_recommendations(
            p1_micro=p1_best.get("micro_f1", 0.0),
            p3_micro=p3_best.get("micro_f1", 0.0),
            unknown_labels=unknown_labels,
            num_merged=num_merged,
        ),
        _footer(),
    ]

    report_md = "\n".join(sections)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info("Vietnamese report written to %s", output_path)
    return report_md
