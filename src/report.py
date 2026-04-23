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

import csv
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
# CSV export
# ---------------------------------------------------------------------------

def _count_train_freq(train_path: Optional[str]) -> Dict[str, int]:
    """Count entity-type occurrences in a .jsonl training file.

    Supports two formats:
    - GLiNER2 span format: {"entities": [{"label": "PERSON", ...}, ...]}
    - Qwen SFT format:     {"output": {"entities": {"PERSON": ["span1", ...], ...}}}

    Returns a dict mapping entity_type → number of entity spans (not examples).
    Returns empty dict if train_path is None or file doesn't exist.
    """
    if not train_path or not os.path.exists(train_path):
        return {}
    freq: Dict[str, int] = {}
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Qwen SFT format: output.entities is a dict {label: [spans]}
            qwen_ents = obj.get("output", {}).get("entities", None)
            if isinstance(qwen_ents, dict):
                for label, spans in qwen_ents.items():
                    freq[label] = freq.get(label, 0) + (len(spans) if isinstance(spans, list) else 1)
            else:
                # GLiNER2 format: entities is a list of dicts with "label" key
                for ent in obj.get("entities", []):
                    label = ent.get("label", "")
                    if label:
                        freq[label] = freq.get(label, 0) + 1
    return freq


def generate_csv_report(
    result_path: str,
    output_path: str,
    train_path: Optional[str] = None,
    top_n: int = 5,
) -> str:
    """Generate a CSV summary report from a phase result JSON.

    The CSV contains three sections separated by blank rows:

    Section 1 — Overall Summary (1 data row)
        run_id, model_name, best_threshold, micro_precision, micro_recall,
        micro_f1, macro_f1, total_tp, total_fp, total_fn, num_examples

    Section 2 — Top-N labels by F1 (top_n data rows)
        rank, group, entity_type, precision, recall, f1, tp, fp, fn,
        train_freq, train_pct

    Section 3 — Bottom-N labels by F1 (top_n data rows, same columns)

    Parameters
    ----------
    result_path : path to a phase result JSON (phase3_results.json or
                  phase_qwen_results.json)
    output_path : where to write the CSV file
    train_path  : optional path to the merged .jsonl training file used for
                  this run — enables train_freq and train_pct columns
    top_n       : number of top / bottom labels to include (default 5)

    Returns
    -------
    The absolute path of the written CSV file.
    """
    data = _load_json(result_path)
    if data is None:
        raise FileNotFoundError(f"Result file not found: {result_path}")

    best = data.get("best_result", {})
    best_thresh = data.get("best_threshold", 0.0)
    per_type: List[Dict[str, Any]] = best.get("per_type", [])

    # Train frequency
    train_freq = _count_train_freq(train_path)
    total_train_spans = sum(train_freq.values()) or 1  # avoid division by zero

    # Sort per_type by f1 descending
    sorted_by_f1 = sorted(per_type, key=lambda x: x.get("f1", 0.0), reverse=True)
    top_labels = sorted_by_f1[:top_n]
    bottom_labels = list(reversed(sorted_by_f1[-top_n:])) if len(sorted_by_f1) >= top_n else list(reversed(sorted_by_f1))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    run_id = os.path.basename(os.path.dirname(result_path))

    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        # ------------------------------------------------------------------
        # Section 1: Overall summary
        # ------------------------------------------------------------------
        writer.writerow([
            "run_id", "model_name", "best_threshold",
            "micro_precision", "micro_recall", "micro_f1", "macro_f1",
            "total_tp", "total_fp", "total_fn", "num_examples",
            "average_inference_time_ms",
        ])
        writer.writerow([
            run_id,
            data.get("model_name", ""),
            best_thresh,
            f"{best.get('micro_precision', 0):.4f}",
            f"{best.get('micro_recall', 0):.4f}",
            f"{best.get('micro_f1', 0):.4f}",
            f"{best.get('macro_f1', 0):.4f}",
            best.get("total_tp", 0),
            best.get("total_fp", 0),
            best.get("total_fn", 0),
            data.get("num_examples", 0),
            f"{data.get('average_inference_time_ms', '')}",
        ])

        writer.writerow([])  # blank separator

        # ------------------------------------------------------------------
        # Section 2 & 3: Top-N / Bottom-N labels
        # ------------------------------------------------------------------
        label_header = [
            "rank", "group", "entity_type",
            "precision", "recall", "f1",
            "tp", "fp", "fn",
            "train_freq", "train_pct",
        ]
        writer.writerow(label_header)

        def _label_row(rank: int, group: str, m: Dict[str, Any]) -> List:
            etype = m.get("entity_type", "")
            freq = train_freq.get(etype, 0)
            pct = freq / total_train_spans * 100 if train_freq else ""
            return [
                rank,
                group,
                etype,
                f"{m.get('precision', 0):.4f}",
                f"{m.get('recall', 0):.4f}",
                f"{m.get('f1', 0):.4f}",
                m.get("tp", 0),
                m.get("fp", 0),
                m.get("fn", 0),
                freq if train_freq else "",
                f"{pct:.2f}%" if train_freq else "",
            ]

        for i, m in enumerate(top_labels, start=1):
            writer.writerow(_label_row(i, "TOP", m))

        writer.writerow([])  # blank separator between top and bottom

        for i, m in enumerate(bottom_labels, start=1):
            writer.writerow(_label_row(i, "BOTTOM", m))

    logger.info("CSV report written to %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Multi-config comparison report
# ---------------------------------------------------------------------------

def _section_multi_comparison(configs: List[Dict[str, Any]]) -> str:
    """Build N-way comparison table from multiple result sets."""
    if not configs:
        return ""

    names = [c.get("label", c.get("model_name", "Unknown")) for c in configs]
    bests = [c.get("best_result", {}) for c in configs]

    header = "| Chỉ số | " + " | ".join(f"**{n}**" for n in names) + " |"
    sep = "|--------|" + "|".join("-" * max(len(n) + 4, 10) for n in names) + "|"

    metrics = [
        ("micro-Precision", "micro_precision"),
        ("micro-Recall", "micro_recall"),
        ("**micro-F1**", "micro_f1"),
        ("macro-F1", "macro_f1"),
    ]

    rows = []
    for label, key in metrics:
        vals = [b.get(key, 0.0) for b in bests]
        best_val = max(vals) if vals else 0
        cells = []
        for v in vals:
            s = _fmt(v)
            if v == best_val and v > 0:
                s = f"**{s}**"
            cells.append(s)
        rows.append(f"| {label} | " + " | ".join(cells) + " |")

    all_types: set = set()
    for b in bests:
        for m in b.get("per_type", []):
            all_types.add(m["entity_type"])

    type_data: Dict[str, Dict[str, float]] = {}
    for idx, b in enumerate(bests):
        for m in b.get("per_type", []):
            et = m["entity_type"]
            if et not in type_data:
                type_data[et] = {}
            type_data[et][names[idx]] = m.get("f1", 0.0)

    type_header = "| Nhãn | " + " | ".join(names) + " | Tốt nhất |"
    type_sep = "|------|" + "|".join("-" * max(len(n), 6) for n in names) + "|----------|"

    type_rows = []
    for et in sorted(all_types):
        vals = [type_data.get(et, {}).get(n, 0.0) for n in names]
        best_val = max(vals) if vals else 0
        best_name = names[vals.index(best_val)] if vals and best_val > 0 else "-"
        cells = []
        for v in vals:
            s = _fmt(v)
            if v == best_val and v > 0:
                s = f"**{s}**"
            cells.append(s)
        type_rows.append(f"| `{et}` | " + " | ".join(cells) + f" | {best_name} |")

    nl = "\n"
    return f"""## So sánh Đa Cấu hình

### Chỉ số tổng hợp

{header}
{sep}
{nl.join(rows)}

### So sánh F1 theo loại thực thể

{type_header}
{type_sep}
{nl.join(type_rows)}

---
"""


def _section_resource_comparison(configs: List[Dict[str, Any]]) -> str:
    """Build resource/cost comparison table."""
    names = [c.get("label", c.get("model_name", "Unknown")) for c in configs]

    header = "| Tiêu chí | " + " | ".join(names) + " |"
    sep = "|----------|" + "|".join("-" * max(len(n), 8) for n in names) + "|"

    aspects = [
        ("Cần fine-tuning?", lambda c: "Không" if "llm" in c.get("phase", "").lower() else "Có (LoRA)"),
        ("Thiết bị inference", lambda c: "API (cloud)" if "llm" in c.get("phase", "").lower() else "GPU (local)"),
        ("Tất định (deterministic)?", lambda c: "Không" if "llm" in c.get("phase", "").lower() else "Có"),
        ("Hoạt động offline?", lambda c: "Không" if "llm" in c.get("phase", "").lower() else "Có"),
    ]

    rows = []
    for label, fn in aspects:
        cells = [fn(c) for c in configs]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")

    nl = "\n"
    return f"""### So sánh Tài nguyên

{header}
{sep}
{nl.join(rows)}

---
"""


def generate_comparison_report(
    result_paths: List[str],
    output_path: str,
    labels: Optional[List[str]] = None,
) -> str:
    """Generate a comparison report from multiple result JSON files.

    Parameters
    ----------
    result_paths : list of paths to result JSON files
    output_path  : where to save the comparison report
    labels       : optional display names for each config (auto-derived if None)

    Returns
    -------
    The generated markdown string.
    """
    configs = []
    for i, path in enumerate(result_paths):
        data = _load_json(path)
        if data is None:
            logger.warning("Skipping missing result: %s", path)
            continue
        if labels and i < len(labels):
            data["label"] = labels[i]
        else:
            data["label"] = data.get("model_name", os.path.basename(path))
        configs.append(data)

    if not configs:
        raise FileNotFoundError("No valid result files found for comparison.")

    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    header_section = f"""# Báo cáo So sánh Đa Cấu hình NER

| Thông tin | Giá trị |
|-----------|---------|
| **Ngày tạo** | {now} |
| **Số cấu hình** | {len(configs)} |
| **Ngôn ngữ dữ liệu** | Tiếng Việt |

---
"""

    sections = [
        header_section,
        _section_multi_comparison(configs),
        _section_resource_comparison(configs),
        _footer(),
    ]

    report_md = "\n".join(sections)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info("Comparison report written to %s", output_path)
    return report_md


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
