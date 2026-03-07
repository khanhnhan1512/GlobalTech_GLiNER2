# Tóm Tắt Kết Quả Cuối Cùng | Final Results Summary

**Dự án | Project:** Vietnamese NER Pipeline with GLiNER2  
**Ngày | Date:** 07/03/2026  
**Trạng thái | Status:** ✅ Hoàn tất | Completed

---

## Kết Quả Chính | Key Results

### So Sánh Tổng Hợp | Overall Comparison

| Chỉ số<br>Metric | Baseline<br>(Phase 1) | Fine-tuned<br>(Phase 3) | Cải thiện<br>Improvement |
|--------|----------|------------|----------|
| **Micro F1** | 21.31% | **49.45%** | ▲ **+28.14 pp** |
| Micro Precision | 20.86% | 43.02% | ▲ +22.16 pp |
| Micro Recall | 21.77% | 58.14% | ▲ +36.37 pp |
| Macro F1 | 15.70% | 42.14% | ▲ +26.44 pp |

> **Kết luận | Conclusion:** Mô hình sau tinh chỉnh cải thiện gần **gấp đôi** hiệu suất so với baseline. | The fine-tuned model nearly **doubled** performance compared to baseline.

---

## Top 5 Cải Thiện Nổi Bật | Top 5 Improvements

| Loại thực thể<br>Entity Type | F1 Baseline | F1 Fine-tuned | Cải thiện<br>Improvement |
|---------------|------------|---------------|----------|
| 🥇 `AGE` | 11.27% | 57.77% | ▲ **+46.50 pp** |
| 🥈 `LAW` | 0.30% | 43.95% | ▲ **+43.65 pp** |
| 🥉 `ORGANIZATION` | 20.93% | 57.41% | ▲ **+36.48 pp** |
| 4️⃣ `DATETIME` | 29.60% | 62.79% | ▲ **+33.19 pp** |
| 5️⃣ `LOCATION` | 31.58% | 61.02% | ▲ **+29.44 pp** |

---

## Dữ Liệu | Data

| Tập dữ liệu<br>Dataset | Số mẫu<br>Samples |
|---------|--------|
| Tập huấn luyện \| Training | 15,807 |
| Tập xác thực \| Validation | 2,789 |
| Tập kiểm tra \| Test | 2,036 |
| **Tổng \| Total** | **20,632** |

---

## Cấu Hình Huấn Luyện | Training Configuration

| Tham số<br>Parameter | Giá trị<br>Value |
|---------|-------|
| Phương pháp \| Method | LoRA |
| LoRA Rank | 16 |
| Epochs | 2 |
| GPU | NVIDIA RTX 3070 + FP16 |
| Kích thước adapter \| Adapter size | ~12.5 MB |

---

## Các File Quan Trọng | Important Files

### Báo cáo | Reports
- 🇻🇳 `execution_report.md` — Báo cáo thực thi đầy đủ (tiếng Việt)
- 🇬🇧 `execution_report_en.md` — Full execution report (English)
- 🇻🇳 `output/report_vi.md` — Báo cáo đánh giá mô hình (tiếng Việt)
- 🇬🇧 `output/report_en.md` — Model evaluation report (English)
- 📊 `PROJECT_ANALYSIS.md` — Phân tích kiến trúc dự án (English)

### Kết quả | Results
- `output/phase1_results.json` — Baseline evaluation
- `output/phase3_results.json` — Fine-tuned evaluation
- `output/lora_adapter/best/` — Best LoRA adapter (deployment-ready)

### Dữ liệu | Data
- `data/test_company.jsonl` — Test set (2,036 samples)
- `output/train_merged.jsonl` — Merged training data (18,596 samples)

---

## Cách Sử Dụng Mô Hình | How to Use the Model

### Tiếng Việt

```python
from gliner2 import GLiNER2
from gliner2.training.lora import load_lora_adapter

# Tải mô hình gốc
base_model = GLiNER2.from_pretrained("fastino/gliner2-base-v1")

# Tải adapter tinh chỉnh
model = load_lora_adapter(base_model, "output/lora_adapter/best")

# Trích xuất thực thể
text = "Bà Nguyễn Thị Lan làm Giám đốc tại Công ty TNHH ABC ở Hà Nội."
entities = model.extract_entities(
    text,
    ["PERSON", "ROLE", "ORGANIZATION", "LOCATION"],
    threshold=0.7
)
print(entities)
```

### English

```python
from gliner2 import GLiNER2
from gliner2.training.lora import load_lora_adapter

# Load base model
base_model = GLiNER2.from_pretrained("fastino/gliner2-base-v1")

# Load fine-tuned adapter
model = load_lora_adapter(base_model, "output/lora_adapter/best")

# Extract entities
text = "Bà Nguyễn Thị Lan làm Giám đốc tại Công ty TNHH ABC ở Hà Nội."
entities = model.extract_entities(
    text,
    ["PERSON", "ROLE", "ORGANIZATION", "LOCATION"],
    threshold=0.7
)
print(entities)
```

---

## Khuyến Nghị Tiếp Theo | Next Recommendations

| Ưu tiên<br>Priority | Việc cần làm<br>Task |
|---------|------|
| 🔴 Cao \| High | Bổ sung `train_synthetic_2~4.jsonl` vào huấn luyện \| Add `train_synthetic_2~4.jsonl` to training |
| 🔴 Cao \| High | Cập nhật `LABEL_MAP` cho 75 nhãn chưa ánh xạ \| Update `LABEL_MAP` for 75 unmapped labels |
| 🟡 Trung bình \| Medium | Phân tích lỗi FP/FN cho GENDER, TRANSPORTATION \| Analyze FP/FN errors for GENDER, TRANSPORTATION |
| 🟢 Thấp \| Low | Thử mô hình lớn hơn hoặc tăng epochs \| Try larger model or increase epochs |

---

*Tài liệu này được tạo tự động | This document was automatically generated — 07/03/2026*
