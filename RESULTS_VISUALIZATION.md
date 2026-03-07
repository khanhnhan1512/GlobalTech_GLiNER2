# Trực Quan Hóa Kết Quả | Results Visualization

**Dự án | Project:** Vietnamese NER with GLiNER2  
**Ngày | Date:** 07/03/2026

---

## 📊 Biểu Đồ So Sánh Tổng Hợp | Overall Comparison Chart

### Micro F1 Score

```
Baseline (Phase 1):     21.31%
████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░

Fine-tuned (Phase 3):   49.45%
████████████████████████████████████████████████░░

Improvement: +28.14 pp (132% increase)
```

### Precision vs Recall

```
                    Precision    Recall
Baseline            20.86%       21.77%
                    ████████     █████████

Fine-tuned          43.02%       58.14%
                    █████████████████████ ████████████████████████████
```

---

## 🎯 Kết Quả Theo Loại Thực Thể | Results by Entity Type

### Top Performers (F1 Score ≥ 57%)

```
DATETIME        62.79% ████████████████████████████████
LOCATION        61.02% ███████████████████████████████
PERSON          57.78% ██████████████████████████████
AGE             57.77% ██████████████████████████████
ORGANIZATION    57.41% ██████████████████████████████
```

### Mid-Range (30% ≤ F1 < 57%)

```
LAW             43.95% ██████████████████████
DISEASE         41.75% █████████████████████
QUANTITY        39.75% ████████████████████
ROLE            32.53% ████████████████
```

### Needs Improvement (F1 < 30%)

```
EVENT           17.88% █████████
TRANSPORTATION  17.75% █████████
GENDER          15.35% ████████
```

---

## 📈 Cải Thiện Từng Loại | Improvement by Entity Type

### Baseline → Fine-tuned

```
AGE             11.27% → 57.77%  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ (+46.50 pp) 🏆
LAW              0.30% → 43.95%  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ (+43.65 pp) 🏆
ORGANIZATION    20.93% → 57.41%  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ (+36.48 pp)
DATETIME        29.60% → 62.79%  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ (+33.19 pp)
LOCATION        31.58% → 61.02%  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲ (+29.44 pp)
DISEASE         13.30% → 41.75%  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲ (+28.45 pp)
PERSON          30.78% → 57.78%  ▲▲▲▲▲▲▲▲▲▲▲▲▲ (+27.00 pp)
ROLE            10.25% → 32.53%  ▲▲▲▲▲▲▲▲▲▲▲ (+22.28 pp)
TRANSPORTATION   4.10% → 17.75%  ▲▲▲▲▲▲▲ (+13.65 pp)
EVENT            5.30% → 17.88%  ▲▲▲▲▲▲ (+12.58 pp)
QUANTITY        27.67% → 39.75%  ▲▲▲▲▲▲ (+12.08 pp)
GENDER           3.29% → 15.35%  ▲▲▲▲▲▲ (+12.06 pp)
```

---

## 🎭 Phân Tích Precision vs Recall | Precision vs Recall Analysis

### Baseline (Threshold 0.7)

| Entity | Precision | Recall | Balance |
|--------|-----------|--------|---------|
| PERSON | 47.18% | 22.84% | ⚠️ Low recall |
| LOCATION | 34.84% | 28.88% | ⚖️ Balanced |
| DATETIME | 34.46% | 25.94% | ⚠️ Low recall |
| LAW | 0.24% | 0.40% | ❌ Both very low |

### Fine-tuned (Threshold 0.7)

| Entity | Precision | Recall | Balance |
|--------|-----------|--------|---------|
| LOCATION | 60.91% | 61.12% | ✅ Excellent balance |
| DATETIME | 58.21% | 68.16% | ✅ Good balance |
| PERSON | 56.80% | 58.81% | ✅ Excellent balance |
| ORGANIZATION | 57.51% | 57.32% | ✅ Perfect balance |
| AGE | 42.57% | 89.83% | ⚠️ High recall, lower precision |
| GENDER | 8.44% | 84.62% | ⚠️ Very high recall, very low precision |

---

## 📉 Confusion Patterns | Mẫu Nhầm Lẫn

### Baseline Issues

```
LAW:     TP=1    FP=417   FN=252    ← Hardly recognizes LAW entities
GENDER:  TP=10   FP=519   FN=68     ← Over-predicts GENDER
EVENT:   TP=19   FP=422   FN=257    ← Misses most EVENT entities
```

### Fine-tuned Improvements

```
LAW:     TP=129  FP=205   FN=124    ← 129× more true positives!
AGE:     TP=106  FP=143   FN=12     ← Catches 90% of AGE entities
PERSON:  TP=798  FP=607   FN=559    ← 2.6× more true positives
```

---

## 🔢 Thống Kê Dữ Liệu | Data Statistics

### Dataset Distribution

```
Training:    15,807 samples  ████████████████████████████████████████████████████████████████
Validation:   2,789 samples  ███████████
Test:         2,036 samples  ████████
```

### Training Data Sources

```
Company Data:     18,313 samples (98.5%)  ████████████████████████████████████████████████
Synthetic Data:      283 samples (1.5%)   ██
────────────────────────────────────────────────
Total:            18,596 samples (100%)
```

---

## ⚙️ Cấu Hình Huấn Luyện | Training Configuration

| Parameter | Value | Visual |
|-----------|-------|--------|
| LoRA Rank | 16 | ████████ (medium) |
| Epochs | 2 | ██ (low) |
| Batch Size | 2 | ██ (very small) |
| Learning Rate (encoder) | 1e-5 | ████ (conservative) |
| Learning Rate (task) | 5e-4 | ████████████████████ (moderate) |

---

## 🎯 Ngưỡng Tối Ưu | Optimal Threshold Analysis

### F1 Score by Threshold

```
Threshold    Baseline    Fine-tuned    Gap
0.3          17.21%      30.28%        +13.07 pp
0.4          18.81%      35.89%        +17.08 pp
0.5          20.07%      40.97%        +20.90 pp
0.6          21.02%      45.60%        +24.58 pp
0.7 ⭐       21.31%      49.45%        +28.14 pp  ← Best
```

**Observation:** Gap widens at higher thresholds → fine-tuned model produces more confident predictions.

---

## 🏆 Thành Tựu Chính | Key Achievements

### ✅ Hoàn Thành | Completed

- [x] Baseline evaluation on 2,036 Vietnamese test samples
- [x] Data normalization with 75 label variants mapped
- [x] LoRA fine-tuning with 18,596 training samples
- [x] Post-training evaluation showing 132% improvement
- [x] Bilingual reports (Vietnamese + English)
- [x] Deployment-ready LoRA adapter (~12.5 MB)

### 🎖️ Cải Thiện Đáng Chú Ý | Notable Improvements

| Achievement | Detail |
|-------------|--------|
| **Overall Performance** | Micro F1 doubled from 21% to 49% |
| **LAW Recognition** | From 0.3% to 44% (146× improvement) |
| **AGE Detection** | From 11% to 58% (5× improvement) |
| **Recall Boost** | From 22% to 58% (+36 pp) |
| **All Entities Improved** | 12/12 entity types showed gains |

---

## 🚀 Sẵn Sàng Triển Khai | Deployment Ready

### Model Artifacts

```
✅ Base Model:           fastino/gliner2-base-v1 (HuggingFace)
✅ LoRA Adapter:         output/lora_adapter/best/ (~12.5 MB)
✅ Configuration:        output/lora_adapter/best/adapter_config.json
✅ Training Config:      output/lora_adapter/training_config.json
✅ Evaluation Results:   output/phase3_results.json
```

### Usage Example

```python
from gliner2 import GLiNER2
from gliner2.training.lora import load_lora_adapter

# Load and deploy
base = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
model = load_lora_adapter(base, "output/lora_adapter/best")

# Extract with optimal threshold
entities = model.extract_entities(text, entity_types, threshold=0.7)
```

---

## 📝 Tài Liệu Liên Quan | Related Documentation

| Document | Language | Purpose |
|----------|----------|---------|
| [README.md](README.md) | 🇻🇳 🇬🇧 | Quick start guide |
| [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) | 🇻🇳 🇬🇧 | Executive summary |
| [execution_report.md](execution_report.md) | 🇻🇳 | Full execution details |
| [execution_report_en.md](execution_report_en.md) | 🇬🇧 | Full execution details |
| [output/report_vi.md](output/report_vi.md) | 🇻🇳 | Model evaluation |
| [output/report_en.md](output/report_en.md) | 🇬🇧 | Model evaluation |
| [REPORTS_INDEX.md](REPORTS_INDEX.md) | 🇻🇳 🇬🇧 | All reports index |

---

*Tài liệu được tạo tự động | Automatically generated — 07/03/2026*
