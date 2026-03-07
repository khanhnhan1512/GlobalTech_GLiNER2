# Vietnamese NER Pipeline with GLiNER2 | Pipeline NER Tiếng Việt với GLiNER2

🇬🇧 **English** | 🇻🇳 **Tiếng Việt**

---

## 🇬🇧 English

### Overview

This project implements a complete Named Entity Recognition (NER) pipeline for Vietnamese text using GLiNER2. It evaluates a baseline model, fine-tunes it with LoRA on Vietnamese data, and generates comprehensive evaluation reports.

### Quick Start

```bash
# Install dependencies
cd GLiNER2
pip install -e .
pip install torch transformers safetensors tqdm

# Run full pipeline
cd ..
python src/run_pipeline.py
```

### Results Summary

| Metric | Baseline | Fine-tuned | Improvement |
|--------|----------|------------|-------------|
| **Micro F1** | 21.31% | **49.45%** | **+28.14 pp** |
| Micro Precision | 20.86% | 43.02% | +22.16 pp |
| Micro Recall | 21.77% | 58.14% | +36.37 pp |

**12 Entity Types:** PERSON, ORGANIZATION, LOCATION, DATETIME, DISEASE, ROLE, QUANTITY, LAW, EVENT, AGE, GENDER, TRANSPORTATION

### Project Structure

```
My_GLiNER2/
├── GLiNER2/              # GLiNER2 library (v1.2.4)
├── data/                 # Training & test data
├── src/                  # Pipeline source code
│   ├── config.py         # Configuration
│   ├── data_normalize.py # Label normalization
│   ├── evaluate.py       # P/R/F1 evaluation
│   ├── train.py          # LoRA fine-tuning
│   ├── run_pipeline.py   # Main entry point
│   └── report.py         # Report generation
├── output/               # Generated results
│   ├── phase1_results.json
│   ├── phase3_results.json
│   ├── report_vi.md      # Vietnamese report
│   ├── report_en.md      # English report
│   └── lora_adapter/best/ # Fine-tuned adapter (~12.5 MB)
└── docs/
    ├── execution_report.md     # Vietnamese execution report
    ├── execution_report_en.md  # English execution report
    └── PROJECT_ANALYSIS.md     # Technical analysis
```

### Usage

```bash
# Full pipeline (all 4 phases)
python src/run_pipeline.py

# Baseline evaluation only
python src/run_pipeline.py --skip-finetune

# Regenerate report from existing results
python src/run_pipeline.py --report-only

# Use different model
python src/run_pipeline.py --model knowledgator/gliner2-multitask-large-v0.5

# Override hyperparameters
python src/run_pipeline.py --epochs 5 --batch-size 4
```

### Using the Fine-tuned Model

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
```

### Documentation

- 📊 **[PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md)** — Complete technical analysis
- 🇬🇧 **[execution_report_en.md](execution_report_en.md)** — Full execution report (English)
- 🇻🇳 **[execution_report.md](execution_report.md)** — Báo cáo thực thi đầy đủ (Tiếng Việt)
- 📈 **[FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md)** — Bilingual results summary
- 🇬🇧 **[output/report_en.md](output/report_en.md)** — Model evaluation (English)
- 🇻🇳 **[output/report_vi.md](output/report_vi.md)** — Đánh giá mô hình (Tiếng Việt)

### Requirements

- Python 3.8+
- PyTorch with CUDA (GPU recommended)
- GLiNER2 library (included in `GLiNER2/` directory)

### License

Apache License 2.0

---

## 🇻🇳 Tiếng Việt

### Tổng quan

Dự án này triển khai một pipeline nhận diện thực thể có tên (NER) hoàn chỉnh cho văn bản tiếng Việt sử dụng GLiNER2. Pipeline đánh giá mô hình baseline, tinh chỉnh với LoRA trên dữ liệu tiếng Việt, và tạo báo cáo đánh giá toàn diện.

### Bắt Đầu Nhanh

```bash
# Cài đặt thư viện
cd GLiNER2
pip install -e .
pip install torch transformers safetensors tqdm

# Chạy toàn bộ pipeline
cd ..
python src/run_pipeline.py
```

### Tóm Tắt Kết Quả

| Chỉ số | Baseline | Tinh chỉnh | Cải thiện |
|--------|----------|------------|-----------|
| **Micro F1** | 21.31% | **49.45%** | **+28.14 pp** |
| Micro Precision | 20.86% | 43.02% | +22.16 pp |
| Micro Recall | 21.77% | 58.14% | +36.37 pp |

**12 Loại Thực Thể:** PERSON, ORGANIZATION, LOCATION, DATETIME, DISEASE, ROLE, QUANTITY, LAW, EVENT, AGE, GENDER, TRANSPORTATION

### Cấu Trúc Dự Án

```
My_GLiNER2/
├── GLiNER2/              # Thư viện GLiNER2 (v1.2.4)
├── data/                 # Dữ liệu huấn luyện & kiểm tra
├── src/                  # Mã nguồn pipeline
│   ├── config.py         # Cấu hình
│   ├── data_normalize.py # Chuẩn hóa nhãn
│   ├── evaluate.py       # Đánh giá P/R/F1
│   ├── train.py          # Tinh chỉnh LoRA
│   ├── run_pipeline.py   # Điểm khởi chạy chính
│   └── report.py         # Tạo báo cáo
├── output/               # Kết quả sinh ra
│   ├── phase1_results.json
│   ├── phase3_results.json
│   ├── report_vi.md      # Báo cáo tiếng Việt
│   ├── report_en.md      # Báo cáo tiếng Anh
│   └── lora_adapter/best/ # Adapter tinh chỉnh (~12.5 MB)
└── docs/
    ├── execution_report.md     # Báo cáo thực thi (tiếng Việt)
    ├── execution_report_en.md  # Execution report (English)
    └── PROJECT_ANALYSIS.md     # Phân tích kỹ thuật
```

### Cách Sử Dụng

```bash
# Pipeline đầy đủ (4 giai đoạn)
python src/run_pipeline.py

# Chỉ đánh giá baseline
python src/run_pipeline.py --skip-finetune

# Tạo lại báo cáo từ kết quả có sẵn
python src/run_pipeline.py --report-only

# Dùng mô hình khác
python src/run_pipeline.py --model knowledgator/gliner2-multitask-large-v0.5

# Ghi đè siêu tham số
python src/run_pipeline.py --epochs 5 --batch-size 4
```

### Sử Dụng Mô Hình Tinh Chỉnh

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
```

### Tài Liệu

- 📊 **[PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md)** — Phân tích kỹ thuật đầy đủ
- 🇬🇧 **[execution_report_en.md](execution_report_en.md)** — Full execution report (English)
- 🇻🇳 **[execution_report.md](execution_report.md)** — Báo cáo thực thi đầy đủ (Tiếng Việt)
- 📈 **[FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md)** — Tóm tắt kết quả song ngữ
- 🇬🇧 **[output/report_en.md](output/report_en.md)** — Model evaluation (English)
- 🇻🇳 **[output/report_vi.md](output/report_vi.md)** — Đánh giá mô hình (Tiếng Việt)

### Yêu Cầu Hệ Thống

- Python 3.8+
- PyTorch với CUDA (khuyến nghị GPU)
- Thư viện GLiNER2 (có sẵn trong thư mục `GLiNER2/`)

### Giấy Phép

Apache License 2.0

---

## 📊 Performance Highlights | Điểm Nổi Bật

### Best Performing Entities | Thực Thể Hoạt Động Tốt Nhất

| Entity | F1 Score | Precision | Recall |
|--------|----------|-----------|--------|
| `DATETIME` | 62.79% | 58.21% | 68.16% |
| `LOCATION` | 61.02% | 60.91% | 61.12% |
| `PERSON` | 57.78% | 56.80% | 58.81% |
| `AGE` | 57.77% | 42.57% | 89.83% |
| `ORGANIZATION` | 57.41% | 57.51% | 57.32% |

### Most Improved | Cải Thiện Nhiều Nhất

| Entity | Improvement |
|--------|-------------|
| `AGE` | +46.50 pp |
| `LAW` | +43.65 pp |
| `ORGANIZATION` | +36.48 pp |
| `DATETIME` | +33.19 pp |
| `LOCATION` | +29.44 pp |

---

## 🚀 Quick Links | Liên Kết Nhanh

- 📖 [GLiNER2 Documentation](GLiNER2/README.md)
- 🎓 [GLiNER2 Tutorials](GLiNER2/tutorial/)
- 🏗️ [Architecture Plan](ARCHITECTURE_PLAN.md)
- 📊 [Project Analysis](PROJECT_ANALYSIS.md)
- 🇻🇳 [Báo cáo Tiếng Việt](output/report_vi.md)
- 🇬🇧 [English Report](output/report_en.md)

---

**Status:** ✅ Pipeline completed successfully | Hoàn tất thành công  
**Last Updated:** March 7, 2026 | 07/03/2026
