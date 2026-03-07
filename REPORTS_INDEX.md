# Danh Mục Báo Cáo | Reports Index

Tất cả các báo cáo trong dự án này đều có **phiên bản tiếng Việt và tiếng Anh**.  
All reports in this project are available in **both Vietnamese and English versions**.

---

## 📋 Báo Cáo Chính | Main Reports

### 1. Tóm Tắt Kết Quả | Results Summary

| 🇻🇳 Tiếng Việt | 🇬🇧 English |
|----------------|-------------|
| Xem phần tiếng Việt trong [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) | See English section in [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) |

**Nội dung | Content:**
- So sánh tổng hợp baseline vs. fine-tuned | Overall baseline vs. fine-tuned comparison
- Top 5 cải thiện nổi bật | Top 5 improvements
- Thống kê dữ liệu | Data statistics
- Hướng dẫn sử dụng mô hình | Model usage guide

---

### 2. Báo Cáo Thực Thi | Execution Report

| 🇻🇳 Tiếng Việt | 🇬🇧 English |
|----------------|-------------|
| [execution_report.md](execution_report.md) | [execution_report_en.md](execution_report_en.md) |

**Nội dung | Content:**
- Các bước thực hiện chi tiết | Detailed execution steps
- Vấn đề gặp phải và giải pháp | Issues encountered and solutions
- Cấu hình môi trường | Environment configuration
- Kết quả từng giai đoạn | Phase-by-phase results
- Khuyến nghị tiếp theo | Next recommendations

---

### 3. Báo Cáo Đánh Giá Mô Hình | Model Evaluation Report

| 🇻🇳 Tiếng Việt | 🇬🇧 English |
|----------------|-------------|
| [output/report_vi.md](output/report_vi.md) | [output/report_en.md](output/report_en.md) |

**Nội dung | Content:**
- Kết quả chi tiết theo ngưỡng | Detailed results by threshold
- So sánh từng loại thực thể | Per-entity type comparison
- Báo cáo chuẩn hóa dữ liệu | Data normalization report
- Bảng ánh xạ nhãn | Label mapping table
- Cấu hình huấn luyện | Training configuration

---

### 4. Phân Tích Dự Án | Project Analysis

| 🇬🇧 English |
|-------------|
| [PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md) |

**Nội dung | Content:**
- Tổng quan kiến trúc | Architecture overview
- Luồng dữ liệu | Data flow
- Công nghệ sử dụng | Technology stack
- Module chính | Key modules
- Ghi chú triển khai | Implementation notes

---

## 📊 Kết Quả JSON | JSON Results

| File | Mô tả | Description |
|------|-------|-------------|
| [output/phase1_results.json](output/phase1_results.json) | Kết quả đánh giá baseline | Baseline evaluation results |
| [output/phase3_results.json](output/phase3_results.json) | Kết quả đánh giá fine-tuned | Fine-tuned evaluation results |

---

## 🎯 Mô Hình | Models

| Loại | Đường dẫn | Kích thước | Mô tả |
|------|-----------|-----------|-------|
| LoRA Adapter (Best) | `output/lora_adapter/best/` | ~12.5 MB | Adapter tốt nhất theo validation loss |
| LoRA Adapter (Final) | `output/lora_adapter/final/` | ~12.5 MB | Adapter tại epoch cuối |
| Checkpoints | `output/lora_adapter/checkpoint-*` | ~12.5 MB each | Các checkpoint trung gian |

---

## 📈 Kết Quả Nhanh | Quick Results

### Micro F1 Score

```
Baseline:    21.31% ████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
Fine-tuned:  49.45% ████████████████████████████████████████░░░░░
                    ▲ +28.14 pp (132% improvement)
```

### Top Entity Types (F1 Score)

| Rank | Entity | Baseline | Fine-tuned | Improvement |
|------|--------|----------|------------|-------------|
| 🥇 | `DATETIME` | 29.60% | **62.79%** | +33.19 pp |
| 🥈 | `LOCATION` | 31.58% | **61.02%** | +29.44 pp |
| 🥉 | `PERSON` | 30.78% | **57.78%** | +27.00 pp |

---

## 🔧 Cấu Hình | Configuration

| Tham số<br>Parameter | Giá trị<br>Value |
|---------|-------|
| Base Model | `fastino/gliner2-base-v1` |
| Method | LoRA (r=16, α=32) |
| Epochs | 2 |
| Training Samples | 15,807 |
| Validation Samples | 2,789 |
| Test Samples | 2,036 |
| GPU | NVIDIA RTX 3070 + FP16 |

---

## 📞 Liên Hệ | Contact

**Team:** GlobalTech AI Team  
**Date:** March 7, 2026 | 07/03/2026

---

*Tài liệu này được cập nhật tự động | This document is automatically updated*
