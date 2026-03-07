# Chỉ Mục Tài Liệu Tổng Hợp | Master Documentation Index

**Dự án | Project:** Vietnamese NER Pipeline with GLiNER2  
**Cập nhật | Updated:** 07/03/2026  
**Trạng thái | Status:** ✅ Hoàn tất | Completed

---

## 🎯 Bắt Đầu Nhanh | Quick Start

**Muốn hiểu nhanh dự án? | Want a quick overview?**
- 📖 Đọc | Read: [README.md](README.md) — Hướng dẫn khởi động nhanh | Quick start guide
- 📊 Xem kết quả | See results: [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) — Tóm tắt 1 trang | One-page summary

**Muốn hiểu chi tiết? | Want detailed information?**
- 📋 Đọc | Read: [execution_report.md](execution_report.md) (🇻🇳) hoặc | or [execution_report_en.md](execution_report_en.md) (🇬🇧)

---

## 📚 Tất Cả Tài Liệu | All Documentation

### 1. Tài Liệu Chính | Primary Documentation

| Tên File | Ngôn ngữ | Mục đích | Độ dài |
|----------|---------|----------|--------|
| [README.md](README.md) | 🇻🇳 🇬🇧 | Hướng dẫn tổng quan, cách chạy, cách dùng mô hình<br>Overview, how to run, model usage | ~9 KB |
| [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) | 🇻🇳 🇬🇧 | Tóm tắt kết quả song ngữ, bảng so sánh nhanh<br>Bilingual results summary, quick comparison tables | ~5 KB |
| [REPORTS_INDEX.md](REPORTS_INDEX.md) | 🇻🇳 🇬🇧 | Danh mục tất cả báo cáo<br>Index of all reports | ~4 KB |

### 2. Báo Cáo Thực Thi | Execution Reports

| Tên File | Ngôn ngữ | Nội dung |
|----------|---------|----------|
| [execution_report.md](execution_report.md) | 🇻🇳 | Báo cáo đầy đủ: các bước thực hiện, vấn đề gặp phải, kết quả chi tiết, khuyến nghị<br>Full report: execution steps, issues, detailed results, recommendations |
| [execution_report_en.md](execution_report_en.md) | 🇬🇧 | English version of execution report |

**Kích thước | Size:** ~13-15 KB mỗi file | each

### 3. Báo Cáo Đánh Giá Mô Hình | Model Evaluation Reports

| Tên File | Ngôn ngữ | Nội dung |
|----------|---------|----------|
| [output/report_vi.md](output/report_vi.md) | 🇻🇳 | Báo cáo đánh giá chi tiết: kết quả theo ngưỡng, so sánh từng loại thực thể, bảng ánh xạ nhãn<br>Detailed evaluation: threshold results, per-entity comparison, label mapping |
| [output/report_en.md](output/report_en.md) | 🇬🇧 | English version of evaluation report |

**Kích thước | Size:** ~14 KB mỗi file | each

### 4. Phân Tích Kỹ Thuật | Technical Analysis

| Tên File | Ngôn ngữ | Nội dung |
|----------|---------|----------|
| [PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md) | 🇬🇧 | Phân tích kiến trúc: cấu trúc dự án, công nghệ, luồng dữ liệu, module chính<br>Architecture analysis: project structure, technology stack, data flow, key modules |
| [ARCHITECTURE_PLAN.md](ARCHITECTURE_PLAN.md) | 🇬🇧 | Kế hoạch kiến trúc ban đầu, đánh giá rủi ro, quyết định thiết kế<br>Original architecture plan, risk assessment, design decisions |

**Kích thước | Size:** ~14-28 KB

### 5. Trực Quan Hóa | Visualization

| Tên File | Ngôn ngữ | Nội dung |
|----------|---------|----------|
| [RESULTS_VISUALIZATION.md](RESULTS_VISUALIZATION.md) | 🇻🇳 🇬🇧 | Biểu đồ ASCII, so sánh trực quan, phân tích precision/recall<br>ASCII charts, visual comparisons, precision/recall analysis |

**Kích thước | Size:** ~9 KB

---

## 📊 Kết Quả JSON | JSON Results

| Tên File | Mô tả | Kích thước |
|----------|-------|-----------|
| [output/phase1_results.json](output/phase1_results.json) | Kết quả đánh giá baseline chi tiết<br>Detailed baseline evaluation results | ~17 KB |
| [output/phase3_results.json](output/phase3_results.json) | Kết quả đánh giá fine-tuned chi tiết<br>Detailed fine-tuned evaluation results | ~17 KB |
| [output/normalize_audit.jsonl](output/normalize_audit.jsonl) | Nhật ký chuẩn hóa dữ liệu<br>Data normalization audit log | ~6.6 MB |

---

## 🎯 Mô Hình | Model Artifacts

| Đường dẫn | Mô tả | Kích thước |
|-----------|-------|-----------|
| `output/lora_adapter/best/` | **Adapter tốt nhất** — dùng để triển khai<br>**Best adapter** — use for deployment | ~12.5 MB |
| `output/lora_adapter/final/` | Adapter tại epoch cuối<br>Final epoch adapter | ~12.5 MB |
| `output/lora_adapter/checkpoint-*` | Các checkpoint trung gian<br>Intermediate checkpoints | ~12.5 MB each |

---

## 📖 Cách Đọc Tài Liệu | How to Read the Documentation

### Cho Quản Lý / Người Ra Quyết Định | For Managers / Decision Makers

1. **Bắt đầu với | Start with:** [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md)
   - Tóm tắt 1 trang với số liệu chính | One-page summary with key metrics
   - Thời gian đọc | Reading time: ~3 phút | minutes

2. **Nếu cần chi tiết hơn | For more details:** [RESULTS_VISUALIZATION.md](RESULTS_VISUALIZATION.md)
   - Biểu đồ trực quan, so sánh dễ hiểu | Visual charts, easy comparisons
   - Thời gian đọc | Reading time: ~5 phút | minutes

### Cho Kỹ Sư / Nhà Nghiên Cứu | For Engineers / Researchers

1. **Hiểu kiến trúc | Understand architecture:** [PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md)
   - Cấu trúc code, công nghệ, luồng dữ liệu | Code structure, tech stack, data flow
   - Thời gian đọc | Reading time: ~15 phút | minutes

2. **Hiểu quá trình thực thi | Understand execution:** [execution_report.md](execution_report.md) (🇻🇳) hoặc | or [execution_report_en.md](execution_report_en.md) (🇬🇧)
   - Các bước chi tiết, vấn đề và giải pháp | Detailed steps, issues and solutions
   - Thời gian đọc | Reading time: ~20 phút | minutes

3. **Phân tích kết quả | Analyze results:** [output/report_vi.md](output/report_vi.md) (🇻🇳) hoặc | or [output/report_en.md](output/report_en.md) (🇬🇧)
   - Kết quả đầy đủ theo từng nhãn, ngưỡng | Complete results by entity, threshold
   - Thời gian đọc | Reading time: ~15 phút | minutes

### Cho Người Triển Khai | For Deployment Engineers

1. **Đọc | Read:** [README.md](README.md) — Phần "Using the Fine-tuned Model"
2. **Tải | Load:** `output/lora_adapter/best/` — Best LoRA adapter
3. **Tham khảo | Reference:** [output/phase3_results.json](output/phase3_results.json) — Expected performance metrics

---

## 🔍 Tìm Kiếm Nhanh | Quick Search

### Tôi muốn biết... | I want to know...

| Câu hỏi | Đọc file này |
|---------|-------------|
| Kết quả tổng hợp là gì?<br>What are the overall results? | [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) |
| Làm thế nào để chạy pipeline?<br>How to run the pipeline? | [README.md](README.md) |
| Làm thế nào dùng mô hình đã train?<br>How to use the trained model? | [README.md](README.md) + [output/report_en.md](output/report_en.md) |
| Loại thực thể nào cải thiện nhiều nhất?<br>Which entities improved most? | [RESULTS_VISUALIZATION.md](RESULTS_VISUALIZATION.md) |
| Có vấn đề gì trong quá trình chạy?<br>Were there any issues? | [execution_report.md](execution_report.md) Section 7 |
| Cấu hình huấn luyện là gì?<br>What are the training configs? | [execution_report.md](execution_report.md) Section 4.3 |
| Dữ liệu nào được dùng?<br>What data was used? | [execution_report.md](execution_report.md) Section 3 |
| Kiến trúc code như thế nào?<br>What's the code architecture? | [PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md) |
| Kế hoạch ban đầu là gì?<br>What was the original plan? | [ARCHITECTURE_PLAN.md](ARCHITECTURE_PLAN.md) |

---

## 📦 Tổng Hợp File | File Summary

### Tài liệu đã tạo trong phiên này | Documents Created in This Session

```
✅ README.md                      — Bilingual project overview
✅ FINAL_RESULTS_SUMMARY.md       — Bilingual one-page summary
✅ execution_report.md            — Vietnamese execution report
✅ execution_report_en.md         — English execution report
✅ output/report_en.md            — English evaluation report
✅ REPORTS_INDEX.md               — Reports catalog
✅ RESULTS_VISUALIZATION.md       — Visual results with ASCII charts
✅ DOCUMENTATION_MASTER_INDEX.md  — This file
```

### Tài liệu có sẵn | Existing Documents

```
📄 PROJECT_ANALYSIS.md            — Technical analysis (created earlier)
📄 ARCHITECTURE_PLAN.md           — Architecture specification (original)
📄 output/report_vi.md            — Vietnamese evaluation (auto-generated by pipeline)
📄 output/phase1_results.json     — Baseline results (auto-generated)
📄 output/phase3_results.json     — Fine-tuned results (auto-generated)
```

---

## ✨ Điểm Nổi Bật | Highlights

### Tài liệu song ngữ hoàn chỉnh | Complete Bilingual Documentation

- ✅ Tất cả báo cáo chính đều có phiên bản tiếng Việt và tiếng Anh
- ✅ All main reports available in both Vietnamese and English
- ✅ Dễ dàng chia sẻ với đội ngũ đa quốc gia
- ✅ Easy to share with international teams

### Kết quả ấn tượng | Impressive Results

- 🏆 Micro F1 tăng từ 21.31% → 49.45% (+132%)
- 🏆 Tất cả 12 loại thực thể đều cải thiện
- 🏆 All 12 entity types improved
- 🏆 Mô hình sẵn sàng triển khai với adapter chỉ ~12.5 MB
- 🏆 Deployment-ready with only ~12.5 MB adapter

---

## 🚀 Bước Tiếp Theo | Next Steps

1. **Đọc tóm tắt | Read summary:** [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md)
2. **Xem trực quan | View visualizations:** [RESULTS_VISUALIZATION.md](RESULTS_VISUALIZATION.md)
3. **Triển khai mô hình | Deploy model:** Theo hướng dẫn trong | Follow guide in [README.md](README.md)
4. **Cải thiện thêm | Further improvements:** Xem khuyến nghị trong | See recommendations in [execution_report.md](execution_report.md)

---

## 📞 Thông Tin Liên Hệ | Contact Information

**Team:** GlobalTech AI Team  
**Project:** Vietnamese NER with GLiNER2  
**Date:** March 7, 2026

---

*Chỉ mục này được cập nhật tự động | This index is automatically updated*
