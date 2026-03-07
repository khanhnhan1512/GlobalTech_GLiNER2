# Báo Cáo Thực Thi Dự Án — Pipeline NER Tiếng Việt với GLiNER2

**Ngày thực hiện:** 07/03/2026  
**Người thực hiện:** GlobalTech AI Team  
**Môi trường:** Windows 10, Python (Anaconda), NVIDIA GeForce RTX 3070, CUDA + FP16  
**Mô hình nền:** `fastino/gliner2-base-v1`  
**Trạng thái:** ✅ Hoàn tất toàn bộ pipeline

---

## 1. Tổng Quan Dự Án

Dự án xây dựng một pipeline nhận diện thực thể có tên (Named Entity Recognition - NER) cho văn bản tiếng Việt, sử dụng thư viện **GLiNER2**. Mục tiêu chính là:

1. Đánh giá hiệu năng của mô hình GLiNER2 gốc (chưa tinh chỉnh) trên dữ liệu tiếng Việt.
2. Chuẩn hóa và hợp nhất dữ liệu huấn luyện từ nhiều nguồn khác nhau.
3. Tinh chỉnh mô hình bằng phương pháp **LoRA** (Low-Rank Adaptation) trên tập dữ liệu đã hợp nhất.
4. Đánh giá lại mô hình sau tinh chỉnh và tạo báo cáo so sánh.

Pipeline nhận diện **12 loại thực thể**: `PERSON`, `ORGANIZATION`, `LOCATION`, `DATETIME`, `DISEASE`, `ROLE`, `QUANTITY`, `LAW`, `EVENT`, `AGE`, `GENDER`, `TRANSPORTATION`.

---

## 2. Cấu Hình Môi Trường

| Thành phần | Chi tiết |
|------------|---------|
| Hệ điều hành | Windows 10 (Build 26200) |
| Python | Anaconda (conda environment) |
| Deep Learning | PyTorch + CUDA |
| GPU | NVIDIA GeForce RTX 3070 |
| CUDA | Khả dụng — `torch.cuda.is_available() = True` |
| Mixed Precision | FP16 — bật sẵn trong cấu hình |
| Thư viện NER | GLiNER2 v1.2.4 (bản cục bộ) |
| Mô hình encoder | `fastino/gliner2-base-v1` (DeBERTa-v3 based, ~205M params) |

---

## 3. Dữ Liệu Sử Dụng

| Tập dữ liệu | Số mẫu | Ghi chú |
|-------------|--------|---------|
| `train_company.jsonl` | 18.313 | Dữ liệu gốc, nhãn chuẩn |
| `train_synthetic_1.jsonl` | 283 | Dữ liệu tổng hợp IT, đã chuẩn hóa nhãn |
| **Tổng hợp nhất** (`train_merged.jsonl`) | **18.596** | |
| Tập huấn luyện (85%) | 15.807 | `train_merged_train_split.jsonl` |
| Tập xác thực (15%) | 2.789 | `train_merged_val_split.jsonl` |
| Tập kiểm tra | 2.036 | `test_company.jsonl` (không dùng để huấn luyện) |

> **Lưu ý:** `train_synthetic_2~4.jsonl` tồn tại trong thư mục `data/` nhưng chưa được đưa vào huấn luyện. Đây là điểm cải tiến cho vòng lặp tiếp theo.

---

## 4. Các Bước Thực Hiện (Pipeline)

### Phase 1 — Đánh giá Baseline ✅

Mô hình `fastino/gliner2-base-v1` (chưa tinh chỉnh) được đánh giá trên 2.036 mẫu kiểm tra. Quét 5 ngưỡng tin cậy từ 0.3 đến 0.7. Kết quả được lưu vào `output/phase1_results.json`.

**Kết quả tốt nhất (ngưỡng 0.7):**
- Micro F1: **21.31%**
- Micro Precision: 20.86%
- Micro Recall: 21.77%
- Macro F1: 15.70%

### Phase 2 — Chuẩn hóa & Hợp nhất Dữ liệu ✅

- Ánh xạ tất cả nhãn từ dữ liệu tổng hợp (tiếng Việt dạng nhiều biến thể) về 12 nhãn chuẩn qua `LABEL_MAP` trong `config.py`.
- Các nhãn không ánh xạ được đánh dấu `UNKNOWN` và bị loại khỏi tập huấn luyện (75 loại nhãn, xem chi tiết ở Phụ lục).
- Hợp nhất dữ liệu công ty và dữ liệu tổng hợp đã chuẩn hóa.
- Chia tập train/val theo tỉ lệ 85/15.
- Kết quả audit lưu vào `output/normalize_audit.jsonl`.

### Phase 3a — Tinh chỉnh LoRA ✅

| Tham số | Giá trị |
|---------|---------|
| Phương pháp | LoRA (Low-Rank Adaptation) |
| LoRA Rank (r) | 16 |
| LoRA Alpha (α) | 32.0 |
| LoRA Dropout | 0.05 |
| Module điều chỉnh | encoder, span_rep, classifier, count_embed, count_pred |
| Số epoch | 2 |
| Batch size huấn luyện | 2 |
| Learning rate (encoder) | 1e-5 |
| Learning rate (task) | 5e-4 |
| Scheduler | Linear |
| Mixed Precision | FP16 ✅ |
| Early stopping | Bật (patience = 3) |
| Đánh giá định kỳ | Mỗi 500 bước trên tập xác thực |
| Checkpoint lưu | checkpoint-13000, checkpoint-13500, checkpoint-14000, final |
| Adapter tốt nhất | `output/lora_adapter/best/` (~12.5 MB) |

### Phase 3b — Đánh giá Mô hình Tinh chỉnh ✅

Mô hình tinh chỉnh được đánh giá trên cùng 2.036 mẫu kiểm tra với cùng cấu hình ngưỡng. Kết quả lưu vào `output/phase3_results.json`.

**Kết quả tốt nhất (ngưỡng 0.7):**
- Micro F1: **49.45%** (▲ +28.14 pp so với baseline)
- Micro Precision: 43.02% (▲ +22.16 pp)
- Micro Recall: 58.14% (▲ +36.37 pp)
- Macro F1: 42.14% (▲ +26.44 pp)

### Phase 4 — Tạo Báo cáo Song Ngữ ✅

Báo cáo so sánh đầy đủ baseline vs. tinh chỉnh được tạo tự động:
- Tiếng Việt: `output/report_vi.md`
- English: `output/report_en.md`

---

## 5. Kết Quả Chi Tiết

### 5.1 Tổng Hợp Theo Ngưỡng

#### Phase 1 — Baseline

| Ngưỡng | Precision | Recall | Micro F1 | Macro F1 |
|--------|-----------|--------|----------|----------|
| 0.3 | 12.03% | 30.21% | 17.21% | 14.31% |
| 0.4 | 14.06% | 28.41% | 18.81% | 15.14% |
| 0.5 | 16.14% | 26.52% | 20.07% | 15.71% |
| 0.6 | 18.46% | 24.41% | 21.02% | 15.98% |
| **0.7** ⭐ | **20.86%** | **21.77%** | **21.31%** | **15.70%** |

#### Phase 3 — Sau Fine-tuning

| Ngưỡng | Precision | Recall | Micro F1 | Macro F1 |
|--------|-----------|--------|----------|----------|
| 0.3 | 19.53% | 67.36% | 30.28% | 25.36% |
| 0.4 | 24.70% | 65.59% | 35.89% | 29.71% |
| 0.5 | 30.20% | 63.69% | 40.97% | 34.03% |
| 0.6 | 36.28% | 61.39% | 45.60% | 38.22% |
| **0.7** ⭐ | **43.02%** | **58.14%** | **49.45%** | **42.14%** |

### 5.2 So Sánh Tổng Hợp (Ngưỡng 0.7 — Tốt nhất)

| Chỉ số | Baseline | Fine-tuned | Thay đổi |
|--------|----------|------------|---------|
| Micro Precision | 20.86% | 43.02% | ▲ **+22.16 pp** |
| Micro Recall | 21.77% | 58.14% | ▲ **+36.37 pp** |
| **Micro F1** | **21.31%** | **49.45%** | ▲ **+28.14 pp** |
| Macro F1 | 15.70% | 42.14% | ▲ **+26.44 pp** |
| Total TP | 1.704 | 4.552 | ▲ +2.848 |
| Total FP | 6.463 | 6.029 | ▼ -434 |
| Total FN | 6.125 | 3.277 | ▼ -2.848 |

> **Kết luận tổng thể:** Micro F1 tăng từ **21.31% → 49.45%** — cải thiện **+28.14 điểm phần trăm** (gần gấp đôi). Không có nhãn nào bị giảm hiệu suất.

### 5.3 So Sánh Từng Loại Thực Thể (Ngưỡng 0.7)

| Loại thực thể | F1 Baseline | F1 Fine-tuned | Thay đổi |
|---------------|------------|--------------|---------|
| `PERSON` | 30.78% | 57.78% | ▲ +27.00 pp |
| `ORGANIZATION` | 20.93% | 57.41% | ▲ +36.48 pp |
| `LOCATION` | 31.58% | 61.02% | ▲ +29.44 pp |
| `DATETIME` | 29.60% | 62.79% | ▲ +33.19 pp |
| `DISEASE` | 13.30% | 41.75% | ▲ +28.45 pp |
| `ROLE` | 10.25% | 32.53% | ▲ +22.28 pp |
| `QUANTITY` | 27.67% | 39.75% | ▲ +12.08 pp |
| `LAW` | **0.30%** | **43.95%** | ▲ **+43.65 pp** ⭐ |
| `EVENT` | 5.30% | 17.88% | ▲ +12.58 pp |
| `AGE` | 11.27% | 57.77% | ▲ **+46.50 pp** ⭐ |
| `GENDER` | 3.29% | 15.35% | ▲ +12.06 pp |
| `TRANSPORTATION` | 4.10% | 17.75% | ▲ +13.65 pp |

**Cải thiện nổi bật nhất:**
- `AGE`: 11.27% → 57.77% **(+46.50 pp)** — từ rất kém thành tốt
- `LAW`: 0.30% → 43.95% **(+43.65 pp)** — từ gần như không nhận diện được thành hoạt động ổn
- `ORGANIZATION`: 20.93% → 57.41% **(+36.48 pp)**
- `DATETIME`: 29.60% → 62.79% **(+33.19 pp)**

**Nhãn còn cần cải thiện:**
- `GENDER` (F1 = 15.35%): Precision rất thấp (8.44%), mô hình đoán nhầm nhiều
- `TRANSPORTATION` (F1 = 17.75%): Tương tự GENDER, Precision chỉ 10.34%
- `EVENT` (F1 = 17.88%): Recall chỉ 19.57%, bỏ sót nhiều

---

## 6. Cấu Trúc Thư Mục Đầu Ra (`output/`)

```
output/
├── phase1_results.json           ← Kết quả đánh giá baseline (Phase 1)
├── phase3_results.json           ← Kết quả đánh giá fine-tuned (Phase 3b)
├── report_vi.md                  ← Báo cáo tự động bằng tiếng Việt (Phase 4)
├── train_merged.jsonl            ← Dữ liệu huấn luyện đã hợp nhất (18.596 mẫu)
├── train_merged_train_split.jsonl← Tập huấn luyện (15.807 mẫu)
├── train_merged_val_split.jsonl  ← Tập xác thực (2.789 mẫu)
├── normalize_audit.jsonl         ← Nhật ký chuẩn hóa nhãn chi tiết
└── lora_adapter/
    ├── best/                     ← Adapter tốt nhất (theo val_loss) ← DÙNG ĐỂ TRIỂN KHAI
    │   ├── adapter_config.json
    │   └── adapter_weights.safetensors  (~12.5 MB)
    ├── final/                    ← Adapter tại epoch cuối
    ├── checkpoint-13000/
    ├── checkpoint-13500/
    ├── checkpoint-14000/
    └── training_config.json
```

---

## 7. Các Vấn Đề Gặp Phải và Hướng Xử Lý

### Vấn đề 1 — Unicode encoding trên Windows

**Mô tả:** Lỗi `UnicodeDecodeError` khi đọc file `.jsonl` tiếng Việt từ terminal trên Windows do hệ thống dùng encoding `cp1252` mặc định.

**Giải pháp:** Luôn chỉ định `encoding='utf-8'` khi mở file Python chứa văn bản tiếng Việt:
```python
open('file.jsonl', encoding='utf-8')
```

### Vấn đề 2 — Pipeline bị gián đoạn sau Phase 3a (lần chạy trước)

**Mô tả:** Lần chạy trước (03/03/2026) đã hoàn thành Phase 3a (tinh chỉnh, lưu adapter) nhưng dừng trước Phase 3b, khiến `phase3_results.json` không được tạo ra.

**Giải pháp:** Chạy lại toàn bộ pipeline. Pipeline tự động bỏ qua Phase 1 do `phase1_results.json` đã tồn tại, tiết kiệm thời gian đáng kể.

### Vấn đề 3 — 75 biến thể nhãn không ánh xạ được

**Mô tả:** Dữ liệu tổng hợp sử dụng nhiều tên nhãn không thống nhất (ví dụ: `số_tiền`, `chức vụ` có dấu cách, `phần mềm`, `nguoi`...) mà `LABEL_MAP` chưa bao phủ.

**Trạng thái hiện tại:** Các nhãn này bị đánh dấu `UNKNOWN` và loại khỏi dữ liệu huấn luyện. Không ảnh hưởng đến chất lượng nhưng làm mất một số mẫu huấn luyện có giá trị.

**Khuyến nghị:** Bổ sung các biến thể này vào `LABEL_MAP` trong `src/config.py` (xem Phụ lục), sau đó chạy lại từ Phase 2.

---

## 8. Đánh Giá Tổng Thể và Khuyến Nghị

### Kết luận

Fine-tuning LoRA trên tập dữ liệu tiếng Việt hợp nhất đã mang lại **cải thiện toàn diện và đáng kể** trên tất cả 12 loại thực thể. Mô hình đã sẵn sàng cho kiểm thử thực tế.

| Hạng mục | Đánh giá |
|----------|----------|
| Tổng thể | ✅ Cải thiện mạnh — Micro F1 tăng gần gấp đôi |
| Nhãn chung (PERSON, ORG, LOC, TIME) | ✅ Đạt F1 > 57% — hoạt động tốt |
| Nhãn đặc thù VN (LAW, DISEASE) | ✅ Cải thiện vượt trội từ gần 0% |
| Nhãn dạng ngắn (AGE) | ✅ F1 = 57.77%, Recall = 89.83% |
| Nhãn ít dữ liệu (GENDER, TRANSPORTATION) | ⚠️ Precision thấp, vẫn cần cải thiện |
| Kích thước adapter | ✅ Chỉ ~12.5 MB, dễ triển khai |

### Bước Tiếp Theo (Ưu tiên)

| Ưu tiên | Công việc |
|---------|-----------|
| 🔴 Cao | Bổ sung `train_synthetic_2~4.jsonl` vào `TRAIN_SYNTHETIC_PATHS` trong `config.py` và chạy lại từ Phase 2 để tăng lượng dữ liệu huấn luyện |
| 🔴 Cao | Cập nhật `LABEL_MAP` để bao phủ 75 biến thể nhãn chưa được ánh xạ (đặc biệt: `số_tiền`, `chức vụ`, `phần mềm`, `nguoi`) |
| 🟡 Trung bình | Phân tích FP/FN cụ thể cho `GENDER`, `TRANSPORTATION`, `EVENT` để tìm hiểu nguyên nhân Precision thấp |
| 🟡 Trung bình | Thử nghiệm ngưỡng riêng từng nhãn (per-class threshold) thay vì một ngưỡng chung |
| 🟢 Thấp | Tăng `num_epochs` hoặc thử mô hình lớn hơn (`fastino/gliner2-large-v1`) để cải thiện thêm |
| 🟢 Thấp | Thêm các ví dụ không có thực thể (negative examples) vào dữ liệu tổng hợp để giảm over-prediction |

---

## Phụ lục — Nhãn Chưa Ánh Xạ Được (UNKNOWN)

Các nhãn dưới đây xuất hiện trong dữ liệu tổng hợp nhưng chưa có trong `LABEL_MAP`. Cần được xem xét và bổ sung:

| Nhóm | Nhãn cần thêm | Ánh xạ đề xuất |
|------|--------------|----------------|
| Tiền / Số tiền | `số_tiền`, `số tiền`, `so_tien`, `sotien`, `Số tiền`, `amount` | `QUANTITY` |
| Chức vụ (có khoảng trắng) | `chức vụ`, `Chức vụ`, `chucvu`, `position` | `ROLE` |
| Phần mềm | `phần mềm`, `phan_mềm`, `Phần mềm`, `phanmem`, `software` | `ORGANIZATION` |
| Hợp đồng / Điều khoản | `điều khoản`, `Điều khoản`, `hợp đồng`, `clause`, `legal_clause` | `LAW` |
| Người (biến thể) | `nguoi`, `nhan_vien` | `PERSON` |
| Ngày tháng (biến thể) | `ngày tháng`, `ngày_tháng_năm`, `date` | `DATETIME` |
| Địa điểm (biến thể) | `địa điểm`, `tỉnh_thành` | `LOCATION` |
| Sự kiện (biến thể) | `sự kiện` | `EVENT` |

---

## 9. Tài Liệu Dự Án | Project Documentation

Tất cả các báo cáo đều có **phiên bản tiếng Việt và tiếng Anh**:

### Báo cáo chính | Main Reports

| Tài liệu | Tiếng Việt 🇻🇳 | English 🇬🇧 |
|----------|----------------|-------------|
| Tóm tắt kết quả \| Results Summary | [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) | [FINAL_RESULTS_SUMMARY.md](FINAL_RESULTS_SUMMARY.md) |
| Báo cáo thực thi \| Execution Report | [execution_report.md](execution_report.md) | [execution_report_en.md](execution_report_en.md) |
| Báo cáo đánh giá \| Evaluation Report | [output/report_vi.md](output/report_vi.md) | [output/report_en.md](output/report_en.md) |
| Phân tích dự án \| Project Analysis | — | [PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md) |
| Hướng dẫn \| README | [README.md](README.md) | [README.md](README.md) |
| Danh mục báo cáo \| Reports Index | [REPORTS_INDEX.md](REPORTS_INDEX.md) | [REPORTS_INDEX.md](REPORTS_INDEX.md) |

### Kết quả JSON | JSON Results
- `output/phase1_results.json` — Baseline evaluation
- `output/phase3_results.json` — Fine-tuned evaluation

---

*Báo cáo cập nhật lần cuối: 07/03/2026 — Phiên làm việc hoàn tất.*
