# Vietnamese NER Pipeline — BERT → Qwen

Pipeline nhận diện thực thể có tên (NER) cho văn bản đa ngôn ngữ (VI/ZH/EN).  
Kiến trúc: **XLM-RoBERTa** chọn top-K nhãn phù hợp → **Qwen2.5-1.5B** (QLoRA) sinh kết quả NER dạng JSON.

---

## Kiến trúc

```
Văn bản đầu vào
      │
      ▼
┌─────────────────────────────────┐
│  BERT Label Router              │
│  XLM-RoBERTa-base (multilingual)│
│  → top-K nhãn phù hợp với text  │
└────────────────┬────────────────┘
                 │  top-K nhãn + mô tả
                 ▼
┌─────────────────────────────────┐
│  Qwen2.5-1.5B-Instruct          │
│  + QLoRA adapter (fine-tuned)   │
│  Input:  prompt có nhãn + mô tả │
│  Output: JSON [{text, label}…]  │
└─────────────────────────────────┘
```

**Tại sao BERT router?**  
Dataset có ~1000+ nhãn khác nhau (open-label). Nhét toàn bộ vào prompt → token limit. BERT chọn ~20 nhãn khả năng cao nhất cho từng văn bản (Recall@15 ≈ 85–90%), giữ prompt ngắn và Qwen focus vào đúng loại thực thể.

---

## Cài đặt

**Yêu cầu:** Python 3.8+, PyTorch 2.x với CUDA, GPU ≥ 8 GB VRAM (RTX 3070 là minimum cho QLoRA Qwen 1.5B).

```bash
# 1. Tạo conda env (hoặc dùng venv)
conda create -n ner-pipeline python=3.10
conda activate ner-pipeline

# 2. Cài PyTorch với đúng CUDA version của GPU
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6
# pip install torch --index-url https://download.pytorch.org/whl/cu121 # CUDA 12.1
# pip install torch --index-url https://download.pytorch.org/whl/cu118 # CUDA 11.8

# 3. Cài các thư viện còn lại
pip install -r requirements.txt
```

---

## Chạy nhanh

```bash
cd src

# Full pipeline: normalise data → train BERT → train Qwen → eval
python run_pipeline.py --qwen-only \
    --train-file ../data/train/train_final_85_rich_desc.jsonl \
    --test-file  ../data/test/test_final_15_rich_desc.jsonl \
    --label-strategy bert \
    --open-labels \
    --run-id my_run_v1

# Smoke test (500 train samples, 100 test samples, 1 epoch — ~35 phút)
bash scripts/smoke_test.sh
bash scripts/smoke_test.sh --freq   # nhanh hơn, không train BERT
```

Kết quả lưu tại `output/runs/<run_id>/`:
- `phase_qwen_results.json` — F1/P/R theo từng nhãn
- `phase_qwen_results.csv` — bảng CSV
- `qwen_adapter/best/` — LoRA adapter đã train

---

## Cấu trúc repo

```
My_GLiNER2/
├── data/
│   ├── train/
│   │   └── train_final_85_rich_desc.jsonl   # 313k ví dụ, có mô tả nhãn
│   └── test/
│       └── test_final_15_rich_desc.jsonl    # 55k ví dụ
│
├── src/                          # Logic pipeline chính
│   ├── run_pipeline.py           # Entry point — CLI chạy pipeline
│   ├── config.py                 # Tất cả config, label map, PipelineConfig dataclass
│   ├── bert_label_classifier.py  # BERT router: train + inference
│   ├── label_store.py            # FrequencyLabelSelector + LabelVectorStore (FAISS)
│   ├── qwen_train.py             # QLoRA SFT fine-tuning
│   ├── qwen_ner.py               # QwenNERBackend: inference với adapter
│   ├── qwen_prompt.py            # Prompt format duy nhất (train = serve = eval)
│   ├── data_normalize.py         # Chuẩn hoá + merge + split train/val
│   ├── evaluate.py               # Tính P/R/F1
│   ├── report.py                 # Sinh CSV report
│   ├── model_factory.py          # Factory load BERT/Qwen backend
│   ├── llm_ner.py                # LLMNERClient (OpenRouter API, để so sánh)
│   └── ner_backend.py            # Abstract base class NERBackend
│
├── scripts/
│   ├── smoke_test.sh             # End-to-end smoke test với data nhỏ
│   ├── ner_gateway.py            # Production: BERT router + Qwen (port 18003)
│   ├── ner_proxy.py              # Production: sentence-split proxy cho vLLM (port 18002)
│   ├── host_vllm.sh              # Khởi động vLLM server (port 18001)
│   ├── label_api.py              # API thêm nhãn mới (port 9000)
│   ├── gen_data.py               # Sinh training data mới qua Qwen/vLLM
│   ├── eval_entities.py          # Strict eval với nervaluate/seqeval
│   ├── eval_xlmr_classifier.py   # Đánh giá BERT router độc lập
│   └── train_xlmr_classifier.py  # Train BERT router độc lập
│
├── output/
│   └── runs/
│       └── <run_id>/             # Mỗi run có thư mục riêng, không ghi đè nhau
│           ├── train_merged.jsonl
│           ├── qwen_adapter/best/
│           ├── phase_qwen_results.json
│           └── phase_qwen_results.csv
│
├── requirements.txt
├── environment.yml
└── scripts/smoke_test.sh
```

---

## Pipeline chi tiết

### Các giai đoạn

| Giai đoạn | Mô tả | Thời gian (RTX 3070) |
|---|---|---|
| **Phase 2** | Normalise labels + merge train files + split train/val | ~30s trên 313k mẫu |
| **Phase B** | Train BERT label classifier (XLM-R multi-label) | ~2–4h trên full data |
| **Phase Q1** | Qwen QLoRA SFT (4-bit NF4) | ~6–12h/epoch trên full data |
| **Phase Q2** | Qwen eval trên test set | ~30–60 phút trên 55k mẫu |

### Tất cả CLI flags

```bash
python src/run_pipeline.py [OPTIONS]

# --- Chế độ chạy ---
  --qwen-only           Full pipeline (Phase 2 + BERT + Qwen train + eval)
  --qwen-eval-only      Chỉ eval adapter đã có, bỏ qua train
  --llm-only            Chạy LLM so sánh qua OpenRouter
  --compare a.json b.json   Sinh báo cáo so sánh nhiều kết quả

# --- Data ---
  --run-id NAME         Tên run (default: run_YYYYMMDD_HHMM)
  --train-file PATH     File JSONL train (override mặc định)
  --test-file  PATH     File JSONL test  (override mặc định)
  --open-labels         Lấy nhãn từ data thay vì CANONICAL_LABELS cố định

# --- Label strategy ---
  --label-strategy bert|frequency|faiss    (default: faiss)
  --label-store-top-k N    Top-K nhãn trả về (default: 20)
  --labels-csv PATH        CSV với cột label,description (cho FAISS)

# --- Qwen train ---
  --qwen-epochs N               Số epoch (default: 3)
  --qwen-lr FLOAT               Learning rate (default: 2e-4)
  --qwen-seq-len N              Max sequence length (default: 512, tự nâng lên 1024 nếu dùng description)
  --qwen-max-samples N          Giới hạn N mẫu train (0 = dùng hết)
  --qwen-eval-max-samples N     Giới hạn N mẫu eval (0 = dùng hết)
  --qwen-model HF_ID            Base model (default: Qwen/Qwen2.5-1.5B-Instruct)
  --qwen-adapter-dir PATH       Override thư mục adapter

# --- Ablations (3 Mods) ---
  --qwen-train-num-candidate-labels N   Mod 1: số nhãn trong prompt train
  --qwen-no-hard-negatives              Mod 1: dùng random thay vì hard negatives
  --qwen-no-label-descriptions          Mod 2: tắt mô tả nhãn trong prompt
  --qwen-constrained-decoding           Mod 3: constrain JSON output

# --- BERT continued training ---
  --bert-continue-from RUN_DIR  Tiếp tục train BERT từ run cũ
```

### Format dữ liệu

Mỗi dòng JSONL là một ví dụ:

```json
{
  "input": "Ông Nguyễn Văn A, Giám đốc Công ty TNHH XYZ tại Hà Nội, cho biết...",
  "output": "[{\"text\": \"Nguyễn Văn A\", \"label\": \"PER\"}, {\"text\": \"Giám đốc\", \"label\": \"POSITION\"}, {\"text\": \"Công ty TNHH XYZ\", \"label\": \"ORG\"}, {\"text\": \"Hà Nội\", \"label\": \"LOC\"}]",
  "entity_descriptions": {
    "PER": "Tên người, nhân vật cụ thể (Person)",
    "ORG": "Tổ chức, công ty, đảng phái, cơ quan, hiệp hội (Organization)"
  }
}
```

`entity_descriptions` (có trong `_rich_desc.jsonl`) được dùng cho **Mod 2** — nhúng mô tả vào prompt để Qwen phân biệt nhãn tốt hơn.

---

## Ba chiến lược chọn nhãn

| Strategy | Recall | Tốc độ | Khi nào dùng |
|---|---|---|---|
| `bert` | @15 ≈ 85–90% | Cần train ~2-4h, inference nhanh | **Production, kết quả tốt nhất** |
| `frequency` | @100 ≈ 80% | Không cần train, build tức thì | Smoke test, bootstrap nhanh |
| `faiss` | @20 ≈ 5% | Cần embed, tương đối chậm | Hầu như không dùng |

Chuyển đổi strategy: `--label-strategy bert` (hoặc `frequency`/`faiss`).

---

## Production serving

Ba process chạy song song:

```
Client
  │  POST /ner {"text": "..."}
  ▼
[18003] ner_gateway.py     ← BERT router + gọi xuống 18002
  │  POST /v1/chat/completions
  ▼
[18002] ner_proxy.py       ← sentence-split, forward xuống vLLM
  │
  ▼
[18001] vLLM               ← Qwen2.5 + LoRA adapter
```

**Khởi động (thứ tự quan trọng):**

```bash
# 1. vLLM (GPU process, port 18001)
bash scripts/host_vllm.sh

# 2. ner_proxy (port 18002)
export NO_PROXY=127.0.0.1,localhost
python scripts/ner_proxy.py

# 3. ner_gateway (port 18003)
export NER_RUN_DIR=output/runs/my_run_v1   # thư mục chứa BERT classifier
python scripts/ner_gateway.py
```

**Gọi API:**

```bash
curl -X POST http://localhost:18003/ner \
  -H "Content-Type: application/json" \
  -d '{"text": "Bà Nguyễn Thị Lan làm Giám đốc tại Công ty TNHH ABC ở Hà Nội."}'
```

---

## Thêm nhãn mới

Label API (`scripts/label_api.py`) tự động hoá toàn bộ quy trình thêm entity type mới:

```bash
python scripts/label_api.py --port 9000
```

**Flow:**
1. `POST /labels/check` — kiểm tra nhãn mới có trùng với nhãn hiện có không
2. `POST /labels/generate` — sinh training data mới cho nhãn đó (gọi Qwen/vLLM)
3. `GET /jobs/{job_id}` — theo dõi tiến độ
4. Sau khi sinh data xong → tự động trigger BERT continued training + Qwen SFT retrain

---

## Tuỳ chỉnh

### Đổi base model Qwen

```bash
python src/run_pipeline.py --qwen-only --qwen-model Qwen/Qwen2.5-3B-Instruct ...
```

Các model nhỏ hơn (`0.5B`, `1.5B`) chạy được trên 8 GB VRAM với QLoRA. Model `3B`+ cần ≥ 12 GB.

### Thêm training data

Thêm đường dẫn file JSONL vào `TRAIN_SYNTHETIC_PATHS` trong [src/config.py](src/config.py):

```python
TRAIN_SYNTHETIC_PATHS = [
    os.path.join(DATA_DIR, "train", "train_new_domain.jsonl"),
]
```

### Thay đổi số nhãn BERT trả về

```bash
python src/run_pipeline.py --qwen-only --label-store-top-k 30 ...
```

Tăng `top_k` → recall cao hơn nhưng prompt dài hơn → Qwen chậm hơn. Optimal ≈ 15–25.

### Chỉnh LoRA

Sửa trong [src/config.py](src/config.py):

```python
qwen_lora_r: int = 16        # rank — tăng lên 32/64 để model capacity lớn hơn
qwen_lora_alpha: float = 32  # thường = 2 × lora_r
qwen_lora_dropout: float = 0.05
```

### Ablation 3 Mods

```bash
# Tắt descriptions (Mod 2 off)
python src/run_pipeline.py --qwen-only --qwen-no-label-descriptions ...

# Dùng random negatives thay vì hard negatives (Mod 1 ablation)
python src/run_pipeline.py --qwen-only --qwen-no-hard-negatives ...

# Constrained decoding (Mod 3, chậm hơn ~5x)
python src/run_pipeline.py --qwen-only --qwen-constrained-decoding ...
```

---

## Các script hỗ trợ

| Script | Mục đích |
|---|---|
| `scripts/smoke_test.sh` | End-to-end test với data nhỏ |
| `scripts/eval_entities.py` | Strict eval: nervaluate COR/INC/PAR/MIS + seqeval BIO |
| `scripts/eval_xlmr_classifier.py` | Đánh giá BERT router: Recall@K, mAP |
| `scripts/train_xlmr_classifier.py` | Train BERT router độc lập (không qua run_pipeline) |
| `scripts/show_prompt_parity.py` | Kiểm tra prompt train = prompt serve (byte-for-byte) |
| `scripts/label_similarity.py` | So sánh nhãn mới với nhãn hiện có (cosine similarity) |
| `scripts/merge_rich_desc_csv.py` | Gắn mô tả nhãn vào JSONL dataset |
| `scripts/ner_api_client.py` | Client test NER gateway |

---

## Ghi chú kỹ thuật

- **Prompt parity**: `src/qwen_prompt.py` là nguồn duy nhất cho prompt format. Train, eval offline, và serving dùng đúng một hàm — không có drift.
- **NaN guard**: `GradGuardedTrainer` trong `qwen_train.py` skip optimizer step khi gradient NaN (hay xảy ra với bf16 + QLoRA), bảo vệ adapter khỏi corruption.
- **PyTorch 2.6 compat**: `_guarded_step` được wrap bằng `types.MethodType` để `step.__func__` tồn tại — tránh crash `patch_track_step_called`.
- **Seq length auto-raise**: Khi dùng Mod 2 (descriptions), code tự nâng `max_seq_length` từ 512 lên 1024 để tránh cắt assistant target → NaN loss.
- **Run isolation**: Mỗi run có thư mục riêng `output/runs/<run_id>/`. Có thể chạy song song nhiều experiment mà không xung đột.
