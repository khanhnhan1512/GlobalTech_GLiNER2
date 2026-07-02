# Vietnamese NER Pipeline - BERT → Qwen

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
Dataset có nhiều nhãn khác nhau (open-label). Nhét toàn bộ vào prompt → token limit. BERT chọn k nhãn khả năng cao nhất cho từng văn bản, giữ prompt ngắn và Qwen focus vào đúng loại thực thể.

---

## Cài đặt

**Yêu cầu:** Python 3.8+, PyTorch 2.x với CUDA, GPU ≥ 8 GB VRAM.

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
# Full pipeline: split data → train BERT → train Qwen → eval
# (đây là lệnh dùng để tạo ra run tốt nhất hiện tại: open_cross_rich_v3)
python src/run_pipeline.py --qwen-only \
    --train-file data/train/train_final_85_rich_desc.jsonl \
    --test-file  data/test/test_final_15_rich_desc.jsonl \
    --label-strategy bert \
    --run-id open_cross_rich_v3\
    --label-store-top-k 15

# Smoke test (500 train samples, 100 test samples, 1 epoch - ~35 phút)
bash scripts/smoke_test.sh
bash scripts/smoke_test.sh --freq   # nhanh hơn, không train BERT
```

Kết quả lưu tại `output/runs/<run_id>/`:
- `phase_qwen_results.json` - F1/P/R theo từng nhãn
- `phase_qwen_results.csv` - bảng CSV
- `qwen_adapter/best/` - LoRA adapter đã train
- `bert_label_classifier/` - BERT classifier đã train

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
│   ├── run_pipeline.py           # Entry point - CLI chạy pipeline
│   ├── config.py                 # Tất cả config, PipelineConfig dataclass
│   ├── bert_label_classifier.py  # BERT router: train + inference
│   ├── label_store.py            # FrequencyLabelSelector + LabelVectorStore (FAISS)
│   ├── qwen_train.py             # QLoRA SFT fine-tuning
│   ├── qwen_ner.py               # QwenNERBackend: inference với adapter
│   ├── qwen_prompt.py            # Prompt format duy nhất (train = serve = eval)
│   ├── data_normalize.py         # Load + shuffle + split train/val
│   ├── evaluate.py               # Tính P/R/F1
│   ├── report.py                 # Sinh CSV report
│   ├── model_factory.py          # Factory load BERT/Qwen backend
│   └── ner_backend.py            # Abstract base class NERBackend
│
├── scripts/
│   ├── smoke_test.sh             # End-to-end smoke test với data nhỏ
│   ├── ner_gateway.py            # Production: BERT router + Qwen (port 18003)
│   ├── ner_proxy.py              # Production: sentence-split proxy cho vLLM (port 18002)
│   ├── host_vllm.sh              # Khởi động vLLM server (port 18001)
│   ├── label_api.py              # API thêm nhãn mới (port 9000)
│   ├── gen_data.py               # Sinh training data mới qua Qwen/vLLM
│   └── label_similarity.py       # So sánh nhãn mới với nhãn hiện có (dùng bởi label_api)
│
├── output/
│   └── runs/
│       └── <run_id>/             # Mỗi run có thư mục riêng, không ghi đè nhau
│        
│
├── requirements.txt
├── environment.yml
└── scripts/smoke_test.sh
```

---

## Run ID

**Run ID** là tên định danh cho một lần chạy pipeline. Mỗi run có thư mục riêng tại `output/runs/<run_id>/` chứa toàn bộ artifact: BERT classifier, Qwen adapter, kết quả eval - hoàn toàn độc lập với các run khác.

Tạo run mới khi:
- Thay đổi kiến trúc (label strategy, LoRA rank, số epoch…)
- Train trên dataset mới hoặc mở rộng thêm label
- Thử nghiệm hyperparameter khác nhau

**Run tốt nhất hiện tại:** `open_cross_rich_v3`
- Train: `data/train/train_final_85_rich_desc.jsonl` (~313k mẫu)
- Test: `data/test/test_final_15_rich_desc.jsonl` (~55k mẫu)

```bash
python src/run_pipeline.py --qwen-only \
    --train-file data/train/train_final_85_rich_desc.jsonl \
    --test-file  data/test/test_final_15_rich_desc.jsonl \
    --label-strategy bert \
    --run-id open_cross_rich_v3
```

Khi thêm label mới qua Label API, hệ thống tự tạo run mới tên `open_cross_rich_v3_add_<job>` - là bản nâng cấp của `open_cross_rich_v3` với BERT được fine-tune thêm trên data của label mới và Qwen adapter được copy hoặc retrain lại từ đầu.

---

## Pipeline chi tiết

### Các giai đoạn

| Giai đoạn | Mô tả | Thời gian (đo từ run open_cross_rich_v3) |
|---|---|---|
| **Phase 1** | Load train data + shuffle + split train/val | ~20s trên 313k mẫu |
| **Phase 2** | Train BERT label classifier (XLM-R multi-label) | ~2.3h trên 313k mẫu (3 epoch) |
| **Phase 3** | Qwen QLoRA SFT (4-bit NF4) + hard-negative mining | ~18h/epoch (~56h cho 3 epoch full data) |
| **Phase 4** | Qwen eval trên test set | ~14h trên 55k mẫu (~0.9s/mẫu) |

### Tất cả CLI flags

```bash
python src/run_pipeline.py [OPTIONS]

# --- Chế độ chạy ---
  --qwen-only           Full pipeline (Phase 1+2+3+4)
  --qwen-eval-only      Chỉ eval adapter đã có, bỏ qua train
  --compare a.json b.json   Sinh báo cáo so sánh nhiều kết quả

# --- Data ---
  --run-id NAME         Tên run (default: run_YYYYMMDD_HHMM)
  --train-file PATH     File JSONL train (override mặc định)
  --test-file  PATH     File JSONL test  (override mặc định)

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
  "output": {
    "entities": {
      "PER": ["Nguyễn Văn A"],
      "POSITION": ["Giám đốc"],
      "ORG": ["Công ty TNHH XYZ"],
      "LOC": ["Hà Nội"]
    },
    "entity_descriptions": {
      "PER": "Tên người, nhân vật cụ thể (Person)",
      "ORG": "Tổ chức, công ty, đảng phái, cơ quan, hiệp hội (Organization)"
    }
  }
}
```

`entity_descriptions` (có trong `_rich_desc.jsonl`) được dùng để nhúng mô tả vào prompt để Qwen phân biệt nhãn tốt hơn.

---

## Các chiến lược chọn nhãn

| Strategy | Tốc độ | Khi nào dùng |
|---|---|---|
| `bert` | Cần train ~2-4h, inference nhanh | **Production, kết quả tốt nhất** |
| `frequency` | Không cần train, build tức thì | Smoke test, bootstrap nhanh |
| `faiss` | Cần embed, tương đối chậm | Hầu như không dùng |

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
export NER_RUN_DIR=output/runs/my_run_v1   # thư mục run_id mà bạn muốn dùng
python scripts/ner_gateway.py
```

**Gọi API:**

```bash
curl -X POST http://localhost:18003/ner \
  -H "Content-Type: application/json" \
  -d '{"text": "Bà Nguyễn Thị Lan làm Giám đốc tại Công ty TNHH ABC ở Hà Nội."}'
```

---

## Thêm nhãn mới (Label API)

`scripts/label_api.py` là REST API tự động hoá việc thêm entity type mới vào model tốt nhất hiện tại (`open_cross_rich_v3`). Sau khi sinh data, API **tự train tiếp BERT + Qwen**. Việc merge data vào file train gốc là **thủ công** - chỉ merge sau khi bạn tự kiểm tra chất lượng model mới.

### Khởi động

```bash
conda activate ner-pipeline
export NO_PROXY=127.0.0.1,localhost,0.0.0.0
export no_proxy=127.0.0.1,localhost,0.0.0.0

python scripts/label_api.py \
    --port 9000 \
    --best-run-id open_cross_rich_v3 \
    --original-train-file data/train/train_final_85_rich_desc.jsonl \
    --test-file data/test/test_final_15_rich_desc.jsonl \
    --log-file label_api.log
```

Log khởi động phải thấy `Label registry loaded ... 41 labels`. Nếu thấy `registry is empty` → sai đường dẫn `--original-train-file`.

Theo dõi log (terminal khác):
```bash
tail -f label_api.log
```

### Cờ CLI

| Flag | Mặc định | Ý nghĩa |
|---|---|---|
| `--best-run-id` | `open_cross_rich_v3` | Run chứa BERT + Qwen để train tiếp (BẮT BUỘC có cả hai) |
| `--original-train-file` | `train_final_85_rich_desc.jsonl` | Data gốc cho Qwen retrain + registry so nhãn |
| `--test-file` | (rỗng) | Val cho Qwen (không có → tự split 5% từ combined) |
| `--qwen-max-samples` | `0` (dùng hết) | Giới hạn mẫu train Qwen - giảm mạnh thời gian |
| `--qwen-epochs` | `3` | Số epoch Qwen |
| `--skip-qwen-train` | off | **Fast path**: chỉ train BERT, giữ nguyên Qwen adapter cũ |
| `--skip-training` | off | Chỉ gen data, không train gì |
| `--log-file` | (rỗng) | Ghi log ra file (thêm vào console). Ví dụ: `label_api.log` |

### Luồng 4 bước

> **Lưu ý hiển thị:** Nếu không có `jq`, thêm `| python3 -m json.tool --no-ensure-ascii` vào cuối mỗi lệnh để in JSON có dấu tiếng Việt đúng. Nếu Python < 3.9: `| python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))"`.

**1. Kiểm tra nhãn** - so với 41 nhãn thực trong tập train (không side effect):

```bash
curl -sX POST localhost:9000/labels/check \
    -H "Content-Type: application/json" \
    -d '{"labels":[{"name":"WEAPON","description":"Tên vũ khí, súng đạn, chất nổ"}]}' \
    | python3 -m json.tool --no-ensure-ascii
```
Trả về `needs_new_label` + `recommendation` (khớp chính xác / rất tương tự / hoàn toàn mới).

**2. Ước tính thời gian** (tuỳ chọn, không side effect):

```bash
curl -sX POST localhost:9000/labels/estimate \
    -H "Content-Type: application/json" \
    -d '{"labels":[{"name":"WEAPON","description":"Tên vũ khí, súng đạn, chất nổ","language":"vi"}],"num_samples":100}' \
    | python3 -m json.tool --no-ensure-ascii
```
Trả về ước tính tách riêng `bert_continued` (phút) và `qwen_retrain` (giờ), calibrate từ run thật, phản ánh đúng các flag server đang bật.

**3. Sinh data + train** (side effect - cần vLLM đang chạy ở `vllm_port`):

```bash
curl -sX POST localhost:9000/labels/generate \
    -H "Content-Type: application/json" \
    -d '{
      "labels":[{"name":"WEAPON","description":"Tên vũ khí, súng đạn, chất nổ","language":"vi"}],
      "num_samples": 100
    }' \
    | python3 -m json.tool --no-ensure-ascii
# → nhận job_id, trả về ngay (gen data + train chạy nền)
```
`language` chỉ nhận `vi` hoặc `zh`. `vllm_port` mặc định là `8005`.

**4. Theo dõi tiến độ:**

```bash
# Thay <job_id> bằng giá trị nhận được từ bước 3
curl -s localhost:9000/jobs/<job_id> | python3 -m json.tool --no-ensure-ascii

# Hoặc theo dõi log file liên tục (terminal khác)
tail -f label_api.log
```
Trạng thái: `queued → generating → bert_training → qwen_training → completed`. Xem `phases.{gen_data,bert_training,qwen_training}` để biết chi tiết từng bước.

### Điều gì xảy ra sau khi gen data

```
gen data (vLLM) → data/generated/<job_id>/synthetic_<lang>_<label>.jsonl
     │
     ▼ BERT: build_continued() - train TIẾP trên GEN DATA (2 epoch, ~vài phút)
     │        mở rộng head cho nhãn mới, backup bản cũ trước khi ghi đè
     │
     ▼ Qwen: (nếu KHÔNG --skip-qwen-train)
     │        train LẠI trên (data gốc + gen data) với hard negatives
     │        --skip-qwen-train → bỏ qua, adapter cũ xử lý nhãn mới zero-shot
     │
     ▼ Lưu vào output/runs/<best-run-id>_add_<job6>/  (KHÔNG đè lên bản gốc)
```

### Thời gian train (tiếp tục từ v3, thêm 1 nhãn ~6000 mẫu)

| Cấu hình | Tổng thời gian train |
|---|---|
| `--skip-qwen-train` (chỉ BERT) | **~5 phút** |
| `--qwen-max-samples 30000` | ~6.5 giờ |
| `--qwen-max-samples 50000` | ~11 giờ |
| Full data (mặc định) | ~69 giờ |

> BERT **bắt buộc** train tiếp (nó chọn top-K nhãn → phải biết nhãn mới). Qwen thường KHÔNG cần retrain vì nó đọc description trong prompt để nhận nhãn mới zero-shot - chỉ retrain khi nhãn mới overlap ngữ nghĩa với nhãn cũ hoặc cần precision cao.

### Sau khi train xong

Model mới nằm ở `output/runs/<best-run-id>_add_<job_id>/`. Tự kiểm tra chất lượng; **nếu đạt** mới merge gen data vào file train gốc (thủ công) và cập nhật serving. API **không** tự merge để tránh nhiễm data kém.

---

## Tuỳ chỉnh

### Đổi base model Qwen

```bash
python src/run_pipeline.py --qwen-only --qwen-model Qwen/Qwen2.5-3B-Instruct ...
```

Các model nhỏ hơn (`0.5B`, `1.5B`) chạy được trên 8 GB VRAM với QLoRA. Model `3B`+ cần ≥ 12 GB.

### Thêm training data

Concatenate file JSONL mới vào file train chính, rồi truyền qua `--train-file`:

```bash
cat data/train/train_final_85_rich_desc.jsonl data/train/train_new_domain.jsonl \
    > data/train/train_combined.jsonl

python src/run_pipeline.py --qwen-only \
    --train-file data/train/train_combined.jsonl \
    --run-id my_run_v2
```

### Thay đổi số nhãn BERT trả về

```bash
python src/run_pipeline.py --qwen-only --label-store-top-k 30 ...
```

Tăng `top_k` → recall cao hơn nhưng prompt dài hơn → Qwen chậm hơn. Optimal ≈ 15–25.

### Chỉnh LoRA

Sửa trong [src/config.py](src/config.py):

```python
qwen_lora_r: int = 16        # rank - tăng lên 32/64 để model capacity lớn hơn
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
| `scripts/label_similarity.py` | So sánh nhãn mới với nhãn hiện có - dùng bởi `label_api.py` |

---

## Ghi chú kỹ thuật

- **Prompt parity**: `src/qwen_prompt.py` là nguồn duy nhất cho prompt format. Train, eval offline, và serving dùng đúng một hàm - không có drift.
- **NaN guard**: `GradGuardedTrainer` trong `qwen_train.py` skip optimizer step khi gradient NaN (hay xảy ra với bf16 + QLoRA), bảo vệ adapter khỏi corruption.
- **Run isolation**: Mỗi run có thư mục riêng `output/runs/<run_id>/`. Có thể chạy song song nhiều experiment mà không xung đột.
