# Hướng Dẫn Dự Án: Vietnamese NER Pipeline

> Tài liệu này mô tả chi tiết từng file, thư mục trong project, luồng dữ liệu, và hướng dẫn thay thế model mới vào pipeline.

---

## Mục lục

1. [Tổng quan kiến trúc](#1-tổng-quan-kiến-trúc)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Chi tiết từng file nguồn (src/)](#3-chi-tiết-từng-file-nguồn-src)
4. [Dữ liệu đầu vào (data/)](#4-dữ-liệu-đầu-vào-data)
5. [Kết quả đầu ra (output/)](#5-kết-quả-đầu-ra-output)
6. [Luồng chạy pipeline](#6-luồng-chạy-pipeline)
7. [Cách thay model mới vào pipeline](#7-cách-thay-model-mới-vào-pipeline)
8. [Tham số cấu hình đầy đủ](#8-tham-số-cấu-hình-đầy-đủ)
9. [Ví dụ lệnh chạy phổ biến](#9-ví-dụ-lệnh-chạy-phổ-biến)

---

## 1. Tổng quan kiến trúc

Pipeline này giải quyết bài toán **Named Entity Recognition (NER) cho tiếng Việt** với 3 cách tiếp cận song song:

| Cách tiếp cận | Tên gọi | Mô tả ngắn |
|---|---|---|
| **A** | GLiNER2 + Encoder tùy chỉnh | Fine-tune model GLiNER2 với encoder bất kỳ (PhoBERT, XLM-R...) |
| **B** | LLM qua API | Gọi LLM lớn (Qwen, GPT-4...) qua OpenRouter API, không cần GPU |
| **C** | Qwen local fine-tune | Fine-tune Qwen2.5 nhỏ (1.5B) trên máy local bằng QLoRA 4-bit |

Ba cách này **không xung đột nhau** — có thể chạy cùng lúc và so sánh kết quả trong cùng một report.

**Điểm đặc biệt — Open-Label Mode:** Khi tập nhãn quá lớn (4000+ nhãn), pipeline dùng FAISS để tìm top-K nhãn liên quan nhất cho từng đoạn văn, thay vì đưa toàn bộ 4000 nhãn vào prompt.

---

## 2. Cấu trúc thư mục

```
My_GLiNER2/
├── src/                    ← Toàn bộ code pipeline (đây là nơi cần quan tâm nhất)
│   ├── config.py           ← Cấu hình trung tâm (labels, paths, hyperparams)
│   ├── run_pipeline.py     ← Điểm vào chính, điều phối các phase
│   ├── model_factory.py    ← Tải và khởi tạo model
│   ├── ner_backend.py      ← Interface trừu tượng cho mọi NER backend
│   ├── evaluate.py         ← Tính toán metrics (F1, P, R) theo threshold
│   ├── data_normalize.py   ← Chuẩn hóa nhãn + gộp dữ liệu train
│   ├── train.py            ← Fine-tune GLiNER2 với LoRA
│   ├── qwen_train.py       ← Fine-tune Qwen với QLoRA (SFT)
│   ├── qwen_ner.py         ← Inference với Qwen đã fine-tune
│   ├── llm_ner.py          ← Gọi LLM qua OpenRouter API
│   ├── label_store.py      ← FAISS vector store cho open-label retrieval
│   └── report.py           ← Tạo báo cáo Markdown tiếng Việt + CSV
│
├── data/                   ← Dữ liệu đầu vào
│   ├── test/               ← Tập test (không được dùng khi train!)
│   └── train/              ← Tập huấn luyện + file CSV nhãn
│
├── output/                 ← Kết quả chạy pipeline
│   ├── phase1_results.json ← Kết quả baseline (dùng chung mọi run)
│   └── runs/               ← Mỗi lần chạy tạo một thư mục riêng
│       └── <run_id>/       ← Ví dụ: qwen_open4k_v1/
│
├── GLiNER2/                ← Thư viện GLiNER2 cài local (không sửa)
├── plans/                  ← Kế hoạch triển khai tính năng (lịch sử)
├── docs/                   ← Tài liệu bổ sung
├── notebooks/              ← Jupyter notebooks thử nghiệm
├── requirements.txt        ← Dependencies Python
├── environment.yml         ← Conda environment
└── .env                    ← API keys (không commit lên git!)
```

---

## 3. Chi tiết từng file nguồn (src/)

### `config.py` — Cấu hình trung tâm

**Vai trò:** Nơi duy nhất định nghĩa tất cả cấu hình — paths, nhãn, hyperparams. Mọi file khác đều import từ đây.

**Nội dung quan trọng:**

```python
# Danh sách 12 nhãn chuẩn của công ty
CANONICAL_LABELS = [
    "PERSON", "ORGANIZATION", "LOCATION", "DATETIME",
    "DISEASE", "ROLE", "QUANTITY", "LAW", "EVENT",
    "AGE", "GENDER", "TRANSPORTATION",
]

# Mô tả tiếng Anh của từng nhãn (dùng làm hint cho model)
STANDARD_DESCRIPTIONS = {
    "PERSON": "Name of a person, individual, or human being",
    ...
}

# Bảng ánh xạ nhãn synthetic → nhãn chuẩn (300+ variants)
LABEL_MAP = {
    "PER": "PERSON",
    "ORG": "ORGANIZATION",
    "person": "PERSON",
    ...
}
```

**Class `PipelineConfig`** — Dataclass chứa toàn bộ tham số:

| Nhóm | Trường | Mặc định | Ý nghĩa |
|------|--------|----------|---------|
| Định danh | `run_id` | timestamp | Tên thư mục output |
| Model | `model_name` | `fastino/gliner2-base-v1` | Checkpoint GLiNER2 |
| Training | `num_epochs` | 2 | Số epoch |
| Training | `use_lora` | True | Dùng LoRA thay full fine-tune |
| Training | `lora_r` | 16 | LoRA rank |
| Training | `lora_alpha` | 32.0 | LoRA alpha scaling |
| Inference | `eval_thresholds` | [0.3..0.7] | Ngưỡng đánh giá |
| Inference | `batch_size_inference` | 4 | Batch size khi eval |
| Qwen | `qwen_model` | `Qwen2.5-1.5B-Instruct` | Base model Qwen |
| Qwen | `qwen_epochs` | 3 | Số epoch SFT |
| Open-label | `open_label_mode` | False | Dùng nhãn từ dữ liệu |
| Open-label | `label_store_top_k` | 20 | Số nhãn lấy per text |

---

### `run_pipeline.py` — Điểm vào chính

**Vai trò:** Điều phối toàn bộ pipeline theo thứ tự các phase. Đây là file chạy trực tiếp.

**Các phase:**

```
Phase 1   → Đánh giá baseline (model gốc, không fine-tune)
Phase 1b  → Đánh giá LLM qua API (tùy chọn, --llm)
Phase 2   → Chuẩn hóa nhãn + gộp dữ liệu train
Phase 3a  → Fine-tune GLiNER2 với LoRA
Phase 3b  → Đánh giá model đã fine-tune
Phase Qwen Train → Fine-tune Qwen QLoRA (--qwen)
Phase Qwen Eval  → Đánh giá Qwen
Phase 4   → Tạo báo cáo Markdown + CSV
```

**Các hàm chính:**

| Hàm | Tác dụng |
|-----|---------|
| `run_phase1(cfg)` | Chạy inference baseline, lưu `phase1_results.json` |
| `run_phase1b(cfg)` | Gọi LLM API, lưu `phase1b_llm_results.json` |
| `run_phase2(cfg)` | Normalize + merge data, tạo train/val split |
| `run_phase3a(cfg)` | Fine-tune GLiNER2, lưu adapter vào `lora_adapter/` |
| `run_phase3b(cfg)` | Eval model đã fine-tune, lưu `phase3_results.json` |
| `run_build_label_store(cfg)` | Build FAISS index từ CSV nhãn |
| `run_phase_qwen_train(cfg)` | Fine-tune Qwen, lưu adapter vào `qwen_adapter/` |
| `run_phase_qwen_eval(cfg)` | Eval Qwen, lưu `phase_qwen_results.json` |
| `run_phase4(cfg)` | Tạo `report_vi.md` và `*.csv` |

---

### `model_factory.py` — Nơi tải model

**Vai trò:** Nơi "cắm" model vào pipeline. Khi muốn thay model mới, **đây là file cần sửa chính**.

**Các hàm:**

| Hàm | Dùng khi nào |
|-----|-------------|
| `load_gliner2_model(cfg)` | Tải GLiNER2 chuẩn từ checkpoint |
| `build_gliner2_with_encoder(cfg)` | Tạo GLiNER2 với encoder tùy chỉnh (PhoBERT, XLM-R) |
| `load_llm_backend(cfg)` | Khởi tạo `LLMNERClient` (gọi API) |
| `load_qwen_backend(cfg, label_store)` | Tải Qwen đã fine-tune + label store |
| `load_model_for_pipeline(cfg)` | **Router thông minh**: tự chọn hàm phù hợp theo config |

**Logic routing trong `load_model_for_pipeline`:**
```python
if cfg.encoder_override:      → build_gliner2_with_encoder()
elif cfg.llm_enabled:         → load_llm_backend()
else:                          → load_gliner2_model()
```

---

### `ner_backend.py` — Interface cho mọi NER backend

**Vai trò:** Định nghĩa "hợp đồng" (abstract class) mà mọi model NER phải tuân theo. Nhờ đây, `evaluate.py` không cần biết đang dùng GLiNER2 hay Qwen hay LLM.

**Abstract class `NERBackend`:**

```python
class NERBackend(ABC):
    @abstractmethod
    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int = 8,
        threshold: float = 0.5,
        include_confidence: bool = False,
    ) -> List[Dict]:
        # Trả về list dict dạng:
        # {"entities": {"PERSON": ["Nguyễn Văn A"], "ORG": ["ABC Corp"]}}
        ...
    
    @property
    def supports_confidence(self) -> bool: ...  # Có trả confidence score không
    @property
    def supports_threshold(self) -> bool: ...   # Có lọc theo threshold không
```

> **Khi thêm model mới:** Chỉ cần tạo class kế thừa `NERBackend` và implement `batch_extract_entities`. Model mới sẽ tự động hoạt động với toàn bộ pipeline evaluation và reporting.

---

### `evaluate.py` — Tính metrics

**Vai trò:** Chạy inference + tính P/R/F1 theo nhiều ngưỡng confidence. Không biết và không quan tâm đang dùng model nào.

**Luồng hoạt động:**
1. Load tập test JSONL
2. Gọi `backend.batch_extract_entities()` với từng threshold
3. So sánh prediction vs gold (exact span matching, case-insensitive)
4. Tính TP/FP/FN per entity type
5. Tính micro-F1, macro-F1
6. Chọn threshold tốt nhất (max micro-F1)
7. Lưu kết quả JSON

**Cấu trúc kết quả JSON:**
```json
{
  "best_threshold": 0.5,
  "best_micro_f1": 0.782,
  "thresholds": {
    "0.5": {
      "micro_f1": 0.782,
      "per_type": {
        "PERSON": {"precision": 0.91, "recall": 0.87, "f1": 0.89}
      }
    }
  }
}
```

---

### `data_normalize.py` — Chuẩn hóa dữ liệu

**Vai trò:** Chuyển đổi nhãn từ dữ liệu synthetic (có thể có 300+ tên nhãn khác nhau) thành 12 nhãn chuẩn, rồi gộp tất cả vào một file train duy nhất.

**Quá trình xử lý mỗi example:**
1. Với mỗi nhãn trong example, tra cứu `LABEL_MAP` trong `config.py`
2. Nếu có mapping → đổi sang nhãn chuẩn
3. Nếu không có → log là UNKNOWN, bỏ qua
4. Deduplicate mentions
5. Ghi log vào `normalize_audit.jsonl`

**Open-label mode:** Khi bật `--open-labels`, bước normalize bị bypass — nhãn giữ nguyên như trong dữ liệu gốc.

---

### `train.py` — Fine-tune GLiNER2

**Vai trò:** Thực hiện LoRA fine-tuning cho model GLiNER2.

**Quy trình:**
1. Load model cơ sở (từ `model_factory.py`)
2. Áp dụng LoRA vào các layer: encoder, span_rep, classifier, count_embed, count_pred
3. Train qua `GLiNER2Trainer` (từ thư viện local `GLiNER2/`)
4. Lưu adapter tốt nhất vào `lora_adapter/best/`

---

### `qwen_train.py` — Fine-tune Qwen

**Vai trò:** Supervised Fine-Tuning (SFT) Qwen2.5 để làm NER theo kiểu generative (model sinh ra JSON chứa entities).

**Format dữ liệu training:**

```
[System]: Bạn là công cụ NER chuyên nghiệp...

[User]: Entity types: PERSON, ORGANIZATION, LOCATION, ...

Text: Ông Nguyễn Văn A, Giám đốc công ty ABC tại Hà Nội...

[Assistant]: [["Nguyễn Văn A", "PERSON"], ["ABC", "ORGANIZATION"], ["Hà Nội", "LOCATION"]]
```

**Kỹ thuật:** QLoRA 4-bit (NF4 quantization + LoRA adapter), giúp chạy được trên GPU 8GB (RTX 3070).

**Huấn luyện với distractors:** Mỗi example không chỉ có nhãn đúng mà còn có 3-5 nhãn ngẫu nhiên không liên quan — dạy model biết bỏ qua nhãn không có trong văn bản.

---

### `qwen_ner.py` — Inference Qwen

**Vai trò:** Chạy inference với model Qwen đã fine-tune.

**Lớp `QwenNERBackend`:**
- Load base model Qwen + LoRA adapter (4-bit quantization)
- Batched generation với padding
- Parse JSON từ output của model
- Nếu có `label_store`: trước mỗi batch, truy vấn FAISS để lấy top-K nhãn liên quan

**Thông số quan trọng:**
- `max_new_tokens=128`: số token tối đa model sinh ra (thực tế model dừng ở ~25 tokens do EOS)
- `batch_size=8`: xử lý 8 đoạn văn cùng lúc
- Log mỗi 1% batch (để thấy tiến độ mà không bị ngập log)

---

### `llm_ner.py` — NER qua LLM API

**Vai trò:** Gọi LLM lớn (qua OpenRouter hoặc API tương thích OpenAI) để làm NER mà không cần fine-tune.

**Lớp `LLMNERClient`:**
- Async batch processing với concurrency control (tránh rate limit)
- Prompt engineering: system prompt mô tả task + user prompt kèm định nghĩa nhãn
- Parse JSON từ response, có regex fallback nếu JSON không hợp lệ
- Track token usage

**Hỗ trợ nhiều provider:**
- OpenRouter (mặc định)
- OpenAI, Azure OpenAI
- vLLM local, Ollama local

---

### `label_store.py` — FAISS vector store

**Vai trò:** Giải quyết vấn đề "4000 nhãn không vừa vào prompt". Với mỗi đoạn văn, tìm ra ~20 nhãn liên quan nhất thay vì đưa tất cả vào.

**Lớp `LabelVectorStore`:**

```python
# Xây dựng (lần đầu)
store = LabelVectorStore()
store.build(labels_csv_path, run_dir)   # Embed tất cả nhãn, lưu FAISS index

# Tải lại (lần sau)
store = LabelVectorStore.load(run_dir)

# Truy vấn
top_labels = store.retrieve_batch(texts, top_k=20)
# → Với mỗi text, trả về 20 nhãn gần nghĩa nhất
```

**Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (hỗ trợ tiếng Việt)

**File CSV đầu vào:** 2 cột `label` và `description`

---

### `report.py` — Tạo báo cáo

**Vai trò:** Sinh báo cáo tiếng Việt dạng Markdown và CSV cho stakeholders.

**Nội dung báo cáo:**
- Mô tả dataset, số lượng entities
- Kết quả Phase 1 (baseline) và Phase 3 (fine-tuned)
- Bảng so sánh có chỉ số delta (▲ tăng / ▼ giảm / ━ không đổi)
- Breakdown theo từng loại nhãn
- Cấu hình training đã dùng
- Khuyến nghị cải thiện

---

## 4. Dữ liệu đầu vào (data/)

### Cấu trúc thư mục

```
data/
├── test/
│   ├── test_company.jsonl         ← Tập test chuẩn (12 nhãn chuẩn)
│   └── test_openlabels_4k.jsonl   ← Tập test open-label (4000+ nhãn)
└── train/
    ├── train_company.jsonl        ← Dữ liệu train của công ty (đã chuẩn hóa)
    ├── train_company_gen_v*.jsonl ← Dữ liệu synthetic (cần normalize)
    ├── train_openlabels_4k.jsonl  ← Dữ liệu open-label
    └── labels_dictionary_4k.csv  ← Từ điển nhãn cho FAISS store
```

### Format JSONL

Mỗi dòng là một JSON object:

```json
{
  "input": "Ông Nguyễn Văn A, Giám đốc Công ty TNHH ABC tại Hà Nội...",
  "output": {
    "entities": {
      "PERSON": ["Nguyễn Văn A"],
      "ROLE": ["Giám đốc"],
      "ORGANIZATION": ["Công ty TNHH ABC"],
      "LOCATION": ["Hà Nội"]
    },
    "entity_descriptions": {
      "PERSON": "Name of a person, individual, or human being",
      "ORGANIZATION": "Name of a company..."
    }
  }
}
```

### Format CSV nhãn (cho Open-Label)

```csv
label,description
PERSON,Tên người, cá nhân hoặc nhân vật
ORGANIZATION,Tên công ty, tổ chức, cơ quan
PRODUCT,Tên sản phẩm hoặc dịch vụ
...
```

---

## 5. Kết quả đầu ra (output/)

```
output/
├── phase1_results.json           ← Kết quả baseline (dùng chung)
└── runs/
    └── <run_id>/                 ← Ví dụ: qwen_open4k_v1
        ├── train_merged.jsonl                   ← Data sau normalize+merge
        ├── train_merged_train_split.jsonl       ← 85% để train
        ├── train_merged_val_split.jsonl         ← 15% để validate
        ├── normalize_audit.jsonl                ← Log quá trình normalize nhãn
        ├── phase3_results.json                  ← Kết quả GLiNER2 fine-tuned
        ├── phase3_results.csv                   ← CSV tóm tắt
        ├── phase1b_llm_results.json             ← Kết quả LLM API (nếu --llm)
        ├── phase_qwen_results.json              ← Kết quả Qwen (nếu --qwen)
        ├── report_vi.md                         ← Báo cáo tiếng Việt
        ├── lora_adapter/                        ← LoRA adapter GLiNER2
        │   └── best/
        ├── qwen_adapter/                        ← LoRA adapter Qwen
        │   └── best/
        ├── label_store.faiss                    ← FAISS index nhãn
        ├── label_store_labels.json              ← Metadata nhãn
        └── label_store_embeddings.npy           ← Vector embeddings nhãn
```

---

## 6. Luồng chạy pipeline

### Sơ đồ tổng thể

```
[data/train/*.jsonl]
        │
        ▼ Phase 2: Normalize + Merge
[data_normalize.py]
  - LABEL_MAP lookup
  - Deduplicate
  - Split 85/15
        │
        ▼ Phase 3a: Fine-tune
[train.py / qwen_train.py]
  - Load base model
  - LoRA / QLoRA
  - Save adapter
        │
        ▼ Phase 3b / Qwen Eval: Đánh giá
[evaluate.py]
  - Load test set
  - batch_extract_entities()
  - Multi-threshold sweep
  - Tính F1
        │
        ▼ Phase 4: Report
[report.py]
  - So sánh baseline vs fine-tuned
  - Sinh Markdown + CSV
```

### Thứ tự thực thi mặc định

```python
# run_pipeline.py thực hiện theo thứ tự:
1. run_phase1(cfg)         # Baseline (chỉ chạy 1 lần, cache lại)
2. run_phase2(cfg)         # Normalize data
3. run_phase3a(cfg)        # Fine-tune
4. run_phase3b(cfg)        # Eval fine-tuned
5. run_phase_qwen_train()  # (nếu --qwen) Fine-tune Qwen
6. run_phase_qwen_eval()   # (nếu --qwen) Eval Qwen
7. run_phase1b(cfg)        # (nếu --llm) Eval LLM API
8. run_phase4(cfg)         # Report
```

---

## 7. Cách thay model mới vào pipeline

Có 3 cách thay model, tương ứng 3 cấp độ can thiệp:

---

### Cách 1: Thay encoder trong GLiNER2 (ít thay đổi nhất)

**Khi nào dùng:** Muốn thử encoder tiếng Việt tốt hơn (PhoBERT, XLM-RoBERTa...)

**Không cần sửa code**, chỉ cần thêm tham số CLI:

```bash
python src/run_pipeline.py --encoder vinai/phobert-base-v2
```

**Bên trong pipeline:**
1. `run_pipeline.py` truyền `encoder_override` vào `PipelineConfig`
2. `model_factory.py → load_model_for_pipeline()` phát hiện `encoder_override` → gọi `build_gliner2_with_encoder()`
3. Tải encoder từ HuggingFace, xây dựng GLiNER2 với head ngẫu nhiên
4. Fine-tune bắt buộc vì head chưa được train

**Lưu ý:** Một số encoder có giới hạn sequence length (XLM-R: 514 token). Pipeline tự xử lý qua `_patch_encoder_truncation()`.

---

### Cách 2: Thay LLM API model (không cần GPU, không cần fine-tune)

**Khi nào dùng:** Muốn thử model lớn hơn (GPT-4, Claude, Llama 3.3 70B...)

**Không cần sửa code:**

```bash
python src/run_pipeline.py \
  --llm-only \
  --llm-model "anthropic/claude-3-5-sonnet" \
  --llm-base-url "https://openrouter.ai/api/v1"
```

Hoặc dùng Ollama local:
```bash
python src/run_pipeline.py \
  --llm-only \
  --llm-model "llama3.3:70b" \
  --llm-base-url "http://localhost:11434/v1"
```

**Cài API key** trong file `.env`:
```
OPENROUTER_API_KEY=sk-or-...
```

---

### Cách 3: Thay Qwen bằng model generative khác (cần sửa code nhỏ)

**Khi nào dùng:** Muốn fine-tune model khác như Llama, Gemma, Mistral...

**Bước 1:** Sửa `qwen_train.py` — thay model name và tokenizer logic

```python
# Dòng ~50 trong qwen_train.py
model_name = cfg.qwen_model   # Thay bằng "meta-llama/Llama-3.2-1B-Instruct"

# Cần kiểm tra chat template có phù hợp không
# Qwen dùng: <|im_start|>user\n...<|im_end|>
# Llama dùng: <|start_header_id|>user<|end_header_id|>...
```

**Bước 2:** Sửa `qwen_ner.py` — cập nhật parsing nếu output format khác

```python
# Hàm _parse_response() cần xử lý đúng format JSON model sinh ra
def _parse_response(self, text: str) -> dict:
    ...
```

**Bước 3:** Sửa `model_factory.py → load_qwen_backend()` nếu cần load khác

**Bước 4:** Thêm tham số CLI vào `run_pipeline.py` nếu cần

---

### Cách 4: Thêm model hoàn toàn mới (can thiệp nhiều nhất, linh hoạt nhất)

**Khi nào dùng:** Có model tự build, hoặc dùng framework khác (SpaCy, Transformers pipeline...).

**Bước 1:** Tạo class mới trong `ner_backend.py` (hoặc file riêng):

```python
# ner_backend.py (hoặc file mới my_model_backend.py)
from ner_backend import NERBackend

class MyCustomBackend(NERBackend):
    def __init__(self, model_path: str):
        # Load model của bạn ở đây
        self._model = load_my_model(model_path)
    
    @property
    def name(self) -> str:
        return "MyCustomModel-v1"
    
    @property
    def supports_confidence(self) -> bool:
        return True  # hoặc False nếu model không có confidence score
    
    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int = 8,
        threshold: float = 0.5,
        include_confidence: bool = False,
        **kwargs,
    ) -> List[Dict]:
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            # Gọi model của bạn
            batch_outputs = self._model.predict(batch, entity_types)
            # Chuyển về format chuẩn
            for output in batch_outputs:
                results.append({
                    "entities": {
                        "PERSON": ["Nguyễn Văn A"],
                        "ORGANIZATION": ["ABC Corp"],
                        # ...
                    }
                })
        return results
```

**Bước 2:** Đăng ký trong `model_factory.py`:

```python
# model_factory.py
def load_model_for_pipeline(cfg: PipelineConfig) -> NERBackend:
    if cfg.my_model_enabled:       # Thêm config field mới
        return MyCustomBackend(cfg.my_model_path)
    elif cfg.encoder_override:
        return build_gliner2_with_encoder(cfg)
    elif cfg.llm_enabled:
        return load_llm_backend(cfg)
    else:
        return load_gliner2_model(cfg)
```

**Bước 3:** Thêm config field vào `config.py`:

```python
# config.py trong PipelineConfig
my_model_enabled: bool = False
my_model_path: str = ""
```

**Bước 4:** Thêm CLI arg vào `run_pipeline.py`:

```python
parser.add_argument("--my-model", action="store_true")
parser.add_argument("--my-model-path", type=str, default="")
```

Sau 4 bước này, model mới **tự động** được đánh giá bởi `evaluate.py` và xuất hiện trong báo cáo của `report.py`.

---

## 8. Tham số cấu hình đầy đủ

### CLI Arguments

```bash
python src/run_pipeline.py [OPTIONS]

# === Định danh & data ===
--run-id <name>              # Tên thư mục output (mặc định: timestamp)
--train-file <path>          # Override tập train
--test-file <path>           # Override tập test

# === Model GLiNER2 ===
--model <hf-model-id>        # Checkpoint GLiNER2 (mặc định: fastino/gliner2-base-v1)
--encoder <hf-model-id>      # Encoder tùy chỉnh (PhoBERT, XLM-R...)
--epochs <int>               # Số epoch fine-tune (mặc định: 2)
--batch-size <int>           # Batch size training (mặc định: 2)
--batch-size-inference <int> # Batch size inference (mặc định: 4)
--no-lora                    # Full fine-tune thay LoRA
--thresholds <float...>      # Ngưỡng eval: "0.3 0.5 0.7"

# === Control flow ===
--skip-finetune              # Chỉ đánh giá baseline, bỏ phase 2-3
--eval-only                  # Load adapter đã có, chỉ eval lại
--report-only                # Chỉ tạo report từ JSON đã có
--qwen-only                  # Chỉ chạy Qwen (bỏ GLiNER2)
--qwen-eval-only             # Chỉ eval Qwen (đã có adapter)

# === Open-label mode ===
--open-labels                # Nhãn lấy từ data, không dùng CANONICAL_LABELS
--labels-csv <path>          # CSV nhãn cho FAISS store
--label-store-top-k <int>    # Số nhãn lấy per text (mặc định: 20)

# === LLM backend (Approach B) ===
--llm                        # Bật LLM eval
--llm-only                   # Chỉ chạy LLM eval
--llm-model <model-id>       # Model ID trên OpenRouter
--llm-base-url <url>         # API URL (mặc định: openrouter.ai)
--llm-concurrency <int>      # Max parallel requests (mặc định: 10)

# === Qwen backend (Approach C) ===
--qwen                       # Bật Qwen fine-tune + eval
--qwen-model <hf-model-id>   # Base Qwen model (mặc định: Qwen2.5-1.5B-Instruct)
--qwen-epochs <int>          # Số epoch SFT (mặc định: 3)
--qwen-batch-size <int>      # Batch size Qwen training
--qwen-max-samples <int>     # Giới hạn số sample train (0 = tất cả)
--qwen-eval-max-samples <int># Giới hạn số sample eval (0 = tất cả)
```

---

## 9. Ví dụ lệnh chạy phổ biến

### Chạy full pipeline mặc định

```bash
python src/run_pipeline.py
```

### Chỉ đánh giá baseline (không fine-tune)

```bash
python src/run_pipeline.py --skip-finetune --run-id baseline_test
```

### Fine-tune với PhoBERT encoder

```bash
python src/run_pipeline.py \
  --encoder vinai/phobert-base-v2 \
  --epochs 3 \
  --run-id gliner2_phobert_v1
```

### Thử LLM qua OpenRouter (không cần GPU)

```bash
python src/run_pipeline.py \
  --llm-only \
  --llm-model "qwen/qwen3-30b-a3b-instruct-2507" \
  --run-id llm_qwen3_test
```

### Fine-tune Qwen + đánh giá nhanh (3000 mẫu test)

```bash
python src/run_pipeline.py \
  --qwen-only \
  --run-id qwen_quick_test \
  --train-file data/train/train_company.jsonl \
  --test-file data/test/test_company.jsonl \
  --qwen-max-samples 5000 \
  --qwen-eval-max-samples 1000
```

### Open-label với Qwen (4000+ nhãn)

```bash
python src/run_pipeline.py \
  --qwen-only \
  --run-id qwen_open4k_v1 \
  --train-file data/train/train_openlabels_4k.jsonl \
  --test-file data/test/test_openlabels_4k.jsonl \
  --open-labels \
  --labels-csv data/train/labels_dictionary_4k.csv \
  --label-store-top-k 20 \
  --qwen-max-samples 30000
```

### Chỉ tạo lại report từ kết quả đã có

```bash
python src/run_pipeline.py \
  --report-only \
  --run-id qwen_open4k_v1
```

### Tiếp tục eval Qwen từ adapter đã train (không train lại)

```bash
python src/run_pipeline.py \
  --qwen-eval-only \
  --run-id qwen_open4k_v1 \
  --test-file data/test/test_openlabels_4k.jsonl \
  --open-labels \
  --labels-csv data/train/labels_dictionary_4k.csv \
  --label-store-top-k 20 \
  --qwen-eval-max-samples 3000
```

---

## Tóm tắt nhanh: "Tôi muốn thay model, cần làm gì?"

| Muốn thay | File cần sửa | Khó không? |
|-----------|-------------|------------|
| Encoder bên trong GLiNER2 | Không cần sửa, thêm `--encoder` CLI | Dễ |
| LLM API (GPT-4, Claude...) | Không cần sửa, thêm `--llm-model` CLI | Dễ |
| Qwen → Llama/Gemma (fine-tune local) | `qwen_train.py`, `qwen_ner.py` (chat template) | Trung bình |
| Bất kỳ model nào (framework riêng) | Tạo class kế thừa `NERBackend`, đăng ký trong `model_factory.py` | Trung bình |

**Nguyên tắc cốt lõi:** Mọi model đều phải "nói cùng ngôn ngữ" với pipeline thông qua interface `NERBackend.batch_extract_entities()`. Khi đã implement interface này, model mới tự động tương thích với evaluation, metrics, và reporting.
