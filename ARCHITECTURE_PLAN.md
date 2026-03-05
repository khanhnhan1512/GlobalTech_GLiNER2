# GLiNER2 Vietnamese Fine-tuning: Architecture Plan

**Role:** Principal AI Architect
**Purpose:** Technical specification for Claude 3.5 Sonnet to implement the full pipeline
**Date:** 2026-03-05

---

## Table of Contents

1. [Critical Assessment](#1-critical-assessment)
2. [Architecture Blueprint](#2-architecture-blueprint)
3. [Evaluation Strategy](#3-evaluation-strategy)
4. [Vietnamese Report Template](#4-vietnamese-report-template)
5. [Priority Action Items](#5-priority-action-items)

---

## 1. Critical Assessment

### 1.1 CRITICAL: Schema Mismatch Between Company Data and Synthetic Data

This is the **single most dangerous issue** in the pipeline.

**Company data** (`test_company.jsonl`, `train_company.jsonl`) uses standardized entity labels:

| Label Key | Vietnamese Description |
|-----------|----------------------|
| `PERSON` | Tên hoặc danh xưng của người |
| `ORGANIZATION` | Tên cơ quan, tổ chức, doanh nghiệp hoặc tập đoàn |
| `LOCATION` | Địa điểm, địa chỉ, quốc gia hoặc khu vực địa lý |
| `DATETIME` | Thực thể thuộc loại DATETIME |
| `DISEASE` | Tên các loại bệnh |
| `ROLE` | Thực thể thuộc loại ROLE |
| `QUANTITY` | Thực thể thuộc loại QUANTITY |
| `LAW` | Các điều khoản, văn bản, quy định pháp luật |
| `EVENT` | Thực thể thuộc loại EVENT |
| `AGE` | Độ tuổi của người hoặc bệnh nhân |
| `GENDER` | Giới tính của cá nhân |
| `TRANSPORTATION` | Thực thể thuộc loại TRANSPORTATION |

**Synthetic data** (`train_synthetic_*.jsonl`) uses **completely different, inconsistent** labels:

| Variant 1 | Variant 2 | Variant 3 | Intended Meaning |
|-----------|-----------|-----------|-----------------|
| `tên_người` | `người` | `nguoi` | Person |
| `tổ_chức` | `tổ chức` | `to_chuc` | Organization |
| `chức_vụ` | `chức vụ` | `chuc_vu` | Role |
| `phần_mềm` | `phần mềm` | `phan_mềm` / `phan_mem` | Software |
| `số_tiền` | `số tiền` | `so_tien` | Money/Amount |
| `ngày` | `ngày_tháng` | `ngay` | Date |
| `điều_khoản` | `điều khoản` | `dieu_khoan` | Legal clause |
| `địa_điểm` | `địa điểm` | — | Location |
| `luật_pháp` | — | — | Law |
| `sự_kiện` | — | — | Event |
| `tiêu_chuẩn` | — | — | Standard |
| `nền_tảng` | — | — | Platform |
| `đội_ngũ` | — | — | Team |
| `công_nghệ` | — | — | Technology |
| `vùng_địa lý` | — | — | Geographic area |
| `số_lượng` | — | — | Quantity |

**Impact if NOT fixed:** Training on merged data will teach the model fragmented, contradictory schemas. Performance on `test_company.jsonl` will likely **degrade** rather than improve.

**Mandatory fix:** Normalize ALL synthetic data labels to match the company label taxonomy BEFORE training.

### 1.2 Text Case Inconsistency

- **Company data:** all lowercase (`"bệnh nhân 235 : nam , 25 tuổi"`)
- **Synthetic data:** mixed case (`"Ngày 5 tháng 4 năm 2025, bà Lê Minh Hương"`)
- GLiNER2's `WhitespaceTokenSplitter` (`processor.py:128`) lowercases text by default
- Entity spans must still match after lowercasing — need re-verification

### 1.3 Domain Gap

- **Company data:** news, medical/COVID reports, legal documents, sports — diverse Vietnamese web content
- **Synthetic data:** IT contracts, software licensing — narrow corporate domain with fabricated names
- Synthetic data may contribute noise rather than signal for the test set's distribution

### 1.4 Context Length

- `max_width=8` in `model.py:36` = max **span width** (8 tokens per entity), NOT sequence length
- Real limit = underlying transformer encoder's `max_position_embeddings` (typically 512 for BERT-class)
- Long Vietnamese texts in company data WILL be silently truncated
- **Action:** Audit all data for token count after subword tokenization

### 1.5 Vietnamese Subword Tokenization

- Pre-trained GLiNER2 uses a multilingual encoder
- Vietnamese compound words with spaces (e.g., `"bệnh viện đa khoa hội an"` = one hospital name, 5 tokens) are handled correctly by the whitespace tokenizer as multi-token spans
- Diacritics are critical (`"hà nội"` vs `"ha noi"`) — ensure no normalization strips them

### 1.6 Missing Negative Examples in Synthetic Data

- Company data has samples with **empty entities** `{}` — important negative examples
- Synthetic data has **zero negative examples** — every sample has entities
- **Risk:** Without negative examples, the model will over-predict (low precision)

---

## 2. Architecture Blueprint

### 2.1 Directory Structure

```
My_GLiNER2/
├── GLiNER2/                          # Official repo (DO NOT MODIFY)
├── data/
│   ├── train_company.jsonl           # Original company training data
│   ├── test_company.jsonl            # Original company test data
│   ├── train_synthetic_1.jsonl       # Original synthetic data
│   ├── train_synthetic_2.jsonl
│   ├── train_synthetic_3.jsonl
│   └── train_synthetic_4.jsonl
├── src/
│   ├── config.py                     # All hyperparameters, paths, label mapping
│   ├── data_normalize.py             # Schema normalization pipeline
│   ├── data_audit.py                 # Data quality checks & statistics
│   ├── evaluate.py                   # Evaluation logic (P/R/F1)
│   ├── train.py                      # Fine-tuning orchestration
│   ├── run_pipeline.py               # Main entry: baseline -> train -> re-eval
│   └── report.py                     # Vietnamese report generation
├── outputs/
│   ├── baseline/                     # Baseline eval results
│   ├── finetuned_model/              # Saved model checkpoints
│   ├── finetuned_eval/               # Fine-tuned eval results
│   └── report/                       # Final Vietnamese report (.md)
└── logs/                             # Training logs
```

### 2.2 Module Specifications

---

#### `src/config.py`

**Purpose:** Single source of truth for all configuration.

**Contents:**

```python
@dataclass
class PipelineConfig:
    # --- Paths ---
    gliner2_repo: str = "GLiNER2"
    data_dir: str = "data"
    output_dir: str = "outputs"
    log_dir: str = "logs"

    train_company_file: str = "data/train_company.jsonl"
    test_company_file: str = "data/test_company.jsonl"
    synthetic_files: List[str] = field(default_factory=lambda: [
        "data/train_synthetic_1.jsonl",
        "data/train_synthetic_2.jsonl",
        "data/train_synthetic_3.jsonl",
        "data/train_synthetic_4.jsonl",
    ])
    normalized_train_file: str = "data/normalized_train_combined.jsonl"

    # --- Model ---
    pretrained_model: str = "fastino/gliner2-base-v1"

    # --- Training ---
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "encoder", "span_rep", "classifier", "count_embed", "count_pred"
    ])
    encoder_lr: float = 1e-5
    task_lr: float = 5e-4
    num_epochs: int = 15
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.1
    scheduler_type: str = "cosine"
    early_stopping_patience: int = 5
    val_split_ratio: float = 0.1  # Hold out from train_company for validation
    fp16: bool = True
    seed: int = 42

    # --- Evaluation ---
    eval_thresholds: List[float] = field(default_factory=lambda: [
        0.3, 0.4, 0.5, 0.6, 0.7
    ])
```

**Entity Label Mapping (CRITICAL):**

```python
# Maps EVERY synthetic label variant -> company label
LABEL_MAP: Dict[str, str] = {
    # Person
    "tên_người": "PERSON",
    "người": "PERSON",
    "nguoi": "PERSON",
    "ten_nguoi": "PERSON",

    # Organization
    "tổ_chức": "ORGANIZATION",
    "tổ chức": "ORGANIZATION",
    "to_chuc": "ORGANIZATION",

    # Role
    "chức_vụ": "ROLE",
    "chức vụ": "ROLE",
    "chuc_vu": "ROLE",

    # Location
    "địa_điểm": "LOCATION",
    "địa điểm": "LOCATION",
    "dia_diem": "LOCATION",
    "vùng_địa lý": "LOCATION",

    # Datetime
    "ngày": "DATETIME",
    "ngày_tháng": "DATETIME",
    "ngay": "DATETIME",
    "ngay_thang": "DATETIME",

    # Money / Quantity
    "số_tiền": "QUANTITY",
    "số tiền": "QUANTITY",
    "so_tien": "QUANTITY",
    "số_lượng": "QUANTITY",

    # Law
    "điều_khoản": "LAW",
    "điều khoản": "LAW",
    "dieu_khoan": "LAW",
    "luật_pháp": "LAW",

    # Event
    "sự_kiện": "EVENT",

    # --- Labels with NO direct company counterpart ---
    # Decision: DROP these entity types from synthetic data
    # "phần_mềm" / "phần mềm" / "phan_mềm" / "phan_mem"  -> DROP
    # "công_nghệ"                                           -> DROP
    # "tiêu_chuẩn"                                          -> DROP
    # "nền_tảng"                                            -> DROP
    # "đội_ngũ"                                             -> DROP
}

# Standardized entity descriptions (from company data)
STANDARD_DESCRIPTIONS: Dict[str, str] = {
    "PERSON": "Tên hoặc danh xưng của người",
    "ORGANIZATION": "Tên cơ quan, tổ chức, doanh nghiệp hoặc tập đoàn",
    "LOCATION": "Địa điểm, địa chỉ, quốc gia hoặc khu vực địa lý",
    "DATETIME": "Thực thể thuộc loại DATETIME",
    "DISEASE": "Tên các loại bệnh",
    "ROLE": "Thực thể thuộc loại ROLE",
    "QUANTITY": "Thực thể thuộc loại QUANTITY",
    "LAW": "Các điều khoản, văn bản, quy định pháp luật",
    "EVENT": "Thực thể thuộc loại EVENT",
    "AGE": "Độ tuổi của người hoặc bệnh nhân",
    "GENDER": "Giới tính của cá nhân",
    "TRANSPORTATION": "Thực thể thuộc loại TRANSPORTATION",
}
```

> **IMPORTANT:** Before implementing, Sonnet MUST scan all 4 synthetic files programmatically to extract the **complete** set of unique entity keys. The `LABEL_MAP` above is based on sampling — there may be additional variants.

---

#### `src/data_normalize.py`

**Purpose:** Transform synthetic data to match company data's schema.

**Algorithm for each synthetic record:**

1. Parse JSONL record → `{"input": text, "output": {"entities": {...}, "entity_descriptions": {...}}}`
2. Lowercase the `input` text
3. For each entity type key in `output.entities`:
   a. Look up in `LABEL_MAP` → get mapped company label
   b. If no mapping exists → mark record for DROP, log reason
   c. If mapping exists → rename key to company label
4. For each entity mention (string value) under a mapped type:
   a. Lowercase the mention string
   b. Check if lowercased mention exists as substring in lowercased input text
   c. If NOT found → remove that specific mention, log warning
   d. If entity type has zero remaining mentions after filtering → remove that type
5. Replace `entity_descriptions` with `STANDARD_DESCRIPTIONS` for remaining types
6. If record has zero entity types remaining → DROP record
7. Write surviving records to output file

**Merge order in output file:**
1. All records from `train_company.jsonl` (unchanged)
2. All surviving records from normalized `train_synthetic_*.jsonl`

**Output:**
- `data/normalized_train_combined.jsonl`
- `logs/normalization_report.json` with:
  - Records per source file (before/after)
  - Drop count per reason per file
  - Unmapped label list (for manual review)

---

#### `src/data_audit.py`

**Purpose:** Quality gate before training.

**Checks to perform:**

1. **Format validation:** Use GLiNER2's `TrainingDataset.validate()` on combined file
2. **Record counts:** Total, per source file
3. **Entity type distribution:** Histogram of entity type frequencies
4. **Text length analysis:**
   - Character count: min, max, mean, p95
   - Subword token count (using model's tokenizer): min, max, mean, p95
   - Count of samples exceeding encoder max length (512 tokens)
5. **Entity span length:** Distribution of entity mention token counts
6. **Negative example ratio:** % of samples with empty entities
7. **Duplicate detection:** Exact text duplicates across files
8. **Entity description consistency:** Verify all descriptions match `STANDARD_DESCRIPTIONS`

**Output:**
- Console summary table
- `outputs/data_audit_report.json`

---

#### `src/evaluate.py`

**Purpose:** Compute P/R/F1 for a given model on `test_company.jsonl`.

**Detailed specification:**

```python
def evaluate(model_path: str, test_file: str, thresholds: List[float]) -> dict:
    """
    Args:
        model_path: Path to pre-trained or fine-tuned model
        test_file: Path to test_company.jsonl
        thresholds: List of thresholds to evaluate

    Returns:
        dict with:
            - best_threshold: float
            - best_micro_f1: float
            - per_threshold_results: dict[threshold -> metrics]
            - per_type_results: dict[entity_type -> {P, R, F1, support}]
            - per_sample_details: list of per-sample predictions
    """
```

**Entity extraction per test sample:**

```python
# For each test sample:
record = json.loads(line)
text = record["input"]
ground_truth_entities = record["output"]["entities"]  # dict
entity_types = list(record["output"].get("entity_descriptions", {}).keys())

# If entity_types is empty but entities is also empty -> skip (negative example)
# If entity_types is empty but entities has keys -> use entity keys as types

# Run inference
predictions = model.extract_entities(text, entity_types, threshold=threshold)
```

**Matching logic:**

```python
def normalize_span(text: str) -> str:
    """Normalize entity span for comparison."""
    return " ".join(text.lower().strip().split())

def compute_sample_metrics(ground_truth: dict, predictions: list) -> dict:
    """
    ground_truth: {"PERSON": ["nguyen van a", "tran b"], "LOCATION": ["ha noi"]}
    predictions: [{"text": "nguyen van a", "label": "PERSON"}, ...]

    Returns: {"tp": int, "fp": int, "fn": int, "per_type": dict}
    """
    # Build gold set: set of (normalized_text, entity_type)
    gold_set = set()
    for etype, mentions in ground_truth.items():
        for mention in mentions:
            gold_set.add((normalize_span(mention), etype))

    # Build pred set: set of (normalized_text, entity_type)
    pred_set = set()
    for pred in predictions:
        pred_set.add((normalize_span(pred["text"]), pred["label"]))

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    return {"tp": tp, "fp": fp, "fn": fn}
```

**Aggregation:**

```python
# Micro metrics (sum all TP/FP/FN across all samples)
micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0

# Per-type metrics (TP/FP/FN per entity type, then P/R/F1 each)
# Macro F1 = mean of per-type F1 scores
```

**Run at multiple thresholds**, select best by micro F1, report all.

---

#### `src/train.py`

**Purpose:** Fine-tune GLiNER2 using LoRA.

**Steps:**

1. Load normalized training data from `normalized_train_combined.jsonl`
2. Hold out `val_split_ratio` of `train_company.jsonl` records for validation
   - Split deterministically using seed
   - Validation set must come from company data only (not synthetic)
3. Initialize model: `GLiNER2.from_pretrained(config.pretrained_model)`
4. Configure training:

```python
from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig

training_config = TrainingConfig(
    output_dir="outputs/finetuned_model",
    experiment_name="gliner2_vietnamese_finetune",
    num_epochs=config.num_epochs,
    batch_size=config.batch_size,
    gradient_accumulation_steps=config.gradient_accumulation_steps,
    encoder_lr=config.encoder_lr,
    task_lr=config.task_lr,
    warmup_ratio=config.warmup_ratio,
    scheduler_type=config.scheduler_type,
    fp16=config.fp16,
    use_lora=config.use_lora,
    lora_r=config.lora_r,
    lora_alpha=config.lora_alpha,
    lora_dropout=config.lora_dropout,
    lora_target_modules=config.lora_target_modules,
    save_adapter_only=True,
    eval_strategy="epoch",
    save_best=True,
    early_stopping=True,
    early_stopping_patience=config.early_stopping_patience,
    seed=config.seed,
)
```

5. Train:

```python
trainer = GLiNER2Trainer(model, training_config)
results = trainer.train(
    train_data=train_records,
    eval_data=val_records
)
```

6. Save training metadata to `outputs/finetuned_model/training_metadata.json`

**Rationale for LoRA:** With ~1K-5K training samples, full fine-tuning risks catastrophic forgetting of pre-trained multilingual representations. LoRA preserves the base model while adapting to the Vietnamese domain.

---

#### `src/run_pipeline.py`

**Purpose:** Orchestrate the full pipeline end-to-end.

**Execution order:**

```python
def main():
    config = PipelineConfig()

    # Step 1: Normalize synthetic data
    print("Step 1/6: Normalizing synthetic data...")
    normalize_data(config)

    # Step 2: Audit data quality
    print("Step 2/6: Auditing data quality...")
    audit_report = audit_data(config)
    if audit_report["critical_issues"]:
        print("CRITICAL ISSUES FOUND. Review before continuing.")
        return

    # Step 3: Baseline evaluation
    print("Step 3/6: Baseline evaluation...")
    baseline_results = evaluate(
        model_path=config.pretrained_model,
        test_file=config.test_company_file,
        thresholds=config.eval_thresholds
    )
    save_json(baseline_results, "outputs/baseline/results.json")

    # Step 4: Fine-tune
    print("Step 4/6: Fine-tuning...")
    train(config)

    # Step 5: Re-evaluate fine-tuned model
    print("Step 5/6: Fine-tuned evaluation...")
    finetuned_results = evaluate(
        model_path="outputs/finetuned_model/best",
        test_file=config.test_company_file,
        thresholds=config.eval_thresholds
    )
    save_json(finetuned_results, "outputs/finetuned_eval/results.json")

    # Step 6: Generate report
    print("Step 6/6: Generating Vietnamese report...")
    generate_report(baseline_results, finetuned_results, config)
```

---

#### `src/report.py`

**Purpose:** Generate the final Vietnamese markdown report.

**Implementation:**
- Load `outputs/baseline/results.json` and `outputs/finetuned_eval/results.json`
- Compute deltas and improvement percentages
- Fill in the report template (see Section 4)
- Save to `outputs/report/bao_cao_danh_gia_gliner2.md`
- Optionally generate comparison bar chart as PNG (using matplotlib)

---

## 3. Evaluation Strategy

### 3.1 Matching Logic

```
For each test sample:
  ground_truth = set of (entity_text_normalized, entity_type)
  predictions  = set of (entity_text_normalized, entity_type)

  Normalization:
    1. Lowercase
    2. Strip leading/trailing whitespace
    3. Collapse multiple spaces to single space

  TP = |ground_truth INTERSECT predictions|
  FP = |predictions - ground_truth|
  FN = |ground_truth - predictions|
```

### 3.2 Metrics to Compute

| Metric | Scope | Formula |
|--------|-------|---------|
| **Micro Precision** | Global | SUM(TP) / (SUM(TP) + SUM(FP)) |
| **Micro Recall** | Global | SUM(TP) / (SUM(TP) + SUM(FN)) |
| **Micro F1** | Global | 2 x Micro-P x Micro-R / (Micro-P + Micro-R) |
| **Macro F1** | Per-type avg | mean(F1 per entity type) |
| **Per-type P/R/F1** | Per entity type | Standard per-class computation |

### 3.3 GLiNER2-Specific Considerations

1. **Threshold sensitivity:** GLiNER2 uses a confidence threshold. Run evaluation at multiple thresholds (0.3, 0.4, 0.5, 0.6, 0.7) and report the best along with the threshold value.

2. **Entity types for inference:** For each test sample, extract entity types from that sample's `entity_descriptions` keys. Do NOT use a fixed global set. Also run a variant with the full union of all test entity types for comparison.

3. **Empty entity samples:** For test samples with `"entities": {}`, any prediction counts as FP. These samples have zero FN.

4. **Duplicate mentions in ground truth:** Some samples have the same entity text appearing multiple times (e.g., `"hoang dai duong"` twice). Use **set-based** matching — deduplicate by (text, type) pair before comparison.

5. **Entity type mismatch:** A correct span with wrong type counts as both FP (wrong type predicted) and FN (correct type missed).

### 3.4 Per-Sample Detail Output

For error analysis, save per-sample details:

```json
{
    "sample_idx": 0,
    "text": "...",
    "gold_entities": [["nguyen van a", "PERSON"], ...],
    "pred_entities": [["nguyen van a", "PERSON"], ...],
    "tp": [["nguyen van a", "PERSON"]],
    "fp": [["xyz", "LOCATION"]],
    "fn": [["tran b", "PERSON"]]
}
```

---

## 4. Vietnamese Report Template

```markdown
# BAO CAO DANH GIA MO HINH GLINER2
# Trich xuat Thuc the tren Du lieu Tieng Viet

**Ngay bao cao:** [auto-fill]
**Phien ban:** 1.0
**Nguoi thuc hien:** [ten]
**Bo phan:** [bo phan]

---

## 1. Tom tat Tong quan (Executive Summary)

| Chi so | Mo hinh Goc | Mo hinh Tinh chinh | Thay doi |
|--------|-------------|---------------------|----------|
| Micro F1-score | X.XX% | Y.YY% | +Z.ZZ% |
| Micro Precision | X.XX% | Y.YY% | +Z.ZZ% |
| Micro Recall | X.XX% | Y.YY% | +Z.ZZ% |

**Nhan xet chinh:** [1-2 cau ve ket qua tong the]

---

## 2. Phuong phap Danh gia

### 2.1 Mo hinh Co so
- Ten mo hinh: `fastino/gliner2-base-v1`
- Kien truc: GLiNER2 (Unified Schema-Based Information Extraction)
- Ngon ngu: Da ngon ngu (multilingual)

### 2.2 Du lieu
- **Tap kiem tra:** test_company.jsonl -- [N] mau
- **Tap huan luyen:** [M] mau (goc: [m1], tong hop: [m2])
- **Cac loai thuc the:** [liet ke]

### 2.3 Phuong phap Danh gia
- So khop chinh xac (exact span match), khong phan biet hoa/thuong
- Nguong (threshold) toi uu: [gia tri]

---

## 3. Ket qua Chi tiet theo Loai Thuc the

### 3.1 Mo hinh Goc (Baseline)

| Loai Thuc the | Precision | Recall | F1-score | So luong |
|---------------|-----------|--------|----------|----------|
| PERSON | | | | |
| ORGANIZATION | | | | |
| LOCATION | | | | |
| DATETIME | | | | |
| DISEASE | | | | |
| ROLE | | | | |
| QUANTITY | | | | |
| LAW | | | | |
| EVENT | | | | |
| AGE | | | | |
| GENDER | | | | |
| TRANSPORTATION | | | | |
| **Tong (Micro)** | | | | |
| **Macro F1** | | | | |

### 3.2 Mo hinh Tinh chinh (Fine-tuned)

[Bang tuong tu]

### 3.3 So sanh Truc quan

[Bieu do cot so sanh F1-score theo tung loai thuc the -- generated as PNG]

---

## 4. Phan tich Du lieu Huan luyen

### 4.1 Thong ke Tong quan
- Tong so mau: [N]
- Phan bo theo nguon: [bang]
- Phan bo theo loai thuc the: [bang]

### 4.2 Tien xu ly va Chuan hoa
- So mau tong hop bi loai bo: [N] (ly do: [liet ke])
- Phuong phap chuan hoa nhan: [mo ta]

---

## 5. Cau hinh Huan luyen

| Thong so | Gia tri |
|----------|---------|
| Phuong phap | LoRA (Low-Rank Adaptation) |
| Rank (r) | 16 |
| Alpha | 32 |
| Learning rate (encoder) | 1e-5 |
| Learning rate (task) | 5e-4 |
| So epoch | [thuc te] |
| Batch size hieu dung | [gia tri] |
| Early stopping | Co (patience=[N]) |
| Scheduler | Cosine |
| Mixed precision | FP16 |

---

## 6. Phan tich Loi (Error Analysis)

### 6.1 Cac truong hop sai pho bien
- **False Positive pho bien:** [vi du cu the]
- **False Negative pho bien:** [vi du cu the]
- **Nham lan loai thuc the:** [vi du]

### 6.2 Ma tran Nham lan (Confusion Matrix)
[Ma tran thuc the bi nham loai -- neu co du du lieu]

---

## 7. Ket luan va Khuyen nghi

### 7.1 Ket luan
- [Tom tat ket qua so sanh]
- [Danh gia muc do san sang dua vao san xuat]

### 7.2 Khuyen nghi
- [Buoc tiep theo de cai thien]
- [Yeu cau du lieu bo sung]
- [De xuat trien khai]

---

## Phu luc

### A. Mau Du doan
[5-10 vi du cu the so sanh ground truth vs prediction]

### B. Bieu do Duong cong Huan luyen
[Training loss curve, validation loss curve -- generated as PNG]

### C. Phan tich Do nhay Nguong
[Bang P/R/F1 tai cac nguong khac nhau]
```

> **Note for Sonnet:** The template above uses ASCII-safe Vietnamese (no diacritics) in markdown headers for maximum compatibility. The actual report content MUST use proper Vietnamese with full diacritics (e.g., "Tổng kết" not "Tong ket"). The headers above are simplified for template readability only.

---

## 5. Priority Action Items

| Priority | Task | File | Rationale |
|----------|------|------|-----------|
| **P0** | Scan ALL 4 synthetic files to extract complete set of unique entity label keys | `data_normalize.py` | Must be exhaustive before building LABEL_MAP |
| **P0** | Build complete `LABEL_MAP` in `config.py` | `config.py` | Without this, training is **harmful** |
| **P0** | Implement `data_normalize.py` — lowercase text + remap labels + re-verify spans + drop unmappable | `data_normalize.py` | Data quality gate |
| **P1** | Implement `evaluate.py` with multi-threshold and per-type breakdown | `evaluate.py` | Core metric infrastructure |
| **P1** | Implement `train.py` using LoRA with the config spec | `train.py` | Fine-tuning |
| **P2** | Implement `data_audit.py` — token length audit, distribution stats | `data_audit.py` | Catch truncation issues |
| **P2** | Implement `report.py` — Vietnamese markdown generation | `report.py` | Management deliverable |
| **P2** | Implement `run_pipeline.py` — end-to-end orchestration | `run_pipeline.py` | Automation |
| **P3** | Add confusion matrix and error analysis utilities | `evaluate.py` | Deeper insight |
| **P3** | Add matplotlib charts (F1 comparison bar chart, loss curves) | `report.py` | Visual deliverable |

---

## 6. Key Decisions Log

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Training method | LoRA (not full fine-tuning) | ~1K-5K samples; full FT risks catastrophic forgetting of multilingual representations |
| Unmappable synthetic labels | DROP records | Introducing novel entity types not in test set adds noise |
| Validation set source | Company data only (10% held out) | Validation must match test distribution |
| Entity matching | Exact span match (case-insensitive) | Standard NER evaluation; partial match would inflate scores |
| Threshold selection | Grid search over [0.3-0.7] | GLiNER2 is threshold-sensitive; default 0.5 may not be optimal for Vietnamese |
| Text normalization | Lowercase all (company convention) | Company data is already lowercase; model's tokenizer lowercases too |
| Negative examples | Keep company negatives as-is; do NOT add synthetic negatives | Synthetic negatives would be out-of-distribution |

---

## 7. Risk Register

| Risk | Severity | Mitigation |
|------|----------|------------|
| Incomplete LABEL_MAP misses synthetic variants | HIGH | Programmatic scan of all files before implementation |
| Synthetic data degrades performance | MEDIUM | Compare train-on-company-only vs train-on-combined; if combined is worse, drop synthetic |
| Long texts truncated silently | MEDIUM | data_audit.py flags these; consider sentence-level chunking for long docs |
| LoRA rank too low for task | LOW | Start with r=16; if performance plateaus, try r=32 |
| Pre-trained model lacks Vietnamese support | LOW | GLiNER2 base uses multilingual encoder; baseline eval will reveal this |
| Overfitting on small company train set | MEDIUM | LoRA + early stopping + validation monitoring |
