# Project Analysis Report — Vietnamese NER Pipeline with GLiNER2

## 1. Overview

This project implements an end-to-end **Vietnamese Named Entity Recognition (NER)** pipeline built on top of the **GLiNER2** library. Its primary goal is to evaluate a pre-trained GLiNER2 model on Vietnamese text, fine-tune it with domain-specific data using LoRA (Low-Rank Adaptation), and measure the improvement — all orchestrated through a single CLI entry point.

The pipeline operates across four phases:

| Phase | Purpose |
|-------|---------|
| **Phase 1** | Evaluate the baseline (pre-trained) model on a held-out test set |
| **Phase 2** | Normalize heterogeneous data schemas, merge datasets, and create train/val splits |
| **Phase 3** | Fine-tune the model with LoRA, then re-evaluate |
| **Phase 4** | Generate a Vietnamese-language Markdown report comparing baseline vs. fine-tuned results |

---

## 2. Project Structure

```
pum/
├── src/                           # Pipeline source code
│   ├── config.py                  # Central configuration (paths, labels, hyperparams)
│   ├── data_normalize.py          # Schema normalization & dataset merging
│   ├── evaluate.py                # Precision / Recall / F1 evaluation engine
│   ├── train.py                   # LoRA fine-tuning logic
│   ├── run_pipeline.py            # Main entry point (CLI)
│   └── report.py                  # Vietnamese Markdown report generator
│
├── data/                          # Training & test data (JSONL format)
│   ├── train_company.jsonl        # Company-domain training data (~17K lines)
│   ├── test_company.jsonl         # Company-domain test set (~2K lines)
│   ├── train_synthetic_1.jsonl    # Synthetic IT-contract data
│   ├── train_synthetic_2.jsonl
│   ├── train_synthetic_3.jsonl
│   └── train_synthetic_4.jsonl
│
├── output/                        # Runtime-generated artifacts
│   ├── train_merged.jsonl
│   ├── train_merged_train_split.jsonl
│   ├── train_merged_val_split.jsonl
│   ├── phase1_results.json
│   ├── phase3_results.json
│   ├── report_vi.md
│   ├── finetuned_model/
│   └── lora_adapter/
│
├── GLiNER2/                       # GLiNER2 library (local package)
│   ├── gliner2/                   # Core package
│   │   ├── model.py               # Extractor model (encoder + classifier)
│   │   ├── processor.py           # SchemaTransformer, batch preprocessing
│   │   ├── layers.py              # CountLSTM, CountLSTMoE
│   │   ├── api_client.py          # Remote API wrapper
│   │   ├── inference/
│   │   │   ├── engine.py          # GLiNER2 class & schema builder
│   │   │   └── schema_model.py
│   │   └── training/
│   │       ├── trainer.py         # GLiNER2Trainer
│   │       ├── data.py            # InputExample, TrainingDataset
│   │       └── lora.py            # LoRA adapter utilities
│   ├── tutorial/                  # 11 Markdown tutorials
│   ├── benchmark_statistical.py
│   ├── pyproject.toml
│   └── README.md
│
├── main.ipynb                     # Interactive notebook example
└── ARCHITECTURE_PLAN.md           # Technical specification document
```

---

## 3. Domain & Entity Types

The pipeline targets **Vietnamese text** across multiple domains: news, medical, legal, sports, and IT contracts. It recognizes **12 canonical entity types**:

| Entity Type | Description |
|-------------|-------------|
| `PERSON` | Person names |
| `ORGANIZATION` | Organization / company names |
| `LOCATION` | Geographic locations |
| `DATETIME` | Dates, times, durations |
| `DISEASE` | Medical conditions |
| `ROLE` | Job titles / positions |
| `QUANTITY` | Numeric quantities, amounts |
| `LAW` | Legal documents / regulations |
| `EVENT` | Named events |
| `AGE` | Age references |
| `GENDER` | Gender mentions |
| `TRANSPORTATION` | Vehicles / transport modes |

---

## 4. Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.8+ |
| NER Model | GLiNER2 (local package, v1.2.4) |
| Deep Learning | PyTorch |
| Encoder Backbone | HuggingFace Transformers (e.g. DeBERTa-v3) |
| Fine-tuning | LoRA (parameter-efficient adaptation) |
| Model Weights | safetensors |
| Data Format | JSONL |
| Statistical Tests | SciPy (for benchmarks) |
| Pre-trained Checkpoint | `fastino/gliner2-base-v1` (default, configurable) |

---

## 5. Pipeline Architecture

### 5.1 Data Flow

```
                        ┌──────────────────────┐
                        │   run_pipeline.py     │
                        │   (CLI entry point)   │
                        └──────────┬───────────┘
           ┌───────────────────────┼───────────────────────┐
           ▼                       ▼                       ▼
   ┌───────────────┐     ┌─────────────────┐     ┌─────────────────┐
   │   Phase 1     │     │   Phase 2       │     │   Phase 3a      │
   │   Baseline    │     │   Normalize     │     │   LoRA          │
   │   Evaluation  │     │   & Merge Data  │     │   Fine-tuning   │
   └───────┬───────┘     └────────┬────────┘     └────────┬────────┘
           │                      │                       │
           ▼                      ▼                       ▼
   phase1_results.json   train_merged_*.jsonl     lora_adapter/
                                  │                       │
                                  └───────────┬───────────┘
                                              ▼
                                    ┌─────────────────┐
                                    │   Phase 3b      │
                                    │   Fine-tuned    │
                                    │   Evaluation    │
                                    └────────┬────────┘
                                             ▼
                                    phase3_results.json
                                             │
                                             ▼
                                    ┌─────────────────┐
                                    │   Phase 4       │
                                    │   Report Gen    │
                                    │   (Vietnamese)  │
                                    └────────┬────────┘
                                             ▼
                                       report_vi.md
```

### 5.2 Phase Details

**Phase 1 — Baseline Evaluation** (`evaluate.py → run_phase1`)
- Loads the pre-trained GLiNER2 model.
- Runs `batch_extract_entities` over `test_company.jsonl`.
- Evaluates across multiple confidence thresholds (0.3, 0.4, 0.5, 0.6, 0.7).
- Computes per-entity-type Precision, Recall, and F1.
- Selects the best threshold by micro-F1.
- Saves results to `phase1_results.json`.

**Phase 2 — Data Normalization & Merging** (`data_normalize.py → run_phase2`)
- Reads company data (already using canonical labels) and synthetic data (with Vietnamese label names).
- Maps synthetic labels (e.g. `tên_người` → `PERSON`, `tổ_chức` → `ORGANIZATION`) via a `LABEL_MAP`.
- Drops unrecognized labels marked `UNKNOWN`.
- Replaces entity descriptions with standardized descriptions.
- Merges all data into `train_merged.jsonl`, then splits into train and validation sets.

**Phase 3a — LoRA Fine-tuning** (`train.py → run_phase3a`)
- Loads the base GLiNER2 model.
- Applies LoRA adapters to: encoder, span representation, classifier, count embedding, and count prediction layers.
- Trains on the merged training split using `GLiNER2Trainer`.
- Saves the LoRA adapter (and optionally the full fine-tuned model) to `output/`.

**Phase 3b — Fine-tuned Evaluation** (`evaluate.py → run_phase3b`)
- Loads the fine-tuned model.
- Re-runs the same evaluation protocol as Phase 1 on `test_company.jsonl`.
- Saves results to `phase3_results.json`.

**Phase 4 — Report Generation** (`report.py → run_phase4`)
- Reads both Phase 1 and Phase 3 results.
- Generates a comprehensive Vietnamese Markdown report comparing baseline vs. fine-tuned performance.
- Includes per-entity breakdowns, overall metrics, and recommendations.

---

## 6. Key Modules

### `src/config.py`
The central configuration hub. Defines all file paths (`PROJECT_ROOT`, `DATA_DIR`, `OUTPUT_DIR`), the canonical label set, label mappings from synthetic data, standard entity descriptions, and a `PipelineConfig` dataclass holding model name, LoRA parameters, training hyperparameters, evaluation thresholds, and report settings.

### `src/evaluate.py`
The evaluation engine. Implements exact-match entity comparison (case-insensitive) between gold annotations and model predictions. Key data structures include `TypeMetrics` (per-entity P/R/F1), `ThresholdResult` (metrics at one threshold), and `EvaluationResult` (all thresholds with best selection). Computes both micro-averaged and macro-averaged F1 scores.

### `src/train.py`
Handles LoRA fine-tuning. Loads the base model, configures LoRA targets, builds a `TrainingConfig`, and runs `GLiNER2Trainer` on the prepared training data.

### `src/data_normalize.py`
Responsible for schema harmonization. Ensures all datasets conform to the same canonical label set before merging. Produces an audit trail of label mappings applied.

### `src/report.py`
Generates a structured Vietnamese Markdown report from evaluation JSON files, presenting side-by-side comparisons of baseline and fine-tuned model performance.

---

## 7. GLiNER2 Library

The project bundles a local copy of the **GLiNER2** library, which provides:

- **Entity Extraction (NER)** — span-based extraction with confidence scores
- **Text Classification** — document-level labeling
- **Structured Extraction** — JSON output from text
- **Relation Extraction** — entity-pair relationships

### Model Architecture
- **Encoder**: Transformer-based (e.g. DeBERTa-v3-base)
- **Span Representation**: `SpanRepLayer` using marker-based approach
- **Entity Classifier**: MLP that scores candidate spans
- **Count Prediction**: Auxiliary MLP for span length estimation
- **Counting Layer**: `CountLSTM` / `CountLSTMoE` / `CountLSTMv2` variants

### Training Support
- `GLiNER2Trainer` — full training loop with logging and checkpointing
- `InputExample` / `TrainingDataset` — data abstractions
- LoRA — parameter-efficient fine-tuning (adapters for encoder, span_rep, classifier, count layers)

---

## 8. Data Format

All data files use JSONL (one JSON object per line):

```json
{
  "input": "Nguyễn Văn A làm việc tại Công ty TNHH ABC ở Hà Nội.",
  "output": {
    "entities": {
      "PERSON": ["Nguyễn Văn A"],
      "ORGANIZATION": ["Công ty TNHH ABC"],
      "LOCATION": ["Hà Nội"]
    },
    "entity_descriptions": {
      "PERSON": "Tên người",
      "ORGANIZATION": "Tên tổ chức",
      "LOCATION": "Địa điểm"
    }
  }
}
```

---

## 9. CLI Usage

```bash
# Full pipeline (all 4 phases)
python src/run_pipeline.py

# Skip fine-tuning (baseline evaluation only)
python src/run_pipeline.py --skip-finetune

# Regenerate report from existing results
python src/run_pipeline.py --report-only

# Use a different pre-trained model
python src/run_pipeline.py --model knowledgator/gliner2-multitask-large-v0.5
```

---

## 10. Observations & Notes

1. **Partial synthetic data usage**: `config.py` only includes `train_synthetic_1.jsonl` in the training path list, even though `train_synthetic_2–4.jsonl` exist in the `data/` directory. This may be intentional (incremental experimentation) or an oversight.

2. **Evaluation strategy**: Entity matching is case-insensitive exact string match. This is strict — partial matches or overlapping spans are not rewarded. A fuzzy or token-level matching strategy could yield different insights.

3. **Multi-threshold evaluation**: The pipeline evaluates at 5 confidence thresholds (0.3–0.7) and selects the best by micro-F1, which is a sound approach for finding the optimal operating point.

4. **LoRA targets are comprehensive**: Fine-tuning adapts not just the encoder but also span representation, classifier, and counting layers, giving broad coverage for domain adaptation.

5. **Output path inconsistency**: `ARCHITECTURE_PLAN.md` references `outputs/` while the actual code uses `output/`. This is a minor documentation drift.

6. **Validation split source**: The plan suggests validation data should come from company data only, but the implementation splits from the merged dataset (company + synthetic). This means the validation set may contain synthetic examples.

---

## 11. Summary

This project is a well-structured Vietnamese NER pipeline that leverages GLiNER2's span-based entity extraction capabilities. It follows a clear four-phase methodology — baseline evaluation, data preparation, LoRA fine-tuning, and comparative reporting — to systematically measure and improve NER performance on Vietnamese text across 12 entity types. The bundled GLiNER2 library provides a flexible foundation supporting multiple extraction tasks, while LoRA enables parameter-efficient adaptation to the Vietnamese domain without full model retraining.
