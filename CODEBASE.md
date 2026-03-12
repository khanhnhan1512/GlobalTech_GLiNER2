# CODEBASE.md — AI Agent Reference for My_GLiNER2

> **Purpose:** Single-source-of-truth for any AI agent working on this codebase.
> Read this file first before making changes.

---

## 1. Project Overview

**What:** An end-to-end Vietnamese Named Entity Recognition (NER) pipeline built on top of **GLiNER2** (a zero-shot / few-shot NER model). The pipeline evaluates a base model, fine-tunes it with LoRA on Vietnamese data, re-evaluates, and generates a comparison report.

**Language:** Python 3.8+  
**ML Framework:** PyTorch + HuggingFace Transformers  
**NER Engine:** GLiNER2 v1.2.4 (bundled locally in `GLiNER2/`)  
**License:** Apache 2.0  

**Key Result:** micro-F1 improved from ~21% (baseline) to ~49% (LoRA fine-tuned) on a Vietnamese company dataset.

---

## 2. Directory Structure

```
My_GLiNER2/
├── src/                          # All pipeline source code
│   ├── config.py                 # Central config: paths, labels, PipelineConfig dataclass
│   ├── run_pipeline.py           # Main entry point — orchestrates all phases
│   ├── data_normalize.py         # Label normalisation + dataset merging
│   ├── evaluate.py               # Multi-threshold P/R/F1 evaluation
│   ├── train.py                  # LoRA fine-tuning via GLiNER2Trainer
│   └── report.py                 # Vietnamese Markdown report generation
│
├── data/                         # Input data (gitignored)
│   ├── test/
│   │   └── test_company.jsonl        # Test set (~2,036 samples)
│   └── train/
│       ├── train_company.jsonl           # Company data only
│       ├── train_company_gen_v1.jsonl    # Company + AI-generated v1
│       └── train_company_gen_v2.jsonl    # Company + AI-generated v2
│
├── output/                       # All generated outputs (gitignored)
│   ├── phase1_results.json       # Baseline evaluation results
│   └── runs/<run_id>/            # Per-run isolated directory
│       ├── train_merged.jsonl
│       ├── train_merged_train_split.jsonl
│       ├── train_merged_val_split.jsonl
│       ├── normalize_audit.jsonl
│       ├── phase3_results.json
│       ├── report_vi.md
│       ├── finetuned_model/
│       └── lora_adapter/{best,final}/
│
├── GLiNER2/                      # Bundled GLiNER2 library (v1.2.4)
│   ├── gliner2/                  # Core package
│   │   ├── model.py              # GLiNER2 class (from_pretrained, extract_entities, etc.)
│   │   ├── inference/            # Inference engine + schema models
│   │   └── training/             # Trainer, LoRA adapter, data loading
│   ├── tutorial/                 # 11 tutorial markdown files
│   └── pyproject.toml            # Package definition
│
├── main.ipynb                    # Interactive notebook
├── README.md                     # Project README (bilingual EN/VI)
├── .gitignore
└── *.md                          # Various report/doc files at root
```

### What is gitignored

`data/`, `output/`, `__pycache__/`, `.env`, `.venv`, `venv/`, `.idea`, `.vscode`

---

## 3. Pipeline Phases

The pipeline runs 4 phases sequentially via `src/run_pipeline.py`:

```
Phase 1          Phase 2              Phase 3a           Phase 3b          Phase 4
Baseline    →    Data Normalise   →   LoRA Fine-tune →   Re-evaluate   →   Report
Evaluation       + Merge + Split      (GLiNER2Trainer)   Fine-tuned        Generation
                                                         Model
```

| Phase | Function | Module | Input | Output |
|-------|----------|--------|-------|--------|
| 1 | `run_phase1()` | evaluate.py | test_company.jsonl + base model | `phase1_results.json` |
| 2 | `run_phase2()` | data_normalize.py | train_company.jsonl + synthetic files | `train_merged.jsonl`, splits, audit |
| 3a | `run_phase3a()` | train.py | train/val splits + base model | LoRA adapter at `lora_adapter/best/` |
| 3b | `run_phase3b()` | evaluate.py | test_company.jsonl + fine-tuned model | `phase3_results.json` |
| 4 | `run_phase4()` | report.py | phase1 + phase3 JSONs | `report_vi.md` |

### Phase 1 caching
If `output/phase1_results.json` already exists, Phase 1 is skipped automatically (baseline doesn't change between runs).

---

## 4. Module Dependency Graph

```
                      config.py
                    (single source of truth)
                          │
         ┌────────────────┼────────────────┬──────────────┐
         │                │                │              │
         ▼                ▼                ▼              ▼
    train.py     data_normalize.py   evaluate.py    report.py
         │                │                │              │
         └────────────────┴────────────────┴──────────────┘
                          │
                          ▼
                   run_pipeline.py
                   (orchestrator)
```

- **config.py** → imported by ALL other modules. Contains `PipelineConfig`, `CANONICAL_LABELS`, `LABEL_MAP`, `STANDARD_DESCRIPTIONS`, and all path constants.
- **run_pipeline.py** → imports from all 4 modules. The ONLY entry point for running the pipeline.
- **evaluate.py** → standalone (no local imports). Defines `TypeMetrics`, `ThresholdResult`, `EvaluationResult`.
- **train.py** → imports `config.PipelineConfig`. Uses `gliner2` from the bundled `GLiNER2/` package.
- **data_normalize.py** → imports `config.{CANONICAL_LABELS, LABEL_MAP, STANDARD_DESCRIPTIONS, PipelineConfig}`.
- **report.py** → imports `config.{CANONICAL_LABELS, STANDARD_DESCRIPTIONS}`.

---

## 5. Data Format

### JSONL schema (both test and train)

```json
{
  "input": "Vietnamese text string...",
  "output": {
    "entities": {
      "PERSON": ["Nguyễn Văn A", "Trần B"],
      "LOCATION": ["Hà Nội", "TP.HCM"],
      "ORGANIZATION": ["Bộ Y tế"]
    },
    "entity_descriptions": {
      "PERSON": "Name of a person, individual, or human being",
      "LOCATION": "Name of a place, city, country, region, or geographic area"
    }
  }
}
```

### 12 Entity Types (canonical labels)

| Label | Description |
|-------|-------------|
| `PERSON` | Name of a person, individual, or human being |
| `ORGANIZATION` | Name of a company, institution, agency, or official body |
| `LOCATION` | Name of a place, city, country, region, or geographic area |
| `DATETIME` | Date, time, year, month, or temporal expression |
| `DISEASE` | Name of a medical condition, illness, virus, or health disorder |
| `ROLE` | Job title, professional position, or occupational role |
| `QUANTITY` | Numerical amount, measurement, count, or statistical figure |
| `LAW` | Name or identifier of a legal statute, decree, regulation, or policy |
| `EVENT` | Name of an event, meeting, ceremony, competition, or occurrence |
| `AGE` | Age of a person expressed in years or relative terms |
| `GENDER` | Gender identity or sex classification of a person |
| `TRANSPORTATION` | Name of a vehicle, transport route, or means of transport |

### Label normalisation
Synthetic datasets use Vietnamese label names (e.g. `tổ_chức`, `địa_điểm`). The `LABEL_MAP` dict in `config.py` maps ~80 variant spellings to the 12 canonical labels above. Unmapped labels are logged as `UNKNOWN` and excluded from training.

---

## 6. Key Configuration — `PipelineConfig`

Defined in `src/config.py` as a `@dataclass`. Key fields:

| Category | Field | Default | Notes |
|----------|-------|---------|-------|
| Identity | `run_id` | auto timestamp | Determines `output/runs/<run_id>/` |
| Model | `model_name` | `fastino/gliner2-base-v1` | HuggingFace repo or local path |
| Eval | `eval_thresholds` | `[0.3, 0.4, 0.5, 0.6, 0.7]` | Confidence thresholds to sweep |
| Eval | `batch_size_inference` | `4` | Batch size for inference |
| LoRA | `use_lora` | `True` | Enable LoRA fine-tuning |
| LoRA | `lora_r` | `16` | LoRA rank |
| LoRA | `lora_alpha` | `32.0` | LoRA alpha |
| LoRA | `lora_dropout` | `0.05` | LoRA dropout |
| LoRA | `lora_target_modules` | `[encoder, span_rep, classifier, count_embed, count_pred]` | Modules to apply LoRA |
| Training | `num_epochs` | `2` | Training epochs |
| Training | `batch_size_train` | `2` | Training batch size |
| Training | `encoder_lr` | `1e-5` | Encoder learning rate |
| Training | `task_lr` | `5e-4` | Task head learning rate |
| Training | `fp16` | `True` | Mixed precision |
| Training | `early_stopping` | `True` | Stop when val loss plateaus |
| Data | `val_ratio` | `0.15` | Validation split ratio |
| Data | `train_company_path` | `data/train/train_company.jsonl` | Overridable via `--train-file` |
| Data | `test_path` | `data/test/test_company.jsonl` | Fixed test set |

### Per-run paths (auto-derived from `run_dir`)
`merged_train_path`, `normalize_audit_path`, `phase3_results_path`, `report_path`, `finetuned_model_dir`, `lora_adapter_dir` — all computed in `__post_init__` from `output/runs/<run_id>/`.

---

## 7. CLI Usage

```bash
# Full pipeline (all 4 phases)
python src/run_pipeline.py

# Baseline evaluation only (skip fine-tuning)
python src/run_pipeline.py --skip-finetune

# Regenerate report from existing result JSONs
python src/run_pipeline.py --report-only --run-id <existing_run_id>

# Evaluate an existing fine-tuned model (skip data merge + training)
python src/run_pipeline.py --eval-only --run-id <existing_run_id>

# Specify a different training file (overrides TRAIN_COMPANY_PATH in config.py)
python src/run_pipeline.py --train-file data/train/train_company_gen_v1.jsonl --run-id my_run

# Override hyperparameters
python src/run_pipeline.py --model knowledgator/gliner2-multitask-large-v0.5 \
                           --epochs 5 --batch-size 4

# Custom thresholds
python src/run_pipeline.py --thresholds 0.3 0.4 0.5 0.6 0.7 0.8
```

### Fine-tuning Modes

The pipeline supports **two fine-tuning modes**, controlled by the `--no-lora` flag:

| Mode | Flag | Default | Saves to | VRAM |
|------|------|---------|----------|------|
| **LoRA** (adapter-only) | *(omit flag)* | Yes | `<run_dir>/lora_adapter/best/` | Low (~6 GB) |
| **Full fine-tune** | `--no-lora` | No | `<run_dir>/finetuned_model/` | High (~16+ GB) |

```bash
# LoRA mode (default) — fine-tunes only adapter layers
python src/run_pipeline.py

# Full fine-tune mode — fine-tunes ALL model parameters
python src/run_pipeline.py --no-lora

# Full fine-tune + custom hyperparams
python src/run_pipeline.py --no-lora --epochs 3 --batch-size 4

# Evaluate an existing full-finetune run (must pass --no-lora so the loader
# looks in finetuned_model/ instead of lora_adapter/)
python src/run_pipeline.py --no-lora --eval-only --run-id <existing_run_id>
```

**How mode is determined at load time:**
- `cfg.use_lora = True` → `load_finetuned_model()` looks for `adapter_config.json` inside `lora_adapter/best/` (or `final/`).
- `cfg.use_lora = False` → `load_finetuned_model()` looks for `config.json` inside `finetuned_model/`.
- **Important:** When using `--eval-only` on a full fine-tune run, always pass `--no-lora` so the loader targets the correct directory.

---

## 8. Evaluation Logic (evaluate.py)

- **Matching:** Exact span match — `(mention.lower().strip(), entity_type.upper())`.
- **Optimisation:** Attempts single-pass inference with `include_confidence=True` at threshold=0.0, then applies thresholds post-hoc. Falls back to per-threshold inference if the model doesn't support confidence scores.
- **Metrics:** micro-P/R/F1 (across all types), macro-F1 (average F1 of types with gold entities), and per-entity-type breakdown (TP/FP/FN/P/R/F1).
- **Best threshold:** Selected by highest micro-F1.
- **Output:** `EvaluationResult` dataclass serialised to JSON.

---

## 9. Training Logic (train.py)

1. Load base model via `GLiNER2.from_pretrained(model_name)`.
2. Create `TrainingConfig` from `PipelineConfig` fields.
3. Instantiate `GLiNER2Trainer(model, training_config)`.
4. Call `trainer.train(train_data=train_path, eval_data=val_path)`.
5. Model saved to the mode-appropriate directory (see table below).
6. Return `trainer.model` for immediate Phase 3b evaluation.

### Fine-tune mode behaviour

| `cfg.use_lora` | `save_dir` | Saved artifact |
|----------------|-----------|----------------|
| `True` (LoRA) | `<run_dir>/lora_adapter/` | `adapter_config.json` + adapter weights |
| `False` (Full) | `<run_dir>/finetuned_model/` | Full model (`config.json` + weights) |

### Loading fine-tuned model (`load_finetuned_model`)
1. If `cfg.use_lora=True`: scans `lora_adapter/best/` then `lora_adapter/final/` for `adapter_config.json` and loads it onto the base model in-place.
2. If `cfg.use_lora=False` (or adapter not found): loads full model from `finetuned_model/config.json`.
3. Raises `FileNotFoundError` if neither location has a valid model.

---

## 10. Dependencies

No top-level `requirements.txt`. Dependencies are:

| Package | Source | Purpose |
|---------|--------|---------|
| `gliner2` | Bundled in `GLiNER2/` (install with `pip install -e GLiNER2/`) | Core NER model |
| `gliner` | PyPI | Base GLiNER dependency |
| `torch` | PyPI | Deep learning framework |
| `transformers` | PyPI | HuggingFace model loading |
| `safetensors` | PyPI | Efficient model weight I/O |
| `pydantic>=2.0` | PyPI | Schema validation in GLiNER2 |
| `tqdm` | PyPI | Progress bars |

### Installation
```bash
cd GLiNER2 && pip install -e .
pip install torch transformers safetensors tqdm
```

---

## 11. Conventions & Patterns

- **Single source of truth:** All config in `config.py`. Other modules import from it.
- **Run isolation:** Each pipeline run gets its own `output/runs/<run_id>/` directory.
- **Phase 1 caching:** Baseline results are shared across runs (stored at `output/phase1_results.json`).
- **Logging:** Python `logging` module, format `HH:MM:SS [LEVEL] module — message`.
- **Path setup:** `run_pipeline.py` adds `src/` and `GLiNER2/` to `sys.path` at the top, enabling direct imports without package installation.
- **No external config files:** No YAML/JSON configs — everything is in Python.
- **Reports in Vietnamese:** The auto-generated report (`report_vi.md`) is in Vietnamese.

---

## 12. Common Tasks for Agents

### Adding a new entity type
1. Add to `CANONICAL_LABELS` in `config.py`.
2. Add description to `STANDARD_DESCRIPTIONS` in `config.py`.
3. Add label variants to `LABEL_MAP` in `config.py`.

### Switching fine-tune mode
- **LoRA mode (default):** omit `--no-lora`. Adapter saved to `lora_adapter/best/`.
- **Full fine-tune mode:** pass `--no-lora`. Full model saved to `finetuned_model/`. Requires more VRAM.
- To change the default: set `use_lora: bool = False` in `PipelineConfig` in `config.py`.

### Changing training hyperparameters
Edit defaults in `PipelineConfig` dataclass in `config.py`, or pass via CLI flags (`--epochs`, `--batch-size`, `--no-lora`).

### Running an experiment with a specific training file
Pass `--train-file` (project-root-relative or absolute path) and `--run-id` to give it an isolated output folder:
```bash
python src/run_pipeline.py \
  --train-file data/train/train_company_gen_v1.jsonl \
  --run-id company_gen_v1_lora
```

### Adding a new synthetic training file (via config)
1. Place the JSONL file in `data/train/`.
2. Add its path to `TRAIN_SYNTHETIC_PATHS` in `config.py`.
3. Add any new label variant mappings to `LABEL_MAP`.

### Modifying evaluation metrics
Edit `_compute_threshold_metrics()` in `evaluate.py`. The `TypeMetrics` and `ThresholdResult` dataclasses hold the metric structure.

### Changing report format
Edit section builder functions in `report.py` (e.g. `_section_comparison()`, `_section_recommendations()`). The report is assembled in `generate_report()` by joining sections.

### Running only specific phases
Use CLI flags: `--skip-finetune` (Phase 1 only), `--eval-only` (Phase 3b+4), `--report-only` (Phase 4).

---

## 13. File-by-File Summary

| File | Lines | Role | Key Exports |
|------|-------|------|-------------|
| `config.py` | 356 | Central config | `PipelineConfig`, `CANONICAL_LABELS`, `STANDARD_DESCRIPTIONS`, `LABEL_MAP`, path constants |
| `run_pipeline.py` | 389 | Orchestrator + CLI | `main()`, `parse_args()`, `run_phase1..4()` |
| `evaluate.py` | 463 | Evaluation engine | `evaluate()`, `save_results()`, `load_results()`, `print_evaluation_summary()`, `EvaluationResult` |
| `data_normalize.py` | 356 | Data processing | `normalise_and_merge()`, `split_train_val()`, `print_normalise_report()`, `NormaliseResult` |
| `train.py` | 177 | Fine-tuning | `load_base_model()`, `load_finetuned_model()`, `finetune()` |
| `report.py` | 492 | Report generation | `generate_report()` |
