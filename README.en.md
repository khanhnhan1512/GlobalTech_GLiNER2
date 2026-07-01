# Vietnamese NER Pipeline — BERT → Qwen

Named Entity Recognition (NER) pipeline for multilingual text (VI / ZH / EN).  
Architecture: **XLM-RoBERTa** selects top-K candidate labels → **Qwen2.5-1.5B** (QLoRA) extracts entities as JSON.

---

## Architecture

```
Input text
      │
      ▼
┌─────────────────────────────────┐
│  BERT Label Router              │
│  XLM-RoBERTa-base (multilingual)│
│  → top-K labels for this text   │
└────────────────┬────────────────┘
                 │  top-K labels + descriptions
                 ▼
┌─────────────────────────────────┐
│  Qwen2.5-1.5B-Instruct          │
│  + QLoRA adapter (fine-tuned)   │
│  Input:  prompt with labels     │
│  Output: JSON [{text, label}…]  │
└─────────────────────────────────┘
```

**Why a BERT router?**  
The dataset has 1000+ distinct labels (open-label). Putting all of them in the prompt exceeds the token limit. The BERT router selects the ~20 most likely labels for each text (Recall@15 ≈ 85–90%), keeping prompts short so Qwen can focus on the right entity types.

---

## Installation

**Requirements:** Python 3.8+, PyTorch 2.x with CUDA, GPU ≥ 8 GB VRAM (RTX 3070 is the minimum for QLoRA Qwen 1.5B).

```bash
# 1. Create a conda env (or use venv)
conda create -n ner-pipeline python=3.10
conda activate ner-pipeline

# 2. Install PyTorch matching your CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6
# pip install torch --index-url https://download.pytorch.org/whl/cu121 # CUDA 12.1
# pip install torch --index-url https://download.pytorch.org/whl/cu118 # CUDA 11.8

# 3. Install remaining dependencies
pip install -r requirements.txt
```

---

## Quick Start

```bash
cd src

# Full pipeline: split data → train BERT → train Qwen → eval
python run_pipeline.py --qwen-only \
    --train-file ../data/train/train_final_85_rich_desc.jsonl \
    --test-file  ../data/test/test_final_15_rich_desc.jsonl \
    --label-strategy bert \
    --run-id my_run_v1

# Smoke test (500 train samples, 100 test samples, 1 epoch — ~35 min)
bash scripts/smoke_test.sh
bash scripts/smoke_test.sh --freq   # faster, skips BERT training
```

Results are saved to `output/runs/<run_id>/`:
- `phase_qwen_results.json` — F1/P/R per label
- `phase_qwen_results.csv` — CSV table
- `qwen_adapter/best/` — trained LoRA adapter

---

## Repository Structure

```
GlobalTech_GLiNER2/
├── data/
│   ├── train/
│   │   └── train_final_85_rich_desc.jsonl   # 313k examples with label descriptions
│   └── test/
│       └── test_final_15_rich_desc.jsonl    # 55k examples
│
├── src/                          # Core pipeline logic
│   ├── run_pipeline.py           # Entry point — CLI orchestrator
│   ├── config.py                 # All config, PipelineConfig dataclass
│   ├── bert_label_classifier.py  # BERT router: train + inference
│   ├── label_store.py            # FrequencyLabelSelector + LabelVectorStore (FAISS)
│   ├── qwen_train.py             # QLoRA SFT fine-tuning
│   ├── qwen_ner.py               # QwenNERBackend: inference with adapter
│   ├── qwen_prompt.py            # Single source of truth for prompt format
│   ├── data_normalize.py         # Load + shuffle + train/val split
│   ├── evaluate.py               # P/R/F1 computation
│   ├── report.py                 # CSV report generation
│   ├── model_factory.py          # Factory for loading BERT/Qwen backends
│   └── ner_backend.py            # Abstract base class NERBackend
│
├── scripts/
│   ├── smoke_test.sh             # End-to-end test with small data
│   ├── ner_gateway.py            # Production: BERT router + Qwen (port 18003)
│   ├── ner_proxy.py              # Production: sentence-split proxy for vLLM (port 18002)
│   ├── host_vllm.sh              # Start vLLM server (port 18001)
│   ├── label_api.py              # API for adding new labels (port 9000)
│   ├── gen_data.py               # Generate new training data via Qwen/vLLM
│   └── label_similarity.py       # Compare new label against existing ones (used by label_api)
│
├── output/
│   └── runs/
│       └── <run_id>/             # Each run has its own directory — no overwrites
│           ├── train_merged_train_split.jsonl
│           ├── train_merged_val_split.jsonl
│           ├── qwen_adapter/best/
│           ├── phase_qwen_results.json
│           └── phase_qwen_results.csv
│
├── requirements.txt
└── environment.yml
```

---

## Pipeline Phases

| Phase | Description | Time (RTX 3070) |
|---|---|---|
| **Phase 1** | Load train data + shuffle + split train/val | ~10s on 313k samples |
| **Phase 2** | Train BERT label classifier (XLM-R multi-label) | ~2–4h on full data |
| **Phase 3** | Qwen QLoRA SFT (4-bit NF4) | ~6–12h/epoch on full data |
| **Phase 4** | Qwen eval on test set | ~30–60 min on 55k samples |

### All CLI Flags

```bash
python src/run_pipeline.py [OPTIONS]

# --- Run modes ---
  --qwen-only           Full pipeline (Phase 1+2+3+4)
  --qwen-eval-only      Eval existing adapter only, skip training
  --compare a.json b.json   Generate comparison report from multiple result files

# --- Data ---
  --run-id NAME         Run name (default: run_YYYYMMDD_HHMM)
  --train-file PATH     Primary training JSONL (overrides default)
  --test-file  PATH     Test/evaluation JSONL

# --- Label strategy ---
  --label-strategy bert|frequency|faiss    (default: faiss)
  --label-store-top-k N    Top-K labels to return (default: 20)
  --labels-csv PATH        CSV with columns label,description (for FAISS)

# --- Qwen training ---
  --qwen-epochs N               Number of epochs (default: 3)
  --qwen-lr FLOAT               Learning rate (default: 2e-4)
  --qwen-seq-len N              Max sequence length (default: 512; auto-raised to 1024 with descriptions)
  --qwen-max-samples N          Limit training to N samples (0 = use all)
  --qwen-eval-max-samples N     Limit eval to N samples (0 = use all)
  --qwen-model HF_ID            Base model (default: Qwen/Qwen2.5-1.5B-Instruct)
  --qwen-adapter-dir PATH       Override adapter directory

# --- Ablations (3 Mods) ---
  --qwen-train-num-candidate-labels N   Mod 1: candidate labels per train prompt
  --qwen-no-hard-negatives              Mod 1: use random distractors instead of hard negatives
  --qwen-no-label-descriptions          Mod 2: disable label descriptions in prompt
  --qwen-constrained-decoding           Mod 3: constrain JSON output

# --- BERT continued training ---
  --bert-continue-from RUN_DIR  Continue BERT training from a previous run
```

### Data Format

Each JSONL line is one example:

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

`entity_descriptions` (present in `_rich_desc.jsonl` files) is used by **Mod 2** — injecting label descriptions into the prompt so Qwen can better distinguish entity types.

---

## Three Label Selection Strategies

| Strategy | Recall | Speed | When to use |
|---|---|---|---|
| `bert` | @15 ≈ 85–90% | Needs ~2–4h training; fast inference | **Production — best results** |
| `frequency` | @100 ≈ 80% | No training, instant build | Smoke test, quick bootstrap |
| `faiss` | @20 ≈ 5% | Requires embedding; slower | Rarely used |

Switch strategy with `--label-strategy bert` (or `frequency` / `faiss`).

---

## Production Serving

Three processes running in parallel:

```
Client
  │  POST /ner {"text": "..."}
  ▼
[18003] ner_gateway.py     ← BERT router + forwards to 18002
  │  POST /v1/chat/completions
  ▼
[18002] ner_proxy.py       ← sentence-split, forwards to vLLM
  │
  ▼
[18001] vLLM               ← Qwen2.5 + LoRA adapter
```

**Startup order (important):**

```bash
# 1. vLLM (GPU process, port 18001)
bash scripts/host_vllm.sh

# 2. ner_proxy (port 18002)
export NO_PROXY=127.0.0.1,localhost
python scripts/ner_proxy.py

# 3. ner_gateway (port 18003)
export NER_RUN_DIR=output/runs/my_run_v1   # directory containing the BERT classifier
python scripts/ner_gateway.py
```

**Calling the API:**

```bash
curl -X POST http://localhost:18003/ner \
  -H "Content-Type: application/json" \
  -d '{"text": "Bà Nguyễn Thị Lan làm Giám đốc tại Công ty TNHH ABC ở Hà Nội."}'
```

---

## Adding New Labels

The Label API (`scripts/label_api.py`) automates the full workflow for adding a new entity type:

```bash
python scripts/label_api.py --port 9000
```

**Flow:**
1. `POST /labels/check` — check whether the new label is similar to existing ones (fuzzy match against the actual labels in the training set)
2. `POST /labels/generate` — generate new training data for that label (calls Qwen/vLLM)
3. `GET /jobs/{job_id}` — poll job progress
4. After data generation completes → automatically triggers BERT continued training + Qwen SFT retrain

By default the API loads its label registry from `data/train/train_final_85_rich_desc.jsonl`. To use a different file:
```bash
python scripts/label_api.py --port 9000 \
    --original-train-file data/train/train_combined.jsonl
```

---

## Customisation

### Change the base Qwen model

```bash
python src/run_pipeline.py --qwen-only --qwen-model Qwen/Qwen2.5-3B-Instruct ...
```

Smaller models (`0.5B`, `1.5B`) run on 8 GB VRAM with QLoRA. Models `3B`+ require ≥ 12 GB.

### Add training data

Concatenate the new JSONL into the primary train file and pass it via `--train-file`:

```bash
cat data/train/train_final_85_rich_desc.jsonl data/train/train_new_domain.jsonl \
    > data/train/train_combined.jsonl

python src/run_pipeline.py --qwen-only \
    --train-file data/train/train_combined.jsonl \
    --run-id my_run_v2
```

### Change the number of BERT candidate labels

```bash
python src/run_pipeline.py --qwen-only --label-store-top-k 30 ...
```

Higher `top_k` → better recall but longer prompts → slower Qwen inference. Optimal range: 15–25.

### Tune LoRA hyperparameters

Edit in [src/config.py](src/config.py):

```python
qwen_lora_r: int = 16        # rank — increase to 32/64 for more model capacity
qwen_lora_alpha: float = 32  # typically = 2 × lora_r
qwen_lora_dropout: float = 0.05
```

### Ablation: 3 Mods

```bash
# Disable descriptions (Mod 2 off)
python src/run_pipeline.py --qwen-only --qwen-no-label-descriptions ...

# Random negatives instead of hard negatives (Mod 1 ablation)
python src/run_pipeline.py --qwen-only --qwen-no-hard-negatives ...

# Constrained decoding (Mod 3 — ~5x slower)
python src/run_pipeline.py --qwen-only --qwen-constrained-decoding ...
```

---

## Supporting Scripts

| Script | Purpose |
|---|---|
| `scripts/smoke_test.sh` | End-to-end test with small data |
| `scripts/label_similarity.py` | Compare a new label against existing ones — used internally by `label_api.py` |

---

## Technical Notes

- **Prompt parity**: `src/qwen_prompt.py` is the single source of truth for the prompt format. Training, offline eval, and serving all call the same function — no drift possible.
- **NaN guard**: `GradGuardedTrainer` in `qwen_train.py` skips the optimizer step when gradients are NaN (common with bf16 + QLoRA), protecting the adapter from corruption.
- **PyTorch 2.6 compat**: `_guarded_step` is wrapped with `types.MethodType` so `step.__func__` exists — avoids a crash in `patch_track_step_called`.
- **Seq length auto-raise**: When Mod 2 (descriptions) is enabled, `max_seq_length` is automatically raised from 512 to 1024 to prevent truncation of the assistant target, which causes NaN loss.
- **Run isolation**: Each run has its own directory `output/runs/<run_id>/`. Multiple experiments can run in parallel without conflicts.
