# Vietnamese NER Pipeline - BERT → Qwen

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
The dataset has many distinct labels (open-label). Putting all of them in the prompt exceeds the token limit. The BERT router selects the ~20 most likely labels for each text (Recall@15 ≈ 85–90%), keeping prompts short so Qwen can focus on the right entity types.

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
# Full pipeline: split data → train BERT → train Qwen → eval
# (this is the exact command used to produce the current best run: open_cross_rich_v3)
python src/run_pipeline.py --qwen-only \
    --train-file data/train/train_final_85_rich_desc.jsonl \
    --test-file  data/test/test_final_15_rich_desc.jsonl \
    --label-strategy bert \
    --run-id open_cross_rich_v3\
    --label-store-top-k 15

# Smoke test (500 train samples, 100 test samples, 1 epoch - ~35 min)
bash scripts/smoke_test.sh
bash scripts/smoke_test.sh --freq   # faster, skips BERT training
```

Results are saved to `output/runs/<run_id>/`:
- `phase_qwen_results.json` - F1/P/R per label
- `phase_qwen_results.csv` - CSV table
- `qwen_adapter/best/` - trained LoRA adapter
- `bert_label_classifier/` - trained BERT classifier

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
│   ├── run_pipeline.py           # Entry point - CLI orchestrator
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
│       └── <run_id>/             # Each run has its own directory - no overwrites
│
├── requirements.txt
└── environment.yml
```

---

## Run ID

A **run ID** is a unique name for one execution of the pipeline. Each run gets its own isolated directory at `output/runs/<run_id>/` containing all artifacts: the BERT classifier, Qwen adapter, and eval results - completely independent of other runs.

Create a new run when:
- Changing the architecture (label strategy, LoRA rank, number of epochs…)
- Training on a new or expanded dataset
- Experimenting with different hyperparameters

**Current best run:** `open_cross_rich_v3`
- Train: `data/train/train_final_85_rich_desc.jsonl` (~313k examples)
- Test: `data/test/test_final_15_rich_desc.jsonl` (~55k examples)

```bash
python src/run_pipeline.py --qwen-only \
    --train-file data/train/train_final_85_rich_desc.jsonl \
    --test-file  data/test/test_final_15_rich_desc.jsonl \
    --label-strategy bert \
    --run-id open_cross_rich_v3
```

When adding new labels via the Label API, the system automatically creates a new run named `open_cross_rich_v3_add_<job>` - an upgrade of `open_cross_rich_v3` with a BERT classifier fine-tuned on the new label data and a Qwen adapter that is either copied or retrained.

---

## Pipeline Phases

| Phase | Description | Time (measured on the open_cross_rich_v3 run) |
|---|---|---|
| **Phase 1** | Load train data + shuffle + split train/val | ~20s on 313k samples |
| **Phase 2** | Train BERT label classifier (XLM-R multi-label) | ~2.3h on 313k samples (3 epochs) |
| **Phase 3** | Qwen QLoRA SFT (4-bit NF4) + hard-negative mining | ~18h/epoch (~56h for 3 epochs, full data) |
| **Phase 4** | Qwen eval on test set | ~14h on 55k samples (~0.9s/sample) |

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

`entity_descriptions` (present in `_rich_desc.jsonl` files) is used by **Mod 2** - injecting label descriptions into the prompt so Qwen can better distinguish entity types.

---

## Three Label Selection Strategies

| Strategy | Speed | When to use |
|---|---|---|
| `bert` | Needs ~2–4h training; fast inference | **Production - best results** |
| `frequency` | No training, instant build | Smoke test, quick bootstrap |
| `faiss` | Requires embedding; slower | Rarely used |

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

## Adding New Labels (Label API)

`scripts/label_api.py` is a REST API that automates adding a new entity type to the current best model (`open_cross_rich_v3`). After generating data it **automatically continues training BERT + Qwen**. Merging the data into the main train file is **manual** - merge only after you have verified the new model's quality.

### Startup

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

The startup log must show `Label registry loaded ... 41 labels`. If it says `registry is empty`, the `--original-train-file` path is wrong.

Monitor the log file (separate terminal):
```bash
tail -f label_api.log
```

### CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--best-run-id` | `open_cross_rich_v3` | Run holding the BERT + Qwen models to continue from (MUST have both) |
| `--original-train-file` | `train_final_85_rich_desc.jsonl` | Base data for Qwen retrain + the label registry used for similarity checks |
| `--test-file` | (empty) | Validation set for Qwen (absent → 5% split from combined) |
| `--qwen-max-samples` | `0` (all) | Cap Qwen training samples - cuts time sharply |
| `--qwen-epochs` | `3` | Qwen epochs |
| `--skip-qwen-train` | off | **Fast path**: train BERT only, reuse the existing Qwen adapter as-is |
| `--skip-training` | off | Generate data only, no training |
| `--log-file` | (empty) | Write logs to a file in addition to console. Example: `label_api.log` |

### 4-step flow

> **Display tip:** If `jq` is not available, append `| python3 -m json.tool --no-ensure-ascii` to each command to pretty-print JSON with correct Unicode. For Python < 3.9: `| python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin), ensure_ascii=False, indent=2))"`.

**1. Check the label** - compared against the 41 real labels in the training set (no side effect):

```bash
curl -sX POST localhost:9000/labels/check \
    -H "Content-Type: application/json" \
    -d '{"labels":[{"name":"WEAPON","description":"Weapon names, firearms, explosives"}]}' \
    | python3 -m json.tool --no-ensure-ascii
```
Returns `needs_new_label` + `recommendation` (exact match / very similar / brand new).

**2. Estimate time** (optional, no side effect):

```bash
curl -sX POST localhost:9000/labels/estimate \
    -H "Content-Type: application/json" \
    -d '{"labels":[{"name":"WEAPON","description":"Weapon names, firearms, explosives","language":"vi"}],"num_samples":100}' \
    | python3 -m json.tool --no-ensure-ascii
```
Returns separate `bert_continued` (minutes) and `qwen_retrain` (hours) estimates, calibrated from the real run and reflecting the server's active flags.

**3. Generate data + train** (side effect - requires vLLM running on `vllm_port`):

```bash
curl -sX POST localhost:9000/labels/generate \
    -H "Content-Type: application/json" \
    -d '{
      "labels":[{"name":"WEAPON","description":"Weapon names, firearms, explosives","language":"vi"}],
      "num_samples": 100
    }' \
    | python3 -m json.tool --no-ensure-ascii
# → returns a job_id immediately (gen data + training run in the background)
```
`language` accepts only `vi` or `zh`. `vllm_port` defaults to `8005`.

**4. Poll progress:**

```bash
# Replace <job_id> with the value returned in step 3
curl -s localhost:9000/jobs/<job_id> | python3 -m json.tool --no-ensure-ascii

# Or tail the log file continuously (separate terminal)
tail -f label_api.log
```
Status: `queued → generating → bert_training → qwen_training → completed`. Inspect `phases.{gen_data,bert_training,qwen_training}` for per-step detail.

### What happens after data generation

```
gen data (vLLM) → data/generated/<job_id>/synthetic_<lang>_<label>.jsonl
     │
     ▼ BERT: build_continued() - continues training on the GEN DATA (2 epochs, ~minutes)
     │        expands the head for the new label, backs up the old model first
     │
     ▼ Qwen: (unless --skip-qwen-train)
     │        full retrain on (original + gen data) with hard negatives
     │        --skip-qwen-train → skipped; the old adapter handles the new label zero-shot
     │
     ▼ Saved to output/runs/<best-run-id>_add_<job6>/  (does NOT overwrite the original)
```

### Training time (calibrated from v3, adding 1 label ~6000 samples)

| Configuration | Total training time |
|---|---|
| `--skip-qwen-train` (BERT only) | **~5 min** |
| `--qwen-max-samples 30000` | ~6.5h |
| `--qwen-max-samples 50000` | ~11h |
| Full data (default) | ~69h |

> BERT **must** be retrained (it selects the top-K labels, so it has to learn the new one). Qwen usually does NOT need a retrain because it reads the label description in the prompt and recognises the new label zero-shot - retrain only when the new label overlaps semantically with an existing one or you need higher precision.

### After training completes

The new model lives in `output/runs/<best-run-id>_add_<job6>/`. Verify its quality; **only if it passes**, merge the generated data into the main train file (manually) and update serving. The API does **not** auto-merge, to avoid polluting the dataset with low-quality data.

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
qwen_lora_r: int = 16        # rank - increase to 32/64 for more model capacity
qwen_lora_alpha: float = 32  # typically = 2 × lora_r
qwen_lora_dropout: float = 0.05
```

### Ablation: 3 Mods

```bash
# Disable descriptions (Mod 2 off)
python src/run_pipeline.py --qwen-only --qwen-no-label-descriptions ...

# Random negatives instead of hard negatives (Mod 1 ablation)
python src/run_pipeline.py --qwen-only --qwen-no-hard-negatives ...

# Constrained decoding (Mod 3 - ~5x slower)
python src/run_pipeline.py --qwen-only --qwen-constrained-decoding ...
```

---

## Supporting Scripts

| Script | Purpose |
|---|---|
| `scripts/smoke_test.sh` | End-to-end test with small data |
| `scripts/label_similarity.py` | Compare a new label against existing ones - used internally by `label_api.py` |

---

## Technical Notes

- **Prompt parity**: `src/qwen_prompt.py` is the single source of truth for the prompt format. Training, offline eval, and serving all call the same function - no drift possible.
- **NaN guard**: `GradGuardedTrainer` in `qwen_train.py` skips the optimizer step when gradients are NaN (common with bf16 + QLoRA), protecting the adapter from corruption.
- **Run isolation**: Each run has its own directory `output/runs/<run_id>/`. Multiple experiments can run in parallel without conflicts.
