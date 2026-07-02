"""
label_api.py — API thêm label mới vào open_cross_rich_v3.

User flow:
  1. POST /labels/check   — gửi danh sách label mới, nhận kết quả so sánh với label hiện có
  2. POST /labels/generate — gửi các label đã xác nhận muốn thêm (kèm ngôn ngữ),
                             nhận ước tính thời gian + bắt đầu sinh data ngay
  3. GET  /jobs/{job_id}  — theo dõi tiến độ sinh data

Auxiliary:
  GET  /health            — kiểm tra server + danh sách canonical labels
  GET  /labels/canonical  — danh sách label đang dùng với mô tả
  POST /labels/estimate   — ước tính thời gian (không có side effect)
  GET  /jobs              — danh sách tất cả jobs

Run:
  conda activate ner-pipeline
  cd /data/ctv-nhan/My_GLiNER2
  export NO_PROXY=127.0.0.1,localhost,0.0.0.0
  export no_proxy=127.0.0.1,localhost,0.0.0.0
  python scripts/label_api.py --port 9000
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
import uuid
import argparse
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Path setup — MUST come before any local imports
# ---------------------------------------------------------------------------
_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPTS_DIR.parent

sys.path.insert(0, str(_SCRIPTS_DIR))        # gen_data, label_similarity
sys.path.insert(0, str(_PROJECT_ROOT / "src"))  # config, ...

# ---------------------------------------------------------------------------
# Local imports (after path setup)
# ---------------------------------------------------------------------------
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from label_similarity import find_similar_labels
from gen_data import generate_ner_data

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VLLM_PORT_DEFAULT = 8005
GEN_OUTPUT_DIR = str(_PROJECT_ROOT / "data" / "generated")
BATCH_SIZE = 10

# Gen data: conservative estimate for Qwen 3B on company server
# Calibrate this after first real run: actual_minutes / (num_samples / BATCH_SIZE)
GEN_SECONDS_PER_BATCH = 6.0

# Training-time estimates — CALIBRATED from the real open_cross_rich_v3 run
# (main.log). BERT: xlm-r-base multi-label, batch 32, ~0.29 s/step. Qwen: QLoRA
# 1.5B, effective batch 8 (batch 2 × grad-accum 4), ~2.0 s/step, plus hard-negative
# mining via the BERT retriever at ~0.022 s/text.
ORIGINAL_TRAIN_SIZE       = 313_910   # train_final_85_rich_desc.jsonl (actual)

BERT_BATCH                = 32
BERT_SEC_PER_STEP         = 0.29
BERT_CONTINUED_EPOCHS     = 2         # build_continued() default
BERT_OVERHEAD_SEC         = 180       # encoder load + tokenize + save + backup

QWEN_EFF_BATCH            = 8         # qwen_batch_size(2) × qwen_grad_accum(4)
QWEN_SEC_PER_STEP         = 2.0
QWEN_MINING_SEC_PER_TEXT  = 0.022

# ---------------------------------------------------------------------------
# Model label registry — populated at startup from the best run's training data
# ---------------------------------------------------------------------------

_BEST_RUN_ID: str = "open_cross_rich_v3"
_MODEL_LABEL_REGISTRY: Dict[str, str] = {}   # {LABEL_NAME: description}

# ---------------------------------------------------------------------------
# Training config — set at startup from CLI args
# ---------------------------------------------------------------------------

_ORIGINAL_TRAIN_FILE: str = ""   # --original-train-file (for Qwen combined train)
_TEST_FILE: str = ""              # --test-file (Qwen val)
_QWEN_MAX_SAMPLES: int = 0       # --qwen-max-samples (0 = all)
_QWEN_EPOCHS: int = 3            # --qwen-epochs
_SKIP_TRAINING: bool = False     # --skip-training (gen-only mode)
_SKIP_QWEN_TRAIN: bool = False   # --skip-qwen-train (BERT only, reuse existing Qwen adapter)


def _load_label_registry(train_file: str, max_scan_lines: int = 10_000) -> Dict[str, str]:
    """Build {LABEL_NAME: description} from a training JSONL file.

    Reads entity_descriptions from each example. Stops after max_scan_lines
    (0 = all lines) — with shuffled data 10k lines is enough to see all labels.
    """
    if not train_file or not Path(train_file).exists():
        logger.warning("Train file not found: %s — label registry will be empty.", train_file)
        return {}

    registry: Dict[str, str] = {}
    scanned = 0
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            if max_scan_lines and scanned > max_scan_lines:
                break
            try:
                raw = json.loads(line)
                descs = raw.get("output", {}).get("entity_descriptions", {})
                for label, desc in descs.items():
                    key = label.upper()
                    if key not in registry and desc:
                        registry[key] = desc
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    logger.info(
        "Label registry loaded from %s: %d labels (scanned %d lines).",
        os.path.basename(train_file), len(registry), scanned,
    )
    return registry


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _combine_jsonl_files(sources: List[str], out_path: str) -> int:
    """Concat JSONL files → out_path. Returns total line count."""
    total = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for src in sources:
            if not os.path.exists(src):
                continue
            with open(src, "r", encoding="utf-8") as fin:
                for line in fin:
                    if line.strip():
                        fout.write(line if line.endswith("\n") else line + "\n")
                        total += 1
    return total


def _split_jsonl(src: str, train_out: str, val_out: str, val_ratio: float = 0.05, seed: int = 42) -> None:
    """Split a JSONL file into train/val by ratio."""
    import random as _random
    rng = _random.Random(seed)
    with open(src, "r", encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]
    rng.shuffle(lines)
    n_val = max(200, int(len(lines) * val_ratio))
    with open(val_out, "w", encoding="utf-8") as f:
        f.writelines(lines[:n_val])
    with open(train_out, "w", encoding="utf-8") as f:
        f.writelines(lines[n_val:])


def _extract_entity_types(jsonl_path: str, max_lines: int = 5_000) -> List[str]:
    """Scan JSONL and return sorted list of unique entity type labels."""
    labels: set = set()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                ents = row.get("output", row).get("entities", {})
                if isinstance(ents, dict):
                    labels.update(ents.keys())
                elif isinstance(ents, list):
                    for e in ents:
                        if isinstance(e, dict) and "label" in e:
                            labels.add(e["label"])
            except (json.JSONDecodeError, TypeError, AttributeError):
                continue
    return sorted(labels)


def _run_bert_training(job_id: str, gen_files: List[str], best_run_dir: str, new_run_dir: str) -> bool:
    """Run BertLabelClassifier.build_continued() on generated data. Returns True on success."""
    with _jobs_lock:
        _jobs[job_id]["phases"]["bert_training"]["status"] = "running"
    try:
        from bert_label_classifier import BertLabelClassifier

        if not BertLabelClassifier.exists(best_run_dir):
            msg = f"No existing BERT classifier at {best_run_dir}"
            logger.warning("[%s] BERT: %s — skipping.", job_id, msg)
            with _jobs_lock:
                _jobs[job_id]["phases"]["bert_training"].update({"status": "skipped", "error": msg})
            return False

        gen_combined = os.path.join(new_run_dir, "bert_gen_data.jsonl")
        n = _combine_jsonl_files(gen_files, gen_combined)
        logger.info("[%s] BERT: combined gen data → %d samples → %s", job_id, n, gen_combined)

        names_path = os.path.join(best_run_dir, "bert_label_names.json")
        labels_before = 0
        if os.path.exists(names_path):
            with open(names_path, "r", encoding="utf-8") as f:
                labels_before = len(json.load(f).get("label_names", []))

        with _jobs_lock:
            _jobs[job_id]["phases"]["bert_training"]["labels_before"] = labels_before

        classifier = BertLabelClassifier.build_continued(
            train_path=gen_combined,
            load_dir=best_run_dir,
            save_dir=new_run_dir,
        )

        with _jobs_lock:
            _jobs[job_id]["phases"]["bert_training"].update({
                "status": "done",
                "labels_after": len(classifier),
                "new_run_dir": new_run_dir,
            })
        logger.info("[%s] BERT done: %d → %d labels, saved to %s", job_id, labels_before, len(classifier), new_run_dir)
        return True

    except Exception as exc:
        logger.exception("[%s] BERT training failed: %s", job_id, exc)
        with _jobs_lock:
            _jobs[job_id]["phases"]["bert_training"].update({"status": "error", "error": str(exc)})
        return False


def _run_qwen_training(job_id: str, gen_files: List[str], new_run_dir: str) -> bool:
    """Combine original train + gen data → fine-tune Qwen. Returns True on success."""
    with _jobs_lock:
        _jobs[job_id]["phases"]["qwen_training"]["status"] = "running"
    try:
        from config import PipelineConfig
        from qwen_train import finetune_qwen

        # Build combined train file (original + gen)
        combined_train = os.path.join(new_run_dir, "qwen_combined_train.jsonl")
        sources: List[str] = []
        if _ORIGINAL_TRAIN_FILE and os.path.exists(_ORIGINAL_TRAIN_FILE):
            sources.append(_ORIGINAL_TRAIN_FILE)
        else:
            logger.warning("[%s] Qwen: --original-train-file not set — training on gen data only.", job_id)
        sources.extend(f for f in gen_files if os.path.exists(f))
        n_total = _combine_jsonl_files(sources, combined_train)
        logger.info("[%s] Qwen: combined train → %d samples → %s", job_id, n_total, combined_train)

        with _jobs_lock:
            _jobs[job_id]["phases"]["qwen_training"]["combined_train_samples"] = n_total

        # Val path: prefer test file; fallback to 5% split from combined
        if _TEST_FILE and os.path.exists(_TEST_FILE):
            val_path = _TEST_FILE
            train_for_qwen = combined_train
            logger.info("[%s] Qwen: using --test-file as val: %s", job_id, val_path)
        else:
            val_path = os.path.join(new_run_dir, "qwen_val.jsonl")
            train_split = os.path.join(new_run_dir, "qwen_train_split.jsonl")
            _split_jsonl(combined_train, train_split, val_path, val_ratio=0.05)
            train_for_qwen = train_split
            logger.info("[%s] Qwen: split 5%% val from combined train.", job_id)

        entity_types = _extract_entity_types(combined_train)
        logger.info("[%s] Qwen: %d entity types found in combined train.", job_id, len(entity_types))

        cfg = PipelineConfig()
        cfg.run_id = os.path.basename(new_run_dir)
        cfg.qwen_adapter_dir = os.path.join(new_run_dir, "qwen_adapter")
        cfg.qwen_use_label_descriptions = True
        cfg.labels_csv_path = None
        cfg.label_strategy = "bert"
        cfg.label_store_top_k = 15
        # Hard negatives ON: Phase 2 already trained + saved the BERT classifier to
        # new_run_dir (= cfg.run_dir), so finetune_qwen's retriever loads it and mines
        # hard negatives that match the inference label distribution. This matches how
        # the main pipeline trained open_cross_rich_v3 (F1=0.77). Disabling it here would
        # use random distractors → train/inference mismatch → weaker adapter.
        cfg.qwen_train_hard_negatives = True
        cfg.qwen_max_train_samples = _QWEN_MAX_SAMPLES
        cfg.qwen_epochs = _QWEN_EPOCHS

        adapter_dir = finetune_qwen(cfg, train_for_qwen, val_path, entity_types=entity_types)

        with _jobs_lock:
            _jobs[job_id]["phases"]["qwen_training"].update({
                "status": "done",
                "adapter_dir": adapter_dir,
            })
        logger.info("[%s] Qwen done. Adapter: %s", job_id, adapter_dir)
        return True

    except Exception as exc:
        logger.exception("[%s] Qwen training failed: %s", job_id, exc)
        with _jobs_lock:
            _jobs[job_id]["phases"]["qwen_training"].update({"status": "error", "error": str(exc)})
        return False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory job store
# ---------------------------------------------------------------------------
_jobs: Dict[str, dict] = {}
_jobs_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Pydantic request/response models
# ---------------------------------------------------------------------------

class CheckLabelItem(BaseModel):
    name: str = Field(..., description="Tên label mới, ví dụ: 'WEAPON'")
    description: str = Field(..., description="Mô tả ngữ nghĩa của label")


class CheckRequest(BaseModel):
    labels: List[CheckLabelItem] = Field(..., min_length=1)


class GenerateLabelItem(BaseModel):
    name: str = Field(..., description="Tên label mới")
    description: str = Field(..., description="Mô tả ngữ nghĩa của label")
    language: str = Field(..., description="'vi' (Tiếng Việt) hoặc 'zh' (Tiếng Trung)")


class GenerateRequest(BaseModel):
    labels: List[GenerateLabelItem] = Field(..., min_length=1)
    num_samples: int = Field(6000, ge=100, le=50000, description="Số mẫu sinh ra cho mỗi label")
    vllm_port: int = Field(VLLM_PORT_DEFAULT, description="Port của vLLM server sinh data")


class EstimateRequest(BaseModel):
    labels: List[GenerateLabelItem] = Field(..., min_length=1)
    num_samples: int = Field(6000, ge=100, le=50000)
    vllm_port: int = Field(VLLM_PORT_DEFAULT)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="NER Label Addition API",
    description=(
        "API thêm label NER mới vào model open_cross_rich_v3.\n\n"
        "**Flow chuẩn:**\n"
        "1. `POST /labels/check` — xem label mới có tương tự label cũ không\n"
        "2. `POST /labels/generate` — xác nhận add + chọn ngôn ngữ → nhận ước tính thời gian + bắt đầu sinh data\n"
        "3. `GET /jobs/{job_id}` — theo dõi tiến độ"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gen_estimate(num_labels: int, num_samples: int) -> dict:
    """Return gen data time estimate as a dict."""
    batches_per_label = (num_samples + BATCH_SIZE - 1) // BATCH_SIZE
    total_seconds = num_labels * batches_per_label * GEN_SECONDS_PER_BATCH
    total_minutes = total_seconds / 60
    return {
        "estimated_minutes": round(total_minutes, 1),
        "estimated_hours": round(total_minutes / 60, 2),
        "basis": f"{batches_per_label} API calls × {GEN_SECONDS_PER_BATCH}s/call × {num_labels} label(s)",
        "note": "Ước tính dựa trên ~6 giây/batch. Calibrate lại sau lần chạy thật đầu tiên.",
    }


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _bert_continued_estimate(num_new_samples: int) -> dict:
    """BERT build_continued() — trains on the GEN DATA ONLY, 2 epochs (fast)."""
    train_n = max(1, int(num_new_samples * 0.95))       # ~5% val split
    steps = _ceil_div(train_n, BERT_BATCH) * BERT_CONTINUED_EPOCHS
    seconds = steps * BERT_SEC_PER_STEP + BERT_OVERHEAD_SEC
    return {
        "estimated_minutes": round(seconds / 60, 1),
        "train_examples": train_n,
        "epochs": BERT_CONTINUED_EPOCHS,
        "basis": f"{steps} steps × {BERT_SEC_PER_STEP}s + {BERT_OVERHEAD_SEC}s overhead",
    }


def _qwen_retrain_estimate(num_new_samples: int) -> dict:
    """Qwen full retrain on original + gen data (or capped by --qwen-max-samples).

    Reflects the server's configured mode: --skip-qwen-train, --qwen-max-samples,
    --qwen-epochs are read from the module globals set at startup.
    """
    if _SKIP_QWEN_TRAIN:
        return {
            "mode": "skipped",
            "estimated_hours": 0.0,
            "note": "--skip-qwen-train: adapter cũ tái sử dụng, xử lý label mới zero-shot qua prompt.",
        }
    combined = ORIGINAL_TRAIN_SIZE + num_new_samples
    train_n = min(_QWEN_MAX_SAMPLES, combined) if _QWEN_MAX_SAMPLES > 0 else combined
    steps = _ceil_div(train_n * _QWEN_EPOCHS, QWEN_EFF_BATCH)
    sft_sec = steps * QWEN_SEC_PER_STEP
    mining_sec = train_n * QWEN_MINING_SEC_PER_TEXT
    total_sec = sft_sec + mining_sec
    return {
        "mode": "full_retrain",
        "estimated_hours": round(total_sec / 3600, 1),
        "train_examples": train_n,
        "epochs": _QWEN_EPOCHS,
        "capped_by_max_samples": _QWEN_MAX_SAMPLES if _QWEN_MAX_SAMPLES > 0 else None,
        "breakdown": {
            "hard_negative_mining_hours": round(mining_sec / 3600, 2),
            "sft_training_hours": round(sft_sec / 3600, 2),
        },
    }


def _train_estimate(num_new_samples: int) -> dict:
    """Training-time estimate calibrated from the real v3 run (main.log)."""
    bert = _bert_continued_estimate(num_new_samples)
    qwen = _qwen_retrain_estimate(num_new_samples)
    total_hours = round(bert["estimated_minutes"] / 60 + qwen["estimated_hours"], 1)
    return {
        "total_data_size": ORIGINAL_TRAIN_SIZE + num_new_samples,
        "original_data_size": ORIGINAL_TRAIN_SIZE,
        "new_samples": num_new_samples,
        "bert_continued": bert,
        "qwen_retrain": qwen,
        "total_estimated_hours": total_hours,
        "note": (
            "Calibrate từ run open_cross_rich_v3 (main.log). BERT chỉ train trên gen data "
            "(~vài phút); Qwen là bottleneck. Dùng --skip-qwen-train để bỏ Qwen, hoặc "
            "--qwen-max-samples để giảm thời gian train Qwen."
        ),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check")
def health():
    """Kiểm tra server đang chạy và trả về thông tin best model + danh sách labels."""
    labels = sorted(_MODEL_LABEL_REGISTRY.keys())
    return {
        "status": "ok",
        "best_run_id": _BEST_RUN_ID,
        "model_label_count": len(labels),
        "model_labels": labels,
    }


@app.get("/labels/canonical", summary="Danh sách label của best model")
def list_canonical_labels():
    """Trả về toàn bộ labels của best model kèm mô tả."""
    return {
        "best_run_id": _BEST_RUN_ID,
        "labels": [
            {"name": lbl, "description": _MODEL_LABEL_REGISTRY.get(lbl, "")}
            for lbl in sorted(_MODEL_LABEL_REGISTRY.keys())
        ],
        "total": len(_MODEL_LABEL_REGISTRY),
    }


@app.post("/labels/check", summary="Kiểm tra label mới có tương tự label cũ không")
def check_labels(req: CheckRequest):
    """Với mỗi label trong danh sách, trả về:
    - `similar_labels`: các canonical label tương tự nhất (empty = label hoàn toàn mới)
    - `recommendation`: gợi ý dùng label cũ hay thêm mới
    - `needs_new_label`: true nếu không tìm thấy label tương tự
    """
    results = []
    for item in req.labels:
        similar = find_similar_labels(item.name, item.description, registry=_MODEL_LABEL_REGISTRY)
        if similar:
            top = similar[0]
            if top["match_type"] == "exact":
                recommendation = (
                    f"Label '{item.name}' khớp chính xác với '{top['label']}' đã có trong hệ thống. "
                    f"Không cần thêm mới — dùng '{top['label']}' thay thế."
                )
                needs_new = False
            elif top["combined_score"] >= 0.75:
                recommendation = (
                    f"Label '{item.name}' rất tương tự '{top['label']}' "
                    f"(score={top['combined_score']:.2f}). "
                    f"Cân nhắc dùng '{top['label']}' thay vì thêm label mới."
                )
                needs_new = False
            else:
                recommendation = (
                    f"Label '{item.name}' hơi tương tự '{top['label']}' "
                    f"(score={top['combined_score']:.2f}) nhưng đủ khác biệt. "
                    f"Có thể thêm mới nếu ngữ nghĩa thực sự khác."
                )
                needs_new = True
        else:
            recommendation = f"Label '{item.name}' hoàn toàn mới, chưa có trong hệ thống."
            needs_new = True

        results.append({
            "name": item.name,
            "description": item.description,
            "similar_labels": similar,
            "needs_new_label": needs_new,
            "recommendation": recommendation,
        })

    return {
        "results": results,
        "summary": {
            "total": len(results),
            "needs_new": sum(1 for r in results if r["needs_new_label"]),
            "already_covered": sum(1 for r in results if not r["needs_new_label"]),
        },
    }


@app.post("/labels/estimate", summary="Ước tính thời gian (không có side effect)")
def estimate(req: EstimateRequest):
    """Trả về ước tính thời gian sinh data và train.
    Gọi endpoint này để user xác nhận trước khi gọi /labels/generate.
    """
    per_label = []
    for lbl in req.labels:
        batches = (req.num_samples + BATCH_SIZE - 1) // BATCH_SIZE
        per_label.append({
            "name": lbl.name,
            "language": lbl.language,
            "num_samples": req.num_samples,
            "api_calls_to_vllm": batches,
            "estimated_minutes": round(batches * GEN_SECONDS_PER_BATCH / 60, 1),
        })

    total_new_samples = len(req.labels) * req.num_samples
    return {
        "gen_data": {
            **_gen_estimate(len(req.labels), req.num_samples),
            "per_label": per_label,
            "vllm_port": req.vllm_port,
            "output_dir": GEN_OUTPUT_DIR,
        },
        "training": _train_estimate(total_new_samples),
    }


@app.post("/labels/generate", summary="Bắt đầu sinh data cho label mới")
def generate_labels(req: GenerateRequest):
    """Xác nhận danh sách label cần thêm và bắt đầu sinh data.

    **Trả về ngay lập tức:**
    - `job_id` để theo dõi tiến độ
    - Ước tính thời gian sinh data và training

    Dùng `GET /jobs/{job_id}` để poll tiến độ.

    **Lưu ý:** Training sẽ được kích hoạt thủ công sau khi gen data xong và đã merge data.
    """
    # Validate language
    invalid = [lbl.name for lbl in req.labels if lbl.language not in ("vi", "zh")]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"language phải là 'vi' hoặc 'zh'. Label bị lỗi: {invalid}",
        )

    job_id = uuid.uuid4().hex[:8]
    total_new_samples = len(req.labels) * req.num_samples
    gen_est = _gen_estimate(len(req.labels), req.num_samples)
    train_est = _train_estimate(total_new_samples)

    job = {
        "job_id": job_id,
        # queued → generating → bert_training → qwen_training → completed | failed
        "status": "queued",
        "labels": [{"name": lbl.name, "language": lbl.language} for lbl in req.labels],
        "num_samples_per_label": req.num_samples,
        "vllm_port": req.vllm_port,
        "estimate": {"gen_data": gen_est, "training": train_est},
        "phases": {
            "gen_data": {
                "status": "pending",
                "progress": {
                    lbl.name: {"status": "pending", "generated": 0, "output_file": None, "error": None}
                    for lbl in req.labels
                },
            },
            "bert_training": {
                "status": "pending",
                "labels_before": None,
                "labels_after": None,
                "new_run_dir": None,
                "error": None,
            },
            "qwen_training": {
                "status": "pending",
                "combined_train_samples": None,
                "adapter_dir": None,
                "error": None,
            },
        },
        "output_files": [],
        "new_run_dir": None,
        "error": None,
    }

    with _jobs_lock:
        _jobs[job_id] = job

    thread = threading.Thread(
        target=_run_generation,
        args=(job_id, req),
        daemon=True,
        name=f"gen-{job_id}",
    )
    thread.start()

    logger.info(
        "Job %s started: %d label(s), %d samples each, port %d",
        job_id, len(req.labels), req.num_samples, req.vllm_port,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "estimate": {"gen_data": gen_est, "training": train_est},
        "poll_url": f"/jobs/{job_id}",
        "message": (
            f"Đã bắt đầu sinh data cho {len(req.labels)} label. "
            f"Ước tính ~{gen_est['estimated_minutes']} phút. "
            f"Theo dõi tại GET /jobs/{job_id}"
        ),
    }


@app.get("/jobs/{job_id}", summary="Trạng thái của một job")
def get_job(job_id: str):
    """Trả về trạng thái chi tiết của job theo dõi sinh data."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'")
    return job


@app.get("/jobs", summary="Danh sách tất cả jobs")
def list_jobs():
    """Trả về danh sách tất cả jobs (mới nhất trước)."""
    with _jobs_lock:
        jobs = list(reversed(list(_jobs.values())))
    return {"jobs": jobs, "total": len(jobs)}


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

def _run_generation(job_id: str, req: GenerateRequest) -> None:
    """Gen data for each label, then automatically train BERT (continued) and Qwen (full retrain)."""
    job_output_dir = os.path.join(GEN_OUTPUT_DIR, job_id)
    os.makedirs(job_output_dir, exist_ok=True)

    with _jobs_lock:
        _jobs[job_id]["status"] = "generating"
        _jobs[job_id]["phases"]["gen_data"]["status"] = "running"

    output_files = []
    has_gen_error = False

    # ---- Phase 1: Generate data ----
    for lbl in req.labels:
        lang = lbl.language.lower()
        out_file = os.path.join(job_output_dir, f"synthetic_{lang}_{lbl.name.lower()}.jsonl")

        with _jobs_lock:
            _jobs[job_id]["phases"]["gen_data"]["progress"][lbl.name]["status"] = "generating"

        logger.info("[%s] Generating %d × %s (%s) ...", job_id, req.num_samples, lbl.name, lang)

        try:
            generate_ner_data(
                label=lbl.name,
                description=lbl.description,
                language=lang,
                num_samples=req.num_samples,
                port=req.vllm_port,
                output_dir=job_output_dir,
            )

            if os.path.exists(out_file):
                with open(out_file, "r", encoding="utf-8") as f:
                    count = sum(1 for line in f if line.strip())
            else:
                count = 0

            output_files.append(out_file)
            with _jobs_lock:
                _jobs[job_id]["phases"]["gen_data"]["progress"][lbl.name].update({
                    "status": "done",
                    "generated": count,
                    "output_file": out_file,
                })
            logger.info("[%s] Done: %s → %d samples → %s", job_id, lbl.name, count, out_file)

        except Exception as exc:
            has_gen_error = True
            logger.exception("[%s] Error on label '%s': %s", job_id, lbl.name, exc)
            with _jobs_lock:
                _jobs[job_id]["phases"]["gen_data"]["progress"][lbl.name].update({
                    "status": "error",
                    "error": str(exc),
                })

    with _jobs_lock:
        all_gen_failed = all(
            v["status"] == "error"
            for v in _jobs[job_id]["phases"]["gen_data"]["progress"].values()
        )

    if all_gen_failed:
        with _jobs_lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["phases"]["gen_data"]["status"] = "error"
            _jobs[job_id]["phases"]["bert_training"]["status"] = "skipped"
            _jobs[job_id]["phases"]["qwen_training"]["status"] = "skipped"
        logger.error("[%s] All gen failed — skipping training.", job_id)
        return

    with _jobs_lock:
        _jobs[job_id]["phases"]["gen_data"]["status"] = "done_with_errors" if has_gen_error else "done"
        _jobs[job_id]["output_files"] = output_files

    if _SKIP_TRAINING or not output_files:
        with _jobs_lock:
            _jobs[job_id]["status"] = "completed_with_errors" if has_gen_error else "completed"
            _jobs[job_id]["phases"]["bert_training"]["status"] = "skipped"
            _jobs[job_id]["phases"]["qwen_training"]["status"] = "skipped"
            _jobs[job_id]["next_step"] = (
                f"Gen data xong (training bị tắt). Files sinh ra: {output_files}"
            )
        return

    # ---- Phase 2: BERT continued training ----
    new_run_dir = str(_PROJECT_ROOT / "output" / "runs" / f"{_BEST_RUN_ID}_add_{job_id[:6]}")
    os.makedirs(new_run_dir, exist_ok=True)
    best_run_dir = str(_PROJECT_ROOT / "output" / "runs" / _BEST_RUN_ID)

    with _jobs_lock:
        _jobs[job_id]["status"] = "bert_training"
        _jobs[job_id]["new_run_dir"] = new_run_dir

    bert_ok = _run_bert_training(job_id, output_files, best_run_dir, new_run_dir)

    # ---- Phase 3: Qwen — copy from best run or retrain ----
    if _SKIP_QWEN_TRAIN:
        src_adapter = os.path.join(best_run_dir, "qwen_adapter")
        dst_adapter = os.path.join(new_run_dir, "qwen_adapter")
        qwen_ok = True
        if os.path.isdir(src_adapter):
            try:
                shutil.copytree(src_adapter, dst_adapter)
                logger.info("[%s] Qwen adapter copied: %s → %s", job_id, src_adapter, dst_adapter)
                with _jobs_lock:
                    _jobs[job_id]["phases"]["qwen_training"].update({
                        "status": "copied",
                        "adapter_dir": dst_adapter,
                    })
            except Exception as exc:
                logger.exception("[%s] Failed to copy Qwen adapter: %s", job_id, exc)
                with _jobs_lock:
                    _jobs[job_id]["phases"]["qwen_training"].update({
                        "status": "error",
                        "error": f"Copy failed: {exc}",
                    })
                qwen_ok = False
        else:
            logger.warning(
                "[%s] --skip-qwen-train: no Qwen adapter found at %s — new run has no Qwen model.",
                job_id, src_adapter,
            )
            with _jobs_lock:
                _jobs[job_id]["phases"]["qwen_training"].update({
                    "status": "skipped",
                    "note": f"Adapter not found at {src_adapter}",
                })
    else:
        with _jobs_lock:
            _jobs[job_id]["status"] = "qwen_training"
        qwen_ok = _run_qwen_training(job_id, output_files, new_run_dir)

    # ---- Final status ----
    with _jobs_lock:
        all_ok = bert_ok and qwen_ok and not has_gen_error
        any_ok = bert_ok or qwen_ok
        final_status = "completed" if all_ok else ("completed_with_errors" if any_ok else "failed")
        _jobs[job_id]["status"] = final_status
        _jobs[job_id]["next_step"] = (
            f"Training {'completed' if all_ok else 'done with errors'}. "
            f"New models in: {new_run_dir}\n"
            f"NEXT: Verify model quality manually, then merge gen data into "
            f"the original train file if results are satisfactory.\n"
            f"Generated files: {output_files}"
        )

    logger.info("[%s] Job %s. New run dir: %s", job_id, final_status, new_run_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NER Label Addition API")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9000, help="Port to listen on (default: 9000)")
    parser.add_argument(
        "--best-run-id",
        default="open_cross_rich_v3",
        help=(
            "Run ID of the current best model — MUST contain both a trained BERT "
            "classifier (bert_label_classifier/) and a Qwen adapter (qwen_adapter/best/). "
            "BERT continued training loads from this run; new models are saved to "
            "'<best-run-id>_add_<job>'. (default: open_cross_rich_v3)"
        ),
    )
    parser.add_argument(
        "--original-train-file",
        default="",
        help=(
            "Path to the original training JSONL used for Qwen combined training. "
            "Example: data/train/train_final_85_rich_desc.jsonl. "
            "Relative paths are resolved from the project root. "
            "If omitted, Qwen trains on generated data only."
        ),
    )
    parser.add_argument(
        "--test-file",
        default="",
        help=(
            "Path to test/val JSONL for Qwen validation. "
            "Example: data/test/test_final_15_rich_desc.jsonl. "
            "If omitted, 5%% of combined train is split as val."
        ),
    )
    parser.add_argument(
        "--qwen-max-samples",
        type=int,
        default=0,
        help="Max samples for Qwen SFT training (0 = use all). Default: 0",
    )
    parser.add_argument(
        "--qwen-epochs",
        type=int,
        default=3,
        help="Number of SFT epochs for Qwen fine-tuning. Default: 3",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip BERT and Qwen training after gen data (gen-only mode).",
    )
    parser.add_argument(
        "--skip-qwen-train",
        action="store_true",
        help=(
            "Skip Qwen retraining after gen data — only update BERT classifier. "
            "The existing Qwen adapter is reused as-is; it will handle new labels "
            "zero-shot via label descriptions in the prompt. "
            "Saves ~2-4h of training. Recommended when new labels are semantically "
            "distinct and have clear descriptions."
        ),
    )
    parser.add_argument(
        "--log-file",
        default="",
        help=(
            "Path to write logs (in addition to console). Useful for monitoring "
            "long-running training jobs. Relative paths are resolved from the "
            "project root. Example: label_api.log"
        ),
    )
    args = parser.parse_args()

    # Attach file handler to root logger so ALL modules (uvicorn, qwen_train,
    # bert_classifier …) write to the same log file alongside the console.
    if args.log_file:
        _log_path = (
            args.log_file if os.path.isabs(args.log_file)
            else str(_PROJECT_ROOT / args.log_file)
        )
        _fh = logging.FileHandler(_log_path, encoding="utf-8")
        _fh.setLevel(logging.INFO)
        _fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        ))
        logging.getLogger().addHandler(_fh)
        logger.info("File logging enabled → %s", _log_path)

    # Bypass proxy for local vLLM calls
    os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "127.0.0.1,localhost,0.0.0.0")
    os.environ["no_proxy"] = os.environ.get("no_proxy", "127.0.0.1,localhost,0.0.0.0")

    # Set training config globals. This block runs at module scope, so plain
    # assignment already rebinds the module-level names — no `global` needed (and
    # a `global` here is a SyntaxError because the names are annotated above).
    _BEST_RUN_ID = args.best_run_id

    _ORIGINAL_TRAIN_FILE = (
        str(_PROJECT_ROOT / args.original_train_file)
        if args.original_train_file
        else ""
    )
    _TEST_FILE = (
        str(_PROJECT_ROOT / args.test_file)
        if args.test_file
        else ""
    )
    _QWEN_MAX_SAMPLES = args.qwen_max_samples
    _QWEN_EPOCHS = args.qwen_epochs
    _SKIP_TRAINING = args.skip_training
    _SKIP_QWEN_TRAIN = args.skip_qwen_train

    # Load label registry from original training data
    _train_for_registry = _ORIGINAL_TRAIN_FILE or str(
        _PROJECT_ROOT / "data" / "train" / "train_final_85_rich_desc.jsonl"
    )
    _MODEL_LABEL_REGISTRY = _load_label_registry(_train_for_registry)
    if not _MODEL_LABEL_REGISTRY:
        logger.error(
            "Label registry is empty — pass --original-train-file pointing to your training JSONL "
            "so similarity checks compare against the real label set."
        )

    logger.info("Starting NER Label Addition API on %s:%d", args.host, args.port)
    logger.info("Best model run : %s  (%d labels in registry)", _BEST_RUN_ID, len(_MODEL_LABEL_REGISTRY))
    logger.info("Gen output dir : %s", GEN_OUTPUT_DIR)
    logger.info("vLLM port      : %d (default)", VLLM_PORT_DEFAULT)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
