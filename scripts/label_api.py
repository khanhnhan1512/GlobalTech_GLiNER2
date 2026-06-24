"""
label_api.py — API thêm label mới vào open_cross_rich_v2.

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
  cd /data/ctv-nhan/GlobalTech_GLiNER2
  export NO_PROXY=127.0.0.1,localhost,0.0.0.0
  export no_proxy=127.0.0.1,localhost,0.0.0.0
  python scripts/label_api.py --port 9000
"""

from __future__ import annotations

import json
import logging
import os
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

from config import CANONICAL_LABELS, STANDARD_DESCRIPTIONS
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

# Training estimates (rough, to be calibrated on real hardware)
TRAIN_GLINER_HOURS_ESTIMATE = "2–4"
TRAIN_QWEN_HOURS_ESTIMATE   = "2–4"
ORIGINAL_TRAIN_SIZE         = 267_000  # approximate size of train_final_85_rich_desc.jsonl

# ---------------------------------------------------------------------------
# Model label registry — populated at startup from the best run's training data
# ---------------------------------------------------------------------------

_BEST_RUN_ID: str = "open_cross_rich_v2"
_MODEL_LABEL_REGISTRY: Dict[str, str] = {}   # {LABEL_NAME: description}


def _load_model_registry(run_id: str, max_scan_lines: int = 10_000) -> Dict[str, str]:
    """Scan train_merged.jsonl of a run to build {LABEL_NAME: description}.

    Stops after max_scan_lines to keep startup fast — in a well-shuffled
    dataset the full label set appears well within the first 10 K lines.
    Falls back to an empty dict if the file is missing.
    """
    merged_path = _PROJECT_ROOT / "output" / "runs" / run_id / "train_merged.jsonl"
    if not merged_path.exists():
        logger.warning(
            "train_merged.jsonl not found for run_id '%s' at %s — registry will be empty.",
            run_id, merged_path,
        )
        return {}

    registry: Dict[str, str] = {}
    scanned = 0
    with open(merged_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            if scanned > max_scan_lines:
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
        "Model registry loaded from run '%s': %d labels (scanned %d lines).",
        run_id, len(registry), scanned,
    )
    return registry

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
        "API thêm label NER mới vào model open_cross_rich_v2.\n\n"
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


def _train_estimate(num_new_samples: int) -> dict:
    """Return rough training time estimate as a dict."""
    total_data = ORIGINAL_TRAIN_SIZE + num_new_samples
    return {
        "total_data_size": total_data,
        "original_data_size": ORIGINAL_TRAIN_SIZE,
        "new_samples": num_new_samples,
        "gliner2_estimated_hours": TRAIN_GLINER_HOURS_ESTIMATE,
        "qwen_estimated_hours": TRAIN_QWEN_HOURS_ESTIMATE,
        "note": (
            "Ước tính thô — cần calibrate trên server thực tế. "
            "Train sẽ được kích hoạt sau khi gen data xong và data đã được merge."
        ),
        "status": "deferred",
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
        similar = find_similar_labels(item.name, item.description, registry=_MODEL_LABEL_REGISTRY or None)
        if similar:
            top = similar[0]
            if top["match_type"] == "exact_map":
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
        "status": "queued",  # queued → running → completed | failed
        "labels": [
            {"name": lbl.name, "language": lbl.language}
            for lbl in req.labels
        ],
        "num_samples_per_label": req.num_samples,
        "vllm_port": req.vllm_port,
        "estimate": {"gen_data": gen_est, "training": train_est},
        "progress": {
            lbl.name: {"status": "pending", "generated": 0, "output_file": None, "error": None}
            for lbl in req.labels
        },
        "output_files": [],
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
    """Chạy gen_data.py cho từng label trong request, cập nhật job store theo thời gian thực."""
    job_output_dir = os.path.join(GEN_OUTPUT_DIR, job_id)
    os.makedirs(job_output_dir, exist_ok=True)

    with _jobs_lock:
        _jobs[job_id]["status"] = "running"

    output_files = []
    has_error = False

    for lbl in req.labels:
        lang = lbl.language.lower()
        # gen_data.py writes to: {output_dir}/synthetic_{lang}_{label_lower}.jsonl
        out_file = os.path.join(job_output_dir, f"synthetic_{lang}_{lbl.name.lower()}.jsonl")

        with _jobs_lock:
            _jobs[job_id]["progress"][lbl.name]["status"] = "generating"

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

            # Count actual lines written (may be < num_samples if some API calls failed)
            if os.path.exists(out_file):
                with open(out_file, "r", encoding="utf-8") as f:
                    count = sum(1 for line in f if line.strip())
            else:
                count = 0

            output_files.append(out_file)
            with _jobs_lock:
                _jobs[job_id]["progress"][lbl.name].update({
                    "status": "done",
                    "generated": count,
                    "output_file": out_file,
                })

            logger.info("[%s] Done: %s → %d samples → %s", job_id, lbl.name, count, out_file)

        except Exception as exc:
            has_error = True
            logger.exception("[%s] Error on label '%s': %s", job_id, lbl.name, exc)
            with _jobs_lock:
                _jobs[job_id]["progress"][lbl.name].update({
                    "status": "error",
                    "error": str(exc),
                })

    # Determine final status
    with _jobs_lock:
        all_failed = all(
            v["status"] == "error"
            for v in _jobs[job_id]["progress"].values()
        )
        final_status = "failed" if all_failed else ("completed_with_errors" if has_error else "completed")
        _jobs[job_id]["status"] = final_status
        _jobs[job_id]["output_files"] = output_files
        if output_files:
            _jobs[job_id]["next_step"] = (
                f"Gen data xong. Bước tiếp theo:\n"
                f"1. Merge các file mới vào train_final_85_rich_desc.jsonl\n"
                f"2. Chạy lại pipeline với run_id mới, --train-file trỏ tới file đã merge, "
                f"--open-labels (retrain trên nền best model '{_BEST_RUN_ID}')\n"
                f"Files sinh ra: {output_files}"
            )

    logger.info("[%s] Job %s. Files: %s", job_id, final_status, output_files)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NER Label Addition API")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9000, help="Port to listen on (default: 9000)")
    parser.add_argument(
        "--best-run-id",
        default="open_cross_rich_v2",
        help=(
            "Run ID of the current best model. "
            "Label similarity checks are made against this run's training labels. "
            "Generated data will be intended for retraining this model. "
            "(default: open_cross_rich_v2)"
        ),
    )
    args = parser.parse_args()

    # Bypass proxy for local vLLM calls
    os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "127.0.0.1,localhost,0.0.0.0")
    os.environ["no_proxy"] = os.environ.get("no_proxy", "127.0.0.1,localhost,0.0.0.0")

    # Load model label registry from best run's training data
    _BEST_RUN_ID = args.best_run_id
    _MODEL_LABEL_REGISTRY = _load_model_registry(_BEST_RUN_ID)
    if not _MODEL_LABEL_REGISTRY:
        logger.warning(
            "Registry empty — falling back to CANONICAL_LABELS from config.py. "
            "Check that output/runs/%s/train_merged.jsonl exists on this machine.",
            _BEST_RUN_ID,
        )
        _MODEL_LABEL_REGISTRY = {
            lbl: STANDARD_DESCRIPTIONS.get(lbl, "") for lbl in CANONICAL_LABELS
        }

    logger.info("Starting NER Label Addition API on %s:%d", args.host, args.port)
    logger.info("Best model run : %s  (%d labels)", _BEST_RUN_ID, len(_MODEL_LABEL_REGISTRY))
    logger.info("Gen output dir : %s", GEN_OUTPUT_DIR)
    logger.info("vLLM port      : %d (default)", VLLM_PORT_DEFAULT)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
