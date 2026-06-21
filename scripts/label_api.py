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
# Based on open_cross_rich_v2 data size ~267K records, 3 epochs
TRAIN_GLINER_HOURS_ESTIMATE = "2–4"
TRAIN_QWEN_HOURS_ESTIMATE   = "2–4"
ORIGINAL_TRAIN_SIZE         = 267_000  # approximate size of train_final_85.jsonl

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
    """Kiểm tra server đang chạy và trả về danh sách canonical labels."""
    return {
        "status": "ok",
        "canonical_label_count": len(CANONICAL_LABELS),
        "canonical_labels": CANONICAL_LABELS,
    }


@app.get("/labels/canonical", summary="Danh sách label hiện có")
def list_canonical_labels():
    """Trả về toàn bộ canonical labels và mô tả đang được sử dụng."""
    return {
        "labels": [
            {"name": lbl, "description": STANDARD_DESCRIPTIONS.get(lbl, "")}
            for lbl in CANONICAL_LABELS
        ],
        "total": len(CANONICAL_LABELS),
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
        similar = find_similar_labels(item.name, item.description)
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
                "Gen data xong. Bước tiếp theo:\n"
                "1. Merge file mới với train_final_85.jsonl\n"
                "2. Chạy lại pipeline với run_id mới và --train-file pointing to merged file\n"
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
    args = parser.parse_args()

    # Bypass proxy for local vLLM calls (gen_data also sets these, but set here too for safety)
    os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "127.0.0.1,localhost,0.0.0.0")
    os.environ["no_proxy"] = os.environ.get("no_proxy", "127.0.0.1,localhost,0.0.0.0")

    logger.info("Starting NER Label Addition API on %s:%d", args.host, args.port)
    logger.info("Canonical labels: %s", ", ".join(CANONICAL_LABELS))
    logger.info("Gen output dir : %s", GEN_OUTPUT_DIR)
    logger.info("vLLM port      : %d (default)", VLLM_PORT_DEFAULT)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
