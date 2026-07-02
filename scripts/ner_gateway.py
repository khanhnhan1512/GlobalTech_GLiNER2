"""
Full-pipeline NER gateway - the SINGLE entry point for end users (e.g. a demo).

This is the piece that makes the served system behave EXACTLY like the
open_cross_rich_v3 pipeline did at eval time:

    raw text
       │
       ▼
    [1] BERT label router  (XLM-R classifier, this process, CPU)
        BertLabelClassifier.retrieve(text, top_k=15)  ->  top-15 labels
       │
       ▼
    [2] Build the trained prompt (Mod 2 — label descriptions):
        system = <exact SFT system prompt>
        user   = "Entity types:\n- LABEL: <description>\n...\n\nText: <text>"
       │
       ▼
    [3] Qwen (vLLM, separate process/GPU)  ->  JSON array of {text, label}
       │
       ▼
    entities (filtered to the routed labels)

Why this exists: vLLM + ner_proxy only run the Qwen half - they expect the
caller to already know the labels. The BERT router (which picks the right
labels out of 1000) lived only in the offline train/eval code. This gateway
puts it back into the live serving path, so the numbers a user sees match the
reported eval F1.

Run (in the `ner-pipeline` conda env, from the repo root):
    python scripts/ner_gateway.py

Then the user only sends raw text:
    curl -s -X POST http://127.0.0.1:18003/ner \
      -H "Content-Type: application/json" \
      -d '{"text": "Nguyễn Văn A sống ở Hà Nội."}'

Env vars (all optional):
    NER_RUN_DIR        run dir with the BERT classifier   (default output/runs/open_cross_rich_v3)
    NER_UPSTREAM       NER endpoint to call               (default http://127.0.0.1:18002)
                       -> defaults to ner_proxy (18002) so long paragraphs get
                          sentence-split. Point at vLLM (18001) directly to match
                          eval exactly (whole text, no split).
    NER_MODEL_NAME     model/LoRA name to request         (default open_cross_rich_v3)
    NER_TOP_K          labels BERT routes per text        (default 15, matches eval)
    NER_MAX_TOKENS     generation cap per request         (default 256)
    NER_FILTER_LABELS  drop entities whose label isn't    (default 1)
                       in the routed set
    NER_GATEWAY_HOST / NER_GATEWAY_PORT                   (default 0.0.0.0 / 18003)
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

# --- Make `src` importable when run from anywhere -------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.bert_label_classifier import BertLabelClassifier  # noqa: E402
from src.qwen_prompt import (  # noqa: E402
    SYSTEM_PROMPT,
    build_user_message,
    build_entity_label_schema,
    load_prompt_config,
    load_label_descriptions,
)

# --- Force direct localhost (HPC proxies break loopback) ------------------
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")

# --- Config ---------------------------------------------------------------
RUN_DIR = os.getenv("NER_RUN_DIR", os.path.join(_REPO_ROOT, "output", "runs", "open_cross_rich_v3"))
UPSTREAM = os.getenv("NER_UPSTREAM", "http://127.0.0.1:18002").rstrip("/")  # ner_proxy (split); use 18001 for vLLM direct
MODEL_NAME = os.getenv("NER_MODEL_NAME", "open_cross_rich_v3")
TOP_K = int(os.getenv("NER_TOP_K", "15"))           # matches --label-store-top-k 15 used in training
MAX_TOKENS = int(os.getenv("NER_MAX_TOKENS", "256"))
FILTER_LABELS = os.getenv("NER_FILTER_LABELS", "1") == "1"
TIMEOUT_S = float(os.getenv("NER_TIMEOUT", "60"))
HOST = os.getenv("NER_GATEWAY_HOST", "0.0.0.0")
PORT = int(os.getenv("NER_GATEWAY_PORT", "18003"))

# System prompt + user-message format come from src.qwen_prompt (the SAME module
# training uses) so serving never drifts from what the model was trained on.
_SYSTEM_PROMPT = SYSTEM_PROMPT

# Mod 2 - reproduce the trained prompt contract (label descriptions). The flag +
# description map were persisted to RUN_DIR at train time; env vars can override.
_PROMPT_CFG = load_prompt_config(RUN_DIR)
_ENV_DESC = os.getenv("NER_USE_DESCRIPTIONS")
USE_DESCRIPTIONS = (
    (_ENV_DESC == "1") if _ENV_DESC is not None
    else bool(_PROMPT_CFG.get("use_label_descriptions", False))
)
DESCRIPTIONS: Dict[str, str] = load_label_descriptions(RUN_DIR)
# Mod 3 - constrained decoding: ask vLLM for guided JSON (label enum per request).
CONSTRAINED = os.getenv("NER_CONSTRAINED", "0") == "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ner_gateway")

# --- Load the BERT router once at startup (CPU; GPU belongs to vLLM) ------
logger.info("Loading BERT label router from %s (CPU) ...", RUN_DIR)
_BERT: BertLabelClassifier = BertLabelClassifier.load_cpu(RUN_DIR)
logger.info("BERT router ready: %d labels, top_k=%d", len(_BERT), TOP_K)

app = FastAPI(title="Open-NER Pipeline Gateway (open_cross_rich_v3)")


class NERRequest(BaseModel):
    text: str
    top_k: Optional[int] = None              # override routed-label count
    labels: Optional[List[str]] = None       # manual override (skip BERT)


# --- Response parsing (tolerant to markdown fences) -----------------------
_FENCE_OPEN = re.compile(r"^```(?:json)?\s*")
_FENCE_CLOSE = re.compile(r"\s*```$")


def _parse_entities(raw: str) -> List[Dict[str, str]]:
    s = (raw or "").strip()
    s = _FENCE_OPEN.sub("", s)
    s = _FENCE_CLOSE.sub("", s).strip()
    try:
        arr = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(arr, list):
        return []
    out: List[Dict[str, str]] = []
    for it in arr:
        if isinstance(it, dict) and "text" in it and "label" in it:
            t = str(it["text"]).strip()
            lab = str(it["label"]).strip().upper()
            if t and lab:
                out.append({"text": t, "label": lab})
    return out


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "status": "ok",
        "labels_total": len(_BERT),
        "top_k": TOP_K,
        "model": MODEL_NAME,
        "upstream": UPSTREAM,
    }


@app.post("/ner")
async def ner(req: NERRequest) -> Dict[str, Any]:
    text = (req.text or "").strip()
    if not text:
        return {"status": "error", "message": "Input text is empty."}

    # --- [1] Route labels: BERT picks top-K (unless caller overrides) -----
    if req.labels:
        selected = [str(x).strip().upper() for x in req.labels if str(x).strip()]
        routed_by = "manual"
    else:
        k = req.top_k or TOP_K
        selected = _BERT.retrieve(text, top_k=k)
        routed_by = "bert"
    if not selected:
        return {"status": "error", "message": "No labels selected."}

    # --- [2] Build the trained prompt (Mod 2-aware, byte-for-byte == training) -
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(
                text, selected, DESCRIPTIONS, USE_DESCRIPTIONS)},
        ],
        "temperature": 0,     # greedy - matches training (do_sample=False)
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    # Mod 3 - constrained decoding: vLLM restricts output to valid JSON whose
    # `label` is one of the routed labels. Forwarded as-is by ner_proxy.
    if CONSTRAINED:
        schema = build_entity_label_schema(selected)
        if schema is not None:
            body["guided_json"] = schema

    # --- [3] Call Qwen (vLLM) ---------------------------------------------
    try:
        with httpx.Client(trust_env=False, timeout=TIMEOUT_S) as client:
            resp = client.post(f"{UPSTREAM}/v1/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Upstream call failed: %s: %s", type(exc).__name__, exc)
        return {
            "status": "error",
            "message": f"Qwen upstream error: {type(exc).__name__}: {exc}",
            "upstream": UPSTREAM,
        }

    raw_output = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "[]"
    entities = _parse_entities(raw_output)

    # Enforce the routing contract: keep only entities whose label was routed.
    allowed = {s.upper() for s in selected}
    dropped = 0
    if FILTER_LABELS:
        kept = [e for e in entities if e["label"] in allowed]
        dropped = len(entities) - len(kept)
        entities = kept

    # Group by label for a readable demo view.
    grouped: Dict[str, List[str]] = {}
    for e in entities:
        grouped.setdefault(e["label"], [])
        if e["text"] not in grouped[e["label"]]:
            grouped[e["label"]].append(e["text"])

    return {
        "status": "success",
        "text": text,
        "routed_by": routed_by,
        "selected_labels": selected,     # what BERT fed into the prompt
        "entities": entities,            # flat list of {text, label}
        "entities_by_label": grouped,    # grouped view
        "num_entities": len(entities),
        "dropped_off_label": dropped,
    }


if __name__ == "__main__":
    import uvicorn

    logger.info("Open-NER 1K full-pipeline gateway on %s:%d", HOST, PORT)
    logger.info("  BERT router : %s (%d labels, top_k=%d)", RUN_DIR, len(_BERT), TOP_K)
    logger.info("  Qwen upstream: %s  (model=%s)", UPSTREAM, MODEL_NAME)
    logger.info(
        "  Mod2 descriptions: %s (%d loaded)   Mod3 constrained: %s",
        USE_DESCRIPTIONS, len(DESCRIPTIONS), CONSTRAINED,
    )
    if USE_DESCRIPTIONS and not DESCRIPTIONS:
        logger.warning(
            "  USE_DESCRIPTIONS is on but NO descriptions found in %s "
            "(qwen_label_descriptions.json) - prompts will fall back to label names, "
            "which may NOT match training. Copy that file into the gateway's RUN_DIR.",
            RUN_DIR,
        )
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
