
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")

# Defaults use the 18xxx range: vLLM upstream on 18001, this proxy on 18002.
# (Avoids the 800x ports that are commonly already taken on the shared HPC node.)
UPSTREAM = os.getenv("NER_PROXY_UPSTREAM", "http://127.0.0.1:18001").rstrip("/")
HOST = os.getenv("NER_PROXY_HOST", "0.0.0.0")
PORT = int(os.getenv("NER_PROXY_PORT", "18002"))
MAX_WORKERS = int(os.getenv("NER_PROXY_MAX_WORKERS", "8"))
# Per-sub-request timeout. Each sentence finishes in a few seconds; a stalled
# upstream sequence should fail fast instead of blocking the whole merge.
TIMEOUT_S = float(os.getenv("NER_PROXY_TIMEOUT", "30"))
# Cap generation per sub-request. A sentence's NER output is a short JSON array
# (~120 tokens; local eval used max_new_tokens=128). 256 bounds worst-case
# generation well under the timeout even if upstream throughput collapses.
MAX_TOKENS = int(os.getenv("NER_PROXY_MAX_TOKENS", "256"))
# Force greedy decoding (temperature=0) to match how the model was trained/
# evaluated (do_sample=False). The caller usually omits temperature, so vLLM
# would otherwise sample at its default (0.7/1.0) - off-distribution for this
# SFT'd model, which leaks off-spec labels and risks non-terminating draws.
FORCE_GREEDY = os.getenv("NER_PROXY_FORCE_GREEDY", "1") == "1"
# Drop entities whose label is not in the caller's requested "Entity types".
# Enforces the request contract (e.g. asked PERSON,ORGANIZATION -> no LOCATION).
FILTER_LABELS = os.getenv("NER_PROXY_FILTER_LABELS", "1") == "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ner_proxy")

# ---------------------------------------------------------------------------
# Vietnamese sentence splitter (copy từ ner_api_client.py để file self-contained)
# ---------------------------------------------------------------------------
_VI_UPPER = (
    "A-Z"
    "ÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶ"
    "ĐÈÉẺẼẸÊỀẾỂỄỆ"
    "ÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    "ÙÚỦŨỤƯỪỨỬỮỰ"
    "ỲÝỶỸỴ"
)
_DASH_SPLITTER = re.compile(r"\s+[-–]\s+")
_SENT_SPLITTER = re.compile(rf"(?<=[.!?])\s+(?=[{_VI_UPPER}0-9])")


def split_vi_sentences(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    normalised = _DASH_SPLITTER.sub(". ", text)
    parts = _SENT_SPLITTER.split(normalised)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# NER request detection
# ---------------------------------------------------------------------------
# Two prompt formats are accepted (both produced by src/qwen_prompt.build_user_message):
#   names-only  :  "Entity types: A, B, C\n\nText: <text>"
#   Mod 2 (desc):  "Entity types:\n- A: <desc>\n- B: <desc>\n\nText: <text>"
# We capture the ENTIRE "Entity types ... " block verbatim so per-sentence requests
# can re-inject it untouched (descriptions and all), only swapping the Text part.
_NER_PATTERN = re.compile(
    r"^\s*(?P<block>Entity types:.*?)\n\s*\n\s*Text:\s*(?P<text>.+?)\s*$",
    re.DOTALL,
)
# Strip the "Entity types:" label off the front of a captured block.
_BLOCK_PREFIX = re.compile(r"^\s*Entity types:\s*", re.DOTALL)


def _extract_ner_payload(user_content: str) -> Optional[Tuple[str, str]]:
    """Return (types_block, text) if the user message matches an NER prompt, else None.

    ``types_block`` is the verbatim "Entity types: ..." block (single-line names OR
    the multi-line "- LABEL: desc" form) - reused as-is when rebuilding per-sentence
    sub-requests so the prompt the model sees never drifts.
    """
    if not isinstance(user_content, str):
        return None
    m = _NER_PATTERN.match(user_content)
    if not m:
        return None
    return m.group("block").rstrip(), m.group("text").strip()


def _labels_from_block(block: str) -> set:
    """Extract the SET of label names (uppercased) from an Entity-types block,
    handling both the comma-separated and the "- LABEL: desc" formats."""
    body = _BLOCK_PREFIX.sub("", block, count=1).strip()
    if not body:
        return set()
    if body.lstrip().startswith("-"):  # Mod 2 descriptioned format
        labels = set()
        for line in body.splitlines():
            line = line.strip()
            if not line.startswith("-"):
                continue
            item = line[1:].strip()          # drop leading "-"
            lab = item.split(":", 1)[0].strip()  # label is everything before the ": desc"
            if lab:
                labels.add(lab.upper())
        return labels
    return {t.strip().upper() for t in body.split(",") if t.strip()}


def _find_user_message(messages: List[Dict[str, Any]]) -> Optional[int]:
    """Index of the LAST user message (NER input ở đây), hoặc None."""
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            return idx
    return None


# ---------------------------------------------------------------------------
# Fan-out + merge
# ---------------------------------------------------------------------------
_FENCE_OPEN = re.compile(r"^```(?:json)?\s*")
_FENCE_CLOSE = re.compile(r"\s*```$")


def _parse_entities(raw: str) -> List[Dict[str, str]]:
    """Parse assistant content -> list of {text, label}. Tolerant to markdown fence."""
    s = (raw or "").strip()
    s = _FENCE_OPEN.sub("", s)
    s = _FENCE_CLOSE.sub("", s).strip()
    try:
        arr = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(arr, list):
        return []
    return [
        {"text": str(it["text"]), "label": str(it["label"])}
        for it in arr
        if isinstance(it, dict) and "text" in it and "label" in it
    ]


async def _call_upstream_one(
    client: httpx.AsyncClient,
    body: Dict[str, Any],
    sem: asyncio.Semaphore,
    idx: int = -1,
) -> Dict[str, Any]:
    """Forward 1 request to upstream vLLM; return parsed JSON response.

    Logs per-sentence elapsed + finish_reason so a hang can be pinpointed:
      - finish_reason="length" -> generation hit the max_tokens cap (bounded but
        slow); raise the cap or it's genuine output.
      - a timeout with NO finish_reason -> upstream produced no response at all,
        i.e. a server-side stall (vLLM scheduler / LoRA throughput collapse).
    """
    async with sem:
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{UPSTREAM}/v1/chat/completions",
                json=body,
                timeout=TIMEOUT_S,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            dt = time.perf_counter() - t0
            logger.warning(
                "sent[%d] FAILED after %.1fs: %s: %s",
                idx, dt, type(exc).__name__, exc,
            )
            raise
        dt = time.perf_counter() - t0
        choice0 = (data.get("choices") or [{}])[0]
        finish = choice0.get("finish_reason")
        ctoks = (data.get("usage") or {}).get("completion_tokens")
        logger.info(
            "sent[%d] OK in %.1fs finish_reason=%s completion_tokens=%s",
            idx, dt, finish, ctoks,
        )
        return data


def _build_split_bodies(
    original: Dict[str, Any],
    user_idx: int,
    types_block: str,
    sentences: List[str],
) -> List[Dict[str, Any]]:
    """Clone request body N times, replace user message's `Text: ...` per sentence.

    The captured ``types_block`` (verbatim "Entity types: ..." - including any Mod 2
    descriptions) is re-injected unchanged; only the Text part swaps per sentence.
    Everything else is preserved: system prompt, model, temperature, guided_json, etc.
    """
    bodies = []
    for sent in sentences:
        clone = json.loads(json.dumps(original))  # deep copy (avoids alias)
        clone["messages"][user_idx]["content"] = (
            f"{types_block}\n\nText: {sent}"
        )
        # Always disable streaming for sub-requests - we merge before responding.
        clone["stream"] = False
        # Bound generation so a runaway sentence can't hang the whole request.
        # `is None` (not falsy) so an explicit max_tokens:0 isn't silently overridden.
        if clone.get("max_tokens") is None:
            clone["max_tokens"] = MAX_TOKENS
        # Match training-time greedy decoding (do_sample=False). Only inject when
        # the caller omitted temperature - respect an explicit client choice.
        if FORCE_GREEDY and clone.get("temperature") is None:
            clone["temperature"] = 0
            clone["top_p"] = 1.0
        bodies.append(clone)
    return bodies


def _merge_responses(
    sub_responses: List[Dict[str, Any]],
    model_name: str,
    allowed_labels: Optional[set] = None,
) -> Dict[str, Any]:
    """Combine N upstream responses -> 1 ChatCompletion response.

    - content: dedupe (text, label) preserving first-seen order, re-serialise as JSON array.
    - usage:   sum prompt_tokens + completion_tokens across sub-responses.
    - allowed_labels: if set, drop entities whose label isn't in this set
      (enforces the caller's requested "Entity types"). Compare uppercased.
    """
    seen: set[Tuple[str, str]] = set()
    merged_entities: List[Dict[str, str]] = []
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = "stop"
    dropped = 0

    for sub in sub_responses:
        usage = sub.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)

        choices = sub.get("choices") or []
        if not choices:
            continue
        content = (choices[0].get("message") or {}).get("content") or ""
        for ent in _parse_entities(content):
            key = (ent["text"].strip(), ent["label"].strip().upper())
            if not (key[0] and key[1]):
                continue
            if allowed_labels is not None and key[1] not in allowed_labels:
                dropped += 1
                continue
            if key not in seen:
                seen.add(key)
                merged_entities.append({"text": key[0], "label": key[1]})
        # If any sub-response hit length limit, surface that as finish_reason.
        sub_finish = choices[0].get("finish_reason")
        if sub_finish and sub_finish != "stop":
            finish_reason = sub_finish

    if dropped:
        logger.info("Dropped %d entity/entities with labels outside requested types", dropped)

    merged_content = json.dumps(merged_entities, ensure_ascii=False)
    return {
        "id": f"proxy-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": merged_content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Open-NER 1K Proxy", version="1.0")


@app.get("/healthz")
async def healthz() -> Dict[str, Any]:
    return {"status": "ok", "upstream": UPSTREAM}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:
        # Not valid JSON -> pure pass-through (let upstream return its own error).
        return await _pure_proxy(request)

    messages = body.get("messages")
    is_stream = bool(body.get("stream", False))

    # Pass-through cases: streaming, malformed body, or no user message.
    if is_stream or not isinstance(messages, list) or not messages:
        logger.info("Pass-through (stream=%s, has_messages=%s)", is_stream, bool(messages))
        return await _pure_proxy(request, json_body=body)

    user_idx = _find_user_message(messages)
    if user_idx is None:
        return await _pure_proxy(request, json_body=body)

    user_content = messages[user_idx].get("content")
    ner_payload = _extract_ner_payload(user_content)
    if ner_payload is None:
        logger.info("Pass-through: user message không match NER pattern")
        return await _pure_proxy(request, json_body=body)

    types_block, text = ner_payload
    sentences = split_vi_sentences(text)
    if len(sentences) <= 1:
        logger.info("Pass-through: text đã là 1 sentence (no benefit splitting)")
        return await _pure_proxy(request, json_body=body)

    logger.info(
        "Splitting paragraph into %d sentences, fanning out (max_workers=%d)",
        len(sentences),
        MAX_WORKERS,
    )
    for _i, _s in enumerate(sentences):
        logger.info("  sent[%d] (%d chars): %s", _i, len(_s), _s[:160])
    sub_bodies = _build_split_bodies(body, user_idx, types_block, sentences)
    sem = asyncio.Semaphore(MAX_WORKERS)
    # trust_env=False: ignore HTTP_PROXY/HTTPS_PROXY/no_proxy env vars. Corporate
    # HPC proxies often route 127.0.0.1 through themselves and hang - disabling
    # env detection forces direct localhost connection.
    async with httpx.AsyncClient(trust_env=False) as client:
        try:
            sub_responses = await asyncio.gather(
                *(_call_upstream_one(client, b, sem, idx=i)
                  for i, b in enumerate(sub_bodies)),
                return_exceptions=True,
            )
        except Exception as exc:
            logger.exception("Upstream call failed")
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream error: {exc}", "type": "proxy_error"}},
            )

    # Filter failed sub-responses; if all failed, return 502 with diagnostic info.
    ok_responses = [r for r in sub_responses if isinstance(r, dict)]
    failed_excs = [r for r in sub_responses if isinstance(r, BaseException)]
    if failed_excs:
        first = failed_excs[0]
        logger.warning(
            "%d/%d sub-requests failed. First exception: %s: %s",
            len(failed_excs), len(sub_responses),
            type(first).__name__, first,
        )
        # sub_responses preserves input order -> index maps to sentences[i].
        for i, r in enumerate(sub_responses):
            if isinstance(r, BaseException):
                logger.warning(
                    "  -> sent[%d] failed: %s | text=%s",
                    i, type(r).__name__, sentences[i][:160],
                )
    if not ok_responses:
        first = failed_excs[0] if failed_excs else None
        msg = (
            f"All sub-requests failed. Upstream={UPSTREAM}. "
            f"First error: {type(first).__name__}: {first}"
            if first else "All sub-requests failed (unknown reason)."
        )
        return JSONResponse(
            status_code=502,
            content={"error": {"message": msg, "type": "proxy_error"}},
        )

    allowed = None
    if FILTER_LABELS:
        allowed = _labels_from_block(types_block)
    merged = _merge_responses(
        ok_responses,
        model_name=body.get("model", "ner_qwen"),
        allowed_labels=allowed,
    )
    return JSONResponse(content=merged)


# Catch-all reverse proxy for every other endpoint (/v1/models, /v1/embeddings, ...).
@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def passthrough(path: str, request: Request) -> Response:
    return await _pure_proxy(request)


async def _pure_proxy(
    request: Request,
    json_body: Optional[Dict[str, Any]] = None,
) -> Response:
    """Forward request bytes-for-bytes to upstream (no transformation)."""
    url = f"{UPSTREAM}{request.url.path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    # Drop hop-by-hop headers that proxies must not forward.
    hop_by_hop = {"host", "content-length", "connection", "keep-alive", "transfer-encoding"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in hop_by_hop}

    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
    else:
        body_bytes = await request.body()

    async with httpx.AsyncClient(trust_env=False) as client:
        try:
            upstream_resp = await client.request(
                method=request.method,
                url=url,
                content=body_bytes,
                headers=headers,
                timeout=TIMEOUT_S,
            )
        except httpx.RequestError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream unreachable: {exc}", "type": "proxy_error"}},
            )

    # Drop hop-by-hop response headers (content-encoding etc. might confuse client).
    resp_headers = {
        k: v for k, v in upstream_resp.headers.items()
        if k.lower() not in {"content-encoding", "content-length", "transfer-encoding", "connection"}
    }
    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


# ---------------------------------------------------------------------------
# Entrypoint - `python scripts/ner_proxy.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    # Startup health check: ping upstream so config errors fail fast at boot
    # rather than after a client sends the first request (and waits 2 min).
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as c:
            r = c.get(f"{UPSTREAM}/v1/models")
            if r.status_code == 200:
                logger.info("Upstream OK: %s/v1/models -> 200", UPSTREAM)
            else:
                logger.warning("Upstream returned HTTP %d at %s/v1/models", r.status_code, UPSTREAM)
    except Exception as exc:
        logger.warning("Upstream NOT reachable at startup (%s): %s: %s", UPSTREAM, type(exc).__name__, exc)
        logger.warning("If vLLM is elsewhere: NER_PROXY_UPSTREAM=http://<host>:<port> python scripts/ner_proxy.py")

    logger.info("Starting Open-NER 1K Proxy on %s:%d, upstream=%s", HOST, PORT, UPSTREAM)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
