"""Client wrapper cho Open-NER 1K API (model open_1K_v1 / alias ner_qwen).

Vì model được train trên sentence-level input, paragraph input sẽ chậm và
chất lượng giảm. Script này:
  1. Split paragraph → sentences (regex VN-aware, không cần deps ngoài).
  2. Gọi /v1/chat/completions song song qua ThreadPoolExecutor.
  3. Merge entities, dedupe theo (text, label).

Usage
-----
    python scripts/ner_api_client.py \
        --types "PERSON,ORGANIZATION,COUNTRY,LOCATION" \
        --text "Đoàn đại diện Qatar đến Tehran ..."

Hoặc dùng như library:

    from ner_api_client import extract_paragraph
    result = extract_paragraph(paragraph, entity_types=["PERSON", "ORG"])
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple

# Must set BEFORE importing openai — HPC proxy strips localhost otherwise.
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")

from openai import OpenAI  # noqa: E402


DEFAULT_BASE_URL = "http://0.0.0.0:8001/v1"
DEFAULT_MODEL = "ner_qwen"

# System prompt — match exactly with what model thấy lúc training để best accuracy.
# Nguồn: src/qwen_train.py:45-53
SYSTEM_PROMPT = (
    "You are a Vietnamese named entity recognition (NER) assistant. "
    "Given a text, extract all named entities and return them as a JSON array. "
    'Each element must be an object with exactly two keys: '
    '"text" (the entity mention as it appears in the text) and '
    '"label" (the entity type in uppercase). '
    "If no entities are found, return an empty array []. "
    "Output ONLY valid JSON. Do not include any explanation."
)

# Vietnamese uppercase letters (basic Latin + accented). Dùng cho lookahead
# khi split câu — đầu câu thường là chữ hoa.
_VI_UPPER = (
    "A-Z"
    "ÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶ"
    "ĐÈÉẺẼẸÊỀẾỂỄỆ"
    "ÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    "ÙÚỦŨỤƯỪỨỬỮỰ"
    "ỲÝỶỸỴ"
)

# Em-dash / en-dash thường được dùng trong tiêu đề VN news như:
#   "Tiêu đề — Nội dung câu đầu ..."
# → treat như sentence boundary.
_DASH_SPLITTER = re.compile(r"\s+[—–]\s+")

# Sentence end: . ! ? followed by whitespace then uppercase or digit.
_SENT_SPLITTER = re.compile(rf"(?<=[.!?])\s+(?=[{_VI_UPPER}0-9])")


def split_vi_sentences(text: str) -> List[str]:
    """Split Vietnamese paragraph into sentences. Pure-regex, no external deps."""
    text = text.strip()
    if not text:
        return []

    # Promote em/en-dash separators to periods so the main splitter picks them up.
    normalised = _DASH_SPLITTER.sub(". ", text)
    parts = _SENT_SPLITTER.split(normalised)

    # Filter empty / whitespace-only fragments.
    return [p.strip() for p in parts if p.strip()]


def _call_one(
    client: OpenAI,
    sentence: str,
    entity_types: List[str],
    model: str,
) -> List[Dict[str, str]]:
    """Send one /chat/completions request, return parsed [{"text", "label"}, ...]."""
    user_msg = f"Entity types: {', '.join(entity_types)}\n\nText: {sentence}"
    resp = client.chat.completions.create(
        model=model,
        stream=False,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    raw = resp.choices[0].message.content or ""
    raw = raw.strip()

    # Strip markdown fences if model wraps output in ```json ... ```.
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw).strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []

    if not isinstance(parsed, list):
        return []
    return [
        item for item in parsed
        if isinstance(item, dict) and "text" in item and "label" in item
    ]


def extract_paragraph(
    paragraph: str,
    entity_types: List[str],
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_workers: int = 8,
) -> List[Dict[str, str]]:
    """Split → batch-call API → merge.

    Returns deduplicated list of {"text", "label"} preserving first-seen order.
    """
    sentences = split_vi_sentences(paragraph)
    if not sentences:
        return []

    client = OpenAI(api_key="EMPTY", base_url=base_url)

    # Concurrent calls — vLLM does dynamic batching server-side so parallel
    # requests improve throughput vs sequential.
    futures: Dict[int, list] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(sentences))) as pool:
        future_to_idx = {
            pool.submit(_call_one, client, sent, entity_types, model): idx
            for idx, sent in enumerate(sentences)
        }
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            try:
                futures[idx] = fut.result()
            except Exception as exc:  # network / API errors
                print(f"[warn] sentence {idx} failed: {exc}", file=sys.stderr)
                futures[idx] = []

    # Merge in original sentence order, dedupe by (text, label).
    seen: set[Tuple[str, str]] = set()
    merged: List[Dict[str, str]] = []
    for idx in range(len(sentences)):
        for ent in futures.get(idx, []):
            key = (ent["text"].strip(), ent["label"].strip().upper())
            if key[0] and key[1] and key not in seen:
                seen.add(key)
                merged.append({"text": key[0], "label": key[1]})

    return merged


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--text", required=True, help="Paragraph to extract NER from")
    parser.add_argument(
        "--types",
        required=True,
        help="Comma-separated entity types, e.g. 'PERSON,ORGANIZATION,COUNTRY'",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument(
        "--show-sentences",
        action="store_true",
        help="Also print the sentence split (for debugging)",
    )
    args = parser.parse_args()

    entity_types = [t.strip() for t in args.types.split(",") if t.strip()]

    if args.show_sentences:
        sents = split_vi_sentences(args.text)
        print(f"[info] split into {len(sents)} sentence(s):", file=sys.stderr)
        for i, s in enumerate(sents):
            print(f"  [{i}] {s}", file=sys.stderr)

    result = extract_paragraph(
        args.text,
        entity_types=entity_types,
        base_url=args.base_url,
        model=args.model,
        max_workers=args.max_workers,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
