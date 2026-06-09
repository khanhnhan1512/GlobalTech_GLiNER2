"""
qwen_prompt.py — SINGLE source of truth for the Qwen NER prompt.

Why this module exists
----------------------
The exact prompt the Qwen model sees was previously hand-duplicated in four
places: src/qwen_train.py (training), src/qwen_ner.py (offline eval inference),
scripts/ner_gateway.py + scripts/ner_proxy.py (production serving). Any drift
between them moves the model off-distribution and silently hurts accuracy.

Mod 2 (label descriptions) makes that drift risk acute, so all four sites now
import the format from here. Change the prompt ONCE, here, and every path stays
byte-for-byte identical.

It also owns:
  - the label→description loader (Mod 2),
  - persistence of the prompt contract to a run dir so inference reproduces the
    exact format the model was trained with (no flag-mismatch foot-guns),
  - the JSON schema builder for constrained decoding (Mod 3).

This module imports only the stdlib so it loads cheaply from both ``src`` (as
``qwen_prompt``) and the repo root (as ``src.qwen_prompt``).
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# The system prompt — IDENTICAL across train / eval / serving.
# Changing a single word here moves the SFT'd model off-distribution.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a Vietnamese named entity recognition (NER) assistant. "
    "Given a text, extract all named entities and return them as a JSON array. "
    "Each element must be an object with exactly two keys: "
    "\"text\" (the entity mention as it appears in the text) and "
    "\"label\" (the entity type in uppercase). "
    "If no entities are found, return an empty array []. "
    "Output ONLY valid JSON. Do not include any explanation."
)

# Artifacts written to the run dir at train time so inference matches exactly.
LABEL_DESCRIPTIONS_FILE = "qwen_label_descriptions.json"
PROMPT_CONFIG_FILE = "qwen_prompt_config.json"


# ---------------------------------------------------------------------------
# The user message — the ONE function every site must call.
# ---------------------------------------------------------------------------
def build_user_message(
    text: str,
    labels: List[str],
    descriptions: Optional[Dict[str, str]] = None,
    use_descriptions: bool = False,
) -> str:
    """Build the NER user message. Two byte-for-byte-stable formats.

    use_descriptions=False (names-only — the original format):
        ``Entity types: A, B, C\\n\\nText: <text>``

    use_descriptions=True (Mod 2 — one definition per line):
        ``Entity types:\\n- A: <desc A>\\n- B: <desc B>\\n\\nText: <text>``

    When a label has no description, it falls back to just the label name
    (``- A``), matching llm_ner._build_entity_definitions. The trailing
    ``\\n\\nText: <text>`` separator is IDENTICAL in both formats, so the
    ner_proxy splitter can locate ``Text:`` either way.
    """
    if use_descriptions:
        desc = descriptions or {}
        lines = []
        for lab in labels:
            d = desc.get(lab) or desc.get(lab.upper())
            lines.append(f"- {lab}: {d}" if d else f"- {lab}")
        block = "\n".join(lines)
        return f"Entity types:\n{block}\n\nText: {text}"
    types_str = ", ".join(labels)
    return f"Entity types: {types_str}\n\nText: {text}"


# ---------------------------------------------------------------------------
# Label description loading (Mod 2)
# ---------------------------------------------------------------------------
def load_label_descriptions_csv(csv_path: str) -> Dict[str, str]:
    """Load a {LABEL(upper) -> description} map from a label CSV.

    Same CSV format LabelVectorStore uses: columns ``label, description``,
    tolerant to UTF-8 BOM and duplicate labels (keeps first occurrence).
    """
    desc: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rn = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            lab = rn.get("label", "").strip().upper()
            if lab and lab not in desc:
                desc[lab] = rn.get("description", "").strip()
    return desc


# ---------------------------------------------------------------------------
# Persisting / reloading the prompt contract so inference == training
# ---------------------------------------------------------------------------
def save_prompt_artifacts(
    run_dir: str,
    descriptions: Optional[Dict[str, str]],
    use_descriptions: bool,
) -> None:
    """Persist the prompt contract (the description map + the on/off flag) so
    every inference path reproduces exactly what the model was trained with."""
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, PROMPT_CONFIG_FILE), "w", encoding="utf-8") as f:
        json.dump({"use_label_descriptions": bool(use_descriptions)}, f, ensure_ascii=False)
    if descriptions:
        with open(os.path.join(run_dir, LABEL_DESCRIPTIONS_FILE), "w", encoding="utf-8") as f:
            json.dump(descriptions, f, ensure_ascii=False)


def load_prompt_config(run_dir: str) -> Dict:
    """Return the saved prompt config ({} if absent)."""
    p = os.path.join(run_dir, PROMPT_CONFIG_FILE)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def load_label_descriptions(run_dir: str) -> Dict[str, str]:
    """Return the saved label→description map ({} if absent)."""
    p = os.path.join(run_dir, LABEL_DESCRIPTIONS_FILE)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


# ---------------------------------------------------------------------------
# Constrained decoding schema (Mod 3)
# ---------------------------------------------------------------------------
def build_entity_label_schema(labels: List[str]) -> Optional[Dict]:
    """JSON schema for the NER output: an array of {text, label} objects where
    ``label`` is constrained to the ``labels`` enum and ``text`` is free.

    Returns None when ``labels`` is empty (an empty enum is invalid JSON schema)
    so the caller can skip constraining that request.
    """
    labels = [str(l) for l in labels if str(l).strip()]
    if not labels:
        return None
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "label": {"type": "string", "enum": labels},
            },
            "required": ["text", "label"],
            "additionalProperties": False,
        },
    }
