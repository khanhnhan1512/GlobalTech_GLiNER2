"""
label_similarity.py — Check if a new label is similar to existing canonical labels.

Two-pass approach:
  1. LABEL_MAP exact lookup — covers Vietnamese/Chinese/lowercase variant spellings.
  2. Fuzzy scoring — name SequenceMatcher + keyword overlap + description Jaccard.
"""

from __future__ import annotations

import os
import re
import sys
from difflib import SequenceMatcher
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import CANONICAL_LABELS, LABEL_MAP, STANDARD_DESCRIPTIONS


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _name_sim(a: str, b: str) -> float:
    """Character-level similarity between two label name strings."""
    return SequenceMatcher(None, a.upper(), b.upper()).ratio()


def _keyword_overlap(name: str, canonical: str, canon_desc: str) -> float:
    """Fraction of tokens in `name` that appear in canonical name or its description.

    Splits on underscore, hyphen, and whitespace so 'JOB_TITLE' → ['job', 'title'].
    Helps match 'JOB_TITLE' → ROLE ('job title' appears in description).
    """
    tokens = set(re.split(r"[_\-\s,/]+", name.lower()))
    tokens = {t for t in tokens if len(t) > 1}  # drop single chars
    if not tokens:
        return 0.0
    haystack = (canonical + " " + canon_desc).lower()
    hits = sum(1 for t in tokens if t in haystack)
    return hits / len(tokens)


def _desc_jaccard(desc_a: str, desc_b: str) -> float:
    """Word-level Jaccard similarity. Works best when both are English."""
    a = set(re.split(r"\W+", desc_a.lower())) - {"", "a", "an", "the", "or", "and", "of"}
    b = set(re.split(r"\W+", desc_b.lower())) - {"", "a", "an", "the", "or", "and", "of"}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_similar_labels(
    name: str,
    description: str,
    threshold: float = 0.40,
    top_k: int = 3,
    registry: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    """Return up to top_k labels similar to (name, description).

    Result dict per match:
        label          — label string
        match_type     — "exact_map" | "fuzzy"
        name_sim       — SequenceMatcher score on label name
        keyword_score  — fraction of name tokens found in label name/desc
        desc_sim       — Jaccard on description words
        combined_score — weighted combination used for ranking
        canonical_desc — description of the matched label

    Empty list → no similar label found; the new label should be added.

    registry : optional {LABEL_NAME: description} extracted from a trained
               model's training data.  When provided the comparison is made
               against these entries instead of the built-in CANONICAL_LABELS,
               which is required for open-label trained models like
               open_cross_rich_v2 whose label set differs from the fixed 12.
    """
    if registry:
        return _find_in_registry(name, description, registry, threshold, top_k)

    # ------------------------------------------------------------------
    # Default path: fixed 12 canonical labels (original behaviour)
    # ------------------------------------------------------------------
    name_stripped = name.strip()

    # Pass 1: exact lookup in LABEL_MAP (handles vi/zh variant spellings)
    for variant, canonical in LABEL_MAP.items():
        if variant.upper() == name_stripped.upper():
            canon_desc = STANDARD_DESCRIPTIONS.get(canonical, "")
            return [{
                "label": canonical,
                "match_type": "exact_map",
                "name_sim": 1.0,
                "keyword_score": 1.0,
                "desc_sim": round(_desc_jaccard(description, canon_desc), 3),
                "combined_score": 1.0,
                "canonical_desc": canon_desc,
            }]

    # Pass 2: fuzzy scoring against all 12 canonical labels
    results: List[Dict] = []
    for canonical in CANONICAL_LABELS:
        canon_desc = STANDARD_DESCRIPTIONS.get(canonical, "")

        ns = _name_sim(name_stripped, canonical)
        kw = _keyword_overlap(name_stripped, canonical, canon_desc)
        ds = _desc_jaccard(description, canon_desc)

        combined = 0.45 * ns + 0.35 * kw + 0.20 * ds

        if combined >= threshold:
            results.append({
                "label": canonical,
                "match_type": "fuzzy",
                "name_sim": round(ns, 3),
                "keyword_score": round(kw, 3),
                "desc_sim": round(ds, 3),
                "combined_score": round(combined, 3),
                "canonical_desc": canon_desc,
            })

    results.sort(key=lambda x: -x["combined_score"])
    return results[:top_k]


def _find_in_registry(
    name: str,
    description: str,
    registry: Dict[str, str],
    threshold: float,
    top_k: int,
) -> List[Dict]:
    """Compare (name, description) against a dynamic {label: desc} registry."""
    name_stripped = name.strip()

    # Pass 1: exact name match
    for label in registry:
        if label.upper() == name_stripped.upper():
            canon_desc = registry[label]
            return [{
                "label": label,
                "match_type": "exact_map",
                "name_sim": 1.0,
                "keyword_score": 1.0,
                "desc_sim": round(_desc_jaccard(description, canon_desc), 3),
                "combined_score": 1.0,
                "canonical_desc": canon_desc,
            }]

    # Pass 2: fuzzy scoring against all registry entries
    results: List[Dict] = []
    for label, canon_desc in registry.items():
        ns = _name_sim(name_stripped, label)
        kw = _keyword_overlap(name_stripped, label, canon_desc)
        ds = _desc_jaccard(description, canon_desc)
        combined = 0.45 * ns + 0.35 * kw + 0.20 * ds
        if combined >= threshold:
            results.append({
                "label": label,
                "match_type": "fuzzy",
                "name_sim": round(ns, 3),
                "keyword_score": round(kw, 3),
                "desc_sim": round(ds, 3),
                "combined_score": round(combined, 3),
                "canonical_desc": canon_desc,
            })

    results.sort(key=lambda x: -x["combined_score"])
    return results[:top_k]
