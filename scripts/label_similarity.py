"""
label_similarity.py — Check if a new label is similar to existing labels.

Fuzzy scoring: name SequenceMatcher + keyword overlap + description Jaccard.
A registry {LABEL_NAME: description} must always be provided — typically built
from the training data via label_api._load_label_registry().
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Dict, List


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _name_sim(a: str, b: str) -> float:
    """Character-level similarity between two label name strings."""
    return SequenceMatcher(None, a.upper(), b.upper()).ratio()


def _keyword_overlap(name: str, canonical: str, canon_desc: str) -> float:
    """Fraction of tokens in `name` that appear in canonical name or its description."""
    tokens = set(re.split(r"[_\-\s,/]+", name.lower()))
    tokens = {t for t in tokens if len(t) > 1}
    if not tokens:
        return 0.0
    haystack = (canonical + " " + canon_desc).lower()
    hits = sum(1 for t in tokens if t in haystack)
    return hits / len(tokens)


def _desc_jaccard(desc_a: str, desc_b: str) -> float:
    """Word-level Jaccard similarity."""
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
    registry: Dict[str, str],
    threshold: float = 0.40,
    top_k: int = 3,
) -> List[Dict]:
    """Return up to top_k labels similar to (name, description).

    registry : {LABEL_NAME: description} built from the training data.

    Result dict per match:
        label          — matched label string
        match_type     — "exact" | "fuzzy"
        name_sim       — SequenceMatcher score on label name
        keyword_score  — fraction of name tokens found in label name/desc
        desc_sim       — Jaccard on description words
        combined_score — weighted combination used for ranking
        canonical_desc — description of the matched label

    Returns empty list if no similar label found (the new label should be added).
    """
    name_stripped = name.strip()

    # Pass 1: exact name match
    for label in registry:
        if label.upper() == name_stripped.upper():
            canon_desc = registry[label]
            return [{
                "label": label,
                "match_type": "exact",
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
