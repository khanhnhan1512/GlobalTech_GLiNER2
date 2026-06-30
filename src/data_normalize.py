"""
data_normalize.py - Schema normalisation and dataset merging.

Steps:
  1. Scan all synthetic JSONL files and collect every unique label key.
  2. Map each key through LABEL_MAP → canonical label (or "UNKNOWN").
  3. Rewrite each synthetic example using canonical labels + STANDARD_DESCRIPTIONS.
  4. Merge normalised synthetic data with company training data.
  5. Write merged file to MERGED_TRAIN_PATH.
  6. Write per-example audit log to NORMALIZE_AUDIT_PATH.

Outputs
-------
  output/train_merged.jsonl      - ready for Qwen SFT training
  output/normalize_audit.jsonl   - one JSON object per source example with
                                   mapping decisions and any UNKNOWN labels
"""

from __future__ import annotations

import json
import logging
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config import (
    CANONICAL_LABELS,
    LABEL_MAP,
    STANDARD_DESCRIPTIONS,
    PipelineConfig,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class NormaliseResult:
    """Summary statistics returned by normalise_and_merge()."""
    source_files: List[str] = field(default_factory=list)
    total_source_examples: int = 0
    total_merged_examples: int = 0
    unknown_labels: Dict[str, int] = field(default_factory=dict)
    dropped_examples: int = 0
    label_mapping_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    # source_label -> canonical_label -> count


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON at %s:%d — %s", path, lineno, exc)
    return examples


def _write_jsonl(path: str, examples: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def _normalise_label(raw_label: str) -> Tuple[str, bool]:
    """Return (canonical_label, is_known).

    Lookup order:
      1. Exact match in LABEL_MAP.
      2. Case-insensitive match on stripped key.
      3. Falls back to "UNKNOWN".
    """
    if raw_label in LABEL_MAP:
        return LABEL_MAP[raw_label], True

    stripped = raw_label.strip()
    if stripped in LABEL_MAP:
        return LABEL_MAP[stripped], True

    lower = stripped.lower()
    lower_map = {k.lower(): v for k, v in LABEL_MAP.items()}
    if lower in lower_map:
        return lower_map[lower], True

    return "UNKNOWN", False


# ---------------------------------------------------------------------------
# Core normalisation logic
# ---------------------------------------------------------------------------

def _normalise_example(
    example: Dict[str, Any],
    source_file: str,
    mapping_counts: Dict[str, Dict[str, int]],
    unknown_labels: Dict[str, int],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Normalise a single JSONL example from a synthetic file.

    Returns (normalised_example_or_None, audit_record).
    Returns None if the example has no mappable entities.
    """
    text: str = example.get("input", "")
    output: Dict[str, Any] = example.get("output", {})
    raw_entities: Dict[str, List[str]] = output.get("entities", {})

    audit: Dict[str, Any] = {
        "source_file": source_file,
        "input_preview": text[:120],
        "raw_labels": list(raw_entities.keys()),
        "mappings": {},
        "unknown": [],
        "dropped": False,
    }

    # Merge entities that map to the same canonical label
    merged_entities: Dict[str, List[str]] = defaultdict(list)
    for raw_label, mentions in raw_entities.items():
        canonical, known = _normalise_label(raw_label)

        # Track mapping statistics
        mapping_counts.setdefault(raw_label, defaultdict(int))
        mapping_counts[raw_label][canonical] += 1

        audit["mappings"][raw_label] = canonical

        if not known:
            unknown_labels[raw_label] = unknown_labels.get(raw_label, 0) + 1
            audit["unknown"].append(raw_label)
            # Skip unmappable labels (do not include in output)
            continue

        if canonical == "UNKNOWN":
            continue

        # Deduplicate mentions within each canonical type
        existing = set(merged_entities[canonical])
        for mention in mentions:
            if mention not in existing:
                merged_entities[canonical].append(mention)
                existing.add(mention)

    # Build canonical entity_descriptions (only for types present)
    canonical_descriptions = {
        label: STANDARD_DESCRIPTIONS[label]
        for label in merged_entities
        if label in STANDARD_DESCRIPTIONS
    }

    # Examples with zero entities after normalisation are kept as negatives
    # (consistent with company data format) but still written out
    normalised = {
        "input": text,
        "output": {
            "entities": dict(merged_entities),
            "entity_descriptions": canonical_descriptions,
        },
    }

    return normalised, audit


def normalise_synthetic_file(
    path: str,
    mapping_counts: Dict[str, Dict[str, int]],
    unknown_labels: Dict[str, int],
    audit_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Load, normalise, and return examples from one synthetic file."""
    raw_examples = _load_jsonl(path)
    normalised: List[Dict[str, Any]] = []
    source_name = os.path.basename(path)

    for ex in raw_examples:
        norm, audit = _normalise_example(ex, source_name, mapping_counts, unknown_labels)
        audit_records.append(audit)
        if norm is not None:
            normalised.append(norm)
        else:
            audit["dropped"] = True

    logger.info(
        "%s: %d raw → %d normalised examples",
        source_name, len(raw_examples), len(normalised),
    )
    return normalised


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _to_canonical_format(example: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert any recognised record format to {"input": str, "output": dict}.

    Handles two source formats:
    - Canonical: {"input": "...", "output": {"entities": {...}, ...}}
    - Flat text: {"text": "...", "entities": {...}, ...}  (flat format)

    Returns None when the record cannot be recognised (caller should skip/drop).
    """
    if "input" in example:
        if "output" not in example:
            return dict(example, output={})
        return example
    if "text" in example:
        output = dict(example.get("output", {}))
        for key in ("entities", "entity_descriptions", "classifications",
                    "relations", "json_structures"):
            if key in example and key not in output:
                output[key] = example[key]
        return {"input": example["text"], "output": output}
    return None


def _passthrough_example(
    example: Dict[str, Any],
    source_file: str,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Normalise and pass through example (no label mapping). Used for open_label_mode.

    Returns (canonical_example_or_None, audit_record).  None means the example
    had an unrecognised format and should be dropped.
    """
    canon = _to_canonical_format(example)
    if canon is None:
        audit: Dict[str, Any] = {
            "source_file": source_file,
            "input_preview": str(list(example.keys()))[:120],
            "raw_labels": [],
            "mappings": {},
            "unknown": [],
            "dropped": True,
            "note": "open_label_mode – unrecognised format, no 'input' or 'text' key",
        }
        return None, audit

    text: str = canon["input"]
    output: Dict[str, Any] = canon.get("output", {})
    raw_entities: Dict[str, List[str]] = output.get("entities", {})
    audit = {
        "source_file": source_file,
        "input_preview": text[:120],
        "raw_labels": list(raw_entities.keys()),
        "mappings": {k: k for k in raw_entities},
        "unknown": [],
        "dropped": False,
        "note": "open_label_mode – no normalisation applied",
    }
    return canon, audit


def normalise_and_merge(cfg: PipelineConfig) -> NormaliseResult:
    """Full normalisation + merge pipeline.

    1. Load company training data (already canonical).
    2. Load + normalise each synthetic file.
    3. Merge and shuffle.
    4. Write merged JSONL and audit log.

    Returns NormaliseResult with summary statistics.
    """
    result = NormaliseResult()
    mapping_counts: Dict[str, Dict[str, int]] = {}
    unknown_labels: Dict[str, int] = {}
    audit_records: List[Dict[str, Any]] = []

    merged: List[Dict[str, Any]] = []

    # --- Company/primary training data ---
    if os.path.exists(cfg.train_company_path):
        company_examples = _load_jsonl(cfg.train_company_path)
        result.source_files.append(cfg.train_company_path)
        result.total_source_examples += len(company_examples)
        logger.info(
            "Loaded %d training examples from %s",
            len(company_examples), cfg.train_company_path,
        )
        note = "open_label_mode – passthrough" if cfg.open_label_mode else "company data – no normalisation applied"
        skipped_fmt = 0
        for ex in company_examples:
            canon = _to_canonical_format(ex)
            if canon is None:
                skipped_fmt += 1
                audit_records.append({
                    "source_file": os.path.basename(cfg.train_company_path),
                    "input_preview": str(list(ex.keys()))[:120],
                    "raw_labels": [],
                    "mappings": {},
                    "unknown": [],
                    "dropped": True,
                    "note": "unrecognised format – no 'input' or 'text' key",
                })
                continue
            merged.append(canon)
            audit_records.append({
                "source_file": os.path.basename(cfg.train_company_path),
                "input_preview": canon["input"][:120],
                "raw_labels": list(canon.get("output", {}).get("entities", {}).keys()),
                "mappings": {},
                "unknown": [],
                "dropped": False,
                "note": note,
            })
        if skipped_fmt:
            logger.warning(
                "Skipped %d company examples with unrecognised format "
                "(missing 'input'/'text' key) in %s",
                skipped_fmt, cfg.train_company_path,
            )
    else:
        logger.warning("Train file not found: %s", cfg.train_company_path)

    # --- Synthetic data (needs normalisation, skipped in open_label_mode) ---
    for syn_path in cfg.train_synthetic_paths:
        if not os.path.exists(syn_path):
            logger.warning("Synthetic file not found (skipping): %s", syn_path)
            continue
        raw_examples = _load_jsonl(syn_path)
        result.total_source_examples += len(raw_examples)
        result.source_files.append(syn_path)

        if cfg.open_label_mode:
            source_name = os.path.basename(syn_path)
            syn_skipped = 0
            for ex in raw_examples:
                norm, audit = _passthrough_example(ex, source_name)
                audit_records.append(audit)
                if norm is not None:
                    merged.append(norm)
                else:
                    syn_skipped += 1
            logger.info(
                "%s: %d examples (open_label_mode passthrough, %d skipped – bad format)",
                source_name, len(raw_examples) - syn_skipped, syn_skipped,
            )
        else:
            normalised = normalise_synthetic_file(
                syn_path, mapping_counts, unknown_labels, audit_records
            )
            merged.extend(normalised)

    # --- Shuffle for training ---
    random.seed(cfg.random_seed)
    random.shuffle(merged)

    result.total_merged_examples = len(merged)
    result.unknown_labels = unknown_labels
    result.dropped_examples = result.total_source_examples - result.total_merged_examples
    result.label_mapping_counts = {k: dict(v) for k, v in mapping_counts.items()}

    # --- Write outputs ---
    _write_jsonl(cfg.merged_train_path, merged)
    logger.info("Wrote %d merged examples to %s", len(merged), cfg.merged_train_path)

    _write_jsonl(cfg.normalize_audit_path, audit_records)
    logger.info("Wrote %d audit records to %s", len(audit_records), cfg.normalize_audit_path)

    # --- Log summary ---
    if unknown_labels:
        logger.warning(
            "Found %d UNKNOWN label(s) that could not be mapped:\n%s",
            len(unknown_labels),
            json.dumps(unknown_labels, ensure_ascii=False, indent=2),
        )
    else:
        logger.info("All synthetic labels mapped successfully — no UNKNOWN labels.")

    logger.info(
        "Merge complete: %d source examples → %d merged (dropped=%d)",
        result.total_source_examples,
        result.total_merged_examples,
        result.dropped_examples,
    )

    return result


def split_train_val(
    merged_path: str,
    val_ratio: float,
    random_seed: int,
) -> Tuple[str, str]:
    """Split merged JSONL into train/val files alongside the merged file.

    Returns (train_path, val_path).
    """
    examples = _load_jsonl(merged_path)
    random.seed(random_seed)
    random.shuffle(examples)

    n_val = max(1, int(len(examples) * val_ratio))
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]

    base = merged_path.replace(".jsonl", "")
    train_path = base + "_train_split.jsonl"
    val_path = base + "_val_split.jsonl"

    _write_jsonl(train_path, train_examples)
    _write_jsonl(val_path, val_examples)

    logger.info(
        "Split %d examples → %d train / %d val (ratio=%.2f)",
        len(examples), len(train_examples), len(val_examples), val_ratio,
    )
    return train_path, val_path


def print_normalise_report(result: NormaliseResult) -> None:
    """Print a human-readable normalisation summary to stdout."""
    print("\n" + "=" * 60)
    print("DATA NORMALISATION SUMMARY")
    print("=" * 60)
    print(f"Source files    : {len(result.source_files)}")
    for f in result.source_files:
        print(f"  - {os.path.basename(f)}")
    print(f"Total source ex : {result.total_source_examples}")
    print(f"Merged examples : {result.total_merged_examples}")
    print(f"Dropped         : {result.dropped_examples}")

    if result.unknown_labels:
        print(f"\nUNKNOWN labels ({len(result.unknown_labels)}):")
        for lbl, cnt in sorted(result.unknown_labels.items(), key=lambda x: -x[1]):
            print(f"  {lbl!r:30s} x{cnt}")
    else:
        print("\nNo UNKNOWN labels — all synthetic labels mapped successfully.")

    if result.label_mapping_counts:
        print("\nLabel mapping decisions (synthetic → canonical):")
        for src_lbl, mapping in sorted(result.label_mapping_counts.items()):
            for canonical, cnt in mapping.items():
                print(f"  {src_lbl!r:30s} → {canonical:15s} x{cnt}")
    print("=" * 60 + "\n")
