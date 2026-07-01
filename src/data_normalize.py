"""
data_normalize.py — Load train file, shuffle, and split into train/val.
"""
from __future__ import annotations

import json
import logging
import os
import random
from typing import Any, Dict, List, Tuple

from config import PipelineConfig

logger = logging.getLogger(__name__)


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


def load_and_split(cfg: PipelineConfig) -> Tuple[str, str]:
    """Load train file, shuffle, split into train/val. Returns (train_path, val_path)."""
    if not os.path.exists(cfg.train_company_path):
        raise FileNotFoundError(f"Train file not found: {cfg.train_company_path}")

    examples = _load_jsonl(cfg.train_company_path)
    logger.info("Loaded %d examples from %s", len(examples), cfg.train_company_path)

    random.seed(cfg.random_seed)
    random.shuffle(examples)

    n_val = max(1, int(len(examples) * cfg.val_ratio))
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]

    base = cfg.merged_train_path.replace(".jsonl", "")
    train_path = base + "_train_split.jsonl"
    val_path = base + "_val_split.jsonl"

    _write_jsonl(train_path, train_examples)
    _write_jsonl(val_path, val_examples)

    logger.info(
        "Split %d examples → %d train / %d val (ratio=%.2f)",
        len(examples), len(train_examples), len(val_examples), cfg.val_ratio,
    )
    return train_path, val_path
