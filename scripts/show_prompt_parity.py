"""
show_prompt_parity.py — Mod 1 verification: TRAIN vs INFERENCE prompt parity.

Prints, side by side, the prompt a text would get at INFERENCE vs the prompt the
same text gets at TRAIN time after Mod 1, so you can confirm both now use:
  - the SAME retriever (BERT) as the hard-negative / candidate source,
  - the SAME number of candidate labels (top-K),
  - the SAME hard, near-miss distractors (not easy random ones).

The only intended difference: TRAIN oracle-injects the gold positives (so the SFT
target is always derivable), while INFERENCE takes the raw retriever top-K.

Usage (from repo root, in the env that can load the BERT classifier):
    # Sample N examples straight from a gold test file (uses its gold as positives)
    python scripts/show_prompt_parity.py \
        --run-dir output/runs/open_1k_v1 \
        --test-file data/test/test_open_1k.jsonl \
        --num 3 --top-k 20

    # Or a single ad-hoc text (no gold positives → train side shows pure top-K)
    python scripts/show_prompt_parity.py \
        --run-dir output/runs/open_1k_v1 \
        --text "Qatar làm trung gian cho đàm phán ngừng bắn giữa Mỹ và Iran tại Tehran."
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
for _p in (_SRC, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Direct localhost / offline-friendly model loads.
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")

from qwen_train import (  # noqa: E402
    _SYSTEM_PROMPT,
    _build_user_message,
    _build_candidate_labels,
)
from bert_label_classifier import BertLabelClassifier  # noqa: E402


def _load_examples(test_file: str, num: int, seed: int) -> List[Dict]:
    """Return up to `num` {'text', 'positives'} sampled from a gold JSONL file."""
    rows = []
    with open(test_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("input") or rec.get("text", "")
            entities = rec.get("entities") or rec.get("output", {}).get("entities", {})
            if not text:
                continue
            positives = sorted({k.upper() for k in entities.keys()}) if isinstance(entities, dict) else []
            rows.append({"text": text, "positives": positives})
    random.Random(seed).shuffle(rows)
    return rows[:num]


def _show(idx: int, text: str, positives: List[str], bert: BertLabelClassifier,
          top_k: int, seed: int) -> None:
    # INFERENCE: raw retriever top-K (exactly what ner_gateway / qwen_ner feed).
    infer_labels = bert.retrieve(text, top_k=top_k)
    # TRAIN (Mod 1): oracle positives + hard negatives from the SAME retriever,
    # filled to top_k, shuffled. Buffer the retrieval like the trainer does.
    retrieved = bert.retrieve(text, top_k=min(top_k + 16, len(bert)))
    rng = random.Random(seed + idx)
    train_labels = _build_candidate_labels(
        positives, retrieved, list(bert.all_labels), top_k, rng,
    )

    print("=" * 78)
    print(f"[{idx}] TEXT: {text[:220]}{'…' if len(text) > 220 else ''}")
    print(f"     gold positives ({len(positives)}): {positives}")
    print("-" * 78)
    print(f"INFERENCE prompt  ({len(infer_labels)} labels, raw BERT top-{top_k}):")
    print(f"  system: {_SYSTEM_PROMPT[:70]}…")
    print("  user:")
    print("    " + _build_user_message(text, infer_labels).replace("\n", "\n    "))
    print("-" * 78)
    print(f"TRAIN prompt      ({len(train_labels)} labels = positives ∪ hard-neg, shuffled):")
    print(f"  system: {_SYSTEM_PROMPT[:70]}…")
    print("  user:")
    print("    " + _build_user_message(text, train_labels).replace("\n", "\n    "))
    missed = [p for p in positives if p not in set(infer_labels)]
    if missed:
        print(f"  NOTE: retriever MISSED {len(missed)} positive(s) at inference: {missed}")
        print("        (train oracle-injects them; this is the expected oracle/retrieval gap)")
    print("=" * 78 + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Mod 1: show TRAIN vs INFERENCE prompt parity")
    ap.add_argument("--run-dir", default=os.path.join(_REPO_ROOT, "output", "runs", "open_1k_v1"),
                    help="Run dir holding the BERT classifier (default: output/runs/open_1k_v1)")
    ap.add_argument("--test-file", default=None, help="Gold JSONL to sample texts (+ positives) from")
    ap.add_argument("--text", default=None, help="A single ad-hoc text instead of sampling a file")
    ap.add_argument("--num", type=int, default=3, help="How many examples to sample from --test-file")
    ap.add_argument("--top-k", type=int, default=20, help="Inference top-K (match label_store_top_k)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not BertLabelClassifier.exists(args.run_dir):
        sys.exit(f"No BERT classifier in {args.run_dir} — train it first (label_strategy='bert').")

    print(f"Loading BERT retriever (CPU) from {args.run_dir} …")
    bert = BertLabelClassifier.load_cpu(args.run_dir)
    print(f"Loaded: {len(bert)} labels.\n")

    if args.text:
        examples = [{"text": args.text, "positives": []}]
    elif args.test_file:
        examples = _load_examples(args.test_file, args.num, args.seed)
    else:
        sys.exit("Provide --text or --test-file.")

    for i, ex in enumerate(examples):
        _show(i, ex["text"], ex["positives"], bert, args.top_k, args.seed)


if __name__ == "__main__":
    main()
