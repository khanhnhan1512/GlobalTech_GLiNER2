#!/usr/bin/env python3
"""Diagnostic: evaluate the BASE Qwen (no LoRA adapter) on the unseen-label
benchmark.

Question this answers
---------------------
Our fine-tuned model scores ~0.01 F1 on the 8 held-out UNSEEN labels: it almost
never emits a label it was not trained on, even when that label (with its
description) is in the prompt. Hypothesis: SFT on a fixed 33-label set BURNED IN
a closed output vocabulary and destroyed the base model's ability to follow a
novel label instruction.

This script tests that by running the SAME prompt (all labels + descriptions) on
the SAME test set, but with the BASE Qwen2.5-1.5B-Instruct and NO adapter. Then:

    base UNSEEN F1  >  fine-tuned UNSEEN F1   =>  SFT is DESTROYING open-NER
                                                 ability (catastrophic narrowing).
    base UNSEEN F1  <=  fine-tuned UNSEEN F1  =>  the base 1.5B simply can't do
                                                 these labels zero-shot; the wall
                                                 is model capability, not SFT.

Either way it tells us where to push next (regularization vs. label diversity vs.
a stronger base). Eval-only, no training.

Output is a phase_qwen_results.json identical in shape to the pipeline's, so
scripts/report_seen_unseen.py splits it into SEEN/UNSEEN with no extra work.

Usage
-----
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_base_qwen.py \
        --test-file  data/test/test_final_15_rich_desc.jsonl \
        --labels-csv data/train/labels_dictionary_rich_desc.csv \
        --max-samples 8000 \
        --out output/runs/unseen_base_qwen/phase_qwen_results.json

    python scripts/report_seen_unseen.py \
        --labels data/train/unseen_labels.json \
        --results output/runs/unseen_E0_baseline/phase_qwen_results.json \
                  output/runs/unseen_base_qwen/phase_qwen_results.json
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate BASE Qwen (no adapter) on the unseen-label benchmark.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                    help="Base HF model id (same one the adapter was trained on).")
    ap.add_argument("--test-file", default="data/test/test_final_15_rich_desc.jsonl")
    ap.add_argument("--labels-csv", default="data/train/labels_dictionary_rich_desc.csv",
                    help="CSV (label, description) for the Mod-2 descriptioned prompt.")
    ap.add_argument("--max-samples", type=int, default=8000,
                    help="Subsample the test set (0=all). Use the SAME value + seed as the E0/E1 runs for a fair compare.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-descriptions", action="store_true",
                    help="Names-only prompt instead of label descriptions.")
    ap.add_argument("--out", default="output/runs/unseen_base_qwen/phase_qwen_results.json")
    args = ap.parse_args()

    test_path = _resolve(args.test_file)
    csv_path = _resolve(args.labels_csv)
    out_path = _resolve(args.out)
    if not test_path.exists():
        print(f"[ERROR] test file not found: {test_path}", file=sys.stderr)
        sys.exit(1)

    from qwen_ner import QwenNERBackend
    from qwen_prompt import load_label_descriptions_csv
    from evaluate import (
        evaluate, save_results, extract_labels_from_data, print_evaluation_summary,
    )

    # ── Descriptions (Mod-2) ──────────────────────────────────────────────────
    use_desc = not args.no_descriptions
    descriptions = {}
    if use_desc:
        if csv_path.exists():
            descriptions = load_label_descriptions_csv(str(csv_path))
            print(f"Loaded {len(descriptions)} label descriptions from {csv_path.name}")
        else:
            print(f"[WARN] labels CSV not found ({csv_path}); falling back to names-only.")
            use_desc = False

    # ── Labels present in the test set (includes the 8 unseen) ────────────────
    entity_types = extract_labels_from_data(str(test_path))
    print(f"Eval label set: {len(entity_types)} labels (full set in every prompt, no router)")

    # ── Base backend: NO adapter, NO label store (full label set) ─────────────
    print(f"\nLoading BASE model (no adapter): {args.model}")
    backend = QwenNERBackend(
        model_name=args.model,
        adapter_dir="",              # <- triggers base-model path in qwen_ner.py
        max_new_tokens=128,
        load_in_4bit=True,
        label_store=None,            # <- full label set in every prompt
        descriptions=descriptions,
        use_descriptions=use_desc,
    )

    # ── Optional subsample (mirror the pipeline: same seed => same rows) ───────
    data_path = test_path
    if args.max_samples and args.max_samples > 0:
        with open(test_path, encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        if len(lines) > args.max_samples:
            random.seed(args.seed)
            sampled = random.sample(lines, args.max_samples)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            data_path = out_path.parent / "test_base_sampled.jsonl"
            with open(data_path, "w", encoding="utf-8") as f:
                f.writelines(sampled)
            print(f"Subsampled test {len(lines)} -> {args.max_samples} (seed={args.seed})")

    # ── Evaluate (threshold 0.0; base backend reports no confidence) ──────────
    result = evaluate(
        model=backend,
        data_path=str(data_path),
        entity_types=entity_types,
        thresholds=[0.0],
        batch_size=args.batch_size,
        phase="phase_qwen",
        model_name=args.model + " (BASE, zero-shot, no adapter)",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(result, str(out_path))
    print_evaluation_summary(result)
    backend.close()

    print(f"\nResults -> {out_path}")
    print("\nNEXT: split into SEEN/UNSEEN and compare against the fine-tuned runs:")
    print("  python scripts/report_seen_unseen.py \\")
    print("      --labels data/train/unseen_labels.json \\")
    print("      --results output/runs/unseen_E0_baseline/phase_qwen_results.json \\")
    print(f"                {out_path}")


if __name__ == "__main__":
    main()
