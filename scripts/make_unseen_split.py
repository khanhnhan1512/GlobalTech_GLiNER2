#!/usr/bin/env python3
"""Build an UNSEEN-LABEL benchmark from the existing data (B2NER "w/ Unseen
Entities" setting) - no new data required.

Why
---
Our current test set uses the SAME 41 labels as training, so micro-F1 on it
measures "how well the model does what it already knows". It CANNOT tell us
whether a technique improved the model's ability to handle labels it has never
been trained on - which is exactly what "expanding the model's knowledge" means.

This script carves that benchmark out of the data we already have: it removes a
set of held-out labels ENTIRELY from the training file (both the gold entities
and the per-record entity_descriptions), while the test file is left untouched.
After training on the stripped file, evaluating on the untouched test set gives
two groups of per-type metrics:

    SEEN   labels -> did we regress on what we already knew?
    UNSEEN labels -> did the model generalize to labels it never saw?

Selection
---------
Held-out labels are picked stratified over training frequency so the benchmark
is not all-rare (too noisy) or all-common (too destructive). Labels whose TEST
support is below --min-support are never selected, because a handful of gold
mentions cannot produce a stable F1. The most frequent --protect-top labels are
also excluded from selection: holding out e.g. TIME or PER would delete a large
fraction of the training data and change the task rather than test it.

Pass --labels to override the automatic choice entirely.

IMPORTANT - how to evaluate afterwards
--------------------------------------
Evaluate with the FULL label set passed directly in the prompt (no BERT
retriever). The retriever trained on the stripped file only knows the SEEN
labels, so it can never propose an UNSEEN one and that group's recall would be 0
by construction - a measurement artifact, not a result. 41 labels fit under
QwenNERBackend._MAX_PROMPT_LABELS (50), so they all go into every prompt.

Usage
-----
    python scripts/make_unseen_split.py \
        --train data/train/train_final_85_rich_desc.jsonl \
        --test  data/test/test_final_15_rich_desc.jsonl \
        --out-train data/train/train_seen_only.jsonl \
        --out-labels data/train/unseen_labels.json \
        --n-holdout 8

    # explicit choice
    python scripts/make_unseen_split.py ... --labels "SONG,AWARD,EMAIL"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Parsing helpers (tolerant to both record formats used in this repo)
# ---------------------------------------------------------------------------
def _entities_of(rec: dict) -> Dict[str, list]:
    ents = rec.get("entities")
    if ents is None:
        ents = rec.get("output", {}).get("entities", {})
    return ents if isinstance(ents, dict) else {}


def _text_of(rec: dict) -> str:
    return rec.get("text") or rec.get("input", "") or ""


def scan_stats(path: Path) -> Tuple[Counter, Counter, int]:
    """Return (examples_per_label, mentions_per_label, n_records)."""
    ex_cnt: Counter = Counter()
    mention_cnt: Counter = Counter()
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            for lab, mentions in _entities_of(rec).items():
                L = str(lab).upper()
                ex_cnt[L] += 1
                if isinstance(mentions, list):
                    mention_cnt[L] += len(mentions)
    return ex_cnt, mention_cnt, n


# ---------------------------------------------------------------------------
# Held-out label selection
# ---------------------------------------------------------------------------
def select_holdout(
    train_ex: Counter,
    test_mentions: Counter,
    n_holdout: int,
    min_support: int,
    protect_top: int,
) -> List[str]:
    """Stratified pick over training frequency, restricted to labels with enough
    TEST support and excluding the `protect_top` most frequent labels."""
    ranked = [lab for lab, _ in train_ex.most_common()]
    protected = set(ranked[:protect_top])

    eligible = [
        lab for lab in ranked
        if lab not in protected and test_mentions.get(lab, 0) >= min_support
    ]
    if len(eligible) < n_holdout:
        raise SystemExit(
            f"Only {len(eligible)} labels satisfy min_support={min_support} and "
            f"protect_top={protect_top}; cannot pick {n_holdout}. Lower "
            f"--min-support / --protect-top, or pass --labels explicitly."
        )

    # `eligible` is ordered most-frequent -> least. Split into n_holdout equal
    # bands and take the MIDDLE label of each band: deterministic, spreads the
    # picks across the whole frequency range, and avoids band edges.
    picked: List[str] = []
    band = len(eligible) / n_holdout
    for i in range(n_holdout):
        idx = min(len(eligible) - 1, int(band * i + band / 2))
        lab = eligible[idx]
        # nudge forward on collision (possible when bands are < 1 wide)
        while lab in picked and idx + 1 < len(eligible):
            idx += 1
            lab = eligible[idx]
        picked.append(lab)
    return picked


# ---------------------------------------------------------------------------
# Stripping
# ---------------------------------------------------------------------------
def strip_labels(
    in_path: Path,
    out_path: Path,
    holdout: Set[str],
    keep_emptied: bool,
) -> Tuple[int, int, int, int]:
    """Remove `holdout` labels from every training record.

    Returns (n_in, n_written, n_modified, n_emptied).
    """
    n_in = n_written = n_modified = n_emptied = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(in_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_in += 1

            ents = _entities_of(rec)
            hit = [k for k in ents if str(k).upper() in holdout]
            if hit:
                n_modified += 1
                for k in hit:
                    ents.pop(k, None)
                # keep the per-record description map consistent with the gold
                out = rec.get("output")
                if isinstance(out, dict) and isinstance(out.get("entity_descriptions"), dict):
                    for k in list(out["entity_descriptions"]):
                        if str(k).upper() in holdout:
                            out["entity_descriptions"].pop(k, None)

            if not ents:
                n_emptied += 1
                if not keep_emptied:
                    continue  # drop: keeps the train distribution ~100% positive,
                              # matching the baseline recipe

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    return n_in, n_written, n_modified, n_emptied


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Build an unseen-label benchmark from existing data.")
    ap.add_argument("--train", required=True, help="Training JSONL to strip.")
    ap.add_argument("--test", required=True, help="Test JSONL (read-only; used for support stats).")
    ap.add_argument("--out-train", required=True, help="Where to write the stripped training file.")
    ap.add_argument("--out-labels", required=True, help="Where to write the held-out label list (JSON).")
    ap.add_argument("--n-holdout", type=int, default=8, help="How many labels to hold out (default 8).")
    ap.add_argument("--labels", default=None, help="Comma-separated explicit holdout list (overrides auto-selection).")
    ap.add_argument("--min-support", type=int, default=100,
                    help="Minimum gold mentions in TEST for a label to be selectable (default 100).")
    ap.add_argument("--protect-top", type=int, default=5,
                    help="Never hold out the N most frequent training labels (default 5).")
    ap.add_argument("--keep-emptied", action="store_true",
                    help="Keep records that become entity-free as negatives (default: drop them).")
    args = ap.parse_args()

    def _resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else REPO_ROOT / q

    train_path, test_path = _resolve(args.train), _resolve(args.test)
    out_train, out_labels = _resolve(args.out_train), _resolve(args.out_labels)
    for p in (train_path, test_path):
        if not p.exists():
            print(f"[ERROR] Not found: {p}", file=sys.stderr)
            sys.exit(1)

    print(f"Scanning train: {train_path.name}")
    train_ex, train_men, n_train = scan_stats(train_path)
    print(f"  {n_train:,} records, {len(train_ex)} labels")
    print(f"Scanning test : {test_path.name}")
    test_ex, test_men, n_test = scan_stats(test_path)
    print(f"  {n_test:,} records, {len(test_ex)} labels")

    if args.labels:
        holdout = [s.strip().upper() for s in args.labels.split(",") if s.strip()]
        unknown = [l for l in holdout if l not in train_ex]
        if unknown:
            print(f"[ERROR] Labels not present in train: {unknown}", file=sys.stderr)
            sys.exit(1)
    else:
        holdout = select_holdout(train_ex, test_men, args.n_holdout, args.min_support, args.protect_top)

    hset = set(holdout)

    print(f"\n{'='*74}")
    print(f"  HELD-OUT labels ({len(holdout)}) - removed from TRAIN, kept in TEST")
    print(f"{'='*74}")
    print(f"  {'label':<28} {'train_ex':>10} {'train_men':>10} {'test_men':>9}")
    print(f"  {'-'*70}")
    lost_ex = 0
    for lab in sorted(holdout, key=lambda l: -train_ex[l]):
        print(f"  {lab:<28} {train_ex[lab]:>10,} {train_men[lab]:>10,} {test_men.get(lab,0):>9,}")
        lost_ex += train_ex[lab]
    print(f"  {'-'*70}")
    seen_labels = sorted(l for l in train_ex if l not in hset)
    print(f"  SEEN labels kept       : {len(seen_labels)}")
    print(f"  Test mentions UNSEEN   : {sum(test_men.get(l,0) for l in holdout):,}")
    print(f"  Test mentions SEEN     : {sum(v for l, v in test_men.items() if l not in hset):,}")

    print(f"\nStripping train -> {out_train}")
    n_in, n_written, n_modified, n_emptied = strip_labels(train_path, out_train, hset, args.keep_emptied)

    print(f"\n{'='*74}")
    print(f"  Train records in       : {n_in:,}")
    print(f"  Records modified       : {n_modified:,}  ({n_modified/n_in*100:.1f}%)")
    print(f"  Records emptied        : {n_emptied:,}  ({'kept as negatives' if args.keep_emptied else 'DROPPED'})")
    print(f"  Train records written  : {n_written:,}  ({n_written/n_in*100:.1f}% of input)")
    print(f"{'='*74}")

    payload = {
        "unseen_labels": sorted(holdout),
        "seen_labels": seen_labels,
        "source_train": str(train_path),
        "source_test": str(test_path),
        "stripped_train": str(out_train),
        "selection": {
            "mode": "explicit" if args.labels else "auto-stratified",
            "n_holdout": len(holdout),
            "min_support": args.min_support,
            "protect_top": args.protect_top,
            "keep_emptied": bool(args.keep_emptied),
        },
        "stats": {
            "train_records_in": n_in,
            "train_records_written": n_written,
            "train_records_modified": n_modified,
            "train_records_emptied": n_emptied,
            "test_mentions_unseen": sum(test_men.get(l, 0) for l in holdout),
            "test_mentions_seen": sum(v for l, v in test_men.items() if l not in hset),
            "per_label": {
                l: {"train_examples": train_ex[l], "train_mentions": train_men[l],
                    "test_mentions": test_men.get(l, 0)}
                for l in sorted(holdout)
            },
        },
    }
    out_labels.parent.mkdir(parents=True, exist_ok=True)
    with open(out_labels, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nHeld-out label list -> {out_labels}")
    print("\nNEXT: train on the stripped file, then evaluate on the UNTOUCHED test set")
    print("      with the FULL label set in the prompt (no BERT retriever), and split")
    print("      the per-type metrics with scripts/report_seen_unseen.py")


if __name__ == "__main__":
    main()
