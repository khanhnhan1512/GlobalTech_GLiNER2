#!/usr/bin/env python3
"""Diversity-aware data pruning (B2NER, COLING 2025, Sec. 3.2) for the Qwen
open-NER training set.

Goal: from a large, redundant, auto-generated NER training file, select a
SMALLER subset that is balanced across entity types AND semantically diverse
within each type - which the paper shows can MATCH or BEAT training on the full
set (their peak was at ~3.66% of raw data). This directly attacks our
"output capped by data" ceiling (noisy, near-duplicate auto-gen samples).

Algorithm (per the paper)
-------------------------
For each entity type t we keep a pool S_t holding up to `k` samples. Iterating
over the samples in random order, for every gold type t of a sample x whose pool
is not yet full we accept x into S_t with probability

    p(accept) = 1 - ( max_{y in S_t} cosine(x, y) + b )

so a sample that is near-identical to something already in the pool is unlikely
to be added, while a novel one almost always is. `b` (offset) tightens the
diversity requirement; the paper's best peak is at b = 0. If a sample is accepted
into ANY pool, the WHOLE sample (all its mentions) is kept. Up to `k * neg_ratio`
entity-free "negative" samples are also kept.

Embeddings
----------
The paper uses AnglE sentence embeddings. To run locally with zero extra deps we
default to a hashing vectorizer (sklearn, already installed): cosine of L2-
normalized bag-of-ngrams. That captures LEXICAL redundancy (the dominant kind in
auto-generated data). Pass --embedder st for semantic AnglE-like embeddings via
sentence-transformers (multilingual model; must be pip-installed) when you want
semantic - not just lexical - diversity.

Usage
-----
    # local smoke on 5k rows
    python scripts/prune_diversity.py \
        --input data/train/train_final_85_rich_desc.jsonl \
        --output data/train/train_final_85_pruned_k400.jsonl \
        --k 400 --max-samples 5000

    # full run, sweep k for a data-scaling curve (Figure 5 of the paper)
    python scripts/prune_diversity.py --input <in> --output <out> --k 800

The output JSONL preserves the ORIGINAL lines verbatim (keeps entity_descriptions
etc.), so it is a drop-in replacement for --train in the Qwen pipeline.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _gold_labels(rec: dict) -> Set[str]:
    """Uppercased gold entity-type set from a record (supports both formats)."""
    entities = rec.get("entities")
    if entities is None:
        entities = rec.get("output", {}).get("entities", {})
    if not isinstance(entities, dict):
        return set()
    return {str(k).upper() for k in entities.keys() if str(k).strip()}


def _text_of(rec: dict) -> str:
    return rec.get("text") or rec.get("input", "") or ""


def load_records(path: Path, max_samples: Optional[int]) -> Tuple[List[str], List[str], List[Set[str]]]:
    """Return (raw_lines, texts, gold_label_sets), parallel lists.

    raw_lines are kept verbatim so the pruned output is byte-identical per kept
    record (preserving entity_descriptions and any other fields).
    """
    raw_lines: List[str] = []
    texts: List[str] = []
    labels: List[Set[str]] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            txt = _text_of(rec)
            if not txt:
                continue
            raw_lines.append(s)
            texts.append(txt)
            labels.append(_gold_labels(rec))
    return raw_lines, texts, labels


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def build_embeddings(texts: List[str], embedder: str, ngram_mode: str):
    """Return an object supporting ``max_sim(i, pool_indices) -> float`` where all
    vectors are L2-normalized so cosine == dot product.

    Two backends:
      - "hashing" (default): sparse CSR bag-of-ngrams, no fit, no extra deps.
      - "st": dense sentence-transformers embeddings (semantic), optional dep.
    """
    if embedder == "st":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "--embedder st requires sentence-transformers "
                "(pip install sentence-transformers). Use --embedder hashing to run "
                "with zero extra deps."
            ) from exc
        import numpy as np

        model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        embs = model.encode(
            texts, batch_size=256, normalize_embeddings=True,
            show_progress_bar=True, convert_to_numpy=True,
        ).astype("float32")

        class _DenseSim:
            def __init__(self, X):
                self.X = X

            def max_sim(self, i: int, pool: List[int]) -> float:
                if not pool:
                    return 0.0
                sims = self.X[pool] @ self.X[i]
                return float(sims.max())

        return _DenseSim(embs)

    # Default: hashing vectorizer (lexical, L2-normalized -> cosine == dot).
    from sklearn.feature_extraction.text import HashingVectorizer

    if ngram_mode == "char":
        vec = HashingVectorizer(
            n_features=2 ** 20, alternate_sign=False, norm="l2",
            analyzer="char_wb", ngram_range=(2, 4),
        )
    else:  # word
        vec = HashingVectorizer(
            n_features=2 ** 20, alternate_sign=False, norm="l2",
            analyzer="word", ngram_range=(1, 2),
        )
    X = vec.transform(texts).tocsr()

    class _SparseSim:
        def __init__(self, X):
            self.X = X

        def max_sim(self, i: int, pool: List[int]) -> float:
            if not pool:
                return 0.0
            sims = self.X[i] @ self.X[pool].T   # 1 x len(pool), normalized -> cosine
            if sims.nnz == 0:
                return 0.0
            return float(sims.data.max())

    return _SparseSim(X)


# ---------------------------------------------------------------------------
# Diversity-aware pruning
# ---------------------------------------------------------------------------
def prune(
    texts: List[str],
    labels: List[Set[str]],
    sim,
    k: int,
    b: float,
    neg_ratio: float,
    seed: int,
) -> Tuple[Set[int], Dict[str, int]]:
    """Run the B2NER diversity-aware selection. Return (kept_indices, pool_sizes)."""
    rng = random.Random(seed)

    pools: Dict[str, List[int]] = {}
    for lab_set in labels:
        for t in lab_set:
            pools.setdefault(t, [])
    n_types = len(pools)

    order = list(range(len(texts)))
    rng.shuffle(order)

    kept: Set[int] = set()
    full: Set[str] = set()

    for i in order:
        if len(full) == n_types and n_types > 0:
            break  # every pool is full - nothing more to gain
        gold = labels[i]
        if not gold:
            continue  # negatives handled separately below
        accepted = False
        for t in gold:
            pool = pools[t]
            if len(pool) >= k:
                full.add(t)
                continue
            max_sim = sim.max_sim(i, pool)
            accept_prob = 1.0 - (max_sim + b)
            if accept_prob <= 0.0:
                continue
            if accept_prob >= 1.0 or rng.random() < accept_prob:
                pool.append(i)
                accepted = True
                if len(pool) >= k:
                    full.add(t)
        if accepted:
            kept.add(i)

    # Negative samples (no gold entities): keep up to k * neg_ratio of them so the
    # model still sees "nothing to extract" cases. (Paper: up to k/5 per dataset.)
    neg_cap = int(round(k * neg_ratio))
    if neg_cap > 0:
        negatives = [i for i, g in enumerate(labels) if not g]
        rng.shuffle(negatives)
        for i in negatives[:neg_cap]:
            kept.add(i)

    pool_sizes = {t: len(p) for t, p in pools.items()}
    return kept, pool_sizes


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def report(pool_sizes: Dict[str, int], k: int, n_in: int, n_kept: int, n_neg_kept: int) -> None:
    import statistics as st

    sizes = sorted(pool_sizes.values())
    full_cnt = sum(1 for s in sizes if s >= k)
    under = [(t, s) for t, s in pool_sizes.items() if s < k]
    under.sort(key=lambda x: x[1])

    print(f"\n{'='*60}")
    print(f"  Diversity-aware pruning report")
    print(f"{'='*60}")
    print(f"  Entity types           : {len(pool_sizes)}")
    print(f"  Pool cap k             : {k}")
    print(f"  Pools at cap (full)    : {full_cnt}/{len(pool_sizes)}")
    if sizes:
        print(f"  Pool fill  min/med/max : {sizes[0]} / {int(st.median(sizes))} / {sizes[-1]}")
    print(f"  Under-filled (top 8)   : {', '.join(f'{t}={s}' for t, s in under[:8]) or '(none)'}")
    print(f"{'-'*60}")
    print(f"  Input samples          : {n_in:,}")
    print(f"  Kept (incl negatives)  : {n_kept:,}  ({n_kept/n_in*100:.2f}% of input)")
    print(f"  ...of which negatives  : {n_neg_kept:,}")
    print(f"  Reduction              : {(1 - n_kept/n_in)*100:.2f}%")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="B2NER diversity-aware data pruning for Qwen NER training.")
    ap.add_argument("--input", required=True, help="Training JSONL to prune.")
    ap.add_argument("--output", required=True, help="Where to write the pruned JSONL.")
    ap.add_argument("--k", type=int, default=400, help="Max samples per entity type (default 400, paper's value).")
    ap.add_argument("--offset", type=float, default=0.0, help="Similarity offset b (paper best = 0).")
    ap.add_argument("--neg-ratio", type=float, default=0.2, help="Keep up to k*neg_ratio entity-free negatives (paper: 1/5).")
    ap.add_argument("--embedder", choices=["hashing", "st"], default="hashing",
                    help="hashing = lexical, zero-dep (default). st = semantic sentence-transformers.")
    ap.add_argument("--ngram-mode", choices=["word", "char"], default="word",
                    help="Hashing analyzer: word (default, good for VN) or char (robust for ZH/mixed).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (traversal order + acceptance draws).")
    ap.add_argument("--max-samples", type=int, default=None, help="Only read the first N lines (for a quick local smoke).")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.is_absolute():
        in_path = REPO_ROOT / in_path
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    if not in_path.exists():
        print(f"[ERROR] Input not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading: {in_path}")
    t0 = time.time()
    raw_lines, texts, labels = load_records(in_path, args.max_samples)
    n_in = len(raw_lines)
    n_labeled = sum(1 for g in labels if g)
    print(f"  Loaded {n_in:,} records ({n_labeled:,} with gold entities, "
          f"{n_in - n_labeled:,} negatives)  in {time.time()-t0:.1f}s")
    if n_in == 0:
        print("[ERROR] No usable records.", file=sys.stderr)
        sys.exit(1)

    print(f"Building embeddings: embedder={args.embedder} ngram={args.ngram_mode} ...")
    t1 = time.time()
    sim = build_embeddings(texts, args.embedder, args.ngram_mode)
    print(f"  Embeddings ready in {time.time()-t1:.1f}s")

    print(f"Pruning: k={args.k} b={args.offset} neg_ratio={args.neg_ratio} seed={args.seed} ...")
    t2 = time.time()
    kept, pool_sizes = prune(texts, labels, sim, args.k, args.offset, args.neg_ratio, args.seed)
    n_neg_kept = sum(1 for i in kept if not labels[i])
    print(f"  Pruned in {time.time()-t2:.1f}s")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve input order for reproducibility/diffing (kept is a set of indices).
    n_written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n_in):
            if i in kept:
                f.write(raw_lines[i] + "\n")
                n_written += 1

    report(pool_sizes, args.k, n_in, n_written, n_neg_kept)
    print(f"\nWritten {n_written:,} records -> {out_path}")


if __name__ == "__main__":
    main()
