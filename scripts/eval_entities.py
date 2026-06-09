"""
eval_entities.py — strict entity-level NER evaluation with error-type breakdown.

Reports, beyond the pipeline's built-in micro-F1:
  - **Strict entity-level P/R/F1**, both MICRO and MACRO (set match on the
    (surface-text, label) pair — exact, offset-free, always available).
  - **nervaluate** COR/INC/PAR/MIS/SPU breakdown (so you can see whether the
    remaining errors are wrong-label vs missed vs spurious vs boundary) across
    nervaluate's four schemas: ent_type / partial / strict / exact.
  - **seqeval** strict entity F1 over reconstructed BIO tags (optional).

Two ways to supply predictions
------------------------------
1. ``--pred-file preds.jsonl`` — a predictions JSONL aligned line-for-line with
   the gold file. Each line: ``{"entities": {LABEL: [mentions]}}`` (or wrapped in
   ``"output"``). No model load — pure offline scoring of any system's output.

2. ``--run-id ... [--qwen-adapter-dir ...]`` — load the fine-tuned Qwen backend
   (same loader as the pipeline, so Mod 2/Mod 3 prompt contract is honoured) and
   run inference here. Add ``--dump-pred out.jsonl`` to save predictions for reuse.

Span caveat (read this)
-----------------------
The data stores entities as mention STRINGS, not character offsets. For nervaluate
and seqeval we reconstruct spans by locating each mention's first non-overlapping
occurrence in the text. INC/MIS/SPU and type errors are faithful; PAR (partial /
boundary) is an APPROXIMATION because reconstructed offsets may differ from the
(unknown) gold offsets. The set-based strict F1 does not depend on offsets.

Examples
--------
  # Score a dumped predictions file (no GPU)
  python scripts/eval_entities.py --gold-file data/test/test_open_1k.jsonl \
      --pred-file output/runs/open_1k_all/preds.jsonl

  # Run the Qwen backend (all 3 mods) and score, saving preds
  python scripts/eval_entities.py --gold-file data/test/test_open_1k.jsonl \
      --run-id open_1k_all --label-strategy bert --label-store-top-k 20 \
      --labels-csv data/train/labels_dictionary_1k.csv \
      --constrained --dump-pred output/runs/open_1k_all/preds.jsonl \
      --max-samples 2000
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
for _p in (_SRC, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _entities_of(rec: dict) -> Dict[str, List[str]]:
    ents = rec.get("entities")
    if ents is None:
        out = rec.get("output")
        ents = out.get("entities") if isinstance(out, dict) else None
    return ents if isinstance(ents, dict) else {}


def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# ---------------------------------------------------------------------------
# Strict set-based entity F1 (offset-free, exact) — micro + macro
# ---------------------------------------------------------------------------
def _pair_set(entities: Dict[str, List[str]]) -> set:
    s = set()
    for lab, mentions in entities.items():
        for m in mentions:
            mm = str(m).strip().lower()
            if mm:
                s.add((mm, lab.upper()))
    return s


def strict_set_metrics(
    golds: List[Dict[str, List[str]]],
    preds: List[Dict[str, List[str]]],
) -> dict:
    """Micro + macro P/R/F1 on exact (text_lower, label) pairs."""
    from collections import defaultdict

    tp = fp = fn = 0
    per = defaultdict(lambda: [0, 0, 0])  # label -> [tp, fp, fn]
    for g, p in zip(golds, preds):
        gs, ps = _pair_set(g), _pair_set(p)
        for pair in gs & ps:
            tp += 1; per[pair[1]][0] += 1
        for pair in ps - gs:
            fp += 1; per[pair[1]][1] += 1
        for pair in gs - ps:
            fn += 1; per[pair[1]][2] += 1

    def prf(t, fpv, fnv):
        p = t / (t + fpv) if (t + fpv) else 0.0
        r = t / (t + fnv) if (t + fnv) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f

    micro = prf(tp, fp, fn)
    # macro over labels seen in gold (tp+fn > 0)
    f1s = []
    for lab, (t, fpv, fnv) in per.items():
        if t + fnv > 0:
            f1s.append(prf(t, fpv, fnv)[2])
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return {
        "micro_precision": micro[0], "micro_recall": micro[1], "micro_f1": micro[2],
        "macro_f1": macro_f1, "tp": tp, "fp": fp, "fn": fn,
        "num_labels_in_gold": len(f1s),
    }


# ---------------------------------------------------------------------------
# Span reconstruction (first non-overlapping occurrence)
# ---------------------------------------------------------------------------
def reconstruct_spans(text: str, entities: Dict[str, List[str]]) -> List[dict]:
    """Map mention strings → {label, start, end} via first free occurrence.
    Longer mentions are placed first to reduce nesting collisions."""
    low = text.lower()
    used = [False] * len(text)
    items = [(lab.upper(), str(m).strip()) for lab, ms in entities.items() for m in ms]
    items.sort(key=lambda x: -len(x[1]))
    spans = []
    for lab, m in items:
        if not m:
            continue
        ml = m.lower()
        start = 0
        while True:
            idx = low.find(ml, start)
            if idx == -1:
                break
            end = idx + len(ml)
            if not any(used[idx:end]):
                for i in range(idx, end):
                    used[i] = True
                spans.append({"label": lab, "start": idx, "end": end})
                break
            start = idx + 1
    return spans


def bio_tags(text: str, spans: List[dict]) -> List[str]:
    """Whitespace-token BIO tags from char spans (for seqeval)."""
    offs = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    tags = ["O"] * len(offs)
    for sp in spans:
        first = True
        for ti, (s, e) in enumerate(offs):
            if s < sp["end"] and e > sp["start"]:  # token overlaps span
                tags[ti] = ("B-" if first else "I-") + sp["label"]
                first = False
    return tags


# ---------------------------------------------------------------------------
# nervaluate + seqeval (optional deps)
# ---------------------------------------------------------------------------
def nervaluate_report(texts, golds, preds, tags) -> None:
    try:
        from nervaluate import Evaluator
    except Exception as exc:  # noqa: BLE001
        print(f"\n[nervaluate] not available ({exc}) — pip install nervaluate to enable.")
        return
    try:
        true_spans = [reconstruct_spans(t, g) for t, g in zip(texts, golds)]
        pred_spans = [reconstruct_spans(t, p) for t, p in zip(texts, preds)]
        out = Evaluator(true_spans, pred_spans, tags=sorted(tags)).evaluate()

        # Normalise across nervaluate versions:
        #   0.x  -> (results_dict, per_tag, ...)        results[schema] is a dict
        #   1.x  -> {"overall": {schema: EvaluationResult}, ...}  (dataclass values)
        if isinstance(out, tuple):
            results = out[0]
        elif isinstance(out, dict) and "overall" in out:
            results = out["overall"]
        else:
            results = out

        def g(r, k):  # field access for dict (0.x) OR dataclass/object (1.x)
            return r.get(k, 0) if isinstance(r, dict) else getattr(r, k, 0)

        print("\n" + "=" * 74)
        print("nervaluate — error-type breakdown (spans reconstructed; PAR is approx)")
        print("=" * 74)
        print(f"{'schema':10} {'COR':>6} {'INC':>6} {'PAR':>6} {'MIS':>6} {'SPU':>6} "
              f"{'P':>7} {'R':>7} {'F1':>7}")
        print("-" * 74)
        for schema in ("ent_type", "partial", "strict", "exact"):
            if schema not in results:
                continue
            r = results[schema]
            print(f"{schema:10} {g(r,'correct'):>6} {g(r,'incorrect'):>6} {g(r,'partial'):>6} "
                  f"{g(r,'missed'):>6} {g(r,'spurious'):>6} "
                  f"{g(r,'precision'):>7.3f} {g(r,'recall'):>7.3f} {g(r,'f1'):>7.3f}")
        print("  COR=correct  INC=wrong-label  PAR=partial-boundary  MIS=missed  SPU=spurious")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[nervaluate] failed ({type(exc).__name__}: {exc}) — skipping breakdown.")


def seqeval_report(texts, golds, preds) -> None:
    try:
        from seqeval.metrics import f1_score, precision_score, recall_score
    except Exception as exc:  # noqa: BLE001
        print(f"\n[seqeval] not available ({exc}) — pip install seqeval to enable.")
        return
    y_true, y_pred = [], []
    for t, g, p in zip(texts, golds, preds):
        y_true.append(bio_tags(t, reconstruct_spans(t, g)))
        y_pred.append(bio_tags(t, reconstruct_spans(t, p)))
    print("\n" + "=" * 74)
    print("seqeval — strict entity F1 over reconstructed BIO (whitespace tokens)")
    print("=" * 74)
    print(f"  precision={precision_score(y_true, y_pred):.4f}  "
          f"recall={recall_score(y_true, y_pred):.4f}  "
          f"f1={f1_score(y_true, y_pred):.4f}")


# ---------------------------------------------------------------------------
# Prediction via the Qwen backend (optional)
# ---------------------------------------------------------------------------
def predict_with_backend(args, texts: List[str]) -> List[Dict[str, List[str]]]:
    from config import PipelineConfig
    from evaluate import extract_labels_from_data
    from model_factory import load_qwen_backend

    cfg = PipelineConfig(run_id=args.run_id)
    if args.label_strategy:
        cfg.label_strategy = args.label_strategy
    if args.label_store_top_k:
        cfg.label_store_top_k = args.label_store_top_k
    if args.labels_csv:
        p = args.labels_csv
        cfg.labels_csv_path = p if os.path.isabs(p) else os.path.join(_REPO_ROOT, p)
    if args.qwen_adapter_dir:
        qad = args.qwen_adapter_dir
        cfg.qwen_adapter_dir = qad if os.path.isabs(qad) else os.path.join(_REPO_ROOT, qad)
    if args.no_descriptions:
        cfg.qwen_use_label_descriptions = False
    if args.constrained:
        cfg.qwen_constrained_decoding = True

    entity_types = extract_labels_from_data(args.gold_file)
    backend = load_qwen_backend(cfg)
    raw = backend.batch_extract_entities(
        texts, entity_types=entity_types, batch_size=args.batch_size,
    )
    backend.close()
    return [r.get("entities", {}) if isinstance(r, dict) else {} for r in raw]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Strict NER eval + error breakdown")
    ap.add_argument("--gold-file", required=True)
    ap.add_argument("--pred-file", default=None, help="Predictions JSONL aligned to gold")
    ap.add_argument("--max-samples", type=int, default=0, help="Eval at most N examples (0=all)")
    # backend-prediction mode
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--qwen-adapter-dir", default=None)
    ap.add_argument("--label-strategy", default=None)
    ap.add_argument("--label-store-top-k", type=int, default=None)
    ap.add_argument("--labels-csv", default=None)
    ap.add_argument("--no-descriptions", action="store_true")
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dump-pred", default=None, help="Save backend predictions here")
    args = ap.parse_args()

    gold_rows = load_jsonl(args.gold_file)
    if args.max_samples and len(gold_rows) > args.max_samples:
        gold_rows = gold_rows[: args.max_samples]
    texts = [r.get("input") or r.get("text", "") for r in gold_rows]
    golds = [_entities_of(r) for r in gold_rows]

    if args.pred_file:
        pred_rows = load_jsonl(args.pred_file)
        if len(pred_rows) < len(gold_rows):
            sys.exit(f"--pred-file has {len(pred_rows)} rows < gold {len(gold_rows)} — must align.")
        preds = [_entities_of(r) for r in pred_rows[: len(gold_rows)]]
    elif args.run_id:
        print(f"Running Qwen backend (run_id={args.run_id}) over {len(texts)} examples ...")
        preds = predict_with_backend(args, texts)
        if args.dump_pred:
            with open(args.dump_pred, "w", encoding="utf-8") as f:
                for t, p in zip(texts, preds):
                    f.write(json.dumps({"input": t, "entities": p}, ensure_ascii=False) + "\n")
            print(f"Predictions dumped to {args.dump_pred}")
    else:
        sys.exit("Provide --pred-file or --run-id.")

    # --- Strict set-based micro/macro (always) ---
    m = strict_set_metrics(golds, preds)
    print("\n" + "=" * 74)
    print(f"STRICT ENTITY-LEVEL (exact text+label)   —   {len(golds)} examples")
    print("=" * 74)
    print(f"  MICRO  P={m['micro_precision']:.4f}  R={m['micro_recall']:.4f}  F1={m['micro_f1']:.4f}")
    print(f"  MACRO  F1={m['macro_f1']:.4f}   (over {m['num_labels_in_gold']} labels present in gold)")
    print(f"  TP={m['tp']}  FP={m['fp']}  FN={m['fn']}")

    # --- nervaluate + seqeval (offset-reconstructed) ---
    tags = set()
    for g, p in zip(golds, preds):
        tags.update(k.upper() for k in g.keys())
        tags.update(k.upper() for k in p.keys())
    nervaluate_report(texts, golds, preds, tags)
    seqeval_report(texts, golds, preds)
    print()


if __name__ == "__main__":
    main()
