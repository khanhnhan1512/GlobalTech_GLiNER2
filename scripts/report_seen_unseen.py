#!/usr/bin/env python3
"""Split an evaluation's per-type metrics into SEEN vs UNSEEN label groups.

The Qwen pipeline already writes per-type tp/fp/fn into its results JSON
(phase_qwen_results.json), so measuring the unseen-label benchmark needs NO
change to the evaluation code - we just re-aggregate those counts into the two
groups defined by scripts/make_unseen_split.py.

    SEEN   -> labels the model was trained on. Watch for regression.
    UNSEEN -> labels held out of training entirely. This is the number that
              answers "did the model's knowledge actually generalize?".

Micro metrics are computed by SUMMING tp/fp/fn within each group (not by
averaging per-type F1), so they are directly comparable to the overall micro-F1.
Macro is the unweighted mean of per-type F1 inside the group.

Usage
-----
    python scripts/report_seen_unseen.py \
        --results output/runs/<run_id>/phase_qwen_results.json \
        --labels  data/train/unseen_labels.json

    # compare several ablation runs side by side
    python scripts/report_seen_unseen.py --labels data/train/unseen_labels.json \
        --results output/runs/E0/phase_qwen_results.json \
                  output/runs/E1/phase_qwen_results.json \
        --csv output/seen_unseen_comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def pick_threshold_block(data: dict, threshold: Optional[float]) -> dict:
    """Return the threshold result block to report on.

    Prefers the run's own best_threshold; --threshold overrides it.
    """
    blocks = data.get("all_threshold_results") or []
    if not blocks:
        raise SystemExit("No 'all_threshold_results' in results JSON.")
    if threshold is not None:
        for b in blocks:
            if abs(float(b.get("threshold", -1)) - threshold) < 1e-9:
                return b
        raise SystemExit(f"Threshold {threshold} not found. Available: "
                         f"{[b.get('threshold') for b in blocks]}")
    best = data.get("best_threshold")
    if best is not None:
        for b in blocks:
            if abs(float(b.get("threshold", -1)) - float(best)) < 1e-9:
                return b
    # fall back to the highest micro_f1
    return max(blocks, key=lambda b: b.get("micro_f1", 0.0))


def group_metrics(per_type: List[dict], group: set) -> dict:
    tp = fp = fn = 0
    f1s = []
    covered = []
    for m in per_type:
        lab = str(m.get("entity_type", "")).upper()
        if lab not in group:
            continue
        tp += int(m.get("tp", 0))
        fp += int(m.get("fp", 0))
        fn += int(m.get("fn", 0))
        f1s.append(float(m.get("f1", 0.0)))
        covered.append(lab)
    p, r, f = prf(tp, fp, fn)
    return {
        "n_labels": len(covered),
        "micro_precision": round(p, 4),
        "micro_recall": round(r, 4),
        "micro_f1": round(f, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "support": tp + fn,
        "labels": sorted(covered),
    }


def analyse(results_path: Path, unseen: set, seen: set, threshold: Optional[float]) -> dict:
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    block = pick_threshold_block(data, threshold)
    per_type = block.get("per_type") or []
    if not per_type:
        raise SystemExit(f"No 'per_type' metrics in {results_path} - was this run "
                         "evaluated with the Qwen pipeline evaluator?")
    return {
        "run": results_path.parent.name or results_path.stem,
        "results_file": str(results_path),
        "threshold": block.get("threshold"),
        "overall_micro_f1": block.get("micro_f1"),
        "overall_macro_f1": block.get("macro_f1"),
        "SEEN": group_metrics(per_type, seen),
        "UNSEEN": group_metrics(per_type, unseen),
    }


def print_report(rows: List[dict]) -> None:
    for r in rows:
        print(f"\n{'='*76}")
        print(f"  RUN: {r['run']}   (threshold={r['threshold']})")
        print(f"{'='*76}")
        print(f"  Overall  micro-F1={r['overall_micro_f1']}  macro-F1={r['overall_macro_f1']}")
        print(f"  {'-'*72}")
        print(f"  {'group':<8} {'#lab':>5} {'support':>9} {'P':>8} {'R':>8} {'micro-F1':>9} {'macro-F1':>9}")
        for g in ("SEEN", "UNSEEN"):
            m = r[g]
            print(f"  {g:<8} {m['n_labels']:>5} {m['support']:>9,} "
                  f"{m['micro_precision']:>8.4f} {m['micro_recall']:>8.4f} "
                  f"{m['micro_f1']:>9.4f} {m['macro_f1']:>9.4f}")
        if not r["UNSEEN"]["n_labels"]:
            print("\n  [WARN] No UNSEEN labels found in per_type - check that the eval used")
            print("         the FULL label set (not the BERT retriever, which only knows SEEN).")
        elif r["UNSEEN"]["micro_recall"] == 0.0:
            print("\n  [WARN] UNSEEN recall is exactly 0. Almost always means the unseen labels")
            print("         never reached the prompt -> evaluate with the full label set.")

    if len(rows) > 1:
        base = rows[0]
        print(f"\n{'='*76}")
        print(f"  DELTA vs {base['run']}")
        print(f"{'='*76}")
        print(f"  {'run':<28} {'SEEN F1':>10} {'d':>8} {'UNSEEN F1':>11} {'d':>8}")
        for r in rows:
            ds = r["SEEN"]["micro_f1"] - base["SEEN"]["micro_f1"]
            du = r["UNSEEN"]["micro_f1"] - base["UNSEEN"]["micro_f1"]
            print(f"  {r['run']:<28} {r['SEEN']['micro_f1']:>10.4f} {ds:>+8.4f} "
                  f"{r['UNSEEN']['micro_f1']:>11.4f} {du:>+8.4f}")
        print("\n  Read UNSEEN F1 as the knowledge-generalization signal; SEEN F1 as the")
        print("  regression guard. A technique that lifts UNSEEN while holding SEEN wins.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate per-type eval metrics into SEEN / UNSEEN groups.")
    ap.add_argument("--results", nargs="+", required=True,
                    help="One or more phase_qwen_results.json files (first = baseline for deltas).")
    ap.add_argument("--labels", required=True, help="unseen_labels.json from make_unseen_split.py")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Report this threshold instead of each run's best.")
    ap.add_argument("--csv", default=None, help="Optional CSV output path.")
    args = ap.parse_args()

    def _resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else REPO_ROOT / q

    lab_path = _resolve(args.labels)
    if not lab_path.exists():
        print(f"[ERROR] Not found: {lab_path}", file=sys.stderr)
        sys.exit(1)
    with open(lab_path, encoding="utf-8") as f:
        spec = json.load(f)
    unseen = {s.upper() for s in spec.get("unseen_labels", [])}
    seen = {s.upper() for s in spec.get("seen_labels", [])}
    if not unseen:
        print("[ERROR] unseen_labels is empty.", file=sys.stderr)
        sys.exit(1)
    print(f"UNSEEN labels ({len(unseen)}): {sorted(unseen)}")
    print(f"SEEN labels   ({len(seen)})")

    rows = []
    for rp in args.results:
        p = _resolve(rp)
        if not p.exists():
            print(f"[WARN] Skipping missing results file: {p}", file=sys.stderr)
            continue
        rows.append(analyse(p, unseen, seen, args.threshold))
    if not rows:
        print("[ERROR] No results files could be read.", file=sys.stderr)
        sys.exit(1)

    print_report(rows)

    if args.csv:
        out = _resolve(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "threshold", "group", "n_labels", "support",
                        "micro_precision", "micro_recall", "micro_f1", "macro_f1",
                        "tp", "fp", "fn"])
            for r in rows:
                for g in ("SEEN", "UNSEEN"):
                    m = r[g]
                    w.writerow([r["run"], r["threshold"], g, m["n_labels"], m["support"],
                                m["micro_precision"], m["micro_recall"], m["micro_f1"],
                                m["macro_f1"], m["tp"], m["fp"], m["fn"]])
        print(f"\nCSV -> {out}")


if __name__ == "__main__":
    main()
