#!/usr/bin/env python3
"""
Evaluate urchade/gliner_multi-v2.1 (zero-shot) on the open-label NER test set
and compare with open_cross_rich_v3 (fine-tuned Qwen2.5-1.5B, F1=0.7701).

Usage:
    python scripts/eval_gliner_baseline.py
    python scripts/eval_gliner_baseline.py --max-samples 1000
    python scripts/eval_gliner_baseline.py --test-file data/test/test_final_15_rich_desc.jsonl
    python scripts/eval_gliner_baseline.py --train-file data/train/train_final_85_rich_desc.jsonl --max-samples 2000
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).parent.parent
QWEN_RUN = REPO_ROOT / "output" / "runs" / "open_cross_rich_v3"
LABELS_JSON = QWEN_RUN / "qwen_label_descriptions.json"

QWEN_BASELINE = {
    "model": "Qwen2.5-1.5B-Instruct (fine-tuned, open_cross_rich_v3)",
    "n_samples": 55397,
    "precision": 0.8147,
    "recall": 0.7302,
    "f1": 0.7701,
    "threshold": 0.0,
}


def load_labels(labels_json: Path) -> List[str]:
    with open(labels_json, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return list(data.keys())
    return list(data)


def load_data(jsonl_path: Path, max_samples: Optional[int]) -> List[dict]:
    records = []
    skipped = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # A few records in the data are malformed (missing/empty "input").
            # Skip them here so downstream r["input"] can't KeyError, mirroring
            # the training loader which drops empty-text records.
            if not isinstance(rec.get("input"), str) or not rec["input"].strip():
                skipped += 1
                continue
            records.append(rec)
    if skipped:
        print(f"  [load_data] skipped {skipped} record(s) with missing/empty 'input'", file=sys.stderr)
    return records


def extract_gold(record: dict) -> Set[Tuple[str, str]]:
    """Return set of (mention_lower, LABEL_UPPER) tuples from a gold record."""
    gold: Set[Tuple[str, str]] = set()
    entities = record.get("output", {}).get("entities", {})
    for label, mentions in entities.items():
        for mention in mentions:
            if isinstance(mention, str) and mention.strip():
                gold.add((mention.lower().strip(), label.upper()))
    return gold


def compute_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def eval_at_threshold(
    all_preds: List[List[dict]],
    all_gold: List[Set[Tuple[str, str]]],
    threshold: float,
) -> Dict[str, float]:
    tp = fp = fn = 0
    for spans, gold in zip(all_preds, all_gold):
        pred_set: Set[Tuple[str, str]] = set()
        for span in spans:
            if span.get("score", 1.0) >= threshold:
                pred_set.add((span["text"].lower().strip(), span["label"].upper()))
        tp += len(pred_set & gold)
        fp += len(pred_set - gold)
        fn += len(gold - pred_set)
    return compute_prf(tp, fp, fn)


def run_gliner(
    model,
    texts: List[str],
    labels: List[str],
    batch_size: int,
) -> List[List[dict]]:
    """Run GLiNER on all texts in chunks, return raw scored spans per example."""
    all_results: List[List[dict]] = []
    total = len(texts)
    n_batches = (total + batch_size - 1) // batch_size
    t0 = time.time()

    for i in range(0, total, batch_size):
        chunk = texts[i : i + batch_size]
        # GLiNER threshold=0.0 -> return ALL spans with their scores
        preds = model.inference(chunk, labels, threshold=0.0, batch_size=len(chunk))
        all_results.extend(preds)
        done = min(i + batch_size, total)
        elapsed = time.time() - t0
        ms_each = 1000 * elapsed / done
        n_done = (i // batch_size) + 1
        print(
            f"\r  [{done}/{total}] batch {n_done}/{n_batches}  {ms_each:.1f} ms/ex  elapsed {elapsed:.0f}s",
            end="",
            flush=True,
        )

    print(flush=True)
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="GLiNER zero-shot baseline vs. fine-tuned Qwen on open NER labels"
    )
    parser.add_argument(
        "--test-file",
        default=str(REPO_ROOT / "data" / "test" / "test_final_15_rich_desc.jsonl"),
        help="JSONL file to evaluate on (default: test_final_15_rich_desc.jsonl)",
    )
    parser.add_argument(
        "--train-file",
        default=None,
        help="Optional: also evaluate on a sample of the train set",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of examples (default: all). Use e.g. 500 for a quick check.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default 16; use 8 for CPU)")
    parser.add_argument(
        "--model",
        default="urchade/gliner_multi-v2.1",
        help="HuggingFace model ID OR local path to a fine-tuned GLiNER model directory",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Where to write JSON results (default: output/gliner_<model-slug>_results.json)",
    )
    args = parser.parse_args()

    # Auto-generate output path from model slug
    if args.output is None:
        model_slug = Path(args.model).name.replace("/", "_").replace(" ", "_")
        args.output = str(REPO_ROOT / "output" / f"gliner_{model_slug}_results.json")

    # ── Labels ────────────────────────────────────────────────────────────────
    if not LABELS_JSON.exists():
        print(f"[ERROR] Labels file not found: {LABELS_JSON}", file=sys.stderr)
        sys.exit(1)
    labels = load_labels(LABELS_JSON)
    print(f"Labels ({len(labels)}): {labels}")

    # ── Load GLiNER ───────────────────────────────────────────────────────────
    try:
        from gliner import GLiNER
    except ImportError:
        print("[ERROR] gliner package not installed. Run: pip install gliner", file=sys.stderr)
        sys.exit(1)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Support both HuggingFace model IDs and local checkpoint directories.
    model_path = args.model
    if Path(model_path).exists():
        model_path = str(Path(model_path).resolve())
    print(f"\nLoading GLiNER: {model_path} (device={device}) ...")
    model = GLiNER.from_pretrained(model_path)
    model = model.to(device)
    print(f"Model on device: {device}")

    results_out = {}

    # ── Evaluate on requested files ───────────────────────────────────────────
    for tag, file_path in [("test", args.test_file), ("train_sample", args.train_file)]:
        if file_path is None:
            continue
        path = Path(file_path)
        if not path.exists():
            print(f"[WARN] File not found, skipping: {path}", file=sys.stderr)
            continue

        print(f"\n{'='*64}")
        print(f"  Evaluating on: {path.name}")
        print(f"{'='*64}")

        records = load_data(path, args.max_samples)
        print(f"  Loaded {len(records)} examples")

        texts = [r["input"] for r in records]
        all_gold = [extract_gold(r) for r in records]
        gold_count = sum(len(g) for g in all_gold)
        print(f"  Gold entities: {gold_count}")

        print(f"\n  Running GLiNER inference (batch_size={args.batch_size}) ...")
        t_start = time.time()
        all_preds = run_gliner(model, texts, labels, args.batch_size)
        t_total = time.time() - t_start
        ms_per = 1000 * t_total / len(texts) if texts else 0
        print(f"  Inference: {t_total:.1f}s  ({ms_per:.1f} ms/example)")

        # Count raw pred spans (at threshold=0)
        raw_spans = sum(len(p) for p in all_preds)
        print(f"  Raw predicted spans (threshold=0.0): {raw_spans}")

        # Sweep thresholds
        print(f"\n  {'Thresh':>7} {'P':>8} {'R':>8} {'F1':>8} {'TP':>8} {'FP':>8} {'FN':>8}")
        print(f"  {'-'*55}")

        best_f1 = -1.0
        best_thresh = None
        best_m: Optional[Dict] = None
        thresh_results = {}

        for thresh in args.thresholds:
            m = eval_at_threshold(all_preds, all_gold, thresh)
            thresh_results[thresh] = m
            marker = ""
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thresh = thresh
                best_m = m
                marker = " << best"
            print(
                f"  {thresh:>7.2f} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}"
                f"  {m['tp']:>7} {m['fp']:>7} {m['fn']:>7}{marker}"
            )

        model_label = f"GLiNER ({Path(args.model).name}, thresh={best_thresh})"
        print(f"\n  {model_label:<44}:  P={best_m['precision']:.4f}  R={best_m['recall']:.4f}  F1={best_m['f1']:.4f}")
        if tag == "test":
            ref = QWEN_BASELINE
            zero_shot = {"precision": 0.4243, "recall": 0.2281, "f1": 0.2967}
            delta_qwen = best_m["f1"] - ref["f1"]
            delta_zero = best_m["f1"] - zero_shot["f1"]
            sign_q = "+" if delta_qwen >= 0 else ""
            sign_z = "+" if delta_zero >= 0 else ""
            print(f"  GLiNER zero-shot (thresh=0.80, 500 samples)  :  P={zero_shot['precision']:.4f}  R={zero_shot['recall']:.4f}  F1={zero_shot['f1']:.4f}")
            print(f"  Qwen2.5-1.5B fine-tuned (open_cross_rich_v3):  P={ref['precision']:.4f}  R={ref['recall']:.4f}  F1={ref['f1']:.4f}")
            print(f"  Delta vs zero-shot GLiNER                    :  F1 {sign_z}{delta_zero:.4f}")
            print(f"  Delta vs Qwen fine-tuned                     :  F1 {sign_q}{delta_qwen:.4f}")

        results_out[tag] = {
            "file": str(path),
            "n_samples": len(records),
            "gold_entities": gold_count,
            "inference_time_s": round(t_total, 2),
            "ms_per_example": round(ms_per, 2),
            "raw_predicted_spans": raw_spans,
            "threshold_results": {str(k): v for k, v in thresh_results.items()},
            "best_threshold": best_thresh,
            "best_metrics": best_m,
        }

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "gliner_model": args.model,
        "labels": labels,
        "qwen_baseline_open_cross_rich_v3": QWEN_BASELINE,
        "results": results_out,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved: {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
