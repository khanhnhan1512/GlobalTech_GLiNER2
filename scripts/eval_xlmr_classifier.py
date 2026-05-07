"""
Evaluate XLM-RoBERTa BertLabelClassifier on test_openlabels_4k.jsonl.

Two modes:
  --mode sanity   : 500 random samples (fast, ~2-5 min)
  --mode full     : all 31645 test samples (~15-30 min)

Metrics reported:
  Recall@K  : fraction of gold labels captured in top-K predictions
  Precision@K : fraction of top-K predictions that are gold labels
  F1@K      : harmonic mean of Recall@K and Precision@K

Usage:
  python scripts/eval_xlmr_classifier.py --mode sanity
  python scripts/eval_xlmr_classifier.py --mode full
  python scripts/eval_xlmr_classifier.py --mode sanity --top-k 20
"""

import argparse
import json
import logging
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

TEST_PATH = "data/test/test_open_1k.jsonl"
CLASSIFIER_DIR = "output/runs/xlmr_bert_1k_v1"


def load_test_examples(path, n=None, seed=42):
    """Load test examples as (text, gold_label_set) pairs."""
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("input") or obj.get("text", "")
            if not text:
                continue
            out = obj.get("output", {})
            ents = out.get("entities", {}) if isinstance(out, dict) else {}
            gold: set = set()
            if isinstance(ents, dict):
                for label in ents:
                    gold.add(label.upper())
            elif isinstance(ents, list):
                for e in ents:
                    lbl = e.get("label", "")
                    if lbl:
                        gold.add(lbl.upper())
            if gold:
                examples.append((text, gold))

    if n is not None and n < len(examples):
        rng = random.Random(seed)
        examples = rng.sample(examples, n)
        logger.info("Sampled %d / total examples from %s", n, path)
    else:
        logger.info("Loaded %d examples from %s", len(examples), path)

    return examples


def compute_metrics(examples, classifier, top_k):
    """Run classifier on examples and compute Recall/Precision/F1 @K."""
    texts = [t for t, _ in examples]
    gold_sets = [g for _, g in examples]

    t0 = time.time()
    all_preds = classifier.retrieve_batch(texts, top_k=top_k)
    elapsed = time.time() - t0

    recall_sum = 0.0
    precision_sum = 0.0
    zero_gold = 0

    per_k_recall = {k: 0.0 for k in [5, 10, 15, 20, 30] if k <= top_k}

    for pred_labels, gold_labels in zip(all_preds, gold_sets):
        if not gold_labels:
            zero_gold += 1
            continue
        pred_set = set(p.upper() for p in pred_labels)
        gold_set = gold_labels
        hits = len(pred_set & gold_set)
        recall_sum += hits / len(gold_set)
        precision_sum += hits / len(pred_set) if pred_set else 0.0

        # Recall at each sub-K
        for k in per_k_recall:
            pred_at_k = set(p.upper() for p in pred_labels[:k])
            per_k_recall[k] += len(pred_at_k & gold_set) / len(gold_set)

    n = len(examples) - zero_gold
    recall = recall_sum / n if n else 0.0
    precision = precision_sum / n if n else 0.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0

    return {
        "n_examples": len(examples),
        "n_evaluated": n,
        "top_k": top_k,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "recall_at_k": {k: v / n if n else 0.0 for k, v in per_k_recall.items()},
        "elapsed_sec": elapsed,
        "throughput_per_sec": len(examples) / elapsed if elapsed > 0 else 0,
    }


def print_report(metrics, mode, classifier):
    top_k = metrics["top_k"]
    print()
    print("=" * 60)
    print(f"EVAL REPORT  [{mode.upper()} mode]")
    print("=" * 60)
    print(f"  Classifier : {classifier}")
    print(f"  Examples   : {metrics['n_evaluated']} evaluated")
    print(f"  Top-K      : {top_k}")
    print()
    print(f"  Recall@{top_k:<4} : {metrics['recall']:.4f}  ({metrics['recall']*100:.2f}%)")
    print(f"  Precision@{top_k:<2} : {metrics['precision']:.4f}  ({metrics['precision']*100:.2f}%)")
    print(f"  F1@{top_k:<7} : {metrics['f1']:.4f}  ({metrics['f1']*100:.2f}%)")
    print()
    print("  Recall breakdown:")
    for k, v in sorted(metrics["recall_at_k"].items()):
        print(f"    @{k:<4}: {v:.4f}  ({v*100:.2f}%)")
    print()
    print(f"  Elapsed    : {metrics['elapsed_sec']:.1f}s")
    print(f"  Throughput : {metrics['throughput_per_sec']:.1f} examples/sec")
    print("=" * 60)
    print()


def show_examples(examples, classifier, top_k, n=10, seed=42):
    """Print N random examples with predicted vs gold labels."""
    import sys
    out = sys.stdout if sys.stdout.encoding and sys.stdout.encoding.lower() in ("utf-8", "utf-8-sig") else None

    def safe_print(s):
        if out:
            print(s)
        else:
            print(s.encode("utf-8", errors="replace").decode("ascii", errors="replace"))

    rng = random.Random(seed)
    sample = rng.sample(examples, min(n, len(examples)))
    texts = [t for t, _ in sample]
    preds_list = classifier.retrieve_batch(texts, top_k=top_k)

    safe_print(f"\n--- {n} SAMPLE PREDICTIONS (top_k={top_k}) ---")
    for i, ((text, gold), preds) in enumerate(zip(sample, preds_list)):
        pred_set = set(p.upper() for p in preds)
        gold_set = gold
        hits = pred_set & gold_set
        misses = gold_set - pred_set
        recall_i = len(hits) / len(gold_set) if gold_set else 0.0
        # ASCII-safe text preview
        text_preview = text[:100].encode("ascii", errors="replace").decode("ascii")
        safe_print(f"\n[{i+1}] text({len(text)} chars): {text_preview}...")
        safe_print(f"     gold  ({len(gold_set)}): {sorted(gold_set)}")
        safe_print(f"     hits  ({len(hits)}): {sorted(hits)}")
        safe_print(f"     miss  ({len(misses)}): {sorted(misses)}")
        safe_print(f"     recall: {recall_i:.2f}")
    safe_print("")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sanity", "full"], default="sanity")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--sanity-n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-examples", type=int, default=10,
                        help="Number of example predictions to print")
    args = parser.parse_args()

    from bert_label_classifier import BertLabelClassifier

    if not BertLabelClassifier.exists(CLASSIFIER_DIR):
        logger.error(
            "No classifier found at %s. Run train_xlmr_classifier.py first.", CLASSIFIER_DIR
        )
        sys.exit(1)

    logger.info("Loading classifier from %s ...", CLASSIFIER_DIR)
    classifier = BertLabelClassifier.load(CLASSIFIER_DIR)
    logger.info("Classifier loaded: %s", classifier)

    n_samples = args.sanity_n if args.mode == "sanity" else None
    logger.info("Loading test examples (mode=%s, n=%s) ...", args.mode, n_samples)
    examples = load_test_examples(TEST_PATH, n=n_samples, seed=args.seed)

    logger.info("Running inference (top_k=%d) ...", args.top_k)
    metrics = compute_metrics(examples, classifier, top_k=args.top_k)
    print_report(metrics, args.mode, classifier)

    if args.show_examples > 0:
        show_examples(examples, classifier, top_k=args.top_k,
                      n=args.show_examples, seed=args.seed)

    # Save results
    result_path = os.path.join(
        CLASSIFIER_DIR,
        f"eval_{args.mode}_k{args.top_k}.json"
    )
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to %s", result_path)


if __name__ == "__main__":
    main()
