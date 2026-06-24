"""
evaluate.py - Multi-threshold Precision / Recall / F1 evaluation for GLiNER2.

Design decisions
----------------
- Gold entities are loaded from the JSONL "output.entities" field.
- Predicted entities come from GLiNER2.batch_extract_entities().
- Matching is EXACT SPAN (case-insensitive text + exact entity_type).
- A grid of thresholds is swept; the threshold that maximises micro-F1 is
  reported as the "best" threshold alongside per-entity-type breakdown.
- Negative examples (empty gold entities) are included — they correctly
  generate zero TP predictions.
- Results are serialised to JSON for later report generation.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result data structures
# ---------------------------------------------------------------------------

@dataclass
class TypeMetrics:
    """Precision / Recall / F1 for a single entity type."""
    entity_type: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class ThresholdResult:
    """All metrics for one threshold value."""
    threshold: float
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float = 0.0
    macro_f1: float = 0.0
    total_tp: int = 0
    total_fp: int = 0
    total_fn: int = 0
    per_type: List[TypeMetrics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold": self.threshold,
            "micro_precision": round(self.micro_precision, 4),
            "micro_recall": round(self.micro_recall, 4),
            "micro_f1": round(self.micro_f1, 4),
            "macro_f1": round(self.macro_f1, 4),
            "total_tp": self.total_tp,
            "total_fp": self.total_fp,
            "total_fn": self.total_fn,
            "per_type": [m.to_dict() for m in self.per_type],
        }


@dataclass
class EvaluationResult:
    """Complete evaluation output: all thresholds + best threshold summary."""
    phase: str                        # "phase1_baseline" or "phase3_finetuned"
    model_name: str
    data_path: str
    num_examples: int = 0
    inference_time_sec: float = 0.0
    thresholds_swept: List[float] = field(default_factory=list)
    all_threshold_results: List[ThresholdResult] = field(default_factory=list)
    best_threshold: float = 0.5
    best_result: Optional[ThresholdResult] = None

    @property
    def average_inference_time_ms(self) -> float:
        """Average inference time per example in milliseconds."""
        if self.num_examples > 0 and self.inference_time_sec > 0:
            return round(self.inference_time_sec / self.num_examples * 1000, 3)
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "model_name": self.model_name,
            "data_path": self.data_path,
            "num_examples": self.num_examples,
            "inference_time_sec": round(self.inference_time_sec, 3),
            "average_inference_time_ms": self.average_inference_time_ms,
            "thresholds_swept": self.thresholds_swept,
            "all_threshold_results": [r.to_dict() for r in self.all_threshold_results],
            "best_threshold": self.best_threshold,
            "best_result": self.best_result.to_dict() if self.best_result else None,
        }


# ---------------------------------------------------------------------------
# Gold data loading
# ---------------------------------------------------------------------------

def extract_labels_from_data(path: str) -> List[str]:
    """Scan a JSONL file and return sorted list of all unique entity types found."""
    labels: set = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                entities = raw.get("output", {}).get("entities", {})
                labels.update(k.upper() for k in entities.keys())
            except json.JSONDecodeError:
                continue
    return sorted(labels)


def extract_label_schema_from_data(path: str) -> Dict[str, str]:
    """Scan a JSONL file and return {LABEL_NAME: description} mapping.

    Reads entity_descriptions from each example. When a label appears multiple
    times, the first non-empty description wins.  Returns {} if no
    entity_descriptions field is present in the file.
    """
    schema: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                descs = raw.get("output", {}).get("entity_descriptions", {})
                for label, desc in descs.items():
                    key = label.upper()
                    if key not in schema and desc:
                        schema[key] = desc
            except json.JSONDecodeError:
                continue
    return schema


def load_gold_examples(path: str) -> List[Dict[str, Any]]:
    """Load JSONL evaluation set.

    Returns list of {"input": str, "gold_entities": Set[Tuple[str,str]]}
    where each tuple is (mention_lower, entity_type).
    """
    examples: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed line %d in %s: %s", lineno, path, exc)
                continue

            text: str = raw.get("input", "")
            entities: Dict[str, List[str]] = raw.get("output", {}).get("entities", {})

            gold_set: Set[Tuple[str, str]] = set()
            for etype, mentions in entities.items():
                for mention in mentions:
                    gold_set.add((mention.lower().strip(), etype.upper()))

            examples.append({"input": text, "gold_entities": gold_set})

    logger.info("Loaded %d gold examples from %s", len(examples), path)
    return examples


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def _extract_predictions_at_threshold(
    model: Any,
    texts: List[str],
    entity_types: List[str],
    threshold: float,
    batch_size: int,
) -> List[Set[Tuple[str, str]]]:
    """Run batch inference and return per-example predicted entity sets.

    NOTE: prefer _extract_predictions_with_scores + apply_threshold_to_scores
    to avoid running inference multiple times for each threshold sweep.
    """
    try:
        raw_preds = model.batch_extract_entities(
            texts,
            entity_types=entity_types,
            batch_size=batch_size,
            threshold=threshold,
        )
    except Exception as exc:
        logger.error("batch_extract_entities failed (threshold=%.2f): %s", threshold, exc)
        raise

    return _parse_raw_preds(raw_preds)


def _extract_predictions_with_scores(
    model: Any,
    texts: List[str],
    entity_types: List[str],
    batch_size: int,
) -> List[List[Tuple[str, str, float]]]:
    """Run inference ONCE with threshold=0.0 and return raw (mention, type, score) triples.

    This allows the caller to apply multiple thresholds post-hoc without
    running a separate forward pass for each threshold.
    """

    try:
        raw_preds = model.batch_extract_entities(
            texts,
            entity_types=entity_types,
            batch_size=batch_size,
            threshold=0.0,
            include_confidence=True,
        )
    except TypeError:
        # Fallback: model may not support include_confidence
        logger.warning(
            "include_confidence not supported — falling back to per-threshold inference"
        )
        return []
    except Exception as exc:
        logger.error("batch_extract_entities (scores) failed: %s", exc)
        raise

    result: List[List[Tuple[str, str, float]]] = []
    for pred_dict in raw_preds:
        triples: List[Tuple[str, str, float]] = []
        if isinstance(pred_dict, dict):
            entity_dict = pred_dict.get("entities", pred_dict)
            if not isinstance(entity_dict, dict):
                entity_dict = pred_dict
            for etype, mentions in entity_dict.items():
                if not isinstance(mentions, list):
                    continue
                for mention in mentions:
                    if isinstance(mention, dict):
                        text_val = mention.get("text", "")
                        score = float(mention.get("score", mention.get("confidence", 1.0)))
                        if text_val:
                            triples.append((text_val.lower().strip(), etype.upper(), score))
                    elif isinstance(mention, str):
                        triples.append((mention.lower().strip(), etype.upper(), 1.0))
        result.append(triples)
    return result


def _apply_threshold(
    scored_preds: List[List[Tuple[str, str, float]]],
    threshold: float,
) -> List[Set[Tuple[str, str]]]:
    """Filter scored predictions to only those meeting the threshold."""
    return [
        {(mention, etype) for mention, etype, score in triples if score >= threshold}
        for triples in scored_preds
    ]


def _parse_raw_preds(raw_preds: Any) -> List[Set[Tuple[str, str]]]:
    """Convert raw model output to a list of (mention, type) sets."""
    pred_sets: List[Set[Tuple[str, str]]] = []
    for pred_dict in raw_preds:
        pred_set: Set[Tuple[str, str]] = set()
        if isinstance(pred_dict, dict):
            entity_dict = pred_dict.get("entities", pred_dict)
            if not isinstance(entity_dict, dict):
                entity_dict = pred_dict
            for etype, mentions in entity_dict.items():
                if isinstance(mentions, list):
                    for mention in mentions:
                        if isinstance(mention, str):
                            pred_set.add((mention.lower().strip(), etype.upper()))
                        elif isinstance(mention, dict):
                            text_val = mention.get("text", "")
                            if text_val:
                                pred_set.add((text_val.lower().strip(), etype.upper()))
        pred_sets.append(pred_set)
    return pred_sets


# Keep old name as alias for backward compatibility
_extract_predictions = _extract_predictions_at_threshold


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _compute_threshold_metrics(
    gold_sets: List[Set[Tuple[str, str]]],
    pred_sets: List[Set[Tuple[str, str]]],
    threshold: float,
    entity_types: List[str],
) -> ThresholdResult:
    """Compute micro + macro F1 and per-type breakdown for one threshold."""

    type_metrics: Dict[str, TypeMetrics] = {
        etype: TypeMetrics(entity_type=etype) for etype in entity_types
    }

    total_tp = total_fp = total_fn = 0

    for gold, pred in zip(gold_sets, pred_sets):
        tp_pairs = gold & pred
        fp_pairs = pred - gold
        fn_pairs = gold - pred

        total_tp += len(tp_pairs)
        total_fp += len(fp_pairs)
        total_fn += len(fn_pairs)

        for mention, etype in tp_pairs:
            if etype in type_metrics:
                type_metrics[etype].tp += 1

        for mention, etype in fp_pairs:
            if etype in type_metrics:
                type_metrics[etype].fp += 1

        for mention, etype in fn_pairs:
            if etype in type_metrics:
                type_metrics[etype].fn += 1

    # Micro metrics
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    # Macro F1 (only over types that have at least one gold entity)
    active_types = [m for m in type_metrics.values() if (m.tp + m.fn) > 0]
    macro_f1 = (
        sum(m.f1 for m in active_types) / len(active_types)
        if active_types else 0.0
    )

    return ThresholdResult(
        threshold=threshold,
        micro_precision=round(micro_p, 4),
        micro_recall=round(micro_r, 4),
        micro_f1=round(micro_f1, 4),
        macro_f1=round(macro_f1, 4),
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
        per_type=list(type_metrics.values()),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(
    model: Any,
    data_path: str,
    entity_types: List[str],
    thresholds: List[float],
    batch_size: int,
    phase: str,
    model_name: str,
    schema: Optional[Dict[str, str]] = None,
) -> EvaluationResult:
    """Run multi-threshold evaluation.

    Parameters
    ----------
    model       : loaded GLiNER2 instance
    data_path   : path to gold JSONL file
    entity_types: list of label name strings (used for scoring)
    thresholds  : list of threshold floats to sweep
    batch_size  : inference batch size
    phase       : label for this evaluation run ("phase1_baseline" etc.)
    model_name  : string identifier for the model (for report)
    schema      : optional {label_name: description} — when provided the model
                  receives the description strings for inference (matching the
                  training signal) and predictions are remapped back to label
                  names before scoring.  Required when the model was trained
                  with description-conditioned entity types.

    Returns
    -------
    EvaluationResult with all_threshold_results populated and best_threshold set.
    """
    gold_examples = load_gold_examples(data_path)
    texts = [ex["input"] for ex in gold_examples]
    gold_sets = [ex["gold_entities"] for ex in gold_examples]

    # Build inference types and reverse-map when schema is provided.
    # The model was trained to respond to description strings, not bare label names.
    if schema:
        inference_types = list(schema.values())
        desc_to_label = {desc: lbl for lbl, desc in schema.items()}
        logger.info(
            "[%s] schema mode: passing %d descriptions to model, will remap to label names.",
            phase, len(inference_types),
        )
    else:
        inference_types = entity_types
        desc_to_label = None

    result = EvaluationResult(
        phase=phase,
        model_name=model_name,
        data_path=data_path,
        num_examples=len(gold_examples),
        thresholds_swept=list(thresholds),
    )

    # Attempt single-pass inference with confidence scores, then apply thresholds post-hoc.
    # This is much faster than running a separate forward pass per threshold.
    logger.info("[%s] Running single-pass inference (include_confidence=True) ...", phase)
    _t0 = time.perf_counter()
    scored_preds = _extract_predictions_with_scores(model, texts, inference_types, batch_size)

    if scored_preds:
        # Remap description keys → label names so scoring uses canonical names.
        if desc_to_label:
            scored_preds = [
                [(mention, desc_to_label.get(etype, etype), score)
                 for mention, etype, score in triples]
                for triples in scored_preds
            ]
        result.inference_time_sec = time.perf_counter() - _t0
        logger.info("[%s] Single-pass succeeded — applying %d thresholds post-hoc.", phase, len(thresholds))
        for thresh in thresholds:
            pred_sets = _apply_threshold(scored_preds, thresh)
            metrics = _compute_threshold_metrics(gold_sets, pred_sets, thresh, entity_types)
            result.all_threshold_results.append(metrics)
            logger.info(
                "[%s] threshold=%.2f  P=%.3f  R=%.3f  micro-F1=%.3f  macro-F1=%.3f",
                phase, thresh,
                metrics.micro_precision, metrics.micro_recall,
                metrics.micro_f1, metrics.macro_f1,
            )
    else:
        # Fallback: run inference separately for each threshold
        logger.info("[%s] Falling back to per-threshold inference (%d passes).", phase, len(thresholds))
        for thresh in thresholds:
            logger.info("[%s] Running inference at threshold=%.2f ...", phase, thresh)
            _t1 = time.perf_counter()
            pred_sets = _extract_predictions_at_threshold(
                model, texts, inference_types, thresh, batch_size
            )
            # Remap description keys → label names in fallback path too.
            if desc_to_label:
                pred_sets = [
                    {(mention, desc_to_label.get(etype, etype)) for mention, etype in pset}
                    for pset in pred_sets
                ]
            result.inference_time_sec += time.perf_counter() - _t1
            metrics = _compute_threshold_metrics(gold_sets, pred_sets, thresh, entity_types)
            result.all_threshold_results.append(metrics)
            logger.info(
                "[%s] threshold=%.2f  P=%.3f  R=%.3f  micro-F1=%.3f  macro-F1=%.3f",
                phase, thresh,
                metrics.micro_precision, metrics.micro_recall,
                metrics.micro_f1, metrics.macro_f1,
            )

    # Select best threshold by micro-F1
    best = max(result.all_threshold_results, key=lambda r: r.micro_f1)
    result.best_threshold = best.threshold
    result.best_result = best

    logger.info(
        "[%s] Best threshold=%.2f  micro-F1=%.3f  macro-F1=%.3f",
        phase, best.threshold, best.micro_f1, best.macro_f1,
    )

    return result


def save_results(result: EvaluationResult, output_path: str) -> None:
    """Serialise EvaluationResult to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
    logger.info("Evaluation results saved to %s", output_path)


def load_results(path: str) -> Dict[str, Any]:
    """Load a previously saved EvaluationResult dict from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_evaluation_summary(result: EvaluationResult) -> None:
    """Print a human-readable evaluation table to stdout."""
    print("\n" + "=" * 70)
    print(f"EVALUATION SUMMARY  [{result.phase}]")
    print(f"Model : {result.model_name}")
    print(f"Data  : {result.data_path}  ({result.num_examples} examples)")
    print("=" * 70)
    print(f"{'Threshold':>10} {'micro-P':>8} {'micro-R':>8} {'micro-F1':>9} {'macro-F1':>9}")
    print("-" * 50)
    for r in result.all_threshold_results:
        marker = " ◄ best" if r.threshold == result.best_threshold else ""
        print(
            f"{r.threshold:>10.2f} {r.micro_precision:>8.3f} {r.micro_recall:>8.3f} "
            f"{r.micro_f1:>9.3f} {r.macro_f1:>9.3f}{marker}"
        )
    print("=" * 70)

    if result.best_result:
        print(f"\nPer-entity-type breakdown at threshold={result.best_threshold:.2f}:")
        print(f"{'Type':20} {'TP':>5} {'FP':>5} {'FN':>5} {'P':>7} {'R':>7} {'F1':>7}")
        print("-" * 60)
        for m in sorted(result.best_result.per_type, key=lambda x: -x.f1):
            print(
                f"{m.entity_type:20} {m.tp:>5} {m.fp:>5} {m.fn:>5} "
                f"{m.precision:>7.3f} {m.recall:>7.3f} {m.f1:>7.3f}"
            )
    print("=" * 70 + "\n")
