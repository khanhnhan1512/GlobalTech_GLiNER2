"""
run_pipeline.py - BERT→Qwen NER pipeline orchestration.

Pipeline flow (default):
  Phase 2  : Data normalisation + merge + train/val split
  Phase B  : BERT label classifier training (or FAISS/frequency store)
  Phase Q1 : Qwen SFT fine-tuning (QLoRA)
  Phase Q2 : Qwen evaluation on test set → JSON + CSV results

Usage
-----
  # Full pipeline
  python run_pipeline.py --qwen-only --run-id my_run

  # Evaluate existing adapter only
  python run_pipeline.py --qwen-eval-only --run-id my_run

  # LLM comparison via OpenRouter
  python run_pipeline.py --llm-only

  # Generate comparison report from multiple result JSONs
  python run_pipeline.py --compare path1.json path2.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))

if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# ---------------------------------------------------------------------------
# Logging — console + file (main.log at project root)
# ---------------------------------------------------------------------------

_LOG_FILE = os.path.join(_PROJECT_ROOT, "main.log")
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
_LOG_DATEFMT = "%H:%M:%S"

_root_logger = logging.getLogger()
_root_logger.setLevel(logging.INFO)

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
_root_logger.addHandler(_console_handler)

_file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
_root_logger.addHandler(_file_handler)

logger = logging.getLogger("run_pipeline")

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------

from config import PipelineConfig, CANONICAL_LABELS, STANDARD_DESCRIPTIONS  # noqa: E402
from evaluate import extract_labels_from_data, extract_label_schema_from_data  # noqa: E402
from data_normalize import normalise_and_merge, split_train_val, print_normalise_report  # noqa: E402
from evaluate import evaluate, save_results, load_results, print_evaluation_summary  # noqa: E402
from model_factory import load_qwen_backend, load_llm_backend  # noqa: E402


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

class _Timer:
    def __init__(self, name: str) -> None:
        self.name = name
        self._start: float = 0.0

    def __enter__(self) -> "_Timer":
        self._start = time.perf_counter()
        logger.info(">>> Starting: %s", self.name)
        return self

    def __exit__(self, *_) -> None:
        elapsed = time.perf_counter() - self._start
        logger.info("<<< Finished: %s  (%.1fs)", self.name, elapsed)


# ---------------------------------------------------------------------------
# Phase runners
# ---------------------------------------------------------------------------

def run_phase2(cfg: PipelineConfig):
    """Phase 2 — Data normalisation and merging."""
    with _Timer("Phase 2: Data Normalisation + Merge"):
        norm_result = normalise_and_merge(cfg)
        print_normalise_report(norm_result)
        train_split_path, val_split_path = split_train_val(
            merged_path=cfg.merged_train_path,
            val_ratio=cfg.val_ratio,
            random_seed=cfg.random_seed,
        )
    return norm_result, train_split_path, val_split_path


def run_build_label_store(cfg: PipelineConfig) -> Optional[object]:
    """Build (or load cached) label selector.

    strategy='bert'      : XLM-RoBERTa multi-label classifier (best, ~85-90% recall@15)
    strategy='frequency' : static top-K most frequent training labels (~80% recall@100)
    strategy='faiss'     : per-text FAISS semantic retrieval (~5% recall@20)
    """
    from label_store import LabelVectorStore, FrequencyLabelSelector

    if cfg.label_strategy == "frequency":
        if FrequencyLabelSelector.exists(cfg.run_dir):
            logger.info("Frequency label selector already exists — skipping build.")
            return FrequencyLabelSelector.load(cfg.run_dir)

        train_src = (
            cfg.merged_train_path
            if os.path.exists(cfg.merged_train_path)
            else cfg.train_company_path
        )
        if not os.path.exists(train_src):
            logger.warning("label_strategy='frequency': training file not found: %s — closed-label mode.", train_src)
            return None

        with _Timer("Building FrequencyLabelSelector"):
            selector = FrequencyLabelSelector.build(train_path=train_src, save_dir=cfg.run_dir)
        logger.info("Frequency label selector ready: %d labels, top_k=%d", len(selector), cfg.label_store_top_k)
        return selector

    if cfg.label_strategy == "bert":
        from bert_label_classifier import BertLabelClassifier

        bert_continue_from = getattr(cfg, "bert_continue_from", None)

        if bert_continue_from and BertLabelClassifier.exists(bert_continue_from):
            train_src = cfg.train_company_path
            if not train_src or not os.path.exists(train_src):
                logger.error("--bert-continue-from set but --train-file not found: %s", train_src)
                return None
            logger.info("Continuing BERT training from: %s → %s", bert_continue_from, cfg.run_dir)
            with _Timer("Continued BertLabelClassifier fine-tuning"):
                classifier = BertLabelClassifier.build_continued(
                    train_path=train_src,
                    load_dir=bert_continue_from,
                    save_dir=cfg.run_dir,
                )
            logger.info("BERT label classifier ready: %d labels", len(classifier))
            classifier.unload()
            return classifier

        if BertLabelClassifier.exists(cfg.run_dir):
            logger.info("BERT label classifier already exists — skipping training.")
            return BertLabelClassifier.load(cfg.run_dir)

        train_src = (
            cfg.merged_train_path
            if os.path.exists(cfg.merged_train_path)
            else cfg.train_company_path
        )
        if not os.path.exists(train_src):
            logger.warning("label_strategy='bert': training file not found: %s — closed-label mode.", train_src)
            return None

        with _Timer("Training BertLabelClassifier"):
            classifier = BertLabelClassifier.build(train_path=train_src, save_dir=cfg.run_dir)
        logger.info("BERT label classifier ready: %d labels", len(classifier))
        classifier.unload()
        return classifier

    # FAISS strategy
    if not cfg.labels_csv_path:
        return None

    if LabelVectorStore.exists(cfg.run_dir):
        logger.info("Label store already exists — skipping build.")
        return LabelVectorStore.load(cfg.run_dir)

    with _Timer("Building LabelVectorStore"):
        store = LabelVectorStore.build(labels_csv=cfg.labels_csv_path, save_dir=cfg.run_dir)
    logger.info("Label store ready: %d labels, top_k=%d", len(store), cfg.label_store_top_k)
    return store


def run_phase_qwen_train(cfg: PipelineConfig, train_path: str, val_path: str) -> str:
    """Qwen Phase 1 — Fine-tune Qwen2.5 with QLoRA for NER."""
    with _Timer("Qwen Train: QLoRA Fine-tuning"):
        from qwen_train import finetune_qwen
        import random as _random

        if cfg.qwen_max_train_samples > 0:
            def _subsample_file(src_path: str, dst_path: str, n: int, seed: int) -> int:
                with open(src_path, "r", encoding="utf-8") as _f:
                    all_lines = [l for l in _f if l.strip()]
                original = len(all_lines)
                if original <= n:
                    return original
                _random.seed(seed)
                sampled = _random.sample(all_lines, n)
                with open(dst_path, "w", encoding="utf-8") as _f:
                    _f.writelines(sampled)
                return original

            sampled_train = os.path.join(cfg.run_dir, "train_qwen_sampled.jsonl")
            orig_train = _subsample_file(train_path, sampled_train, cfg.qwen_max_train_samples, cfg.random_seed)
            if orig_train > cfg.qwen_max_train_samples:
                logger.info("Train: subsampled %d → %d", orig_train, cfg.qwen_max_train_samples)
                train_path = sampled_train

            val_n = max(500, int(cfg.qwen_max_train_samples * cfg.val_ratio))
            sampled_val = os.path.join(cfg.run_dir, "val_qwen_sampled.jsonl")
            orig_val = _subsample_file(val_path, sampled_val, val_n, cfg.random_seed + 1)
            if orig_val > val_n:
                logger.info("Val: subsampled %d → %d", orig_val, val_n)
                val_path = sampled_val

        entity_types = extract_labels_from_data(train_path)
        if not entity_types:
            entity_types = CANONICAL_LABELS
        logger.info("Qwen train: %d unique labels in %s", len(entity_types), train_path)
        adapter_dir = finetune_qwen(cfg, train_path, val_path, entity_types=entity_types)
    return adapter_dir


def run_phase_qwen_eval(cfg: PipelineConfig) -> dict:
    """Qwen Phase 2 — Evaluate fine-tuned Qwen NER on test set."""
    with _Timer("Qwen Eval"):
        backend = load_qwen_backend(cfg)

        entity_types = extract_labels_from_data(cfg.test_path)
        if not entity_types:
            entity_types = CANONICAL_LABELS
        logger.info("Qwen eval: %d unique labels from test data", len(entity_types))

        eval_data_path = cfg.test_path
        if cfg.qwen_eval_max_samples > 0:
            import random as _random
            sampled_eval = os.path.join(cfg.run_dir, "test_qwen_sampled.jsonl")
            with open(cfg.test_path, "r", encoding="utf-8") as _f:
                all_lines = [l for l in _f if l.strip()]
            orig_n = len(all_lines)
            if orig_n > cfg.qwen_eval_max_samples:
                _random.seed(cfg.random_seed)
                sampled = _random.sample(all_lines, cfg.qwen_eval_max_samples)
                with open(sampled_eval, "w", encoding="utf-8") as _f:
                    _f.writelines(sampled)
                logger.info("Eval: subsampled %d → %d", orig_n, cfg.qwen_eval_max_samples)
                eval_data_path = sampled_eval

        result = evaluate(
            model=backend,
            data_path=eval_data_path,
            entity_types=entity_types,
            thresholds=[0.0],
            batch_size=cfg.qwen_inference_batch_size,
            phase="phase_qwen",
            model_name=cfg.qwen_model + " (fine-tuned)",
        )

        save_results(result, cfg.phase_qwen_results_path)
        print_evaluation_summary(result)
        backend.close()

        from report import generate_csv_report
        generate_csv_report(
            result_path=cfg.phase_qwen_results_path,
            output_path=cfg.phase_qwen_csv_path,
            train_path=cfg.merged_train_path,
        )
        logger.info("Qwen CSV report: %s", cfg.phase_qwen_csv_path)

    return result


def run_phase1b(cfg: PipelineConfig):
    """LLM NER evaluation via OpenRouter."""
    with _Timer("LLM NER Evaluation"):
        from dotenv import load_dotenv
        load_dotenv()

        client = load_llm_backend(cfg, descriptions=STANDARD_DESCRIPTIONS)

        entity_types = extract_labels_from_data(cfg.test_path) if cfg.open_label_mode else CANONICAL_LABELS
        if cfg.open_label_mode:
            logger.info("open_label_mode: using %d labels from test data", len(entity_types))

        result = evaluate(
            model=client,
            data_path=cfg.test_path,
            entity_types=entity_types,
            thresholds=[0.0],
            batch_size=cfg.qwen_inference_batch_size,
            phase="phase1b_llm",
            model_name=cfg.llm_model,
        )

        save_results(result, cfg.phase1b_llm_results_path)
        print_evaluation_summary(result)
        client.close()

    return result


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BERT→Qwen Vietnamese NER Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-id", default=None, metavar="RUN_ID",
                        help="Name of the output subdirectory (default: auto timestamp).")
    parser.add_argument("--train-file", default=None, metavar="PATH",
                        help="Path to primary training JSONL (overrides TRAIN_COMPANY_PATH).")
    parser.add_argument("--test-file", default=None, metavar="PATH",
                        help="Path to test/evaluation JSONL.")
    parser.add_argument("--open-labels", action="store_true",
                        help="Derive entity types dynamically from data (open-label mode).")

    # --- Qwen ---
    parser.add_argument("--qwen-only", action="store_true",
                        help="Run full Qwen pipeline: Phase 2 + BERT + train + eval.")
    parser.add_argument("--qwen-eval-only", action="store_true",
                        help="Load existing adapter, run eval only. Requires --run-id.")
    parser.add_argument("--qwen-model", default=None, metavar="MODEL",
                        help="Qwen base model HuggingFace ID.")
    parser.add_argument("--qwen-adapter-dir", default=None, metavar="PATH",
                        help="Override Qwen adapter directory.")
    parser.add_argument("--qwen-seq-len", type=int, default=None, metavar="N",
                        help="Override qwen_max_seq_length (default 512).")
    parser.add_argument("--qwen-epochs", type=int, default=None, metavar="N",
                        help="Override Qwen SFT epochs.")
    parser.add_argument("--qwen-lr", type=float, default=None, metavar="LR",
                        help="Override Qwen SFT learning rate.")
    parser.add_argument("--qwen-max-samples", type=int, default=None, metavar="N",
                        help="Subsample Qwen training data to N examples (0 = all).")
    parser.add_argument("--qwen-eval-max-samples", type=int, default=None, metavar="N",
                        help="Limit test set to N examples for Qwen eval.")
    parser.add_argument("--qwen-train-num-candidate-labels", type=int, default=None, metavar="K",
                        help="Mod 1: candidate labels per train prompt.")
    parser.add_argument("--qwen-no-hard-negatives", action="store_true",
                        help="Mod 1 ablation: use random distractors instead of hard negatives.")
    parser.add_argument("--qwen-no-label-descriptions", action="store_true",
                        help="Mod 2 ablation: disable label descriptions in prompt.")
    parser.add_argument("--qwen-constrained-decoding", action="store_true",
                        help="Mod 3: constrain generation to valid JSON with label enum.")

    # --- LLM comparison ---
    parser.add_argument("--llm", action="store_true", help="Enable LLM NER evaluation.")
    parser.add_argument("--llm-only", action="store_true", help="Run only LLM evaluation.")
    parser.add_argument("--llm-model", default=None, metavar="MODEL", help="OpenRouter model ID.")
    parser.add_argument("--llm-base-url", default=None, metavar="URL", help="API base URL.")
    parser.add_argument("--llm-concurrency", type=int, default=None, metavar="N",
                        help="Max concurrent API requests.")

    # --- Label store ---
    parser.add_argument("--labels-csv", default=None, metavar="PATH",
                        help="CSV with columns: label, description (for FAISS store).")
    parser.add_argument("--label-store-top-k", type=int, default=None, metavar="K",
                        help="Labels to retrieve per text from the label store.")
    parser.add_argument("--label-strategy", default=None,
                        choices=["faiss", "frequency", "bert"],
                        help="Label selection strategy: bert (best) / frequency / faiss.")

    # --- BERT continued training ---
    parser.add_argument("--bert-continue-from", default=None, metavar="RUN_DIR",
                        help="Existing BertLabelClassifier run dir to continue training from.")

    # --- Comparison report ---
    parser.add_argument("--compare", nargs="+", metavar="RESULT_JSON",
                        help="Generate comparison report from multiple result JSON files.")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cfg = PipelineConfig(run_id=args.run_id) if args.run_id else PipelineConfig()

    if args.train_file:
        train_file = args.train_file
        if not os.path.isabs(train_file):
            train_file = os.path.join(_PROJECT_ROOT, train_file)
        train_file = os.path.normpath(train_file)
        if not os.path.exists(train_file):
            logger.error("--train-file not found: %s", train_file)
            sys.exit(1)
        cfg.train_company_path = train_file
        logger.info("--train-file override: %s", train_file)
    if args.test_file:
        test_file = args.test_file
        if not os.path.isabs(test_file):
            test_file = os.path.join(_PROJECT_ROOT, test_file)
        test_file = os.path.normpath(test_file)
        if not os.path.exists(test_file):
            logger.error("--test-file not found: %s", test_file)
            sys.exit(1)
        cfg.test_path = test_file
        logger.info("--test-file override: %s", test_file)
    if args.open_labels:
        cfg.open_label_mode = True
    if args.llm or args.llm_only:
        cfg.llm_enabled = True
    if args.llm_model:
        cfg.llm_model = args.llm_model
    if args.llm_base_url:
        cfg.llm_base_url = args.llm_base_url
    if args.llm_concurrency is not None:
        cfg.llm_concurrency = args.llm_concurrency
    if args.qwen_only or args.qwen_eval_only:
        cfg.qwen_enabled = True
    if args.qwen_model:
        cfg.qwen_model = args.qwen_model
    if getattr(args, "qwen_adapter_dir", None):
        qad = args.qwen_adapter_dir
        if not os.path.isabs(qad):
            qad = os.path.join(_PROJECT_ROOT, qad)
        cfg.qwen_adapter_dir = os.path.normpath(qad)
        logger.info("--qwen-adapter-dir: %s", cfg.qwen_adapter_dir)
    if args.qwen_seq_len is not None:
        cfg.qwen_max_seq_length = args.qwen_seq_len
    if args.qwen_epochs is not None:
        cfg.qwen_epochs = args.qwen_epochs
    if getattr(args, "qwen_lr", None) is not None:
        cfg.qwen_lr = args.qwen_lr
    if args.qwen_max_samples is not None:
        cfg.qwen_max_train_samples = args.qwen_max_samples
    if args.qwen_eval_max_samples is not None:
        cfg.qwen_eval_max_samples = args.qwen_eval_max_samples
    if getattr(args, "qwen_train_num_candidate_labels", None) is not None:
        cfg.qwen_train_num_candidate_labels = args.qwen_train_num_candidate_labels
    if getattr(args, "qwen_no_hard_negatives", False):
        cfg.qwen_train_hard_negatives = False
    if getattr(args, "qwen_no_label_descriptions", False):
        cfg.qwen_use_label_descriptions = False
    if getattr(args, "qwen_constrained_decoding", False):
        cfg.qwen_constrained_decoding = True
    if args.labels_csv is not None:
        labels_csv = args.labels_csv
        if not os.path.isabs(labels_csv):
            labels_csv = os.path.join(_PROJECT_ROOT, labels_csv)
        labels_csv = os.path.normpath(labels_csv)
        if not os.path.exists(labels_csv):
            logger.error("--labels-csv not found: %s", labels_csv)
            sys.exit(1)
        cfg.labels_csv_path = labels_csv
    if args.label_store_top_k is not None:
        cfg.label_store_top_k = args.label_store_top_k
    if args.label_strategy is not None:
        cfg.label_strategy = args.label_strategy
    if getattr(args, "bert_continue_from", None):
        bcf = args.bert_continue_from
        if not os.path.isabs(bcf) and not os.path.isdir(bcf):
            bcf = os.path.join(_PROJECT_ROOT, "output", "runs", bcf)
        bcf = os.path.normpath(bcf)
        if not os.path.isdir(bcf):
            logger.error("--bert-continue-from not found: %s", bcf)
            sys.exit(1)
        cfg.bert_continue_from = bcf
        logger.info("--bert-continue-from: %s", bcf)
    else:
        cfg.bert_continue_from = None

    cfg.ensure_output_dirs()

    _start_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    logger.info("")
    logger.info("━" * 60)
    logger.info("NEW RUN  started at %s", _start_ts)
    logger.info("Run ID  : %s", cfg.run_id)
    logger.info("Run dir : %s", cfg.run_dir)
    logger.info("=" * 60)

    # --compare: generate comparison report
    if args.compare:
        from report import generate_comparison_report
        for p in args.compare:
            if not os.path.exists(p):
                logger.error("Result file not found: %s", p)
                sys.exit(1)
        generate_comparison_report(result_paths=args.compare, output_path=cfg.comparison_report_path)
        logger.info("Comparison report: %s", cfg.comparison_report_path)
        return

    # --llm-only
    if args.llm_only:
        if os.path.exists(cfg.phase1b_llm_results_path):
            logger.info("LLM results exist — skipping.")
        else:
            run_phase1b(cfg)
        return

    # --qwen-eval-only: load existing adapter, evaluate only
    if args.qwen_eval_only:
        if not os.path.isdir(cfg.qwen_adapter_dir):
            logger.error("Qwen adapter not found: %s\nRun with --qwen-only first.", cfg.qwen_adapter_dir)
            sys.exit(1)
        run_build_label_store(cfg)
        run_phase_qwen_eval(cfg)
        return

    # --qwen-only (default pipeline): Phase 2 + BERT + Qwen train + Qwen eval
    if args.qwen_only:
        pipeline_start = time.perf_counter()

        train_split_path = cfg.merged_train_path.replace(".jsonl", "_train_split.jsonl")
        val_split_path   = cfg.merged_train_path.replace(".jsonl", "_val_split.jsonl")

        _bcf = getattr(cfg, "bert_continue_from", None)
        _inplace_continue = bool(_bcf) and (
            os.path.abspath(_bcf) == os.path.abspath(cfg.run_dir)
        )

        if _inplace_continue:
            logger.info("In-place BERT update — skipping Phase 2.")
        elif os.path.exists(train_split_path) and os.path.exists(val_split_path):
            logger.info("Phase 2 already done — skipping data normalisation.")
        else:
            _, train_split_path, val_split_path = run_phase2(cfg)

        run_build_label_store(cfg)

        if os.path.exists(os.path.join(cfg.qwen_adapter_dir, "best")):
            logger.info("Qwen adapter exists — skipping fine-tuning.")
        else:
            run_phase_qwen_train(cfg, train_split_path, val_split_path)

        _bert_updated = bool(getattr(cfg, "bert_continue_from", None))
        if os.path.exists(cfg.phase_qwen_results_path) and not _bert_updated:
            logger.info("Qwen results exist — skipping eval.")
        else:
            if _bert_updated and os.path.exists(cfg.phase_qwen_results_path):
                _bak = "%s.bak.%s" % (cfg.phase_qwen_results_path, time.strftime("%Y%m%d_%H%M%S"))
                shutil.copy2(cfg.phase_qwen_results_path, _bak)
                logger.info("BERT updated — re-running eval. Old results backed up.")
            run_phase_qwen_eval(cfg)

        total = time.perf_counter() - pipeline_start
        logger.info("Pipeline complete in %.1fs.", total)
        logger.info("Results : %s", cfg.phase_qwen_results_path)
        logger.info("Adapter : %s", cfg.qwen_adapter_dir)
        return

    logger.info("No pipeline mode specified. Use --qwen-only, --qwen-eval-only, --llm-only, or --compare.")
    logger.info("Run `python run_pipeline.py --help` for usage.")


if __name__ == "__main__":
    main()
