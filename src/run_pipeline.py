"""
run_pipeline.py - End-to-end orchestration of the Vietnamese NER pipeline.

Phases
------
  Phase 1 : Baseline evaluation on test_company.jsonl (no fine-tuning)
  Phase 2 : Data normalisation + merging + train/val split
  Phase 3a : LoRA fine-tuning on merged dataset
  Phase 3b : Re-evaluation of fine-tuned model on test_company.jsonl
  Phase 4  : Generate Vietnamese Markdown report

Usage
-----
  # Full pipeline (default)
  python run_pipeline.py

  # Skip fine-tuning (evaluate baseline only)
  python run_pipeline.py --skip-finetune

  # Skip to report only (both result JSONs must exist)
  python run_pipeline.py --report-only

  # Custom model
  python run_pipeline.py --model knowledgator/gliner2-multitask-large-v0.5
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import shutil
import sys
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Windows UTF-8 fix — GLiNER2 prints emoji; cp1252 console crashes without this
# ---------------------------------------------------------------------------

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Path setup — allow running from any directory
# ---------------------------------------------------------------------------

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))
_GLINER2_PKG = os.path.join(_PROJECT_ROOT, "GLiNER2")

for _p in [_SRC_DIR, _GLINER2_PKG]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Logging — console + file (main.log at project root)
# ---------------------------------------------------------------------------

_LOG_FILE = os.path.join(_PROJECT_ROOT, "main.log")
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
_LOG_DATEFMT = "%H:%M:%S"

_root_logger = logging.getLogger()
_root_logger.setLevel(logging.INFO)

# Console handler (same as before)
_console_handler = logging.StreamHandler()
_console_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
_root_logger.addHandler(_console_handler)

# File handler — appends to main.log, rotates on each run via separator
_file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
_root_logger.addHandler(_file_handler)

logger = logging.getLogger("run_pipeline")

# ---------------------------------------------------------------------------
# Local imports (after sys.path setup)
# ---------------------------------------------------------------------------

from config import (  # noqa: E402
    PipelineConfig,
    CANONICAL_LABELS,
    STANDARD_DESCRIPTIONS,
)
from evaluate import extract_labels_from_data, extract_label_schema_from_data  # noqa: E402
from data_normalize import normalise_and_merge, split_train_val, print_normalise_report  # noqa: E402
from evaluate import evaluate, save_results, load_results, print_evaluation_summary  # noqa: E402
from train import load_base_model, load_finetuned_model, finetune  # noqa: E402
from report import generate_report  # noqa: E402
from model_factory import load_model_for_pipeline, build_gliner2_with_encoder, load_llm_backend, load_qwen_backend  # noqa: E402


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

def run_phase1(cfg: PipelineConfig, model=None):
    """Phase 1 — Baseline evaluation."""
    with _Timer("Phase 1: Baseline Evaluation"):
        if model is None:
            model = load_model_for_pipeline(cfg)

        if cfg.open_label_mode:
            schema = extract_label_schema_from_data(cfg.test_path)
            entity_types = sorted(schema.keys()) if schema else extract_labels_from_data(cfg.test_path)
            logger.info(
                "open_label_mode: %d labels from test data%s",
                len(entity_types),
                " (with descriptions)" if schema else " (no descriptions found)",
            )
        else:
            schema = None
            entity_types = CANONICAL_LABELS

        result = evaluate(
            model=model,
            data_path=cfg.test_path,
            entity_types=entity_types,
            thresholds=cfg.eval_thresholds,
            batch_size=cfg.batch_size_inference,
            phase="phase1_baseline",
            model_name=cfg.model_name,
            schema=schema,
        )

        save_results(result, cfg.phase1_results_path)
        print_evaluation_summary(result)

    return model, result


def run_phase1b(cfg: PipelineConfig):
    """Phase 1b — LLM NER evaluation."""
    with _Timer("Phase 1b: LLM NER Evaluation"):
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
            thresholds=[0.0],  # LLM has no confidence — single pass
            batch_size=cfg.batch_size_inference,
            phase="phase1b_llm",
            model_name=cfg.llm_model,
        )

        save_results(result, cfg.phase1b_llm_results_path)
        print_evaluation_summary(result)
        client.close()

    return result


def run_build_label_store(cfg: PipelineConfig) -> Optional[object]:
    """Build (or load cached) label selector based on cfg.label_strategy.

    strategy='faiss'     : requires cfg.labels_csv_path — builds LabelVectorStore.
    strategy='frequency' : requires cfg.train_company_path — builds FrequencyLabelSelector
                           from the merged training data (or train_company_path if merge
                           hasn't run yet).

    Returns the store/selector, or None if neither is configured.
    Saved to cfg.run_dir and auto-loaded by load_qwen_backend().
    """
    from label_store import LabelVectorStore, FrequencyLabelSelector

    if cfg.label_strategy == "frequency":
        if FrequencyLabelSelector.exists(cfg.run_dir):
            logger.info("Frequency label selector already exists in run_dir — skipping build.")
            return FrequencyLabelSelector.load(cfg.run_dir)

        # Prefer merged train (after Phase 2) if it exists; fall back to raw train file
        train_src = (
            cfg.merged_train_path
            if os.path.exists(cfg.merged_train_path)
            else cfg.train_company_path
        )
        if not os.path.exists(train_src):
            logger.warning(
                "label_strategy='frequency' requested but training file not found: %s — "
                "falling back to closed-label mode.",
                train_src,
            )
            return None

        with _Timer("Building FrequencyLabelSelector"):
            selector = FrequencyLabelSelector.build(
                train_path=train_src,
                save_dir=cfg.run_dir,
            )
        logger.info(
            "Frequency label selector ready: %d labels, top_k=%d",
            len(selector), cfg.label_store_top_k,
        )
        return selector

    if cfg.label_strategy == "bert":
        from bert_label_classifier import BertLabelClassifier

        bert_continue_from = getattr(cfg, "bert_continue_from", None)

        # ------------------------------------------------------------------
        # Continued (incremental) training — takes precedence over the
        # skip-if-exists guard below so it works for IN-PLACE updates where
        # run_dir == bert_continue_from (e.g. growing the best run open_1k_v1
        # with new labels). build_continued() backs up the existing classifier
        # before overwriting.
        # ------------------------------------------------------------------
        if bert_continue_from and BertLabelClassifier.exists(bert_continue_from):
            # Use the EXPLICIT --train-file as the new-data source. We must NOT
            # fall back to merged_train_path: inside an existing run_dir it holds
            # the ORIGINAL data, which would shadow the new increment.
            train_src = cfg.train_company_path
            if not train_src or not os.path.exists(train_src):
                logger.error(
                    "--bert-continue-from set but --train-file not found: %s\n"
                    "Continued training needs the new dataset passed via --train-file.",
                    train_src,
                )
                return None
            logger.info(
                "Continuing BERT training from: %s → %s (new data: %s)",
                bert_continue_from, cfg.run_dir, train_src,
            )
            with _Timer("Continued BertLabelClassifier fine-tuning"):
                classifier = BertLabelClassifier.build_continued(
                    train_path=train_src,
                    load_dir=bert_continue_from,
                    save_dir=cfg.run_dir,
                )
            logger.info(
                "BERT label classifier ready: %d labels, top_k=%d",
                len(classifier), cfg.label_store_top_k,
            )
            classifier.unload()
            return classifier

        if BertLabelClassifier.exists(cfg.run_dir):
            logger.info("BERT label classifier already exists in run_dir — skipping training.")
            return BertLabelClassifier.load(cfg.run_dir)

        # Fresh training — prefer merged train if it exists; fall back to raw train file
        train_src = (
            cfg.merged_train_path
            if os.path.exists(cfg.merged_train_path)
            else cfg.train_company_path
        )
        if not os.path.exists(train_src):
            logger.warning(
                "label_strategy='bert' requested but training file not found: %s — "
                "falling back to closed-label mode.",
                train_src,
            )
            return None

        with _Timer("Training BertLabelClassifier"):
            classifier = BertLabelClassifier.build(
                train_path=train_src,
                save_dir=cfg.run_dir,
            )
        logger.info(
            "BERT label classifier ready: %d labels, top_k=%d",
            len(classifier), cfg.label_store_top_k,
        )
        # Release GPU memory before Qwen evaluation
        classifier.unload()
        return classifier

    # Default: FAISS strategy
    if not cfg.labels_csv_path:
        return None

    if LabelVectorStore.exists(cfg.run_dir):
        logger.info("Label store already exists in run_dir — skipping build.")
        return LabelVectorStore.load(cfg.run_dir)

    with _Timer("Building LabelVectorStore"):
        store = LabelVectorStore.build(
            labels_csv=cfg.labels_csv_path,
            save_dir=cfg.run_dir,
        )
    logger.info("Label store ready: %d labels, top_k=%d", len(store), cfg.label_store_top_k)
    return store


def run_phase_qwen_train(cfg: PipelineConfig, train_path: str, val_path: str) -> str:
    """Qwen Phase A — Fine-tune Qwen2.5 with QLoRA for NER."""
    with _Timer("Qwen Phase A: QLoRA Fine-tuning"):
        from qwen_train import finetune_qwen
        import random as _random

        # --- Optional subsampling (train + val proportionally) ---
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

            # Subsample train
            sampled_train = os.path.join(cfg.run_dir, "train_qwen_sampled.jsonl")
            orig_train = _subsample_file(train_path, sampled_train, cfg.qwen_max_train_samples, cfg.random_seed)
            if orig_train > cfg.qwen_max_train_samples:
                logger.info("Train: subsampled %d → %d (seed=%d)", orig_train, cfg.qwen_max_train_samples, cfg.random_seed)
                train_path = sampled_train

            # Subsample val proportionally (same ratio as train subsample)
            val_n = max(500, int(cfg.qwen_max_train_samples * cfg.val_ratio))
            sampled_val = os.path.join(cfg.run_dir, "val_qwen_sampled.jsonl")
            orig_val = _subsample_file(val_path, sampled_val, val_n, cfg.random_seed + 1)
            if orig_val > val_n:
                logger.info("Val: subsampled %d → %d", orig_val, val_n)
                val_path = sampled_val

        # entity_types passed here is only the fallback for empty examples;
        # _load_jsonl_as_chat_dataset builds per-example label lists from the data itself.
        entity_types = extract_labels_from_data(train_path)
        if not entity_types:
            entity_types = CANONICAL_LABELS
        logger.info("Qwen train: %d unique labels found in %s", len(entity_types), train_path)
        adapter_dir = finetune_qwen(cfg, train_path, val_path, entity_types=entity_types)
    return adapter_dir


def run_phase_qwen_eval(cfg: PipelineConfig) -> dict:
    """Qwen Phase B — Evaluate fine-tuned Qwen NER on test set."""
    with _Timer("Qwen Phase B: Evaluation"):
        backend = load_qwen_backend(cfg)

        # Always derive entity types from the actual test data so eval labels
        # always match what the test set contains — no hardcoded canonical list.
        entity_types = extract_labels_from_data(cfg.test_path)
        if not entity_types:
            entity_types = CANONICAL_LABELS
        logger.info("Qwen eval: %d unique labels from test data", len(entity_types))

        # Optional test-set subsampling for quick validation runs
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
                logger.info(
                    "Eval: subsampled %d → %d test examples (seed=%d)",
                    orig_n, cfg.qwen_eval_max_samples, cfg.random_seed,
                )
                eval_data_path = sampled_eval

        result = evaluate(
            model=backend,
            data_path=eval_data_path,
            entity_types=entity_types,
            thresholds=[0.0],  # generative model has no threshold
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


def run_phase3a(cfg: PipelineConfig, train_path: str, val_path: str, base_model=None):
    """Phase 3a — Fine-tuning."""
    with _Timer("Phase 3a: LoRA Fine-tuning"):
        finetuned_model = finetune(
            cfg=cfg,
            train_path=train_path,
            val_path=val_path,
            base_model=base_model,
        )
    return finetuned_model


def run_phase3b(cfg: PipelineConfig, model=None):
    """Phase 3b — Re-evaluation of fine-tuned model."""
    with _Timer("Phase 3b: Fine-tuned Model Evaluation"):
        if model is None:
            model = load_finetuned_model(cfg)

        if cfg.open_label_mode:
            schema = extract_label_schema_from_data(cfg.test_path)
            entity_types = sorted(schema.keys()) if schema else extract_labels_from_data(cfg.test_path)
            logger.info(
                "open_label_mode: %d labels from test data%s",
                len(entity_types),
                " (with descriptions)" if schema else " (no descriptions found)",
            )
        else:
            schema = None
            entity_types = CANONICAL_LABELS

        result = evaluate(
            model=model,
            data_path=cfg.test_path,
            entity_types=entity_types,
            thresholds=cfg.eval_thresholds,
            batch_size=cfg.batch_size_inference,
            phase="phase3_finetuned",
            model_name=cfg.model_name + " (fine-tuned)",
            schema=schema,
        )

        save_results(result, cfg.phase3_results_path)
        print_evaluation_summary(result)

    return result


def run_phase4(cfg: PipelineConfig, norm_result=None):
    """Phase 4 — Vietnamese Markdown report + CSV generation."""
    with _Timer("Phase 4: Report Generation"):
        report_md = generate_report(
            phase1_path=cfg.phase1_results_path,
            phase3_path=cfg.phase3_results_path,
            output_path=cfg.report_path,
            cfg=cfg,
            normalise_result=norm_result,
            descriptions=STANDARD_DESCRIPTIONS,
        )
        logger.info("Report saved to: %s", cfg.report_path)
        _print_report_preview(report_md)

        from report import generate_csv_report
        generate_csv_report(
            result_path=cfg.phase3_results_path,
            output_path=cfg.phase3_csv_path,
            train_path=cfg.merged_train_path,
        )
        logger.info("CSV report: %s", cfg.phase3_csv_path)


def _print_report_preview(md: str, max_lines: int = 30) -> None:
    lines = md.splitlines()
    print("\n--- REPORT PREVIEW (first {} lines) ---".format(max_lines))
    for line in lines[:max_lines]:
        print(line)
    if len(lines) > max_lines:
        print(f"... ({len(lines) - max_lines} more lines) ...")
    print("--- END PREVIEW ---\n")


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GLiNER2 Vietnamese NER Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default=None,
        help="HuggingFace repo ID or local path for base GLiNER2 model.",
    )
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Run Phase 1 baseline evaluation only, skip Phases 2-3.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip all evaluation/training; generate report from existing JSON results.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override training batch size.",
    )
    parser.add_argument(
        "--batch-size-inference",
        type=int,
        default=None,
        help="Override inference batch size for evaluation (default: 4). Reduce if OOM during eval.",
    )
    parser.add_argument(
        "--no-lora",
        action="store_true",
        help=(
            "Disable LoRA; fine-tune ALL model parameters instead (full fine-tune mode). "
            "The trained model is saved to <run_dir>/finetuned_model/ instead of lora_adapter/. "
            "Requires significantly more GPU VRAM than LoRA mode."
        ),
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=None,
        help="Evaluation thresholds (e.g. --thresholds 0.3 0.4 0.5).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help=(
            "Skip Phase 2 (data merge) and Phase 3a (fine-tuning). "
            "Load an existing fine-tuned model and run Phase 3b (evaluation) + Phase 4 (report) only. "
            "With LoRA mode (default): loads adapter from <run_dir>/lora_adapter/best/. "
            "With full fine-tune mode (--no-lora): loads model from <run_dir>/finetuned_model/. "
            "Requires --run-id to point to the run whose model to evaluate."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        metavar="RUN_ID",
        help=(
            "Name of the output subdirectory for this run "
            "(e.g. 'run_20260308_1113' or 'company_only_v1'). "
            "Defaults to an auto-generated timestamp. "
            "Use with --eval-only or --report-only to target an existing run."
        ),
    )
    parser.add_argument(
        "--train-file",
        default=None,
        metavar="PATH",
        help=(
            "Path to the primary training JSONL file (overrides TRAIN_COMPANY_PATH in config.py). "
            "Accepts absolute paths or paths relative to the project root. "
            "Use this to switch between training datasets without editing config.py, e.g.: "
            "--train-file data/train/train_company_gen_v1.jsonl"
        ),
    )
    parser.add_argument(
        "--test-file",
        default=None,
        metavar="PATH",
        help=(
            "Path to the test/evaluation JSONL file (overrides test_path in config.py). "
            "Accepts absolute paths or paths relative to the project root. "
            "E.g.: --test-file data/test/test_open_v1.jsonl"
        ),
    )
    parser.add_argument(
        "--open-labels",
        action="store_true",
        help=(
            "Enable open label mode: entity types are derived dynamically from test/train data "
            "instead of the fixed 12-label CANONICAL_LABELS schema. "
            "Required when using datasets with variable label schemas (e.g. *_open_*.jsonl files). "
            "Also bypasses LABEL_MAP normalisation for training data."
        ),
    )

    # --- Encoder override (Approach A) ---
    parser.add_argument(
        "--encoder",
        default=None,
        metavar="ENCODER",
        help=(
            "Override the encoder model inside GLiNER2 "
            "(e.g. 'vinai/phobert-base-v2', 'xlm-roberta-base'). "
            "Builds GLiNER2 from scratch with this encoder and random head weights. "
            "Fine-tuning is required for meaningful results."
        ),
    )

    # --- LLM NER (Approach B) ---
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM NER evaluation via OpenRouter API (Phase 1b).",
    )
    parser.add_argument(
        "--llm-only",
        action="store_true",
        help="Run only LLM evaluation + report. Skip all GLiNER2 phases.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        metavar="MODEL",
        help="OpenRouter model ID for LLM NER (default: qwen/qwen3-30b-a3b-instruct-2507).",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        metavar="URL",
        help="API base URL for LLM NER (default: OpenRouter).",
    )
    parser.add_argument(
        "--llm-concurrency",
        type=int,
        default=None,
        metavar="N",
        help="Max concurrent API requests for LLM NER (default: 10).",
    )

    # --- Qwen local fine-tuned NER (Approach C) ---
    parser.add_argument(
        "--qwen",
        action="store_true",
        help=(
            "Enable Qwen fine-tuned NER. Fine-tunes Qwen2.5-1.5B-Instruct with QLoRA "
            "on the training data, then evaluates on the test set alongside GLiNER2."
        ),
    )
    parser.add_argument(
        "--qwen-model",
        default=None,
        metavar="MODEL",
        help="Qwen base model HuggingFace ID (default: Qwen/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--qwen-only",
        action="store_true",
        help="Run only Qwen fine-tune + eval. Skip all GLiNER2 phases.",
    )
    parser.add_argument(
        "--qwen-eval-only",
        action="store_true",
        help=(
            "Skip Qwen fine-tuning; load existing adapter from <run_dir>/qwen_adapter/best/ "
            "and run evaluation only. Requires --run-id pointing to an existing run."
        ),
    )

    parser.add_argument(
        "--qwen-adapter-dir",
        default=None,
        metavar="PATH",
        help=(
            "Override the Qwen adapter directory (default: <run_dir>/qwen_adapter). "
            "Use this to evaluate an adapter from a different run without re-training. "
            "E.g.: --qwen-adapter-dir output/runs/qwen_open4k_v1/qwen_adapter"
        ),
    )
    parser.add_argument(
        "--qwen-seq-len",
        type=int,
        default=None,
        metavar="N",
        help="Override qwen_max_seq_length (default: 512). Use 384 for faster training on open_10k.",
    )
    parser.add_argument(
        "--qwen-epochs",
        type=int,
        default=None,
        metavar="N",
        help="Override number of Qwen SFT epochs (default: cfg.qwen_epochs=3).",
    )
    parser.add_argument(
        "--qwen-lr",
        type=float,
        default=None,
        metavar="LR",
        help=(
            "Override Qwen SFT learning rate (default 2e-4). Lower to 1e-4 / 5e-5 "
            "if training diverges to NaN on long runs."
        ),
    )
    parser.add_argument(
        "--qwen-max-samples",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Subsample Qwen training data to at most N examples before fine-tuning. "
            "0 or omitted = use all examples. "
            "Recommended: 30000 for RTX 3070 (~35 min/epoch vs 4-6 hr for full 268k). "
            "Subsample written to <run_dir>/train_qwen_sampled.jsonl for traceability."
        ),
    )
    parser.add_argument(
        "--qwen-eval-max-samples",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Limit test set to at most N examples for Qwen evaluation. "
            "0 or omitted = evaluate all examples. "
            "Use for quick validation runs (e.g. --qwen-eval-max-samples 2000). "
            "Subsample is random (seeded by random_seed)."
        ),
    )
    parser.add_argument(
        "--qwen-train-num-candidate-labels",
        type=int,
        default=None,
        metavar="K",
        help=(
            "Mod 1: number of candidate labels per TRAIN prompt (oracle positives "
            "+ hard negatives), matching the inference top-K so train/inference "
            "label distributions align. Omitted/0 = use --label-store-top-k. "
            "Hard negatives are mined from the same retriever used at inference "
            "(BERT for --label-strategy bert)."
        ),
    )
    parser.add_argument(
        "--qwen-no-hard-negatives",
        action="store_true",
        help=(
            "Mod 1 ablation: disable hard-negative mining and use RANDOM distractors "
            "at the same candidate count instead. Use to measure the hard-vs-random "
            "effect at equal prompt length."
        ),
    )
    parser.add_argument(
        "--qwen-no-label-descriptions",
        action="store_true",
        help=(
            "Mod 2 ablation: disable label descriptions in the Qwen prompt (names "
            "only). Default is descriptions ON (needs --labels-csv). Train and "
            "inference must use the SAME setting — persisted to run_dir at train time."
        ),
    )
    parser.add_argument(
        "--qwen-constrained-decoding",
        action="store_true",
        help=(
            "Mod 3: constrain Qwen generation to valid JSON with label values from "
            "the candidate-label enum. Default off. vLLM uses guided_json; the HF "
            "eval path uses lm-format-enforcer (slower, effectively batch=1)."
        ),
    )

    # --- Label vector store (open-label retrieval) ---
    parser.add_argument(
        "--labels-csv",
        default=None,
        metavar="PATH",
        help=(
            "Path to a CSV file with columns: label, description. "
            "Builds a LabelVectorStore (sentence-transformers + FAISS) for open-label "
            "inference: each text gets its own top-K labels retrieved from the store "
            "instead of the global label list. "
            "Required for open-label datasets with large label pools (e.g. 4k+ labels). "
            "E.g.: --labels-csv data/train/labels_dictionary_4k.csv"
        ),
    )
    parser.add_argument(
        "--label-store-top-k",
        type=int,
        default=None,
        metavar="K",
        help=(
            "Number of labels to retrieve per text from the label vector store "
            "(default: 20 for FAISS; recommend 100 for frequency strategy)."
        ),
    )
    parser.add_argument(
        "--label-strategy",
        default=None,
        choices=["faiss", "frequency", "bert"],
        metavar="STRATEGY",
        help=(
            "Label selection strategy for open-label inference. "
            "'faiss': per-text semantic retrieval (recall@20 ~4-5%). "
            "'frequency': static top-K most frequent labels from training data "
            "(recall@100 ~80%, recommended). "
            "'bert': supervised PhoBERT multi-label classifier, text-specific "
            "(recall@15 ~85-90%). Default: faiss."
        ),
    )

    # --- BERT continued training ---
    parser.add_argument(
        "--bert-continue-from",
        default=None,
        metavar="RUN_DIR",
        help=(
            "Path (or run_id) of an existing BertLabelClassifier to continue training from. "
            "Loads the existing encoder + head, expands with any new labels found in "
            "--train-file, then fine-tunes with a lower LR. "
            "E.g.: --bert-continue-from output/runs/open_1k_v1 "
            "or just --bert-continue-from open_1k_v1"
        ),
    )

    # --- Comparison mode ---
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="RESULT_JSON",
        help=(
            "Generate comparison report from multiple result JSON files. "
            "Usage: --compare path1.json path2.json path3.json"
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Build config — pass run_id at construction so __post_init__ derives all
    # per-run paths correctly before any further override.
    cfg = PipelineConfig(run_id=args.run_id) if args.run_id else PipelineConfig()

    if args.model:
        cfg.model_name = args.model
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size_train = args.batch_size
    if args.batch_size_inference is not None:
        cfg.batch_size_inference = args.batch_size_inference
    if args.no_lora:
        cfg.use_lora = False
        cfg.save_adapter_only = False
    if args.thresholds:
        cfg.eval_thresholds = args.thresholds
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
        logger.info("--open-labels: dynamic label mode enabled")
    if args.encoder:
        cfg.encoder_override = args.encoder
        logger.info("--encoder override: %s", args.encoder)
    if args.llm or args.llm_only:
        cfg.llm_enabled = True
    if args.llm_model:
        cfg.llm_model = args.llm_model
    if args.llm_base_url:
        cfg.llm_base_url = args.llm_base_url
    if args.llm_concurrency is not None:
        cfg.llm_concurrency = args.llm_concurrency
    if args.qwen or args.qwen_only or args.qwen_eval_only:
        cfg.qwen_enabled = True
    if args.qwen_model:
        cfg.qwen_model = args.qwen_model
    if getattr(args, "qwen_adapter_dir", None):
        qad = args.qwen_adapter_dir
        if not os.path.isabs(qad):
            qad = os.path.join(_PROJECT_ROOT, qad)
        qad = os.path.normpath(qad)
        cfg.qwen_adapter_dir = qad
        logger.info("--qwen-adapter-dir override: %s", qad)
    if args.qwen_seq_len is not None:
        cfg.qwen_max_seq_length = args.qwen_seq_len
        logger.info("--qwen-seq-len: %d", cfg.qwen_max_seq_length)
    if args.qwen_epochs is not None:
        cfg.qwen_epochs = args.qwen_epochs
        logger.info("--qwen-epochs: %d", cfg.qwen_epochs)
    if getattr(args, "qwen_lr", None) is not None:
        cfg.qwen_lr = args.qwen_lr
        logger.info("--qwen-lr: %g", cfg.qwen_lr)
    if args.qwen_max_samples is not None:
        cfg.qwen_max_train_samples = args.qwen_max_samples
        logger.info("--qwen-max-samples: %d", cfg.qwen_max_train_samples)
    if args.labels_csv is not None:
        labels_csv = args.labels_csv
        if not os.path.isabs(labels_csv):
            labels_csv = os.path.join(_PROJECT_ROOT, labels_csv)
        labels_csv = os.path.normpath(labels_csv)
        if not os.path.exists(labels_csv):
            logger.error("--labels-csv not found: %s", labels_csv)
            sys.exit(1)
        cfg.labels_csv_path = labels_csv
        logger.info("--labels-csv: %s", labels_csv)
    if args.label_store_top_k is not None:
        cfg.label_store_top_k = args.label_store_top_k
        logger.info("--label-store-top-k: %d", cfg.label_store_top_k)
    if args.label_strategy is not None:
        cfg.label_strategy = args.label_strategy
        logger.info("--label-strategy: %s", cfg.label_strategy)
    if args.qwen_eval_max_samples is not None:
        cfg.qwen_eval_max_samples = args.qwen_eval_max_samples
        logger.info("--qwen-eval-max-samples: %d", cfg.qwen_eval_max_samples)
    if getattr(args, "qwen_train_num_candidate_labels", None) is not None:
        cfg.qwen_train_num_candidate_labels = args.qwen_train_num_candidate_labels
        logger.info("--qwen-train-num-candidate-labels: %d", cfg.qwen_train_num_candidate_labels)
    if getattr(args, "qwen_no_hard_negatives", False):
        cfg.qwen_train_hard_negatives = False
        logger.info("--qwen-no-hard-negatives: hard-negative mining DISABLED (random distractors)")
    if getattr(args, "qwen_no_label_descriptions", False):
        cfg.qwen_use_label_descriptions = False
        logger.info("--qwen-no-label-descriptions: label descriptions DISABLED (names only)")
    if getattr(args, "qwen_constrained_decoding", False):
        cfg.qwen_constrained_decoding = True
        logger.info("--qwen-constrained-decoding: constrained decoding ENABLED")
    if getattr(args, "bert_continue_from", None):
        bcf = args.bert_continue_from
        # Accept bare run_id (e.g. "open_1k_v1") or full path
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

    # Create output directories now that all overrides are applied.
    cfg.ensure_output_dirs()

    # Mark run boundary in log file
    _start_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    logger.info("")
    logger.info("━" * 60)
    logger.info("NEW RUN  started at %s", _start_ts)
    logger.info("Log file : %s", _LOG_FILE)
    logger.info("=" * 60)
    logger.info("Run ID  : %s", cfg.run_id)
    logger.info("Run dir : %s", cfg.run_dir)
    logger.info("=" * 60)
    finetune_mode = "LoRA  (adapter-only)" if cfg.use_lora else "Full  (all parameters)"
    logger.info("Pipeline configuration:")
    logger.info("  model_name        = %s", cfg.model_name)
    logger.info("  finetune_mode     = %s", finetune_mode)
    if cfg.use_lora:
        logger.info("  lora_r / alpha    = %d / %.1f", cfg.lora_r, cfg.lora_alpha)
    logger.info("  num_epochs        = %d", cfg.num_epochs)
    logger.info("  batch_size_train  = %d", cfg.batch_size_train)
    logger.info("  eval_thresholds   = %s", cfg.eval_thresholds)
    logger.info("  train_file        = %s", os.path.basename(cfg.train_company_path))
    logger.info("  test_file         = %s", os.path.basename(cfg.test_path))
    logger.info("  open_label_mode   = %s", cfg.open_label_mode)
    if cfg.encoder_override:
        logger.info("  encoder_override  = %s", cfg.encoder_override)
    if cfg.llm_enabled:
        logger.info("  llm_model         = %s", cfg.llm_model)
        logger.info("  llm_base_url      = %s", cfg.llm_base_url)
        logger.info("  llm_concurrency   = %d", cfg.llm_concurrency)
    if cfg.qwen_enabled:
        logger.info("  qwen_model        = %s", cfg.qwen_model)
        logger.info("  qwen_epochs       = %d", cfg.qwen_epochs)
        logger.info("  qwen_lora_r       = %d", cfg.qwen_lora_r)
        logger.info("  qwen_max_samples  = %s",
                    cfg.qwen_max_train_samples if cfg.qwen_max_train_samples > 0 else "all")
    logger.info("  run_dir           = %s", cfg.run_dir)

    # -----------------------------------------------------------------------
    # --compare: generate comparison report from multiple result JSONs
    # -----------------------------------------------------------------------
    if args.compare:
        logger.info("--compare: generating comparison report from %d result files.", len(args.compare))
        from report import generate_comparison_report
        for p in args.compare:
            if not os.path.exists(p):
                logger.error("Result file not found: %s", p)
                sys.exit(1)
        generate_comparison_report(
            result_paths=args.compare,
            output_path=cfg.comparison_report_path,
        )
        logger.info("Comparison report: %s", cfg.comparison_report_path)
        return

    # -----------------------------------------------------------------------
    # --qwen-only: fine-tune Qwen + evaluate, skip all GLiNER2 phases
    # -----------------------------------------------------------------------
    if args.qwen_only:
        logger.info("--qwen-only: running BERT label classifier + Qwen fine-tune + evaluation.")
        pipeline_start = time.perf_counter()

        # ------------------------------------------------------------------
        # Phase 2: data normalisation + merge + train/val split
        # Skip entirely if both split files already exist on disk.
        # ------------------------------------------------------------------
        train_split_path = cfg.merged_train_path.replace(".jsonl", "_train_split.jsonl")
        val_split_path   = cfg.merged_train_path.replace(".jsonl", "_val_split.jsonl")

        # In-place continued-BERT update (run_dir == bert-continue-from): the
        # original merged data + Qwen adapter already live here and must NOT be
        # regenerated/overwritten. BERT continued training reads --train-file
        # directly, so Phase 2 is unnecessary here.
        _bcf = getattr(cfg, "bert_continue_from", None)
        _inplace_continue = bool(_bcf) and (
            os.path.abspath(_bcf) == os.path.abspath(cfg.run_dir)
        )

        if _inplace_continue:
            logger.info(
                "In-place BERT update — skipping Phase 2 to protect original data in %s.",
                cfg.run_dir,
            )
        elif os.path.exists(train_split_path) and os.path.exists(val_split_path):
            logger.info(
                "Phase 2 already done — skipping data normalisation/merge.\n"
                "  train split : %s\n"
                "  val split   : %s",
                train_split_path, val_split_path,
            )
        else:
            _, train_split_path, val_split_path = run_phase2(cfg)

        # ------------------------------------------------------------------
        # BERT label classifier (or FAISS / frequency store)
        # run_build_label_store() has its own internal skip-if-exists logic.
        # ------------------------------------------------------------------
        run_build_label_store(cfg)

        # ------------------------------------------------------------------
        # Qwen fine-tuning — skip if best/ adapter already saved
        # ------------------------------------------------------------------
        if os.path.exists(os.path.join(cfg.qwen_adapter_dir, "best")):
            logger.info("Qwen adapter exists at %s — skipping fine-tuning.", cfg.qwen_adapter_dir)
        else:
            run_phase_qwen_train(cfg, train_split_path, val_split_path)

        # ------------------------------------------------------------------
        # Qwen evaluation — skip if results already saved.
        # EXCEPTION: when BERT was just continued-trained (--bert-continue-from),
        # the label selector changed, so any cached results are stale → force a
        # fresh eval and back up the old results file first.
        # ------------------------------------------------------------------
        _bert_updated = bool(getattr(cfg, "bert_continue_from", None))
        if os.path.exists(cfg.phase_qwen_results_path) and not _bert_updated:
            logger.info("Qwen results exist at %s — skipping eval.", cfg.phase_qwen_results_path)
        else:
            if _bert_updated and os.path.exists(cfg.phase_qwen_results_path):
                _bak = "%s.bak.%s" % (
                    cfg.phase_qwen_results_path, time.strftime("%Y%m%d_%H%M%S"),
                )
                shutil.copy2(cfg.phase_qwen_results_path, _bak)
                logger.info(
                    "BERT updated — re-running Qwen eval. Old results backed up: %s",
                    os.path.basename(_bak),
                )
            run_phase_qwen_eval(cfg)

        total = time.perf_counter() - pipeline_start
        logger.info("--qwen-only complete in %.1fs.", total)
        logger.info("Results : %s", cfg.phase_qwen_results_path)
        logger.info("Adapter : %s", cfg.qwen_adapter_dir)
        return

    # -----------------------------------------------------------------------
    # --qwen-eval-only: load existing adapter, run Qwen eval only
    # -----------------------------------------------------------------------
    if args.qwen_eval_only:
        logger.info("--qwen-eval-only: loading existing Qwen adapter for evaluation.")
        if not os.path.isdir(cfg.qwen_adapter_dir):
            logger.error(
                "Qwen adapter not found: %s\n"
                "Tip: run with --qwen first to fine-tune.",
                cfg.qwen_adapter_dir,
            )
            sys.exit(1)
        # Build label store if --labels-csv provided and not yet built
        run_build_label_store(cfg)
        run_phase_qwen_eval(cfg)
        logger.info("--qwen-eval-only complete.")
        return

    # -----------------------------------------------------------------------
    # --llm-only: run only LLM evaluation + report
    # -----------------------------------------------------------------------
    if args.llm_only:
        logger.info("--llm-only: running LLM NER evaluation only.")
        pipeline_start = time.perf_counter()

        if os.path.exists(cfg.phase1b_llm_results_path):
            logger.info("Phase 1b results exist at %s — skipping.", cfg.phase1b_llm_results_path)
        else:
            run_phase1b(cfg)

        total = time.perf_counter() - pipeline_start
        logger.info("--llm-only complete in %.1fs.", total)
        logger.info("Results : %s", cfg.phase1b_llm_results_path)
        return

    # -----------------------------------------------------------------------
    # --eval-only: load existing adapter, run Phase 3b + Phase 4 only
    # -----------------------------------------------------------------------
    if args.eval_only:
        logger.info("--eval-only: skipping Phase 2 (data merge) and Phase 3a (fine-tuning).")
        from train import load_finetuned_model
        try:
            finetuned_model = load_finetuned_model(cfg)
        except FileNotFoundError as exc:
            logger.error(
                "Cannot run --eval-only: %s\n"
                "Tip: run without --eval-only first to train and save the model.",
                exc,
            )
            sys.exit(1)
        run_phase3b(cfg, model=finetuned_model)
        run_phase4(cfg, norm_result=None)
        logger.info("--eval-only complete.")
        return

    # -----------------------------------------------------------------------
    # --report-only: just regenerate report from existing results
    # -----------------------------------------------------------------------
    if args.report_only:
        logger.info("--report-only: skipping evaluation and training.")
        if not os.path.exists(cfg.phase1_results_path):
            logger.error("Phase 1 results not found: %s", cfg.phase1_results_path)
            sys.exit(1)
        if not os.path.exists(cfg.phase3_results_path):
            logger.error("Phase 3 results not found: %s", cfg.phase3_results_path)
            sys.exit(1)
        run_phase4(cfg, norm_result=None)
        return

    # -----------------------------------------------------------------------
    # Full pipeline
    # -----------------------------------------------------------------------
    pipeline_start = time.perf_counter()

    # Phase 1: Baseline — skip if results already exist
    base_model = None
    if os.path.exists(cfg.phase1_results_path):
        logger.info(
            "Phase 1 results already exist at %s — skipping baseline evaluation.",
            cfg.phase1_results_path,
        )
        from evaluate import load_results, print_evaluation_summary, EvaluationResult
        p1_dict = load_results(cfg.phase1_results_path)
        logger.info(
            "Loaded Phase 1: best_threshold=%.2f  micro-F1=%.3f",
            p1_dict.get("best_threshold", 0),
            p1_dict.get("best_result", {}).get("micro_f1", 0),
        )
    else:
        base_model, p1_result = run_phase1(cfg)

    # Phase 1b: LLM NER (if --llm flag enabled)
    if cfg.llm_enabled:
        if os.path.exists(cfg.phase1b_llm_results_path):
            logger.info("Phase 1b results exist at %s — skipping.", cfg.phase1b_llm_results_path)
        else:
            run_phase1b(cfg)

    if args.skip_finetune:
        logger.info("--skip-finetune: stopping after Phase 1%s.",
                     " + 1b" if cfg.llm_enabled else "")
        logger.info("Total pipeline time: %.1fs", time.perf_counter() - pipeline_start)
        return

    # Phase 2: Normalise + merge
    norm_result, train_split_path, val_split_path = run_phase2(cfg)

    # Phase 3a: Fine-tune (use model factory for encoder override support)
    if base_model is None:
        base_model = load_model_for_pipeline(cfg)
    finetuned_model = run_phase3a(cfg, train_split_path, val_split_path, base_model=base_model)

    # Phase 3b: Re-evaluate fine-tuned model
    run_phase3b(cfg, model=finetuned_model)

    # Qwen phases (if --qwen flag enabled)
    if cfg.qwen_enabled:
        # Build label store before training/eval if --labels-csv provided
        run_build_label_store(cfg)

        if os.path.exists(os.path.join(cfg.qwen_adapter_dir, "best")):
            logger.info("Qwen adapter exists — skipping fine-tuning.")
        else:
            run_phase_qwen_train(cfg, train_split_path, val_split_path)

        if os.path.exists(cfg.phase_qwen_results_path):
            logger.info("Qwen results exist at %s — skipping eval.", cfg.phase_qwen_results_path)
        else:
            run_phase_qwen_eval(cfg)

    # Phase 4: Generate report
    run_phase4(cfg, norm_result=norm_result)

    total = time.perf_counter() - pipeline_start
    logger.info("=" * 60)
    logger.info("Pipeline complete in %.1f seconds.", total)
    logger.info("Results : %s", cfg.output_dir)
    logger.info("Report  : %s", cfg.report_path)
    if cfg.llm_enabled:
        logger.info("LLM res : %s", cfg.phase1b_llm_results_path)
    if cfg.qwen_enabled:
        logger.info("Qwen res: %s", cfg.phase_qwen_results_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
