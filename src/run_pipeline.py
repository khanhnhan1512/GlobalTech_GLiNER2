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
import json
import logging
import os
import sys
import time
from typing import Optional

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
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_pipeline")

# ---------------------------------------------------------------------------
# Local imports (after sys.path setup)
# ---------------------------------------------------------------------------

from config import (  # noqa: E402
    PipelineConfig,
    CANONICAL_LABELS,
    STANDARD_DESCRIPTIONS,
)
from evaluate import extract_labels_from_data  # noqa: E402
from data_normalize import normalise_and_merge, split_train_val, print_normalise_report  # noqa: E402
from evaluate import evaluate, save_results, load_results, print_evaluation_summary  # noqa: E402
from train import load_base_model, load_finetuned_model, finetune  # noqa: E402
from report import generate_report  # noqa: E402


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
            model = load_base_model(cfg)

        entity_types = extract_labels_from_data(cfg.test_path) if cfg.open_label_mode else CANONICAL_LABELS
        if cfg.open_label_mode:
            logger.info("open_label_mode: using %d labels from test data", len(entity_types))

        result = evaluate(
            model=model,
            data_path=cfg.test_path,
            entity_types=entity_types,
            thresholds=cfg.eval_thresholds,
            batch_size=cfg.batch_size_inference,
            phase="phase1_baseline",
            model_name=cfg.model_name,
        )

        save_results(result, cfg.phase1_results_path)
        print_evaluation_summary(result)

    return model, result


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

        entity_types = extract_labels_from_data(cfg.test_path) if cfg.open_label_mode else CANONICAL_LABELS

        result = evaluate(
            model=model,
            data_path=cfg.test_path,
            entity_types=entity_types,
            thresholds=cfg.eval_thresholds,
            batch_size=cfg.batch_size_inference,
            phase="phase3_finetuned",
            model_name=cfg.model_name + " (fine-tuned)",
        )

        save_results(result, cfg.phase3_results_path)
        print_evaluation_summary(result)

    return result


def run_phase4(cfg: PipelineConfig, norm_result=None):
    """Phase 4 — Vietnamese Markdown report generation."""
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

    # Create output directories now that all overrides are applied.
    cfg.ensure_output_dirs()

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
    logger.info("  run_dir           = %s", cfg.run_dir)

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

    if args.skip_finetune:
        logger.info("--skip-finetune: stopping after Phase 1.")
        logger.info("Total pipeline time: %.1fs", time.perf_counter() - pipeline_start)
        return

    # Phase 2: Normalise + merge
    norm_result, train_split_path, val_split_path = run_phase2(cfg)

    # Phase 3a: Fine-tune (reuse loaded base model if available, else load fresh)
    if base_model is None:
        base_model = load_base_model(cfg)
    finetuned_model = run_phase3a(cfg, train_split_path, val_split_path, base_model=base_model)

    # Phase 3b: Re-evaluate fine-tuned model
    run_phase3b(cfg, model=finetuned_model)

    # Phase 4: Generate report
    run_phase4(cfg, norm_result=norm_result)

    total = time.perf_counter() - pipeline_start
    logger.info("=" * 60)
    logger.info("Pipeline complete in %.1f seconds.", total)
    logger.info("Results : %s", cfg.output_dir)
    logger.info("Report  : %s", cfg.report_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
