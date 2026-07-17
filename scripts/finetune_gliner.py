#!/usr/bin/env python3
"""
Fine-tune urchade/gliner_multi-v2.1 (or any GLiNER checkpoint) on the open-label
NER training data, then save the adapter for downstream eval.

Usage:
    # Full run (all training data, 3 epochs)
    python scripts/finetune_gliner.py

    # Quick trial on a subset
    python scripts/finetune_gliner.py --max-train-samples 50000 --epochs 1

    # Resume from a mid-run checkpoint
    python scripts/finetune_gliner.py --resume-from output/gliner_finetuned/checkpoint-5000

    # After training, evaluate with:
    python scripts/eval_gliner_baseline.py --model output/gliner_finetuned/final --max-samples 5000
"""

import argparse
import json
import logging
import os
import re
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Reduce CUDA OOM from allocator fragmentation on shared GPUs. Must be set
# before torch initialises its CUDA caching allocator (i.e. before any CUDA op),
# so we set it at import time. User-provided value (if any) wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent
QWEN_RUN  = REPO_ROOT / "output" / "runs" / "open_cross_rich_v3"
LABELS_JSON = QWEN_RUN / "qwen_label_descriptions.json"


# ---------------------------------------------------------------------------
# Label loading
# ---------------------------------------------------------------------------

def load_labels(path: Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return list(data.keys()) if isinstance(data, dict) else list(data)


# ---------------------------------------------------------------------------
# Data conversion  (JSONL mention strings -> GLiNER word-token format)
# ---------------------------------------------------------------------------

# GLiNER splits text into words with this regex at inference time, so punctuation
# becomes its own token ("Washington." -> ["Washington", "."]). Training spans MUST
# be built over the same tokenisation: plain text.split() glues punctuation to the
# word, which teaches the model to predict "Washington." while gold (and inference)
# say "Washington" - scored as both a false positive and a false negative.
_TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")


def _tokenize_with_offsets(text: str) -> Tuple[List[str], Dict[int, int]]:
    """Tokenise like GLiNER; return (tokens, mapping char_index -> token_index)."""
    tokens: List[str] = []
    char_to_token: Dict[int, int] = {}
    for token_idx, match in enumerate(_TOKEN_RE.finditer(text)):
        tokens.append(match.group())
        for char_idx in range(match.start(), match.end()):
            char_to_token[char_idx] = token_idx
    return tokens, char_to_token


def convert_record(record: dict) -> Optional[dict]:
    """Convert one training record to GLiNER format.

    GLiNER expects:
        {"tokenized_text": [str, ...],
         "ner": [(start_word_idx, end_word_idx_inclusive, "LABEL"), ...]}

    Returns None if the record is empty or has no usable annotations.
    """
    text = record.get("input", "")
    if not text.strip():
        return None

    entities: dict = record.get("output", {}).get("entities", {})
    words, c2w = _tokenize_with_offsets(text)
    if not words:
        return None

    ner: List[Tuple[int, int, str]] = []
    for label, mentions in entities.items():
        if not label.strip():
            continue
        for mention in mentions:
            if not isinstance(mention, str):
                continue
            mention = mention.strip()
            if not mention:
                continue

            # Prefer case-sensitive match; fall back to case-insensitive.
            start_char = text.find(mention)
            if start_char == -1:
                start_char = text.lower().find(mention.lower())
            if start_char == -1:
                continue  # mention not found in text - skip

            end_char   = start_char + len(mention) - 1
            start_word = c2w.get(start_char)
            end_word   = c2w.get(end_char)

            if start_word is not None and end_word is not None and start_word <= end_word:
                ner.append((start_word, end_word, label))

    # Keep records even with zero annotations so the model sees negative examples.
    return {"tokenized_text": words, "ner": ner}


def load_and_convert(
    path: Path,
    max_samples: Optional[int],
    desc: str = "data",
) -> List[dict]:
    logger.info(f"Loading {desc}: {path}")
    out, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            rec = convert_record(json.loads(line))
            if rec is None:
                skipped += 1
            else:
                out.append(rec)
    total_ner = sum(len(r["ner"]) for r in out)
    logger.info(
        f"  {len(out)} examples loaded, {skipped} skipped, "
        f"{total_ner} NER spans ({total_ner/max(len(out),1):.1f}/ex avg)"
    )
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune GLiNER on open-label Vietnamese NER data"
    )
    parser.add_argument(
        "--train-file",
        default=str(REPO_ROOT / "data" / "train" / "train_final_85_rich_desc.jsonl"),
    )
    parser.add_argument(
        "--val-file",
        default=str(REPO_ROOT / "data" / "test" / "test_final_15_rich_desc.jsonl"),
        help="Validation file (first --max-val-samples lines used)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "output" / "gliner_finetuned"),
    )
    parser.add_argument(
        "--base-model",
        default="urchade/gliner_multi-v2.1",
        help="HuggingFace model ID or local path to start from",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Cap training examples (default: use all)",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=2000,
        help="Number of val examples (default: 2000)",
    )
    parser.add_argument("--epochs",     type=float, default=3.0)
    parser.add_argument("--batch-size", type=int,   default=8,
                        help="Per-device batch size (use 16+ on A100/H100)")
    parser.add_argument("--grad-accum", type=int,   default=2,
                        help="Gradient accumulation steps (effective BS = batch-size x grad-accum)")
    parser.add_argument("--lr",         type=float, default=1e-5,
                        help="Transformer backbone learning rate")
    parser.add_argument("--others-lr",  type=float, default=5e-5,
                        help="LR for span classifier and label projection layers")
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--save-steps",   type=int,   default=500)
    parser.add_argument("--logging-steps",type=int,   default=100)
    parser.add_argument("--resume-from",  default=None,
                        help="Resume training from a saved checkpoint directory")
    parser.add_argument("--fp16",  action="store_true", default=False,
                        help="Mixed-precision FP16 training (RTX 3070 and later)")
    parser.add_argument("--bf16",  action="store_true", default=False,
                        help="BF16 training (A100 / H100)")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader worker processes (0 = main process)")
    parser.add_argument("--log-file", default=None,
                        help="Also write logs to this file (default: <output-dir>/main.log). "
                             "Captures logger messages (script/gliner/transformers). To also "
                             "capture the training loss/progress lines, append '2>&1 | tee main.log'.")
    args = parser.parse_args()

    # --- File logging ------------------------------------------------------
    # basicConfig already streams to stdout; add a FileHandler on the root
    # logger so warnings (e.g. OOM skips) and info also persist to disk.
    log_path = Path(args.log_file) if args.log_file else Path(args.output_dir) / "main.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _file_handler = logging.FileHandler(log_path, encoding="utf-8")
    _file_handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s"))
    logging.getLogger().addHandler(_file_handler)
    logger.info(f"Logging to file: {log_path}")

    # --- Imports -----------------------------------------------------------
    try:
        from gliner import GLiNER
        from gliner.training import Trainer, TrainingArguments
    except ImportError:
        logger.error("gliner not installed. Run: pip install 'gliner>=0.2.25'")
        sys.exit(1)

    import torch

    # --- Mixed precision safety net ----------------------------------------
    # GLiNER's Trainer catches CUDA OOM inside training_step, empties the cache,
    # and returns a dummy loss WITHOUT running backward ("Skipping batch due to
    # CUDA OOM"). Under fp16 this starves the GradScaler of "inf checks" and, at
    # the next gradient-accumulation boundary, optimizer.step() crashes with:
    #   AssertionError: No inf checks were recorded for this optimizer.
    # bf16 needs no GradScaler, so it sidesteps the crash entirely and is the
    # preferred precision on A100/H100 anyway. Auto-upgrade fp16 -> bf16 when the
    # GPU supports it so a stray --fp16 on the server can't reintroduce the bug.
    if args.fp16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        logger.warning(
            "fp16 requested but this GPU supports bf16 - switching to bf16. "
            "fp16 + GLiNER's OOM-skip crashes the GradScaler "
            "('No inf checks were recorded for this optimizer')."
        )
        args.fp16 = False
        args.bf16 = True

    # --- Report the GPU actually in use ------------------------------------
    # CUDA_VISIBLE_DEVICES remaps the selected physical GPU to logical cuda:0,
    # so torch/log messages always say "GPU 0" even with CUDA_VISIBLE_DEVICES=1.
    # Print both so the real card and its free memory are unambiguous.
    if torch.cuda.is_available():
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "<all>")
        free_b, total_b = torch.cuda.mem_get_info(0)
        logger.info(
            f"CUDA: logical cuda:0 = physical GPU {cvd} | "
            f"{torch.cuda.get_device_name(0)} | "
            f"{free_b / 1e9:.1f} GB free / {total_b / 1e9:.1f} GB total"
        )
    else:
        logger.warning("No CUDA device available - training will run on CPU (very slow).")

    # --- Labels ------------------------------------------------------------
    if not LABELS_JSON.exists():
        logger.error(f"Labels file not found: {LABELS_JSON}")
        sys.exit(1)
    labels = load_labels(LABELS_JSON)
    logger.info(f"Entity types ({len(labels)}): {labels}")

    # --- Data --------------------------------------------------------------
    train_data = load_and_convert(Path(args.train_file), args.max_train_samples, "train")
    val_data   = load_and_convert(Path(args.val_file),   args.max_val_samples,   "val")

    if not train_data:
        logger.error("No training data loaded - check --train-file path")
        sys.exit(1)

    # --- Model -------------------------------------------------------------
    logger.info(f"Loading base model: {args.base_model}")
    model = GLiNER.from_pretrained(args.base_model)

    # --- Data collator (robust across GLiNER versions) -----------------------
    # GLiNER API varies significantly across versions:
    #   Newer (≥0.2.20): collate_raw_batch(raw_batch, entity_types=[...])
    #     → internally calls preprocess_example(b["tokenized_text"], b["ner"], class_to_ids)
    #     → returns aggregated dict ready for tokenize_and_prepare_labels
    #   Older: collate_fn expects pre-aggregated dict; preprocess_example has a
    #     different signature; internal key may be "entities" instead of "ner".
    def _make_collator(processor, entity_types):
        import inspect as _i

        classes_to_id = {label: idx for idx, label in enumerate(entity_types)}
        id_to_classes = {idx: label for idx, label in enumerate(entity_types)}

        # Detect newer API: collate_raw_batch accepts entity_types kwarg
        _crb_params = set(_i.signature(processor.collate_raw_batch).parameters) if hasattr(processor, "collate_raw_batch") else set()
        _newer_api = "entity_types" in _crb_params

        def _manual_aggregate(raw_batch):
            """Fallback for very old GLiNER: build aggregated dict manually."""
            tokens_list, ner_list = [], []
            for ex in raw_batch:
                tokens = ex.get("tokenized_text") or ex.get("tokens", [])
                ner_ids = []
                for span in ex.get("ner", []):
                    if len(span) == 3:
                        s, e, lbl = span
                        cid = classes_to_id.get(lbl)
                        if cid is not None:
                            ner_ids.append((s, e, cid))
                tokens_list.append(tokens)
                ner_list.append(ner_ids)
            return {
                "tokens": tokens_list,
                "classes_to_id": [classes_to_id] * len(tokens_list),
                "id_to_classes": [id_to_classes] * len(tokens_list),
                "ner": ner_list,
                "entities": ner_list,   # older GLiNER uses "entities" key
            }

        def _merge(agg, tokenized):
            """Merge tokenizer output with span tensors the model forward needs.

            tokenize_and_prepare_labels returns only {input_ids, attention_mask,
            words_mask, labels}. The model's forward also needs text_lengths,
            span_idx, span_mask from create_batch_dict output (agg).
            """
            out = dict(tokenized)
            # text_lengths = word-count per example (named seq_length in create_batch_dict)
            if "seq_length" in agg:
                out["text_lengths"] = agg["seq_length"]
            for key in ("span_idx", "span_mask"):
                if key in agg:
                    out[key] = agg[key]
            return out

        def collate(raw_batch):
            if not raw_batch:
                return {}

            n = len(raw_batch)
            # create_labels does batch["classes_to_id"][i] with integer i,
            # so classes_to_id MUST be a list of dicts, not a single dict.
            c2id_list = [classes_to_id] * n
            id2c_list = [id_to_classes] * n

            # Path A — newer GLiNER (≥0.2.20): collate_raw_batch accepts class_to_ids list
            if _newer_api:
                agg = processor.collate_raw_batch(
                    raw_batch,
                    class_to_ids=c2id_list,
                    id_to_classes=id2c_list,
                )
                tokenized = processor.tokenize_and_prepare_labels(agg, True)
                return _merge(agg, tokenized)

            # Path B — older GLiNER: try collate_raw_batch with per-example lists
            if hasattr(processor, "collate_raw_batch"):
                try:
                    agg = processor.collate_raw_batch(
                        raw_batch,
                        class_to_ids=c2id_list,
                        id_to_classes=id2c_list,
                    )
                    tokenized = processor.tokenize_and_prepare_labels(agg, True)
                    return _merge(agg, tokenized)
                except Exception as e:
                    logger.warning(f"collate_raw_batch failed ({e}), trying manual")

            # Path C — very old GLiNER: build aggregated dict manually and hope
            # the older model forward doesn't need span_idx/span_mask
            agg = _manual_aggregate(raw_batch)
            tokenized = processor.tokenize_and_prepare_labels(agg, True)
            return _merge(agg, tokenized)

        return collate

    data_collator = _make_collator(model.data_processor, labels)

    # --- Training arguments ------------------------------------------------
    import inspect as _inspect

    output_dir = Path(args.output_dir)

    # Build a full kwargs dict; then filter to only params the installed
    # GLiNER TrainingArguments actually accepts (some versions don't inherit
    # HF TrainingArguments and expose only a subset of fields).
    _all_ta_kwargs: dict = {
        "output_dir": str(output_dir),
        # Core
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        # Learning rates
        "learning_rate": args.lr,
        "others_lr": args.others_lr,
        "weight_decay": 0.01,
        "others_weight_decay": 0.01,
        "max_grad_norm": 1.0,
        # Schedule
        "lr_scheduler_type": "linear",
        "warmup_ratio": args.warmup_ratio,
        # Evaluation & checkpointing (evaluation_strategy for Transformers <4.45)
        "evaluation_strategy": "steps" if val_data else "no",
        "eval_strategy": "steps" if val_data else "no",   # newer alias
        "eval_steps": args.save_steps if val_data else None,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "load_best_model_at_end": bool(val_data),
        "metric_for_best_model": "eval_loss" if val_data else None,
        # Logging
        "logging_steps": args.logging_steps,
        "logging_first_step": True,
        # Precision
        "fp16": args.fp16,
        "bf16": args.bf16,
        # Data loading
        "dataloader_num_workers": args.workers,
        "dataloader_pin_memory": True,
        # GLiNER-specific
        "negatives": 1.0,
        # Misc
        "overwrite_output_dir": True,
        "report_to": "none",
        "seed": 42,
    }

    _ta_valid = set(_inspect.signature(TrainingArguments.__init__).parameters) - {"self"}
    _ta_kwargs = {k: v for k, v in _all_ta_kwargs.items() if k in _ta_valid}
    _ta_dropped = set(_all_ta_kwargs) - set(_ta_kwargs)
    if _ta_dropped:
        logger.info(f"TrainingArguments: skipped unsupported params: {sorted(_ta_dropped)}")

    # evaluation_strategy and eval_strategy are aliases; only keep one
    if "eval_strategy" in _ta_kwargs and "evaluation_strategy" in _ta_kwargs:
        del _ta_kwargs["evaluation_strategy"]

    training_args = TrainingArguments(**_ta_kwargs)

    # --- Trainer -----------------------------------------------------------
    # processing_class was introduced in Transformers 4.46; fall back to tokenizer
    tokenizer = model.data_processor.transformer_tokenizer
    try:
        import inspect as _inspect
        _trainer_params = set(_inspect.signature(Trainer.__init__).parameters)
        _trainer_kwargs = (
            {"processing_class": tokenizer}
            if "processing_class" in _trainer_params
            else {"tokenizer": tokenizer}
        )
    except Exception:
        _trainer_kwargs = {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_data,
        eval_dataset=val_data if val_data else None,
        **_trainer_kwargs,
    )

    eff_bs = args.batch_size * args.grad_accum
    logger.info(
        f"Training: {len(train_data)} examples | "
        f"{args.epochs} epochs | "
        f"effective BS={eff_bs} | "
        f"lr={args.lr} (backbone) / {args.others_lr} (head)"
    )

    trainer.train(resume_from_checkpoint=args.resume_from)

    # --- Save final model --------------------------------------------------
    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    logger.info(f"Final model saved: {final_dir}")

    # --- Print eval command -------------------------------------------------
    print("\n" + "=" * 64)
    print("Training complete. To evaluate the fine-tuned model:")
    print()
    print(f"  python scripts/eval_gliner_baseline.py \\")
    print(f"      --model {final_dir} \\")
    print(f"      --max-samples 5000")
    print()
    print("For a full eval on the entire test set (slow):")
    print()
    print(f"  python scripts/eval_gliner_baseline.py \\")
    print(f"      --model {final_dir}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
