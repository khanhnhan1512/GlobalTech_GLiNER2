"""
qwen_train.py - QLoRA SFT fine-tuning of Qwen2.5 for Vietnamese NER.

Approach
--------
Instruction-following / generative NER:
  Input  : "Extract named entities from the following Vietnamese text.\n
            Entity types: PERSON, ORGANIZATION, ...\n\nText: <text>"
  Output : JSON string  [{"text": "<mention>", "label": "<TYPE>"}, ...]

Training uses QLoRA (4-bit NF4 quantization + LoRA adapters) via the
``trl`` SFTTrainer so the same fine-tune loop works on 8 GB VRAM GPUs
(RTX 3070) with Qwen2.5-1.5B-Instruct.

Usage
-----
  Typically called by run_pipeline.py.  Can also be run standalone:

      python qwen_train.py \\
          --train data/train/train_split.jsonl \\
          --val   data/train/val_split.jsonl \\
          --model Qwen/Qwen2.5-1.5B-Instruct \\
          --output output/runs/qwen_v1/qwen_adapter \\
          --epochs 3
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from config import PipelineConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a Vietnamese named entity recognition (NER) assistant. "
    "Given a text, extract all named entities and return them as a JSON array. "
    "Each element must be an object with exactly two keys: "
    "\"text\" (the entity mention as it appears in the text) and "
    "\"label\" (the entity type in uppercase). "
    "If no entities are found, return an empty array []. "
    "Output ONLY valid JSON. Do not include any explanation."
)


def _build_user_message(text: str, entity_types: List[str]) -> str:
    types_str = ", ".join(entity_types)
    return (
        f"Entity types: {types_str}\n\n"
        f"Text: {text}"
    )


def _build_assistant_message(entities: Dict[str, List[str]]) -> str:
    """Convert {TYPE: [mention, ...]} dict → JSON array string."""
    items = []
    for label, mentions in entities.items():
        for mention in mentions:
            items.append({"text": mention, "label": label})
    return json.dumps(items, ensure_ascii=False)


def format_ner_example(
    text: str,
    entities: Dict[str, List[str]],
    entity_types: List[str],
    tokenizer: Any,
) -> str:
    """Build a single training example as a formatted chat string."""
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(text, entity_types)},
        {"role": "assistant", "content": _build_assistant_message(entities)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _collect_all_labels(path: str) -> List[str]:
    """Scan a JSONL file and return sorted list of all unique entity labels."""
    labels: Set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            entities = rec.get("entities") or rec.get("output", {}).get("entities", {})
            if isinstance(entities, dict):
                labels.update(k.upper() for k in entities.keys())
    return sorted(labels)


def _load_jsonl_as_chat_dataset(
    path: str,
    entity_types: List[str],
    tokenizer: Any,
    max_seq_length: int = 512,
    return_tokenized: bool = False,
) -> "datasets.Dataset":
    """Load a NER JSONL file and convert to HuggingFace Dataset of chat strings.

    For each example, the entity types listed in the prompt are:
      - all labels present in that example (positive labels)
      - a random sample of negative labels from the full dataset label pool
        (so the model learns to ignore types not present in the text)

    This makes the model robust to any label set at inference time,
    regardless of whether those labels were seen during training.
    """
    import datasets as hf_datasets

    # Build full label pool from the file for negative sampling
    all_labels = _collect_all_labels(path)
    # Fall back to entity_types if file scan yields nothing
    if not all_labels:
        all_labels = list(entity_types)

    # Number of negative (distractor) labels to add per example.
    # Cap at 3 to keep prompt length short (avg ~474 tok with 10; ~350 tok with 3).
    # For large label pools (>1000 labels) use 3 distractors — sufficient for training
    # the model to ignore irrelevant types without inflating seq_len.
    n_distractors = 3 if len(all_labels) > 100 else max(2, min(5, len(all_labels) // 3))

    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Support both {"text", "entities"} and {"input", "output": {"entities"}} formats
            text = rec.get("text") or rec.get("input", "")
            entities = rec.get("entities") or rec.get("output", {}).get("entities", {})
            if not text:
                continue

            # Per-example label list: positive labels + random distractors
            positive_labels = sorted({k.upper() for k in entities.keys()} if isinstance(entities, dict) else [])
            positive_set = set(positive_labels)
            negatives_pool = [l for l in all_labels if l not in positive_set]
            distractors = random.sample(negatives_pool, min(n_distractors, len(negatives_pool)))
            per_example_types = sorted(set(positive_labels + distractors))

            # Fallback: if no labels at all, use the global list
            if not per_example_types:
                per_example_types = list(entity_types)

            formatted = format_ner_example(text, entities, per_example_types, tokenizer)
            tokens = tokenizer(formatted, truncation=True, max_length=max_seq_length)
            if return_tokenized:
                records.append({
                    "input_ids": tokens["input_ids"],
                    "attention_mask": tokens["attention_mask"],
                })
            else:
                formatted = tokenizer.decode(tokens["input_ids"], skip_special_tokens=False)
                records.append({"text": formatted})

    logger.info("Loaded %d training examples from %s", len(records), path)
    return hf_datasets.Dataset.from_list(records)


# ---------------------------------------------------------------------------
# QLoRA fine-tuning
# ---------------------------------------------------------------------------

def finetune_qwen(
    cfg: "PipelineConfig",
    train_path: str,
    val_path: str,
    entity_types: Optional[List[str]] = None,
) -> str:
    """Fine-tune Qwen2.5 with QLoRA for NER.

    Parameters
    ----------
    cfg : PipelineConfig with Qwen fields set
    train_path : path to training JSONL (already split)
    val_path : path to validation JSONL
    entity_types : list of entity type labels (defaults to CANONICAL_LABELS)

    Returns
    -------
    Path to the saved LoRA adapter directory.
    """
    try:
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForCausalLM,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model, TaskType
        from trl import SFTTrainer, SFTConfig
        # trl 1.x: top-level; trl 2.x: trl.trainer.utils; trl 3.x+: removed entirely
        try:
            from trl import DataCollatorForCompletionOnlyLM
        except ImportError:
            try:
                from trl.trainer.utils import DataCollatorForCompletionOnlyLM
            except ImportError:
                # Local fallback for trl 3.x+ where the class was removed
                class DataCollatorForCompletionOnlyLM:  # type: ignore[no-redef]
                    def __init__(self, response_template, tokenizer, **_kw):
                        self._tmpl = (
                            response_template if isinstance(response_template, list)
                            else tokenizer.encode(response_template, add_special_tokens=False)
                        )
                        self._pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

                    def __call__(self, features):
                        max_len = max(len(f["input_ids"]) for f in features)
                        input_ids_out, attn_out, labels_out = [], [], []
                        for f in features:
                            ids = list(f["input_ids"])
                            pad = max_len - len(ids)
                            input_ids_out.append(ids + [self._pad_id] * pad)
                            attn_out.append([1] * len(ids) + [0] * pad)
                            tlen = len(self._tmpl)
                            start = next(
                                (j + tlen for j in range(len(ids) - tlen, -1, -1)
                                 if ids[j:j + tlen] == self._tmpl),
                                -1,
                            )
                            lbl = ([-100] * start + ids[start:] if start >= 0 else [-100] * len(ids))
                            labels_out.append(lbl + [-100] * pad)
                        return {
                            "input_ids": torch.tensor(input_ids_out, dtype=torch.long),
                            "attention_mask": torch.tensor(attn_out, dtype=torch.long),
                            "labels": torch.tensor(labels_out, dtype=torch.long),
                        }
    except ImportError as exc:
        raise ImportError(
            "Qwen fine-tuning requires: trl>=1.0.0  peft>=0.11  bitsandbytes>=0.43\n"
            "Install: pip install trl peft bitsandbytes"
        ) from exc

    if entity_types is None:
        from config import CANONICAL_LABELS
        entity_types = CANONICAL_LABELS

    logger.info("=" * 60)
    logger.info("Qwen QLoRA Fine-tuning")
    logger.info("  model        : %s", cfg.qwen_model)
    logger.info("  train_path   : %s", train_path)
    logger.info("  val_path     : %s", val_path)
    logger.info("  output_dir   : %s", cfg.qwen_adapter_dir)
    logger.info("  epochs       : %d", cfg.qwen_epochs)
    logger.info("  batch_size   : %d", cfg.qwen_batch_size)
    logger.info("  lora_r       : %d", cfg.qwen_lora_r)
    logger.info("=" * 60)

    os.makedirs(cfg.qwen_adapter_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Tokenizer
    # ------------------------------------------------------------------
    logger.info("Loading tokenizer: %s", cfg.qwen_model)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.qwen_model, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Detect trl API version early so dataset format can be chosen correctly.
    # trl 3.x removed dataset_text_field from SFTConfig; in that case we must
    # return pre-tokenized {"input_ids", "attention_mask"} instead of {"text"}.
    import inspect as _inspect
    _sft_params = set(_inspect.signature(SFTConfig.__init__).parameters)
    _use_text_field = "dataset_text_field" in _sft_params

    # ------------------------------------------------------------------
    # 2. Datasets
    # ------------------------------------------------------------------
    train_dataset = _load_jsonl_as_chat_dataset(
        train_path, entity_types, tokenizer, cfg.qwen_max_seq_length,
        return_tokenized=not _use_text_field,
    )
    val_dataset = _load_jsonl_as_chat_dataset(
        val_path, entity_types, tokenizer, cfg.qwen_max_seq_length,
        return_tokenized=not _use_text_field,
    )

    # ------------------------------------------------------------------
    # 3. Model with 4-bit quantization
    # ------------------------------------------------------------------
    device_map = "auto" if torch.cuda.is_available() else "cpu"

    # Choose mixed-precision dtype based on GPU capability.
    # Ampere+ (sm_80+) supports BF16 natively (wider range, no overflow).
    # Older GPUs fall back to FP16 (requires AMP gradient scaler).
    # CRITICAL: bnb_4bit_compute_dtype and training fp16/bf16 MUST match —
    # mismatching (e.g. float16 compute + no fp16 flag) causes NaN LoRA weights
    # via unscaled float16 gradient overflow, especially on long training runs.
    _use_bf16 = False
    _use_fp16 = False
    _compute_dtype = torch.float16
    if torch.cuda.is_available():
        try:
            major, _ = torch.cuda.get_device_capability()
            _use_bf16 = major >= 8  # Ampere+ (A100, 3090, 4090, …)
        except Exception:
            pass
        if not _use_bf16:
            _use_fp16 = True
        _compute_dtype = torch.bfloat16 if _use_bf16 else torch.float16

    logger.info(
        "Loading model with QLoRA (4-bit NF4) on device_map=%s  bf16=%s  fp16=%s",
        device_map, _use_bf16, _use_fp16,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=_compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.qwen_model,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    # ------------------------------------------------------------------
    # 4. LoRA config
    # ------------------------------------------------------------------
    lora_config = LoraConfig(
        r=cfg.qwen_lora_r,
        lora_alpha=cfg.qwen_lora_alpha,
        lora_dropout=cfg.qwen_lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=cfg.qwen_lora_target_modules,
    )

    # ------------------------------------------------------------------
    # 5. SFT training
    # ------------------------------------------------------------------
    best_adapter_dir = os.path.join(cfg.qwen_adapter_dir, "best")

    # _sft_params / _use_text_field already computed in section 1 above
    _sft_kwargs: dict = dict(
        output_dir=cfg.qwen_adapter_dir,
        num_train_epochs=cfg.qwen_epochs,
        per_device_train_batch_size=cfg.qwen_batch_size,
        per_device_eval_batch_size=cfg.qwen_batch_size,
        gradient_accumulation_steps=cfg.qwen_grad_accum,
        learning_rate=cfg.qwen_lr,
        fp16=_use_fp16,
        bf16=_use_bf16,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        gradient_checkpointing=False,
        dataloader_num_workers=0,
    )
    if _use_text_field:
        _sft_kwargs["dataset_text_field"] = "text"
    if "packing" in _sft_params:
        _sft_kwargs["packing"] = False

    sft_config = SFTConfig(**_sft_kwargs)

    # Compute loss ONLY on assistant response tokens (not prompt/system/user).
    # Use token IDs to avoid tokenization-in-isolation vs in-context mismatch.
    response_template_ids = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template_ids,
        tokenizer=tokenizer,
    )

    _trainer_params = set(_inspect.signature(SFTTrainer.__init__).parameters)
    _trainer_kwargs: dict = dict(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    # Pass tokenizer under the right param name depending on trl version
    if "tokenizer" in _trainer_params:
        _trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in _trainer_params:
        _trainer_kwargs["processing_class"] = tokenizer
    # peft_config accepted in trl 1.x; trl 2.x+ uses get_peft_model instead
    if "peft_config" in _trainer_params:
        _trainer_kwargs["peft_config"] = lora_config
    else:
        from peft import get_peft_model
        _trainer_kwargs["model"] = get_peft_model(model, lora_config)

    trainer = SFTTrainer(**_trainer_kwargs)

    logger.info("Starting SFT training...")
    trainer.train()

    # Save best adapter
    logger.info("Saving best adapter to %s", best_adapter_dir)
    trainer.model.save_pretrained(best_adapter_dir)
    tokenizer.save_pretrained(best_adapter_dir)

    logger.info("Qwen fine-tuning complete. Adapter saved to: %s", best_adapter_dir)
    return best_adapter_dir


# ---------------------------------------------------------------------------
# CLI (standalone usage)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    _src = os.path.dirname(os.path.abspath(__file__))
    if _src not in sys.path:
        sys.path.insert(0, _src)

    parser = argparse.ArgumentParser(description="Standalone Qwen QLoRA fine-tuning")
    parser.add_argument("--train", required=True, help="Training JSONL path")
    parser.add_argument("--val", required=True, help="Validation JSONL path")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output", default="output/qwen_adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    from config import PipelineConfig
    cfg = PipelineConfig()
    cfg.qwen_model = args.model
    cfg.qwen_adapter_dir = args.output
    cfg.qwen_epochs = args.epochs
    cfg.qwen_batch_size = args.batch_size

    result = finetune_qwen(cfg, args.train, args.val)
    print(f"Adapter saved to: {result}")
