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
# Prompt helpers - formats live in src/qwen_prompt.py (single source of truth,
# shared with qwen_ner.py + scripts/ner_gateway.py + scripts/ner_proxy.py).
# ---------------------------------------------------------------------------
from qwen_prompt import SYSTEM_PROMPT as _SYSTEM_PROMPT, build_user_message


def _build_user_message(
    text: str,
    entity_types: List[str],
    descriptions: Optional[Dict[str, str]] = None,
    use_descriptions: bool = False,
) -> str:
    """Thin wrapper over qwen_prompt.build_user_message (kept for callers/tests
    that import this name)."""
    return build_user_message(text, entity_types, descriptions, use_descriptions)


def _build_assistant_message(entities: Dict[str, List[str]]) -> str:
    """Convert {TYPE: [mention, ...]} dict -> JSON array string."""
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
    descriptions: Optional[Dict[str, str]] = None,
    use_descriptions: bool = False,
) -> str:
    """Build a single training example as a formatted chat string."""
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(
            text, entity_types, descriptions, use_descriptions)},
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


def _load_label_retriever(cfg: "PipelineConfig") -> Any:
    """Load the per-text label retriever used at inference, for hard-negative mining.

    Returns a retriever exposing ``.retrieve_batch(texts, top_k)`` and
    ``.all_labels`` - or None when no per-text retriever applies.

    - label_strategy='bert'  -> BertLabelClassifier on CPU (the production retriever
      for open_1k_v1). CPU keeps the GPU free for the Qwen model loaded next.
    - label_strategy='faiss' -> LabelVectorStore (semantic FAISS retrieval).
    - 'frequency' / anything else -> None. The frequency selector returns the SAME
      labels for every text, so it cannot supply per-text hard negatives; the
      dataset loader then falls back to random distractors.
    """
    try:
        if cfg.label_strategy == "bert":
            from bert_label_classifier import BertLabelClassifier
            if BertLabelClassifier.exists(cfg.run_dir):
                logger.info(
                    "Mod1: loading BERT retriever (CPU) from %s for hard-neg mining.",
                    cfg.run_dir,
                )
                return BertLabelClassifier.load_cpu(cfg.run_dir)
        elif cfg.label_strategy != "frequency":
            from label_store import LabelVectorStore
            if LabelVectorStore.exists(cfg.run_dir):
                logger.info(
                    "Mod1: loading FAISS label store from %s for hard-neg mining.",
                    cfg.run_dir,
                )
                return LabelVectorStore.load(cfg.run_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Mod1: could not load retriever for hard-neg mining: %s: %s",
            type(exc).__name__, exc,
        )
    return None


# Extra labels to over-fetch from the retriever so that, after removing any that
# coincide with the positives, enough hard negatives remain to fill the candidate
# list up to the target size.
_RETRIEVE_BUFFER = 16


def _build_candidate_labels(
    positives: List[str],
    retrieved: List[str],
    neg_pool: List[str],
    n_candidates: int,
    rng: "random.Random",
    exclude: Optional[Set[str]] = None,
) -> List[str]:
    """Build one example's candidate-label list so it matches the INFERENCE distribution.

    Mod 1 - closes the train/inference label-distribution gap. At inference each
    text gets ``top_k`` labels from the retriever (BERT). Training must mirror that:

      1. **Oracle positives** - every gold label of the example is always included,
         even if the retriever would have missed it. This guarantees the target
         JSON is always derivable from the prompt (a coherent SFT target).
      2. **Hard negatives** - fill the rest from ``retrieved`` (the SAME retriever
         used at inference), skipping any that are already positives. These are the
         near-miss labels the model must learn to *reject* - far harder, and far
         closer to inference, than the old random distractors.
      3. **Random padding** - only if the retriever returned too few labels, top up
         from ``neg_pool`` so every prompt reaches the target size.
      4. **Shuffle** (seeded) so the model can't learn a label's position.

    Total size targets ``n_candidates`` (or ``len(positives)`` if larger), matching
    the retriever's top-K at inference time.
    """
    pos = list(dict.fromkeys(p.upper() for p in positives))  # dedup, preserve order
    pos_set = set(pos)
    target = max(n_candidates, len(pos))

    # `exclude` = labels dropped by B2NER-style label dropout. Seeding `seen` with
    # them guarantees they are never re-introduced as a hard negative or random
    # pad, so a dropped gold label is truly absent from the prompt.
    excl = {e.upper() for e in exclude} if exclude else set()
    cands = list(pos)
    seen = set(pos_set) | excl
    # Hard negatives, preserving the retriever's ranking order. Cap-check BEFORE
    # appending so we never overshoot `target` (and so a positives-heavy example
    # whose len already meets target simply keeps its positives, adds nothing).
    for lab in retrieved:
        if len(cands) >= target:
            break
        L = str(lab).upper()
        if L in seen:
            continue
        cands.append(L)
        seen.add(L)

    # Pad with random negatives only if retrieval was insufficient.
    if len(cands) < target and neg_pool:
        remaining = [l.upper() for l in neg_pool if l.upper() not in seen]
        rng.shuffle(remaining)
        for L in remaining:
            if len(cands) >= target:
                break
            cands.append(L)
            seen.add(L)

    rng.shuffle(cands)
    return cands


def _load_jsonl_as_chat_dataset(
    path: str,
    entity_types: List[str],
    tokenizer: Any,
    max_seq_length: int = 512,
    return_tokenized: bool = False,
    *,
    retriever: Any = None,
    n_candidates: int = 20,
    seed: int = 42,
    split_name: str = "train",
    log_examples: int = 0,
    descriptions: Optional[Dict[str, str]] = None,
    use_descriptions: bool = False,
    label_dropout: float = 0.0,
) -> "datasets.Dataset":
    """Load a NER JSONL file and convert to a HuggingFace Dataset of chat strings.

    Mod 1 - the entity types listed in each training prompt are built by
    ``_build_candidate_labels``: all positive labels (oracle) + hard negatives
    mined from ``retriever`` (the SAME retriever used at inference), padded with
    random negatives only if needed, then shuffled. This makes the train prompt
    distribution match inference (same count ``n_candidates``, same hard, near-miss
    distractors) instead of the old "positives + 3 random distractors".

    When ``retriever`` is None the hard-negative source is unavailable and the
    function falls back to purely random distractors (a warning is logged by the
    caller) - kept so the pipeline still runs without a retriever.
    """
    import datasets as hf_datasets

    # Global negative pool - prefer the retriever's full label universe (matches
    # the inference label space); fall back to labels scanned from this file.
    neg_pool: List[str] = []
    if retriever is not None and getattr(retriever, "all_labels", None):
        neg_pool = list(retriever.all_labels)
    if not neg_pool:
        neg_pool = _collect_all_labels(path)
    if not neg_pool:
        neg_pool = list(entity_types)

    # Pass 1 - read all records so retrieval can be done in one batched call.
    raw_records: List[tuple] = []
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
            raw_records.append((text, entities))

    # Batch-retrieve hard-negative candidates from the SAME retriever used at
    # inference. One call over all texts is far cheaper than per-example calls.
    texts = [t for t, _ in raw_records]
    if retriever is not None and texts:
        top_k = min(n_candidates + _RETRIEVE_BUFFER, len(neg_pool))
        logger.info(
            "Mod1[%s]: mining hard negatives for %d texts via %s (top_k=%d) ...",
            split_name, len(texts), type(retriever).__name__, top_k,
        )
        retrieved_all = retriever.retrieve_batch(texts, top_k=top_k)
    else:
        retrieved_all = [[] for _ in texts]

    # Response template the completion-only collator searches for. If it gets
    # truncated away (target cut by max_seq_length), that example yields NO loss
    # signal - track it so silent training corruption becomes loud (see Mod 2).
    _resp_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _target_survives(ids: List[int]) -> bool:
        L = len(_resp_ids)
        for j in range(len(ids) - L, -1, -1):
            if ids[j:j + L] == _resp_ids:
                return True
        return False

    rng = random.Random(seed)
    records = []
    cand_count_sum = 0
    truncated_targets = 0
    dropout_examples = 0
    dropout_labels = 0
    for i, (text, entities) in enumerate(raw_records):
        positive_labels = (
            sorted({k.upper() for k in entities.keys()})
            if isinstance(entities, dict) else []
        )

        # ① B2NER-style random label dropout (TRAIN split only). Drop each gold
        #    label with prob `label_dropout`, but never all of them - keep >=1 so
        #    every example stays positive. A dropped label is removed from BOTH the
        #    candidate list (via `exclude=dropped`) and the assistant target (via
        #    `entities_for_target`), teaching the model to NOT emit a label that is
        #    absent from the prompt (mirrors a retriever miss at inference).
        dropped: Set[str] = set()
        entities_for_target = entities
        if (
            label_dropout > 0.0
            and split_name == "train"
            and isinstance(entities, dict)
            and len(positive_labels) >= 2
        ):
            kept = [L for L in positive_labels if rng.random() >= label_dropout]
            if not kept:  # never drop every positive - keep one at random
                kept = [rng.choice(positive_labels)]
            dropped = set(positive_labels) - set(kept)
            if dropped:
                positive_labels = kept
                entities_for_target = {
                    k: v for k, v in entities.items() if k.upper() not in dropped
                }
                dropout_examples += 1
                dropout_labels += len(dropped)

        per_example_types = _build_candidate_labels(
            positive_labels, retrieved_all[i], neg_pool, n_candidates, rng,
            exclude=dropped,
        )
        # Fallback: if no labels at all, use the global list
        if not per_example_types:
            per_example_types = list(entity_types)

        formatted = format_ner_example(
            text, entities_for_target, per_example_types, tokenizer,
            descriptions=descriptions, use_descriptions=use_descriptions,
        )
        tokens = tokenizer(formatted, truncation=True, max_length=max_seq_length)
        # CRITICAL: if truncation cut the assistant marker, the completion-only
        # collator labels this example all -100. With batch_size>1, a microbatch
        # of only such examples gives loss=NaN -> NaN grads -> the ENTIRE adapter
        # is corrupted (emits "!!!" -> eval all-zeros). DROP these examples; a
        # missing example is infinitely better than a poisoned training step.
        if not _target_survives(tokens["input_ids"]):
            truncated_targets += 1
            continue
        cand_count_sum += len(per_example_types)
        if return_tokenized:
            records.append({
                "input_ids": tokens["input_ids"],
                "attention_mask": tokens["attention_mask"],
            })
        else:
            formatted = tokenizer.decode(tokens["input_ids"], skip_special_tokens=False)
            records.append({"text": formatted})

        if log_examples and i < log_examples:
            logger.info("──── Mod1 %s sample %d ────", split_name, i)
            logger.info("  positives (%d): %s", len(positive_labels), positive_labels)
            if dropped:
                logger.info("  DROPPED gold labels (%d): %s", len(dropped), sorted(dropped))
            logger.info(
                "  candidates (%d, shuffled): %s",
                len(per_example_types), per_example_types,
            )
            logger.info("  TRAIN user message:\n%s", build_user_message(
                text, per_example_types, descriptions, use_descriptions))

    avg = cand_count_sum / len(records) if records else 0.0
    logger.info(
        "Loaded %d %s examples from %s - avg %.1f candidate labels/example (target=%d)",
        len(records), split_name, path, avg, n_candidates,
    )
    if label_dropout > 0.0 and split_name == "train":
        logger.info(
            "① Label-dropout p=%.2f: dropped labels on %d/%d examples "
            "(%.1f%%), %d gold labels removed total.",
            label_dropout, dropout_examples, len(raw_records),
            (dropout_examples / len(raw_records) * 100) if raw_records else 0.0,
            dropout_labels,
        )
    if truncated_targets:
        total = len(records) + truncated_targets
        pct = truncated_targets / total * 100 if total else 0.0
        emit = logger.error if pct >= 10 else logger.warning
        emit(
            "TARGET-TRUNCATION [%s]: DROPPED %d/%d examples (%.1f%%) whose assistant "
            "target was cut at max_seq_length=%d - keeping them would NaN-corrupt the "
            "adapter. If this %% is high, raise --qwen-seq-len (1280/1536) to keep more data.",
            split_name, truncated_targets, total, pct, max_seq_length,
        )
    return hf_datasets.Dataset.from_list(records)


# ---------------------------------------------------------------------------
# Non-finite-gradient guard
# ---------------------------------------------------------------------------

def _make_grad_guarded_trainer(base_cls, max_consecutive_skips: int = 30):
    """Return a subclass of ``base_cls`` (an SFTTrainer/Trainer) that SKIPS any
    optimizer step whose gradients are non-finite, instead of applying a NaN/Inf
    update that permanently corrupts the (LoRA) weights.

    Why this exists: bf16 training has no gradient scaler, so a single overflowing
    batch makes the gradient NaN -> the update poisons every parameter -> all
    subsequent forwards are NaN -> the whole adapter is dead (the server's
    "grad_norm finite for a few steps, then NaN forever" failure on H100). fp16's
    AMP scaler handles exactly this by skipping the step; we replicate that for
    bf16. A purely transient overflow is skipped and training continues healthily;
    a permanent divergence (``max_consecutive_skips`` skips in a row) stops the run
    gracefully so the post-train finite-check can still save the last good adapter.

    The guard runs at ``optimizer.step`` time, i.e. AFTER gradient-norm clipping
    (so a pure +/-Inf grad has already been clipped to 0 and is harmless; only true
    NaNs - which clipping turns into NaN, not 0 - need skipping here).
    """
    import torch as _torch
    import types as _types

    class _GradGuardedTrainer(base_cls):  # type: ignore[valid-type, misc]
        _gg_total_skips = 0
        _gg_consec_skips = 0

        def create_optimizer(self):
            optimizer = super().create_optimizer()
            inner = self.optimizer  # raw torch optimizer (accelerate wraps it later)
            orig_step = inner.step
            trainer = self

            # Accept _self (the optimizer instance) as first arg so that
            # types.MethodType makes this a proper bound method.  PyTorch 2.6+
            # patch_track_step_called requires step.__func__ to exist (it wraps
            # bound methods); plain closures lack __func__ and crash on scheduler
            # creation.  _self is unused - inner from the closure is authoritative.
            def _guarded_step(_self, *args, **kwargs):
                bad = False
                for group in inner.param_groups:
                    for p in group["params"]:
                        g = p.grad
                        if g is not None and not _torch.isfinite(g).all():
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    trainer._gg_total_skips += 1
                    trainer._gg_consec_skips += 1
                    logger.warning(
                        "Non-finite gradient -> SKIPPING optimizer step "
                        "(consecutive=%d, total=%d). Adapter weights protected.",
                        trainer._gg_consec_skips, trainer._gg_total_skips,
                    )
                    inner.zero_grad(set_to_none=True)
                    if trainer._gg_consec_skips >= max_consecutive_skips:
                        logger.error(
                            "%d consecutive non-finite gradient steps - training has "
                            "PERMANENTLY diverged. Stopping gracefully so the last "
                            "good adapter can be saved. Investigate the env "
                            "(bitsandbytes/torch version, GPU, QWEN_ATTN_IMPL).",
                            trainer._gg_consec_skips,
                        )
                        trainer.control.should_training_stop = True
                    return None
                trainer._gg_consec_skips = 0
                return orig_step(*args, **kwargs)

            # Bind as method so step.__func__ exists (required by PyTorch 2.6+).
            inner.step = _types.MethodType(_guarded_step, inner)
            return optimizer

    _GradGuardedTrainer.__name__ = f"GradGuarded{base_cls.__name__}"
    return _GradGuardedTrainer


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
    entity_types : list of entity type labels (derived from training data)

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

    if not entity_types:
        raise ValueError("entity_types must be provided - derive them via extract_labels_from_data(train_path)")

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
    # Mod 1 - load the SAME retriever used at inference so training prompts get
    # hard negatives matching the inference label distribution. Loaded once (CPU,
    # so it never fights the Qwen model for GPU) and shared across train + val.
    # The GPU is still free here: the Qwen model is loaded only in section 3.
    n_candidates = cfg.qwen_train_num_candidate_labels or cfg.label_store_top_k

    # Mod 2 - label descriptions. Load the label->description map from the labels
    # CSV and persist the prompt contract (map + on/off flag) to run_dir so EVERY
    # inference path (qwen_ner, gateway) reproduces the exact trained format.
    from qwen_prompt import load_label_descriptions_csv, save_prompt_artifacts
    use_descriptions = bool(getattr(cfg, "qwen_use_label_descriptions", False))
    descriptions = None
    if use_descriptions:
        if cfg.labels_csv_path and os.path.exists(cfg.labels_csv_path):
            descriptions = load_label_descriptions_csv(cfg.labels_csv_path)
            logger.info(
                "Mod2: label descriptions ON - %d descriptions from %s",
                len(descriptions), os.path.basename(cfg.labels_csv_path),
            )
        else:
            # Fallback: extract descriptions from entity_descriptions field in JSONL
            from evaluate import extract_label_schema_from_data
            _fallback = extract_label_schema_from_data(train_path)
            if _fallback:
                descriptions = _fallback
                logger.info(
                    "Mod2: label descriptions ON - %d descriptions extracted from training JSONL "
                    "(no --labels-csv provided).",
                    len(descriptions),
                )
            else:
                use_descriptions = False
                logger.warning(
                    "Mod2: qwen_use_label_descriptions=True but labels_csv_path is unset/"
                    "missing (%s) and no entity_descriptions found in training JSONL - "
                    "falling back to NAMES-ONLY.",
                    cfg.labels_csv_path or "<empty>",
                )
    # Persist the contract even when names-only, so inference matches deterministically.
    save_prompt_artifacts(cfg.run_dir, descriptions, use_descriptions)

    # Mod 2 prompts are long (~20 definitions, ~850 tokens). If max_seq_length is
    # too short the assistant JSON TARGET is truncated; the completion-only collator
    # then finds NO response tokens, loss becomes NaN, and the adapter is corrupted
    # (emits "!!!" garbage -> eval all-zeros). A warning alone was missed in practice
    # and cost a full training run, so AUTO-RAISE to a safe floor. To keep a short
    # seq for VRAM, disable descriptions via --qwen-no-label-descriptions instead.
    _SAFE_DESC_SEQ = 1024
    if use_descriptions and cfg.qwen_max_seq_length < _SAFE_DESC_SEQ:
        logger.warning(
            "Mod2: qwen_max_seq_length=%d is TOO SHORT for descriptioned prompts - "
            "it would truncate the assistant target and CORRUPT training (NaN loss -> "
            "garbage output). AUTO-RAISING to %d. If VRAM is tight, drop descriptions "
            "with --qwen-no-label-descriptions instead.",
            cfg.qwen_max_seq_length, _SAFE_DESC_SEQ,
        )
        cfg.qwen_max_seq_length = _SAFE_DESC_SEQ

    retriever = _load_label_retriever(cfg) if cfg.qwen_train_hard_negatives else None
    if not cfg.qwen_train_hard_negatives:
        logger.info(
            "Mod1 ablation: hard negatives DISABLED - using random distractors at "
            "%d candidate labels/prompt.", n_candidates,
        )
    if cfg.qwen_train_hard_negatives and retriever is None:
        logger.warning(
            "Mod1: no per-text retriever available (label_strategy=%s) - TRAIN prompts "
            "will use RANDOM distractors, so their distribution will NOT match BERT "
            "inference. To enable hard negatives, run BERT first (label_strategy='bert') "
            "so the classifier exists in run_dir: %s",
            cfg.label_strategy, cfg.run_dir,
        )
    elif retriever is not None:
        logger.info(
            "Mod1: hard-negative mining ON via %s - %d candidate labels/prompt "
            "(matches inference top-K).",
            type(retriever).__name__, n_candidates,
        )

    _label_dropout = float(getattr(cfg, "qwen_train_label_dropout", 0.0) or 0.0)
    if _label_dropout > 0.0:
        logger.info(
            "① B2NER label dropout ENABLED: p=%.2f (train split only).", _label_dropout,
        )
    train_dataset = _load_jsonl_as_chat_dataset(
        train_path, entity_types, tokenizer, cfg.qwen_max_seq_length,
        return_tokenized=not _use_text_field,
        retriever=retriever, n_candidates=n_candidates,
        seed=cfg.random_seed, split_name="train", log_examples=3,
        descriptions=descriptions, use_descriptions=use_descriptions,
        label_dropout=_label_dropout,
    )
    val_dataset = _load_jsonl_as_chat_dataset(
        val_path, entity_types, tokenizer, cfg.qwen_max_seq_length,
        return_tokenized=not _use_text_field,
        retriever=retriever, n_candidates=n_candidates,
        seed=cfg.random_seed + 1, split_name="val", log_examples=1,
        descriptions=descriptions, use_descriptions=use_descriptions,
    )

    # Free the retriever before Qwen training claims memory.
    if retriever is not None:
        try:
            if hasattr(retriever, "unload"):
                retriever.unload()
        except Exception:  # noqa: BLE001
            pass
        del retriever
        import gc
        gc.collect()

    # ------------------------------------------------------------------
    # 3. Model with 4-bit quantization
    # ------------------------------------------------------------------
    device_map = "auto" if torch.cuda.is_available() else "cpu"

    # Choose mixed-precision dtype based on GPU capability.
    # Ampere+ (sm_80+) supports BF16 natively (wider range, no overflow).
    # Older GPUs fall back to FP16 (requires AMP gradient scaler).
    # CRITICAL: bnb_4bit_compute_dtype and training fp16/bf16 MUST match -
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

    # CRITICAL: pin a stable attention backend. If flash-attn is installed (common
    # on H100/L40 servers, absent on most dev boxes), transformers auto-selects
    # flash_attention_2, which produces NaN gradients from step 1 when combined
    # with gradient checkpointing + bf16 + QLoRA on Hopper/Ada - the exact
    # "works locally, NaN on server" failure. SDPA is fast and numerically stable;
    # fall back to eager if a given transformers/GPU combo lacks an SDPA kernel.
    _attn_impl = os.environ.get("QWEN_ATTN_IMPL", "sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.qwen_model,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
            attn_implementation=_attn_impl,
        )
    except (ValueError, ImportError, RuntimeError) as _attn_exc:
        logger.warning(
            "attn_implementation=%s unavailable (%s) - falling back to eager.",
            _attn_impl, _attn_exc,
        )
        _attn_impl = "eager"
        model = AutoModelForCausalLM.from_pretrained(
            cfg.qwen_model,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
            attn_implementation="eager",
        )
    logger.info("Qwen attention backend pinned to: %s", _attn_impl)
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    # CRITICAL QLoRA stability step (was MISSING - root cause of the NaN divergence):
    # prepare_model_for_kbit_training upcasts LayerNorms + the LM head to fp32 and
    # enables input-grads. Without it, 4-bit + bf16 training can diverge to NaN
    # (grad_norm=nan from the first steps) - exactly what corrupted the adapter.
    # It also wires gradient checkpointing, which cuts activation memory so longer
    # (seq 1536) descriptioned prompts fit.
    from peft import prepare_model_for_kbit_training
    try:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    except TypeError:
        # Older peft signatures don't accept gradient_checkpointing_kwargs.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    logger.info("Applied prepare_model_for_kbit_training (fp32 norms + grad-checkpointing) for QLoRA stability.")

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
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        # Do NOT mask NaN/Inf losses behind the running-average in the logs - we
        # WANT to see a NaN loss immediately so the abort callback fires in the
        # first minute instead of after a full epoch on dead weights.
        logging_nan_inf_filter=False,
    )
    if "gradient_checkpointing_kwargs" in _sft_params:
        _sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if _use_text_field:
        _sft_kwargs["dataset_text_field"] = "text"
    if "packing" in _sft_params:
        _sft_kwargs["packing"] = False
    # CRITICAL: pin the trainer's truncation length to the SAME value used in data
    # prep. trl re-tokenizes the text field and otherwise truncates at its DEFAULT
    # (`max_length`=1024 in trl 1.x), which silently overrides --qwen-seq-len and
    # cuts the assistant target on long Mod-2 prompts -> all-(-100) batch -> NaN
    # loss -> 100% NaN adapter -> eval all-zero. This was THE root cause.
    if "max_length" in _sft_params:
        _sft_kwargs["max_length"] = cfg.qwen_max_seq_length
    elif "max_seq_length" in _sft_params:
        _sft_kwargs["max_seq_length"] = cfg.qwen_max_seq_length
    logger.info(
        "SFT truncation length pinned to %d (matches data prep; trl default 1024 "
        "would have cut targets -> NaN).", cfg.qwen_max_seq_length,
    )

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

    # Log-only NaN surfacer. We set logging_nan_inf_filter=False above so the logged
    # loss is truthful (transformers otherwise hides a NaN loss behind the running
    # average). We do NOT abort here - the grad-guard below handles non-finite
    # gradients gracefully by skipping the step, and decides when divergence is
    # permanent. This callback just makes the failure visible in the log.
    import math as _math
    from transformers import TrainerCallback

    class _NaNLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            for key in ("loss", "grad_norm"):
                v = logs.get(key)
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if _math.isnan(fv) or _math.isinf(fv):
                    logger.warning("Non-finite %s (=%s) logged at step %s.",
                                   key, v, state.global_step)
                    return

    _trainer_params = set(_inspect.signature(SFTTrainer.__init__).parameters)
    # Wrap the trainer with a non-finite-gradient guard (see _make_grad_guarded_trainer).
    _GuardedTrainer = _make_grad_guarded_trainer(SFTTrainer)
    _trainer_kwargs: dict = dict(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[_NaNLogCallback()],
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

    trainer = _GuardedTrainer(**_trainer_kwargs)

    logger.info("Starting SFT training...")
    trainer.train()

    _skips = getattr(trainer, "_gg_total_skips", 0)
    if _skips:
        logger.warning(
            "Grad-guard skipped %d non-finite optimizer step(s) during training. "
            "If this is a large fraction of steps the adapter is under-trained - "
            "investigate the env (bitsandbytes/torch version, GPU).", _skips,
        )

    # Guard: never save a NaN/Inf adapter (the all-zero-eval bug). Fail loudly HERE
    # rather than after a multi-hour eval on a corrupted model.
    _bad = 0
    for _name, _p in trainer.model.named_parameters():
        if _p.requires_grad and not torch.isfinite(_p).all():
            _bad += 1
    if _bad:
        raise RuntimeError(
            f"Training produced NaN/Inf in {_bad} trainable adapter tensors - the "
            "adapter is corrupted and would eval all-zero. Root cause is usually a "
            "truncated-target -> NaN-loss batch: ensure --qwen-seq-len covers the "
            "prompts AND that the SFT trainer's max_length matches it; consider "
            "lowering --qwen-lr. NOT saving this adapter."
        )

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
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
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
