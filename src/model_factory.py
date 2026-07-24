from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import PipelineConfig

logger = logging.getLogger(__name__)


def load_qwen_backend(cfg: "PipelineConfig") -> "QwenNERBackend":
    """Load fine-tuned Qwen NER backend with BERT label router.

    Loads BertLabelClassifier (when label_strategy='bert') or FAISS/frequency
    store, then wraps Qwen2.5 + QLoRA adapter for inference.
    """
    from qwen_ner import QwenNERBackend
    from label_store import LabelVectorStore, FrequencyLabelSelector

    best_adapter = os.path.join(cfg.qwen_adapter_dir, "best")
    adapter_dir = best_adapter if os.path.isdir(best_adapter) else cfg.qwen_adapter_dir

    label_store = None
    if getattr(cfg, "qwen_eval_full_label_set", False):
        # Unseen-label benchmark protocol: put the FULL label set in every prompt
        # instead of routing per text. A retriever trained on the stripped file
        # only knows the SEEN labels, so it could never propose a held-out one and
        # that group's recall would be 0 by construction - an artifact, not a
        # result. Training-time hard negatives (Mod 1) are unaffected: this only
        # changes how the EVAL backend picks prompt labels.
        logger.info(
            "qwen_eval_full_label_set=True - closed-label eval: passing the FULL "
            "label set in every prompt (label router bypassed)."
        )
    elif cfg.label_strategy == "bert":
        from bert_label_classifier import BertLabelClassifier
        if BertLabelClassifier.exists(cfg.run_dir):
            logger.info("BERT label classifier found - loading on CPU.")
            label_store = BertLabelClassifier.load_cpu(cfg.run_dir)
        else:
            logger.info("No BERT label classifier in run_dir - closed-label mode.")
    elif cfg.label_strategy == "frequency" and FrequencyLabelSelector.exists(cfg.run_dir):
        logger.info("Frequency label selector found - loading.")
        label_store = FrequencyLabelSelector.load(cfg.run_dir)
    elif cfg.label_strategy not in ("frequency", "bert") and LabelVectorStore.exists(cfg.run_dir):
        logger.info("FAISS label store found - loading.")
        label_store = LabelVectorStore.load(cfg.run_dir)
    else:
        logger.info("No label selector (strategy=%s) - closed-label mode.", cfg.label_strategy)

    from qwen_prompt import load_prompt_config, load_label_descriptions, load_label_descriptions_csv
    pcfg = load_prompt_config(cfg.run_dir)
    use_descriptions = bool(pcfg.get("use_label_descriptions", cfg.qwen_use_label_descriptions))
    descriptions = load_label_descriptions(cfg.run_dir)
    src = "run_dir"
    if use_descriptions and not descriptions and cfg.labels_csv_path and os.path.exists(cfg.labels_csv_path):
        descriptions = load_label_descriptions_csv(cfg.labels_csv_path)
        src = "labels_csv"
    if use_descriptions and not descriptions:
        # Mirror the training fallback: extract descriptions from entity_descriptions in the
        # training JSONL. Covers runs created before save_prompt_artifacts was wired in,
        # or downloaded run folders missing qwen_label_descriptions.json.
        from evaluate import extract_label_schema_from_data
        train_split = cfg.merged_train_path.replace(".jsonl", "_train_split.jsonl")
        for candidate in (train_split, cfg.train_company_path):
            if candidate and os.path.exists(candidate):
                descriptions = extract_label_schema_from_data(candidate)
                if descriptions:
                    src = f"train_jsonl_fallback ({os.path.basename(candidate)})"
                    break
        if not descriptions:
            logger.warning(
                "Mod2: use_descriptions=True but no descriptions found in run_dir, "
                "labels_csv, or train JSONL - falling back to names-only."
            )
            use_descriptions = False
    if use_descriptions:
        logger.info("Mod2: label descriptions enabled (%d from %s).", len(descriptions), src)

    constrained = bool(getattr(cfg, "qwen_constrained_decoding", False))
    if constrained:
        logger.info("Mod3: constrained decoding enabled.")

    logger.info("Loading Qwen NER backend: %s (adapter: %s)", cfg.qwen_model, adapter_dir)
    backend = QwenNERBackend(
        model_name=cfg.qwen_model,
        adapter_dir=adapter_dir,
        max_new_tokens=128,
        load_in_4bit=True,
        label_store=label_store,
        label_store_top_k=cfg.label_store_top_k,
        descriptions=descriptions,
        use_descriptions=use_descriptions,
        constrained_decoding=constrained,
    )
    return backend
