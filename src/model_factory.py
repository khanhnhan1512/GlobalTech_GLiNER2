"""
model_factory.py - Model loading for the BERT→Qwen NER pipeline.

Provides loaders for:
  1. Qwen fine-tuned NER backend (local adapter + BertLabelClassifier)
  2. LLM NER client (OpenRouter / any OpenAI-compatible API)
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from config import PipelineConfig

logger = logging.getLogger(__name__)


def load_llm_backend(
    cfg: "PipelineConfig",
    descriptions: Optional[Dict[str, str]] = None,
) -> "LLMNERClient":
    """Load LLM NER backend from config."""
    from llm_ner import LLMNERClient

    logger.info("Loading LLM NER backend: %s", cfg.llm_model)
    client = LLMNERClient(
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        api_key_env=cfg.llm_api_key_env,
        max_concurrent=cfg.llm_concurrency,
        temperature=cfg.llm_temperature,
        descriptions=descriptions,
    )
    logger.info("LLM NER backend loaded: %s", cfg.llm_model)
    return client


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
    if cfg.label_strategy == "bert":
        from bert_label_classifier import BertLabelClassifier
        if BertLabelClassifier.exists(cfg.run_dir):
            logger.info("BERT label classifier found — loading on CPU.")
            label_store = BertLabelClassifier.load_cpu(cfg.run_dir)
        else:
            logger.info("No BERT label classifier in run_dir — closed-label mode.")
    elif cfg.label_strategy == "frequency" and FrequencyLabelSelector.exists(cfg.run_dir):
        logger.info("Frequency label selector found — loading.")
        label_store = FrequencyLabelSelector.load(cfg.run_dir)
    elif cfg.label_strategy not in ("frequency", "bert") and LabelVectorStore.exists(cfg.run_dir):
        logger.info("FAISS label store found — loading.")
        label_store = LabelVectorStore.load(cfg.run_dir)
    else:
        logger.info("No label selector (strategy=%s) — closed-label mode.", cfg.label_strategy)

    from qwen_prompt import load_prompt_config, load_label_descriptions, load_label_descriptions_csv
    pcfg = load_prompt_config(cfg.run_dir)
    use_descriptions = bool(pcfg.get("use_label_descriptions", cfg.qwen_use_label_descriptions))
    descriptions = load_label_descriptions(cfg.run_dir)
    src = "run_dir"
    if use_descriptions and not descriptions and cfg.labels_csv_path and os.path.exists(cfg.labels_csv_path):
        descriptions = load_label_descriptions_csv(cfg.labels_csv_path)
        src = "labels_csv"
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
