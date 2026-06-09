"""
model_factory.py - Flexible model loading for different encoder backends.

Supports:
  1. Standard GLiNER2 loading from a checkpoint (default)
  2. Building GLiNER2 from scratch with a custom encoder (e.g. XLM-RoBERTa, mDeBERTa)
  3. Loading LLM NER client for API-based inference
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from config import PipelineConfig

logger = logging.getLogger(__name__)


def _ensure_gliner2_on_path() -> None:
    """Add the local GLiNER2 package to sys.path if needed."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    gliner2_pkg = os.path.join(project_root, "GLiNER2")
    if gliner2_pkg not in sys.path and os.path.isdir(gliner2_pkg):
        sys.path.insert(0, gliner2_pkg)


def load_gliner2_model(cfg: "PipelineConfig") -> Any:
    """Load standard GLiNER2 from a pretrained checkpoint.

    This is the default loader — works with ``fastino/gliner2-base-v1``
    or any other full GLiNER2 checkpoint on HuggingFace.
    """
    _ensure_gliner2_on_path()
    from gliner2 import GLiNER2

    logger.info("Loading GLiNER2 model: %s", cfg.model_name)
    model = GLiNER2.from_pretrained(cfg.model_name)
    logger.info("GLiNER2 model loaded successfully.")
    return model


def build_gliner2_with_encoder(
    encoder_name: str,
    max_width: int = 8,
    counting_layer: str = "count_lstm",
    token_pooling: str = "first",
) -> Any:
    """Build a fresh GLiNER2 model with a custom encoder.

    The head weights (span_rep, classifier, count_pred, count_embed) are
    randomly initialised — fine-tuning is required.

    Parameters
    ----------
    encoder_name : HuggingFace model ID for the encoder
                   (e.g. "FacebookAI/xlm-roberta-base", "microsoft/mdeberta-v3-base")
    max_width : maximum span width for GLiNER2
    counting_layer : counting layer type
    token_pooling : token pooling strategy

    Returns
    -------
    GLiNER2 model instance with the specified encoder.
    """
    _ensure_gliner2_on_path()
    from transformers import AutoConfig, AutoTokenizer
    from gliner2.model import ExtractorConfig
    from gliner2.inference.engine import GLiNER2 as GLiNER2Engine

    logger.info("Building GLiNER2 with custom encoder: %s", encoder_name)

    # Build ExtractorConfig pointing to the new encoder
    config = ExtractorConfig(
        model_name=encoder_name,
        max_width=max_width,
        counting_layer=counting_layer,
        token_pooling=token_pooling,
    )

    # Load encoder config and tokenizer from the target encoder
    encoder_config = AutoConfig.from_pretrained(encoder_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(encoder_name, trust_remote_code=True)

    # Instantiate GLiNER2 directly (it inherits from Extractor → PreTrainedModel)
    # This gives a properly initialised nn.Module with all PyTorch internals intact.
    # Encoder weights come from encoder_name; head weights are randomly initialised.
    model = GLiNER2Engine(config, encoder_config=encoder_config, tokenizer=tokenizer)

    # Fix: XLM-RoBERTa has max_position_embeddings=514.
    # Sequences longer than this will crash both token_type_ids buffer expansion
    # and position embedding lookup. Patch the model to truncate to encoder's limit.
    max_pos = getattr(encoder_config, "max_position_embeddings", None)
    if max_pos is not None and max_pos < 4096:
        _patch_encoder_truncation(model, max_pos)
        logger.info(
            "XLM-R truncation patch applied (max_position_embeddings=%d).", max_pos
        )

    logger.info(
        "GLiNER2 built with encoder '%s' (hidden_size=%d). Heads randomly initialised.",
        encoder_name, model.hidden_size,
    )
    return model


def _patch_encoder_truncation(model: Any, max_position_embeddings: int) -> None:
    """Patch GLiNER2 to truncate sequences exceeding encoder's max length.

    XLM-RoBERTa (and RoBERTa) have max_position_embeddings=514, but positions
    start at 2 (0 and 1 are reserved), so the actual usable content length is
    max_position_embeddings - 2 = 512 tokens.

    GLiNER2's processor can generate sequences longer than this (text + schema
    tokens combined). The truncation must happen at the batch level — both
    input_ids/attention_mask AND mapped_indices/original_lengths must be
    consistently truncated before any encode/extract call.

    We patch two code paths:
      - _encode_batch: used during training
      - _extract_from_batch: used during inference (batch_extract_entities)
    """
    import types

    # XLM-R positions start at 2, so max usable tokens = max_position_embeddings - 2
    max_len = max_position_embeddings - 2  # 512 for XLM-R (514 - 2)

    def _truncate_batch(batch):
        """Truncate all sequence-length-dependent fields in a PreprocessedBatch."""
        if batch.input_ids.shape[1] <= max_len:
            return batch
        logger.debug(
            "Truncating batch seq_len %d → %d (encoder max_position_embeddings=%d)",
            batch.input_ids.shape[1], max_len, max_position_embeddings,
        )
        batch.input_ids = batch.input_ids[:, :max_len]
        batch.attention_mask = batch.attention_mask[:, :max_len]
        batch.original_lengths = [min(l, max_len) for l in batch.original_lengths]
        batch.mapped_indices = [mi[:max_len] for mi in batch.mapped_indices]
        return batch

    # Patch training path
    original_encode_batch = model._encode_batch

    def _patched_encode_batch(self, batch):
        return original_encode_batch(_truncate_batch(batch))

    model._encode_batch = types.MethodType(_patched_encode_batch, model)

    # Patch inference path
    original_extract_from_batch = model._extract_from_batch

    def _patched_extract_from_batch(self, batch, threshold, metadata_list,
                                     include_confidence, include_spans):
        return original_extract_from_batch(
            _truncate_batch(batch), threshold, metadata_list,
            include_confidence, include_spans,
        )

    model._extract_from_batch = types.MethodType(_patched_extract_from_batch, model)




def load_llm_backend(
    cfg: "PipelineConfig",
    descriptions: Optional[Dict[str, str]] = None,
) -> "LLMNERClient":
    """Load LLM NER backend from config.

    Parameters
    ----------
    cfg : PipelineConfig with LLM settings
    descriptions : entity type descriptions for the prompt
    """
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
    """Load a fine-tuned Qwen NER backend from the adapter saved in cfg.qwen_adapter_dir.

    Loads the appropriate label selector based on cfg.label_strategy:
    - 'frequency': FrequencyLabelSelector (top-K most frequent training labels)
    - 'faiss':     LabelVectorStore (per-text semantic retrieval)
    If neither selector file is found, falls back to closed-label mode.

    Parameters
    ----------
    cfg : PipelineConfig with qwen_model and qwen_adapter_dir set
    """
    from qwen_ner import QwenNERBackend
    from label_store import LabelVectorStore, FrequencyLabelSelector

    best_adapter = os.path.join(cfg.qwen_adapter_dir, "best")
    adapter_dir = best_adapter if os.path.isdir(best_adapter) else cfg.qwen_adapter_dir

    # Load whichever selector was built for this run
    label_store = None
    if cfg.label_strategy == "bert":
        from bert_label_classifier import BertLabelClassifier
        if BertLabelClassifier.exists(cfg.run_dir):
            logger.info(
                "BERT label classifier found in run_dir — loading on CPU for open-label retrieval "
                "(Qwen holds GPU; BERT runs on CPU at inference time)."
            )
            label_store = BertLabelClassifier.load_cpu(cfg.run_dir)
        else:
            logger.info(
                "No BERT label classifier in run_dir — using closed-label mode."
            )
    elif cfg.label_strategy == "frequency" and FrequencyLabelSelector.exists(cfg.run_dir):
        logger.info(
            "Frequency label selector found in run_dir — loading for open-label retrieval."
        )
        label_store = FrequencyLabelSelector.load(cfg.run_dir)
    elif cfg.label_strategy not in ("frequency", "bert") and LabelVectorStore.exists(cfg.run_dir):
        logger.info("Label store found in run_dir — loading for open-label retrieval.")
        label_store = LabelVectorStore.load(cfg.run_dir)
    else:
        logger.info(
            "No label selector in run_dir (strategy=%s) — using closed-label mode.",
            cfg.label_strategy,
        )

    # Mod 2 — reproduce the EXACT prompt format the model was trained with. The
    # prompt contract (descriptions map + on/off flag) was persisted to run_dir at
    # train time; it OVERRIDES the live cfg flag so a flag mismatch can't silently
    # move inference off-distribution.
    from qwen_prompt import (
        load_prompt_config,
        load_label_descriptions,
        load_label_descriptions_csv,
    )
    pcfg = load_prompt_config(cfg.run_dir)
    use_descriptions = bool(pcfg.get("use_label_descriptions", cfg.qwen_use_label_descriptions))
    descriptions = load_label_descriptions(cfg.run_dir)
    src = "run_dir"
    if use_descriptions and not descriptions and cfg.labels_csv_path and os.path.exists(cfg.labels_csv_path):
        descriptions = load_label_descriptions_csv(cfg.labels_csv_path)
        src = "labels_csv"
    if use_descriptions:
        logger.info(
            "Mod2: inference uses label descriptions (%d loaded from %s).",
            len(descriptions), src,
        )
    constrained = bool(getattr(cfg, "qwen_constrained_decoding", False))
    if constrained:
        logger.info("Mod3: constrained decoding requested for Qwen eval.")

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


def load_model_for_pipeline(
    cfg: "PipelineConfig",
    descriptions: Optional[Dict[str, str]] = None,
) -> Any:
    """Smart model loader — picks the right strategy based on config.

    Decision logic:
      - If ``cfg.encoder_override`` is set → build GLiNER2 with custom encoder
      - Otherwise → load standard GLiNER2 checkpoint
    """
    if cfg.encoder_override:
        return build_gliner2_with_encoder(
            encoder_name=cfg.encoder_override,
        )
    else:
        return load_gliner2_model(cfg)
