"""
train.py - LoRA fine-tuning of GLiNER2 on the merged Vietnamese NER dataset.

Steps
-----
1. Load the base GLiNER2 model.
2. Build a TrainingConfig with LoRA settings from PipelineConfig.
3. Instantiate GLiNER2Trainer and call .train().
4. Save the adapter (or full model if not LoRA).
5. Return the fine-tuned model ready for Phase 3 evaluation.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Optional

from config import PipelineConfig

logger = logging.getLogger(__name__)

# Subdirectory names searched (in priority order) when the trainer saves
# the adapter inside a subdirectory of lora_adapter_dir.
_ADAPTER_SUBDIRS = ["best", "final"]


def _resolve_adapter_dir(adapter_dir: str) -> Optional[str]:
    """Return the actual directory that contains a valid LoRA adapter.

    The trainer may save the adapter in subdirectories (e.g. ``best/``,
    ``final/``) rather than directly in *adapter_dir*.  We check:

    1. *adapter_dir* itself.
    2. ``best/`` and ``final/`` subdirectories (in that order).

    Returns the first path that has an ``adapter_config.json``, or ``None``.
    """
    _ensure_gliner2_on_path()
    from gliner2.training.lora import LoRAAdapterConfig  # type: ignore

    if LoRAAdapterConfig.is_adapter_path(adapter_dir):
        return adapter_dir

    for subdir in _ADAPTER_SUBDIRS:
        candidate = os.path.join(adapter_dir, subdir)
        if LoRAAdapterConfig.is_adapter_path(candidate):
            return candidate

    return None


def _ensure_gliner2_on_path() -> None:
    """Add the local GLiNER2 package to sys.path if not already installed."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    gliner2_pkg = os.path.join(project_root, "GLiNER2")
    if gliner2_pkg not in sys.path and os.path.isdir(gliner2_pkg):
        sys.path.insert(0, gliner2_pkg)
        logger.debug("Inserted %s into sys.path", gliner2_pkg)


def _apply_encoder_patch_if_needed(model: Any, cfg: PipelineConfig) -> None:
    """Apply truncation patch when using a custom encoder with limited max_position_embeddings."""
    if not cfg.encoder_override:
        return
    try:
        from transformers import AutoConfig
        from model_factory import _patch_encoder_truncation
        enc_cfg = AutoConfig.from_pretrained(cfg.encoder_override, trust_remote_code=True)
        max_pos = getattr(enc_cfg, "max_position_embeddings", None)
        if max_pos is not None and max_pos < 4096:
            _patch_encoder_truncation(model, max_pos)
            logger.info(
                "Encoder truncation patch applied on loaded model (max_position_embeddings=%d).",
                max_pos,
            )
    except Exception as exc:
        logger.warning("Could not apply encoder truncation patch: %s", exc)


def load_base_model(cfg: PipelineConfig) -> "GLiNER2":  # noqa: F821
    """Load GLiNER2 base model from HuggingFace or local directory."""
    _ensure_gliner2_on_path()
    from gliner2 import GLiNER2  # type: ignore

    logger.info("Loading base model: %s", cfg.model_name)
    model = GLiNER2.from_pretrained(cfg.model_name)
    logger.info("Base model loaded successfully.")
    return model


def load_finetuned_model(cfg: PipelineConfig) -> "GLiNER2":  # noqa: F821
    """Load the fine-tuned model from output directory.

    Tries LoRA adapter loading first, then falls back to full model load.
    """
    _ensure_gliner2_on_path()
    from gliner2 import GLiNER2  # type: ignore
    from gliner2.training.lora import load_lora_adapter, LoRAAdapterConfig  # type: ignore

    adapter_dir = cfg.lora_adapter_dir
    full_model_dir = cfg.finetuned_model_dir

    if cfg.use_lora:
        resolved_adapter = _resolve_adapter_dir(adapter_dir)
        if resolved_adapter:
            logger.info("Loading LoRA adapter from %s", resolved_adapter)
            base = GLiNER2.from_pretrained(cfg.model_name)
            load_lora_adapter(base, resolved_adapter)  # modifies base in-place, returns lora_layers dict
            logger.info("LoRA adapter loaded successfully.")
            _apply_encoder_patch_if_needed(base, cfg)
            return base

    full_model_config = os.path.join(full_model_dir, "config.json")
    if os.path.isfile(full_model_config):
        logger.info("Loading full fine-tuned model from %s", full_model_dir)
        model = GLiNER2.from_pretrained(full_model_dir)
        logger.info("Fine-tuned model loaded successfully.")
        _apply_encoder_patch_if_needed(model, cfg)
        return model

    raise FileNotFoundError(
        f"No fine-tuned model found. Expected LoRA adapter at '{adapter_dir}' "
        f"(checked for adapter_config.json) or full model at '{full_model_dir}' "
        f"(checked for config.json). Run the fine-tuning step first."
    )


def finetune(
    cfg: PipelineConfig,
    train_path: str,
    val_path: str,
    base_model: Optional["GLiNER2"] = None,  # noqa: F821
) -> "GLiNER2":  # noqa: F821
    """Fine-tune GLiNER2 using GLiNER2Trainer.

    Parameters
    ----------
    cfg        : PipelineConfig with all training hyperparameters.
    train_path : Path to training JSONL (merged + split).
    val_path   : Path to validation JSONL (company split).
    base_model : Pre-loaded GLiNER2 model, or None to load from cfg.model_name.

    Returns
    -------
    Fine-tuned GLiNER2 model instance.
    """
    _ensure_gliner2_on_path()
    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig  # type: ignore

    if base_model is None:
        base_model = load_base_model(cfg)

    # Build TrainingConfig
    save_dir = cfg.lora_adapter_dir if cfg.use_lora and cfg.save_adapter_only else cfg.finetuned_model_dir

    training_cfg = TrainingConfig(
        output_dir=save_dir,
        num_epochs=cfg.num_epochs,
        batch_size=cfg.batch_size_train,
        encoder_lr=cfg.encoder_lr,
        task_lr=cfg.task_lr,
        fp16=cfg.fp16,
        use_lora=cfg.use_lora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        lora_target_modules=cfg.lora_target_modules,
        save_adapter_only=cfg.save_adapter_only,
        eval_strategy=cfg.eval_strategy,
        early_stopping=cfg.early_stopping,
        early_stopping_patience=cfg.early_stopping_patience,
        scheduler_type=cfg.scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        # Windows: multiprocessing DataLoader workers cause MemoryError
        # when spawning large model processes. Use single-process loading.
        num_workers=0,
        pin_memory=False,
    )

    logger.info(
        "Starting fine-tuning: epochs=%d, batch=%d, lora=%s, fp16=%s",
        cfg.num_epochs, cfg.batch_size_train, cfg.use_lora, cfg.fp16,
    )
    logger.info("Train file : %s", train_path)
    logger.info("Val   file : %s", val_path)
    logger.info("Output dir : %s", save_dir)

    trainer = GLiNER2Trainer(base_model, training_cfg)

    try:
        trainer.train(train_data=train_path, eval_data=val_path)
    except Exception as exc:
        import traceback
        logger.error("Training failed: %s\n%s", exc, traceback.format_exc())
        raise

    logger.info("Fine-tuning complete. Model saved to: %s", save_dir)

    # Return the trained model directly from the trainer
    return trainer.model
