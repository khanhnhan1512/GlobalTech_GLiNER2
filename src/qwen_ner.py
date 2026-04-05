"""
qwen_ner.py - QwenNERBackend: local generative NER via a fine-tuned Qwen2.5 model.

Loads a base Qwen2.5 model with a LoRA adapter (saved by qwen_train.py) and
implements the NERBackend interface so it slots into the same evaluation
pipeline as GLiNER2Backend and LLMNERClient without any changes to evaluate.py.

Inference strategy
------------------
- 4-bit quantization for low VRAM usage (same as training)
- Batched generation: multiple texts in one call via padding
- Output parsed as JSON; falls back to regex extraction on parse failure
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from ner_backend import NERBackend

logger = logging.getLogger(__name__)

# Regex fallback: matches {"text": "...", "label": "..."}
_ENTITY_RE = re.compile(
    r'\{\s*"text"\s*:\s*"([^"]+)"\s*,\s*"label"\s*:\s*"([^"]+)"\s*\}',
    re.DOTALL,
)

_SYSTEM_PROMPT = (
    "You are a Vietnamese named entity recognition (NER) assistant. "
    "Given a text, extract all named entities and return them as a JSON array. "
    "Each element must be an object with exactly two keys: "
    "\"text\" (the entity mention as it appears in the text) and "
    "\"label\" (the entity type in uppercase). "
    "If no entities are found, return an empty array []. "
    "Output ONLY valid JSON. Do not include any explanation."
)


def _parse_response(response_text: str) -> List[Dict[str, str]]:
    """Parse LLM output into list of {text, label} dicts.

    Tries JSON first; falls back to regex extraction.
    """
    text = response_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [
                item for item in parsed
                if isinstance(item, dict) and "text" in item and "label" in item
            ]
    except (json.JSONDecodeError, ValueError):
        pass

    # Regex fallback
    return [
        {"text": m.group(1), "label": m.group(2)}
        for m in _ENTITY_RE.finditer(response_text)
    ]


def _group_by_label(items: List[Dict[str, str]]) -> Dict[str, List[str]]:
    """Convert [{text, label}, ...] → {LABEL: [text, ...], ...}."""
    result: Dict[str, List[str]] = {}
    for item in items:
        label = item.get("label", "").upper()
        text = item.get("text", "").strip()
        if label and text:
            result.setdefault(label, []).append(text)
    return result


class QwenNERBackend(NERBackend):
    """NER backend using a locally fine-tuned Qwen2.5 model.

    Parameters
    ----------
    model_name : base model HuggingFace ID (e.g. 'Qwen/Qwen2.5-1.5B-Instruct')
    adapter_dir : path to LoRA adapter directory saved by qwen_train.py
    max_new_tokens : max tokens to generate per response
    load_in_4bit : use 4-bit quantization (recommended for 8GB VRAM)
    device_map : 'auto' to let transformers decide (default)
    """

    def __init__(
        self,
        model_name: str,
        adapter_dir: str,
        max_new_tokens: int = 512,
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ) -> None:
        self._model_name = model_name
        self._adapter_dir = adapter_dir
        self._max_new_tokens = max_new_tokens
        self._load_in_4bit = load_in_4bit
        self._device_map = device_map

        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                "QwenNERBackend requires: peft>=0.6, bitsandbytes>=0.41\n"
                "Install: pip install peft bitsandbytes"
            ) from exc

        logger.info("Loading Qwen tokenizer from adapter: %s", self._adapter_dir)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._adapter_dir, trust_remote_code=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"  # left-pad for batch generation

        logger.info("Loading base model: %s", self._model_name)
        if self._load_in_4bit and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                quantization_config=bnb_config,
                device_map=self._device_map,
                trust_remote_code=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                device_map=self._device_map,
                trust_remote_code=True,
            )

        logger.info("Loading LoRA adapter: %s", self._adapter_dir)
        self._model = PeftModel.from_pretrained(base_model, self._adapter_dir)
        self._model.eval()
        self._loaded = True
        logger.info("QwenNERBackend ready.")

    @property
    def name(self) -> str:
        return f"Qwen-NER ({self._model_name})"

    @property
    def supports_confidence(self) -> bool:
        return False

    @property
    def supports_threshold(self) -> bool:
        return False

    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int = 4,
        threshold: float = 0.0,
        include_confidence: bool = False,
        **kwargs: Any,
    ) -> List[Dict]:
        self._ensure_loaded()

        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_results = self._run_batch(batch, entity_types)
            results.extend(batch_results)

        return results

    # Max entity types to include in a single inference prompt.
    # With 7k+ labels, the prompt becomes too long for the model's context window.
    # We cap at 50: enough to cover most examples' relevant labels while keeping
    # prompt length manageable (~750 tokens total at 50 labels × 15 chars).
    _MAX_PROMPT_LABELS: int = 50

    def _run_batch(self, texts: List[str], entity_types: List[str]) -> List[Dict]:
        import torch

        # Cap label list to avoid context overflow with large open-vocabulary sets.
        # Use a deterministic slice (first N sorted) so results are reproducible.
        if len(entity_types) > self._MAX_PROMPT_LABELS:
            display_types = entity_types[: self._MAX_PROMPT_LABELS]
        else:
            display_types = entity_types

        types_str = ", ".join(display_types)

        # Build prompts for the batch
        prompts = []
        for text in texts:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Entity types: {types_str}\n\nText: {text}",
                },
            ]
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(prompt)

        inputs = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )

        device = next(self._model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        input_len = input_ids.shape[1]

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        new_tokens = output_ids[:, input_len:]
        decoded = self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        results = []
        for response in decoded:
            items = _parse_response(response)
            grouped = _group_by_label(items)
            results.append({"entities": grouped})

        return results

    def close(self) -> None:
        if self._model is not None:
            import torch
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("QwenNERBackend: model unloaded, GPU memory released.")
