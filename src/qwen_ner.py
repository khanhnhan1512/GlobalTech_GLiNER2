from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from ner_backend import NERBackend

# Prompt format is shared with training + serving - single source of truth.
from qwen_prompt import (
    SYSTEM_PROMPT as _SYSTEM_PROMPT,
    build_user_message,
    build_entity_label_schema,
)

logger = logging.getLogger(__name__)

# Regex fallback: matches {"text": "...", "label": "..."}
_ENTITY_RE = re.compile(
    r'\{\s*"text"\s*:\s*"([^"]+)"\s*,\s*"label"\s*:\s*"([^"]+)"\s*\}',
    re.DOTALL,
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
    """Convert [{text, label}, ...] -> {LABEL: [text, ...], ...}."""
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
    label_store : optional LabelVectorStore for open-label retrieval.
        When provided, each text gets its own top-K labels retrieved from
        the store at inference time instead of receiving the global label list.
        This solves the open-label problem: instead of cramming 7k+ labels
        into every prompt, each prompt only sees the ~20 most relevant ones.
    label_store_top_k : number of labels to retrieve per text (default 20)
    """

    def __init__(
        self,
        model_name: str,
        adapter_dir: str,
        max_new_tokens: int = 128,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        label_store: Optional[Any] = None,
        label_store_top_k: int = 20,
        descriptions: Optional[Dict[str, str]] = None,
        use_descriptions: bool = False,
        constrained_decoding: bool = False,
    ) -> None:
        self._model_name = model_name
        self._adapter_dir = adapter_dir
        self._max_new_tokens = max_new_tokens
        self._load_in_4bit = load_in_4bit
        self._device_map = device_map
        self._label_store = label_store
        self._label_store_top_k = label_store_top_k
        # Mod 2 - label descriptions in the prompt (must match training).
        self._descriptions = descriptions or {}
        self._use_descriptions = use_descriptions
        # Descriptioned prompts are much longer (~20 defs); a 1024 input cap would
        # truncate the Text. Give the input more room when descriptions are on.
        self._max_input_len = 2048 if use_descriptions else 1024
        # Mod 3 - constrained decoding (per-example label enum). Lazily probed.
        self._constrained = constrained_decoding
        self._constrained_ready: Optional[bool] = None  # None=unprobed, True/False after

        self._model: Any = None
        self._tokenizer: Any = None
        self._embedder: Any = None  # lazy-loaded SentenceTransformer for retrieval
        self._loaded = False
        # Diagnostics: parse-fail rate (raw output was non-empty but not valid JSON).
        self._parse_fail = 0
        self._nonempty_out = 0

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

        # Adapter is optional: with a real dir we load the fine-tuned LoRA; with an
        # empty/absent dir we evaluate the BASE model zero-shot (unseen-label
        # diagnostic). Load the tokenizer from the adapter when present, else from
        # the base model. local_files_only avoids a ~30s hub timeout offline.
        _have_adapter = bool(self._adapter_dir) and os.path.isdir(self._adapter_dir)
        _tok_src = self._adapter_dir if _have_adapter else self._model_name
        _local_only = os.path.isdir(_tok_src)

        logger.info("Loading Qwen tokenizer from: %s", _tok_src)
        self._tokenizer = AutoTokenizer.from_pretrained(
            _tok_src, trust_remote_code=True, local_files_only=_local_only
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
                local_files_only=True,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                device_map=self._device_map,
                trust_remote_code=True,
                local_files_only=True,
            )

        if _have_adapter:
            logger.info("Loading LoRA adapter: %s", self._adapter_dir)
            self._model = PeftModel.from_pretrained(base_model, self._adapter_dir)
        else:
            logger.warning(
                "No LoRA adapter (adapter_dir=%r) - evaluating the BASE model "
                "zero-shot. Diagnostic use only.", self._adapter_dir,
            )
            self._model = base_model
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

    def _ensure_embedder_loaded(self) -> None:
        """Lazy-load the SentenceTransformer used for label retrieval."""
        if self._embedder is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Label store retrieval requires: pip install sentence-transformers"
            ) from exc
        from label_store import _DEFAULT_EMBED_MODEL
        logger.info("Loading embedding model for label retrieval: %s", _DEFAULT_EMBED_MODEL)
        # local_files_only avoids HuggingFace hub timeout (~5 min) when offline
        self._embedder = SentenceTransformer(_DEFAULT_EMBED_MODEL, local_files_only=True)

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

        # Open-label mode: retrieve per-example labels from the label selector.
        # FrequencyLabelSelector returns the same top-K for every example (no
        # embeddings needed). LabelVectorStore does per-text FAISS retrieval
        # and requires the sentence-transformer embedder to be loaded first.
        per_example_labels: Optional[List[List[str]]] = None
        if self._label_store is not None:
            from label_store import FrequencyLabelSelector
            from bert_label_classifier import BertLabelClassifier
            _needs_embedder = not isinstance(
                self._label_store, (FrequencyLabelSelector, BertLabelClassifier)
            )

            if _needs_embedder:
                self._ensure_embedder_loaded()

            if isinstance(self._label_store, BertLabelClassifier):
                _strategy_name = "bert"
            elif isinstance(self._label_store, FrequencyLabelSelector):
                _strategy_name = "frequency"
            else:
                _strategy_name = "faiss"

            logger.info(
                "Retrieving top-%d labels per example (strategy=%s, pool=%d labels)...",
                self._label_store_top_k,
                _strategy_name,
                len(self._label_store),
            )
            per_example_labels = self._label_store.retrieve_batch(
                texts,
                top_k=self._label_store_top_k,
                embedder=self._embedder,
            )
            # Free GPU memory used by sentence-transformer embeddings before
            # starting Qwen generation (both compete for RTX 3070's 8GB VRAM).
            if _needs_embedder:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        total = len(texts)
        total_batches = (total + batch_size - 1) // batch_size
        log_every = max(1, total_batches // 100)  # log ~every 1%

        import torch as _torch
        _cuda_available = _torch.cuda.is_available()
        # Release CUDA allocator caches periodically to prevent CUDACachingAllocator
        # free_block corruption on long inference runs (typically > 3000 batches).
        _CACHE_CLEAR_INTERVAL = 100

        results = []
        for batch_idx, i in enumerate(range(0, total, batch_size)):
            batch_texts = texts[i : i + batch_size]
            batch_labels: Optional[List[List[str]]] = (
                per_example_labels[i : i + batch_size]
                if per_example_labels is not None
                else None
            )
            batch_results = self._run_batch(batch_texts, entity_types, batch_labels)
            results.extend(batch_results)
            logger.debug("Batch %d/%d done (%d results)", batch_idx + 1, total_batches, len(batch_results))

            if _cuda_available and batch_idx > 0 and batch_idx % _CACHE_CLEAR_INTERVAL == 0:
                _torch.cuda.empty_cache()

            if batch_idx % log_every == 0 or batch_idx == total_batches - 1:
                done = min(i + batch_size, total)
                pct = done / total * 100
                logger.info(
                    "Inference progress: %d/%d examples (%.1f%%) - batch %d/%d",
                    done, total, pct, batch_idx + 1, total_batches,
                )

        return results

    # Max entity types to include per prompt when no label store is available
    # (closed-label / fallback mode). With 7k+ labels, the prompt would overflow
    # the model's context window, so we cap at 50.
    _MAX_PROMPT_LABELS: int = 50

    def _labels_for(
        self,
        idx: int,
        entity_types: List[str],
        per_example_labels: Optional[List[List[str]]],
    ) -> List[str]:
        """Per-text candidate label LIST - used for both the prompt and (in
        constrained mode) the JSON-schema enum.
          - Open-label mode (label_store set): the retrieved labels for this text.
          - Closed-label / fallback: the global list, capped to avoid overflow.
        """
        if per_example_labels is not None:
            return list(per_example_labels[idx])
        return (
            list(entity_types) if len(entity_types) <= self._MAX_PROMPT_LABELS
            else list(entity_types[: self._MAX_PROMPT_LABELS])
        )

    def _make_prompt(self, text: str, labels: List[str]) -> str:
        """Apply the chat template to the shared NER user message (Mod 2 aware)."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(
                text, labels, self._descriptions, self._use_descriptions)},
        ]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    def _parse_counted(self, response: str) -> List[Dict[str, str]]:
        """Parse one response, tracking the parse-fail rate (non-empty output that
        yields no entities via JSON or regex). Lets us report Mod 3's before/after."""
        items = _parse_response(response)
        stripped = (response or "").strip()
        if stripped and stripped != "[]":
            self._nonempty_out += 1
            if not items:
                self._parse_fail += 1
        return items

    def _run_batch(
        self,
        texts: List[str],
        entity_types: List[str],
        per_example_labels: Optional[List[List[str]]] = None,
    ) -> List[Dict]:
        import torch

        # --- Mod 3: constrained decoding. Each example has its OWN label enum, so
        # we generate per example (effectively batch=1) - slower, but guarantees
        # valid JSON + in-enum labels. Only engages if lm-format-enforcer loads.
        if self._constrained and self._constrained_backend_ready():
            return [
                self._generate_constrained(
                    self._make_prompt(t, self._labels_for(i, entity_types, per_example_labels)),
                    self._labels_for(i, entity_types, per_example_labels),
                )
                for i, t in enumerate(texts)
            ]

        # --- Default: batched greedy generation ---
        prompts = [
            self._make_prompt(t, self._labels_for(i, entity_types, per_example_labels))
            for i, t in enumerate(texts)
        ]

        inputs = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._max_input_len,
        )

        device = next(self._model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        input_len = input_ids.shape[1]

        # Resolve EOS token id(s) - Qwen2.5 GenerationConfig has a list
        eos_id = self._model.generation_config.eos_token_id
        if eos_id is None:
            eos_id = self._tokenizer.eos_token_id

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )

        # Decode only the newly generated tokens
        new_tokens = output_ids[:, input_len:]
        decoded = self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        results = []
        for response in decoded:
            items = self._parse_counted(response)
            grouped = _group_by_label(items)
            results.append({"entities": grouped})

        return results

    # -----------------------------------------------------------------------
    # Mod 3 - constrained decoding helpers (HF generate path)
    # -----------------------------------------------------------------------
    def _constrained_backend_ready(self) -> bool:
        """Probe lm-format-enforcer once. Returns False (and logs) if unavailable
        so we degrade gracefully to unconstrained generation."""
        if self._constrained_ready is not None:
            return self._constrained_ready
        try:
            import lmformatenforcer  # noqa: F401
            from lmformatenforcer.integrations.transformers import (  # noqa: F401
                build_transformers_prefix_allowed_tokens_fn,
            )
            self._constrained_ready = True
            logger.info(
                "Mod3: constrained decoding ON (lm-format-enforcer). Generation runs "
                "per-example (batch=1) - slower but guarantees valid JSON + in-enum labels."
            )
        except Exception as exc:  # noqa: BLE001
            self._constrained_ready = False
            logger.warning(
                "Mod3: constrained decoding requested but lm-format-enforcer is "
                "unavailable (%s) - falling back to UNCONSTRAINED. "
                "Install: pip install lm-format-enforcer",
                exc,
            )
        return self._constrained_ready

    def _generate_constrained(self, prompt: str, labels: List[str]) -> Dict:
        """Generate one example constrained to the {text, label-enum} JSON schema."""
        import torch
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_transformers_prefix_allowed_tokens_fn,
        )

        schema = build_entity_label_schema(labels)
        if schema is None:
            return {"entities": {}}

        parser = JsonSchemaParser(schema)
        prefix_fn = build_transformers_prefix_allowed_tokens_fn(self._tokenizer, parser)

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self._max_input_len)
        device = next(self._model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        input_len = input_ids.shape[1]
        eos_id = self._model.generation_config.eos_token_id or self._tokenizer.eos_token_id

        with torch.no_grad():
            out = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=eos_id,
                prefix_allowed_tokens_fn=prefix_fn,
            )
        resp = self._tokenizer.batch_decode(out[:, input_len:], skip_special_tokens=True)[0]
        return {"entities": _group_by_label(self._parse_counted(resp))}

    def close(self) -> None:
        # Report parse-fail rate so Mod 3's before/after can be compared.
        if self._nonempty_out:
            rate = self._parse_fail / self._nonempty_out * 100
            logger.info(
                "QwenNER parse-fail rate: %d/%d non-empty outputs failed to parse (%.2f%%)  "
                "[constrained=%s, descriptions=%s]",
                self._parse_fail, self._nonempty_out, rate,
                self._constrained, self._use_descriptions,
            )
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
