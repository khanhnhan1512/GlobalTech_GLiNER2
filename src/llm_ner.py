"""
llm_ner.py - LLM-based NER via OpenRouter (or any OpenAI-compatible API).

Implements the NERBackend interface so it plugs directly into
the existing evaluation pipeline without changes to evaluate.py.

Supports any model available through OpenRouter or compatible endpoints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from ner_backend import NERBackend

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a Vietnamese Named Entity Recognition (NER) system.
Extract entities from the given Vietnamese text and return them as JSON.
You MUST output valid JSON only. No explanations, no markdown fences, no extra text."""

_USER_PROMPT_TEMPLATE = """\
Extract all named entities from the following Vietnamese text.

Entity types and definitions:
{entity_definitions}

Text: "{input_text}"

Output JSON format:
{{"entities": {{{entity_keys}}}}}

Rules:
1. Extract the EXACT text spans as they appear in the input — do not paraphrase or modify.
2. If no entities of a type exist, use an empty list [].
3. Include ALL entity type keys in the output.
4. Do not invent entities not present in the text.
5. Each entity value must be a list of strings."""


def _build_entity_definitions(entity_types: List[str], descriptions: Optional[Dict[str, str]] = None) -> str:
    if descriptions:
        return "\n".join(f"- {et}: {descriptions.get(et, et)}" for et in entity_types)
    return "\n".join(f"- {et}" for et in entity_types)


def _build_entity_keys(entity_types: List[str]) -> str:
    return ", ".join(f'"{et}": [...]' for et in entity_types)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```")


def _extract_json_from_text(text: str) -> Optional[Dict]:
    """Try to extract a JSON object from LLM response text."""
    text = text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code block
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try finding the first { ... } block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    return None


def _normalize_response(raw: Dict, entity_types: List[str]) -> Dict:
    """Normalize parsed JSON into the expected output format."""
    entities = raw.get("entities", raw)
    if not isinstance(entities, dict):
        entities = {}

    normalized = {}
    for et in entity_types:
        mentions = entities.get(et, entities.get(et.lower(), entities.get(et.upper(), [])))
        if isinstance(mentions, list):
            normalized[et] = [m for m in mentions if isinstance(m, str)]
        else:
            normalized[et] = []

    return {"entities": normalized}


# ---------------------------------------------------------------------------
# LLM NER Client
# ---------------------------------------------------------------------------

class LLMNERClient(NERBackend):
    """NER backend using an LLM via OpenAI-compatible API.

    Works with OpenRouter, OpenAI, Azure OpenAI, Ollama, vLLM, or any
    endpoint that implements the OpenAI chat completions API.

    Parameters
    ----------
    model : model identifier (e.g. "qwen/qwen3-30b-a3b-instruct-2507")
    api_key : API key (or reads from ``api_key_env`` environment variable)
    base_url : API base URL (default: OpenRouter)
    api_key_env : env var name for API key (default: "OPENROUTER_API_KEY")
    max_concurrent : max parallel API requests
    temperature : sampling temperature (0.0 for deterministic)
    max_retries : retries per request on transient errors
    timeout : per-request timeout in seconds
    descriptions : entity type descriptions for the prompt
    extra_body : extra parameters for the API request
    """

    def __init__(
        self,
        model: str = "qwen/qwen3-30b-a3b-instruct-2507",
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key_env: str = "OPENROUTER_API_KEY",
        max_concurrent: int = 10,
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout: float = 60.0,
        descriptions: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict] = None,
    ):
        self._model = model
        self._base_url = base_url
        self._max_concurrent = max_concurrent
        self._temperature = temperature
        self._max_retries = max_retries
        self._timeout = timeout
        self._descriptions = descriptions
        self._extra_body = extra_body or {}

        # Resolve API key
        self._api_key = api_key or os.getenv(api_key_env, "")
        if not self._api_key:
            raise ValueError(
                f"No API key provided. Set {api_key_env} environment variable "
                f"or pass api_key to LLMNERClient."
            )

        # Stats
        self._total_requests = 0
        self._total_successes = 0
        self._total_failures = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0

    @property
    def name(self) -> str:
        return self._model

    @property
    def supports_confidence(self) -> bool:
        return False

    @property
    def supports_threshold(self) -> bool:
        return False

    # -----------------------------------------------------------------------
    # Public API (NERBackend interface)
    # -----------------------------------------------------------------------

    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int = 8,
        threshold: float = 0.5,
        include_confidence: bool = False,
        **kwargs: Any,
    ) -> List[Dict]:
        """Extract entities from texts via LLM API.

        ``threshold`` is accepted but ignored (LLM returns all entities).
        ``include_confidence`` returns score=1.0 for all entities.
        """
        if not texts:
            return []

        logger.info(
            "LLM NER: processing %d texts via %s (concurrency=%d)",
            len(texts), self._model, self._max_concurrent,
        )

        results = self._run_batch(texts, entity_types)

        if include_confidence:
            results = self._add_dummy_confidence(results)

        self._log_stats()
        return results

    def close(self) -> None:
        self._log_stats()

    # -----------------------------------------------------------------------
    # Async batch processing
    # -----------------------------------------------------------------------

    def _run_batch(self, texts: List[str], entity_types: List[str]) -> List[Dict]:
        """Run async batch and return results."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Already in an async context — use nest_asyncio or thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self._async_batch(texts, entity_types))
                return future.result()
        else:
            return asyncio.run(self._async_batch(texts, entity_types))

    async def _async_batch(self, texts: List[str], entity_types: List[str]) -> List[Dict]:
        """Process all texts with concurrency control."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout,
        )

        semaphore = asyncio.Semaphore(self._max_concurrent)
        results: List[Optional[Dict]] = [None] * len(texts)

        async def process_one(idx: int, text: str) -> None:
            async with semaphore:
                results[idx] = await self._extract_single(client, text, entity_types)

        tasks = [process_one(i, t) for i, t in enumerate(texts)]

        # Process with progress logging
        total = len(tasks)
        done_count = 0
        for batch_start in range(0, total, self._max_concurrent * 2):
            batch_end = min(batch_start + self._max_concurrent * 2, total)
            batch = tasks[batch_start:batch_end]
            await asyncio.gather(*batch)
            done_count += len(batch)
            if total > 20:
                logger.info("LLM NER progress: %d/%d (%.0f%%)", done_count, total, done_count / total * 100)

        await client.close()

        # Fill any None results with empty entities
        empty = {"entities": {et: [] for et in entity_types}}
        return [r if r is not None else empty for r in results]

    async def _extract_single(
        self,
        client: Any,
        text: str,
        entity_types: List[str],
    ) -> Dict:
        """Call the LLM API for a single text with retry logic."""
        messages = self._build_messages(text, entity_types)

        for attempt in range(1, self._max_retries + 1):
            self._total_requests += 1
            try:
                kwargs: Dict[str, Any] = {
                    "model": self._model,
                    "messages": messages,
                    "temperature": self._temperature,
                }
                if self._extra_body:
                    kwargs["extra_body"] = self._extra_body

                response = await client.chat.completions.create(**kwargs)

                content = response.choices[0].message.content or ""

                # Track token usage
                if hasattr(response, "usage") and response.usage:
                    self._total_input_tokens += response.usage.prompt_tokens or 0
                    self._total_output_tokens += response.usage.completion_tokens or 0

                parsed = _extract_json_from_text(content)
                if parsed is not None:
                    self._total_successes += 1
                    return _normalize_response(parsed, entity_types)
                else:
                    logger.warning("LLM NER: JSON parse failed (attempt %d): %s...", attempt, content[:200])

            except Exception as exc:
                wait = min(2 ** attempt, 30)
                logger.warning("LLM NER: API error (attempt %d/%d): %s — retrying in %ds",
                               attempt, self._max_retries, str(exc)[:200], wait)
                if attempt < self._max_retries:
                    await asyncio.sleep(wait)

        self._total_failures += 1
        return {"entities": {et: [] for et in entity_types}}

    # -----------------------------------------------------------------------
    # Prompt building
    # -----------------------------------------------------------------------

    def _build_messages(self, text: str, entity_types: List[str]) -> List[Dict[str, str]]:
        entity_defs = _build_entity_definitions(entity_types, self._descriptions)
        entity_keys = _build_entity_keys(entity_types)
        user_content = _USER_PROMPT_TEMPLATE.format(
            entity_definitions=entity_defs,
            input_text=text,
            entity_keys=entity_keys,
        )
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _add_dummy_confidence(results: List[Dict]) -> List[Dict]:
        """Add score=1.0 to all entities for compatibility with include_confidence mode."""
        out = []
        for r in results:
            entities = r.get("entities", r)
            conf_entities = {}
            for etype, mentions in entities.items():
                conf_entities[etype] = [
                    {"text": m, "score": 1.0} if isinstance(m, str) else m
                    for m in mentions
                ]
            out.append({"entities": conf_entities})
        return out

    def _log_stats(self) -> None:
        if self._total_requests == 0:
            return
        logger.info(
            "LLM NER stats: %d requests, %d successes, %d failures, "
            "~%d input tokens, ~%d output tokens",
            self._total_requests, self._total_successes, self._total_failures,
            self._total_input_tokens, self._total_output_tokens,
        )
