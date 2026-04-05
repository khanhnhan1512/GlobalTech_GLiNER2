"""
ner_backend.py - Abstract NER backend interface.

Defines a common protocol that all NER backends must implement,
enabling the pipeline to swap between GLiNER2, LLM-based, or any
future NER engine without changing the evaluation or reporting logic.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class NERBackend(ABC):
    """Abstract base class for NER backends.

    Any backend (GLiNER2, LLM API, future models) must implement
    ``batch_extract_entities`` with this signature so that
    ``evaluate.py`` can call it without knowing the backend type.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for reports (e.g. 'GLiNER2-BERT', 'Qwen3-30B')."""

    @abstractmethod
    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int = 8,
        threshold: float = 0.5,
        include_confidence: bool = False,
        **kwargs: Any,
    ) -> List[Dict]:
        """Extract entities from a batch of texts.

        Parameters
        ----------
        texts : list of input strings
        entity_types : canonical entity type labels
        batch_size : hint for batching (backends may ignore)
        threshold : confidence threshold (LLM backends may ignore)
        include_confidence : if True, return per-entity scores
        **kwargs : backend-specific options

        Returns
        -------
        List[Dict] where each dict has structure:
            {"entities": {"TYPE": ["mention", ...], ...}}
        or with confidence:
            {"entities": {"TYPE": [{"text": "mention", "score": 0.9}, ...], ...}}
        """

    @property
    def supports_confidence(self) -> bool:
        """Whether this backend can return per-entity confidence scores."""
        return False

    @property
    def supports_threshold(self) -> bool:
        """Whether this backend can filter by confidence threshold."""
        return False

    def close(self) -> None:
        """Release any resources (connections, GPU memory, etc.)."""


class GLiNER2Backend(NERBackend):
    """Wraps a loaded GLiNER2 model instance as a NER backend."""

    def __init__(self, model: Any, model_name: str = ""):
        self._model = model
        self._model_name = model_name or getattr(model, "name_or_path", "GLiNER2")

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def supports_confidence(self) -> bool:
        return True

    @property
    def supports_threshold(self) -> bool:
        return True

    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int = 8,
        threshold: float = 0.5,
        include_confidence: bool = False,
        **kwargs: Any,
    ) -> List[Dict]:
        return self._model.batch_extract_entities(
            texts,
            entity_types=entity_types,
            batch_size=batch_size,
            threshold=threshold,
            include_confidence=include_confidence,
            **kwargs,
        )

    @property
    def model(self) -> Any:
        """Access the underlying GLiNER2 model (needed for training)."""
        return self._model
