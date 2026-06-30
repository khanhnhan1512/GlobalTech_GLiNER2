"""
ner_backend.py - Abstract NER backend interface.

Defines a common protocol that all NER backends must implement,
enabling the pipeline to swap between Qwen, LLM-based, or any
future NER engine without changing the evaluation or reporting logic.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class NERBackend(ABC):
    """Abstract base class for NER backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for reports (e.g. 'Qwen2.5-1.5B', 'Qwen3-30B')."""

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

        Returns list of {"entities": {"TYPE": ["mention", ...], ...}}
        """

    @property
    def supports_confidence(self) -> bool:
        return False

    @property
    def supports_threshold(self) -> bool:
        return False

    def close(self) -> None:
        """Release any resources (connections, GPU memory, etc.)."""
