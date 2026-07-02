"""
label_store.py - Label stores for open-label NER retrieval.

Two strategies are provided:

1. LabelVectorStore (strategy='faiss')
   Embeds labels with a sentence-transformer + FAISS index.
   Retrieves a different top-K per text at inference time.
   Recall@20 ~4-5% on Vietnamese text (cross-modal semantic gap).

2. FrequencyLabelSelector (strategy='frequency')
   Counts label occurrences in training data; returns the same top-K
   most-frequent labels for every example.
   Recall@100 ~80% - dramatically better than FAISS for this task.
   No GPU, no embeddings, sub-millisecond inference overhead.

Usage
-----
    # FAISS strategy (original)
    store = LabelVectorStore.build(
        labels_csv="data/train/labels_dictionary_4k.csv",
        save_dir="output/runs/my_run",
    )
    store = LabelVectorStore.load("output/runs/my_run")

    # Frequency strategy (recommended)
    sel = FrequencyLabelSelector.build(
        train_path="data/train/train_open_10k.jsonl",
        save_dir="output/runs/my_run",
    )
    sel = FrequencyLabelSelector.load("output/runs/my_run")

    # Both expose the same retrieve_batch() interface:
    per_example = store.retrieve_batch(texts, top_k=20)
    per_example = sel.retrieve_batch(texts, top_k=100)
"""

from __future__ import annotations

import csv
import json
import logging
import os
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Filename constants inside save_dir
_INDEX_FILE = "label_store.faiss"
_LABELS_FILE = "label_store_labels.json"
_EMBEDDINGS_FILE = "label_store_embeddings.npy"
_FREQ_FILE = "label_freq.json"

# Default sentence-transformer model - multilingual, handles Vietnamese well
_DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class LabelVectorStore:
    """Wraps a FAISS index over label embeddings for top-K retrieval."""

    def __init__(
        self,
        labels: List[str],
        descriptions: List[str],
        embeddings: np.ndarray,
        index,  # faiss.Index
    ) -> None:
        self._labels = labels
        self._descriptions = descriptions
        self._embeddings = embeddings
        self._index = index

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        labels_csv: str,
        save_dir: str,
        embed_model: str = _DEFAULT_EMBED_MODEL,
    ) -> "LabelVectorStore":
        """Build the store from a CSV with columns: label, description.

        Embeds each label as: "<label>: <description>" so the vector
        captures both the label name and its meaning.

        Saves index + metadata to ``save_dir`` for fast reload.
        """
        import faiss
        from sentence_transformers import SentenceTransformer

        labels, descriptions = _load_labels_csv(labels_csv)
        logger.info(
            "Building label store: %d labels from %s",
            len(labels), os.path.basename(labels_csv),
        )

        # Embed "<label>: <description>" for richer semantic matching
        texts_to_embed = [f"{l}: {d}" for l, d in zip(labels, descriptions)]

        logger.info("Loading embedding model: %s", embed_model)
        embedder = SentenceTransformer(embed_model)

        logger.info("Embedding %d labels...", len(texts_to_embed))
        embeddings = embedder.encode(
            texts_to_embed,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,  # cosine similarity via inner product
            convert_to_numpy=True,
        )
        embeddings = embeddings.astype("float32")

        # Build flat inner-product index (= cosine sim since vectors are normalised)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        logger.info("FAISS index built: %d vectors, dim=%d", index.ntotal, dim)

        store = cls(labels, descriptions, embeddings, index)
        store.save(save_dir)
        return store

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, save_dir: str) -> None:
        """Save index + labels + embeddings to save_dir."""
        import faiss

        os.makedirs(save_dir, exist_ok=True)
        faiss.write_index(self._index, os.path.join(save_dir, _INDEX_FILE))
        with open(os.path.join(save_dir, _LABELS_FILE), "w", encoding="utf-8") as f:
            json.dump({"labels": self._labels, "descriptions": self._descriptions}, f,
                      ensure_ascii=False, indent=2)
        np.save(os.path.join(save_dir, _EMBEDDINGS_FILE), self._embeddings)
        logger.info("Label store saved to: %s", save_dir)

    @classmethod
    def load(cls, save_dir: str) -> "LabelVectorStore":
        """Load a previously built store from save_dir."""
        import faiss

        index_path = os.path.join(save_dir, _INDEX_FILE)
        labels_path = os.path.join(save_dir, _LABELS_FILE)
        embeddings_path = os.path.join(save_dir, _EMBEDDINGS_FILE)

        for p in (index_path, labels_path, embeddings_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Label store file not found: {p}\n"
                    "Run LabelVectorStore.build() first."
                )

        index = faiss.read_index(index_path)
        with open(labels_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        embeddings = np.load(embeddings_path)

        logger.info(
            "Label store loaded: %d labels from %s",
            index.ntotal, save_dir,
        )
        return cls(meta["labels"], meta["descriptions"], embeddings, index)

    @classmethod
    def exists(cls, save_dir: str) -> bool:
        """Return True if a saved store exists in save_dir."""
        return all(
            os.path.exists(os.path.join(save_dir, f))
            for f in (_INDEX_FILE, _LABELS_FILE, _EMBEDDINGS_FILE)
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query_text: str,
        top_k: int = 20,
        embedder=None,
    ) -> List[str]:
        """Return top-K labels most relevant to query_text."""
        return self.retrieve_batch([query_text], top_k=top_k, embedder=embedder)[0]

    def retrieve_batch(
        self,
        texts: List[str],
        top_k: int = 20,
        embedder=None,
    ) -> List[List[str]]:
        """Return per-example top-K label lists for a batch of texts.

        Parameters
        ----------
        texts    : list of input texts
        top_k    : number of labels to retrieve per text
        embedder : optional pre-loaded SentenceTransformer instance.
                   Pass one to avoid reloading the model on each call.

        Returns
        -------
        List of label lists, one per input text.
        """
        if embedder is None:
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer(_DEFAULT_EMBED_MODEL)

        query_vecs = embedder.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        k = min(top_k, len(self._labels))
        scores, indices = self._index.search(query_vecs, k)

        results = []
        for row_indices in indices:
            labels = [self._labels[i] for i in row_indices if i >= 0]
            results.append(labels)

        return results

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def all_labels(self) -> List[str]:
        return list(self._labels)

    def __len__(self) -> int:
        return len(self._labels)

    def __repr__(self) -> str:
        return f"LabelVectorStore({len(self._labels)} labels)"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _load_labels_csv(path: str) -> Tuple[List[str], List[str]]:
    """Load label,description pairs from CSV.

    Handles:
    - UTF-8 BOM (common in Excel exports)
    - Missing description column (uses empty string)
    - Duplicate labels (keeps first occurrence)
    """
    labels: List[str] = []
    descriptions: List[str] = []
    seen: set = set()

    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalise column names: strip whitespace, lowercase for lookup
            row_norm = {k.strip().lower(): v.strip() for k, v in row.items()}
            label = row_norm.get("label", "").strip().upper()
            desc = row_norm.get("description", "").strip()

            if not label or label in seen:
                continue

            seen.add(label)
            labels.append(label)
            descriptions.append(desc)

    logger.info("Loaded %d unique labels from %s", len(labels), os.path.basename(path))
    return labels, descriptions


# ---------------------------------------------------------------------------
# FrequencyLabelSelector - strategy='frequency'
# ---------------------------------------------------------------------------

class FrequencyLabelSelector:
    """Returns the top-K most frequent labels from training data for every example.

    Motivation
    ----------
    FAISS semantic retrieval gives recall@20 ~4-5% on this dataset because
    Vietnamese text and English label names live in different embedding spaces.
    Counting label occurrences in training data and returning the same top-K
    for every example gives recall@100 ~80%, at zero inference cost.

    The tradeoff: every example sees the same label set (no per-text
    specialisation), but the coverage is vastly better.

    Persistence
    -----------
    Saves/loads a single JSON file (label_freq.json) to save_dir.
    Compatible with LabelVectorStore.exists() check via a separate .exists().
    """

    def __init__(self, labels_by_freq: List[str]) -> None:
        """
        Parameters
        ----------
        labels_by_freq : labels sorted from most to least frequent.
        """
        self._labels = labels_by_freq

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        train_path: str,
        save_dir: str,
    ) -> "FrequencyLabelSelector":
        """Count label frequencies in a JSONL training file and save.

        Each line in the JSONL must have an ``"entities"`` key that is either:
        - a dict  {label: [mention, ...], ...}    (grouped format)
        - a list  [{text, label}, ...]             (flat format)

        Parameters
        ----------
        train_path : path to training JSONL file
        save_dir   : directory to save label_freq.json
        """
        from collections import Counter

        counter: Counter = Counter()
        skipped = 0

        with open(train_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue

                # Support multiple JSONL formats:
                # 1. {"entities": {label: [mentions]}}            - evaluate.py format
                # 2. {"entities": [{text, label}]}                - flat format
                # 3. {"output": {"entities": {label: [mentions]}}}- train_merged.jsonl (Qwen SFT)
                entities = obj.get("entities")
                if entities is None:
                    out = obj.get("output")
                    if isinstance(out, dict):
                        entities = out.get("entities")

                if isinstance(entities, dict):
                    for label in entities:
                        counter[label.upper()] += len(entities[label]) if isinstance(entities[label], list) else 1
                elif isinstance(entities, list):
                    for item in entities:
                        if isinstance(item, dict) and "label" in item:
                            counter[item["label"].upper()] += 1

        sorted_labels = [label for label, _ in counter.most_common()]
        logger.info(
            "FrequencyLabelSelector: %d unique labels from %s (skipped %d lines)",
            len(sorted_labels), os.path.basename(train_path), skipped,
        )

        selector = cls(sorted_labels)
        selector.save(save_dir)
        return selector

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, _FREQ_FILE)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"labels_by_freq": self._labels}, f, ensure_ascii=False)
        logger.info("FrequencyLabelSelector saved: %d labels → %s", len(self._labels), out_path)

    @classmethod
    def load(cls, save_dir: str) -> "FrequencyLabelSelector":
        freq_path = os.path.join(save_dir, _FREQ_FILE)
        if not os.path.exists(freq_path):
            raise FileNotFoundError(
                f"FrequencyLabelSelector file not found: {freq_path}\n"
                "Run FrequencyLabelSelector.build() first."
            )
        with open(freq_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        labels = data["labels_by_freq"]
        logger.info("FrequencyLabelSelector loaded: %d labels from %s", len(labels), save_dir)
        return cls(labels)

    @classmethod
    def exists(cls, save_dir: str) -> bool:
        return os.path.exists(os.path.join(save_dir, _FREQ_FILE))

    # ------------------------------------------------------------------
    # Retrieval - same interface as LabelVectorStore
    # ------------------------------------------------------------------

    def retrieve_batch(
        self,
        texts: List[str],
        top_k: int = 100,
        embedder=None,  # ignored - kept for API compatibility
    ) -> List[List[str]]:
        """Return the same top-K most frequent labels for every text.

        Parameters
        ----------
        texts  : list of input texts (only used to determine batch size)
        top_k  : number of labels to return per example
        embedder : unused - kept for drop-in compatibility with LabelVectorStore

        Returns
        -------
        List of label lists, one per input text (all identical).
        """
        top = self._labels[:top_k]
        return [top for _ in texts]

    def retrieve(
        self,
        query_text: str,
        top_k: int = 100,
        embedder=None,
    ) -> List[str]:
        return self._labels[:top_k]

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def all_labels(self) -> List[str]:
        return list(self._labels)

    def __len__(self) -> int:
        return len(self._labels)

    def __repr__(self) -> str:
        return f"FrequencyLabelSelector({len(self._labels)} labels)"
