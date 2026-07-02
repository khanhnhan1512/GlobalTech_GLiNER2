"""
bert_label_classifier.py - Supervised multi-label classifier for label retrieval.

Trains a multilingual encoder (default: XLM-RoBERTa-base, 100 languages) to predict
which entity-type labels are present in a given text. At inference time, returns
text-specific top-K labels to feed into the Qwen NER prompt - replacing the static
frequency-based selection.

Architecture
------------
  XLM-RoBERTa-base (278M) → [CLS] embedding (768d) → Linear(768, num_labels) → Sigmoid
  Loss: BCEWithLogitsLoss with per-label pos_weight to handle extreme class imbalance
        (each doc has ~5 positive labels out of 3997 → 99.9% negatives)

Interface (same as LabelVectorStore / FrequencyLabelSelector)
-----------------------------------------------------------
  cls.build(train_path, save_dir)          -> BertLabelClassifier
  cls.load(save_dir)                       -> BertLabelClassifier
  cls.exists(save_dir)                     -> bool
  .retrieve_batch(texts, top_k, embedder)  -> List[List[str]]
  .retrieve(text, top_k)                   -> List[str]
  .all_labels                              -> List[str]
  len(selector)                            -> int

Usage
-----
  # Training (one-time, ~2-4h on RTX 3070)
  selector = BertLabelClassifier.build(
      train_path="output/runs/qwen_open4k_v1/train_merged.jsonl",
      save_dir="output/runs/qwen_bert_v1",
  )

  # Inference
  selector = BertLabelClassifier.load("output/runs/qwen_bert_v1")
  labels_per_text = selector.retrieve_batch(texts, top_k=15)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Saved file names inside save_dir
_BERT_MODEL_DIR = "bert_label_classifier"
_LABEL_NAMES_FILE = "bert_label_names.json"

# Default pretrained model - multilingual, 278M params, 100 languages, max 512 tokens
_DEFAULT_BERT_MODEL = "FacebookAI/xlm-roberta-base"

# Training hyperparameters
_EPOCHS = 3
_BATCH_SIZE = 32
_LR = 2e-5
_VAL_RATIO = 0.05          # 5% val (284K docs → ~14K val, plenty)
_MAX_SEQ_LEN = 512         # XLM-R supports up to 512 tokens
_PATIENCE = 2              # early stopping patience (epochs)
_LOG_STEPS = 500           # log training loss every N steps


def _backup_existing_classifier(target_dir: str) -> Optional[str]:
    """Back up the BERT classifier artifacts in *target_dir* before they are overwritten.

    Used for in-place continued training (save_dir == load_dir), e.g. growing the
    "best" run open_1k_v1 with new labels. If continued training regresses, the
    previous model can be restored from the timestamped backup.

    Copies ``bert_label_classifier/`` and ``bert_label_names.json`` to a sibling
    ``.bak.<timestamp>`` location. Returns the backup suffix, or None if there was
    nothing to back up.
    """
    bert_dir = os.path.join(target_dir, _BERT_MODEL_DIR)
    names_file = os.path.join(target_dir, _LABEL_NAMES_FILE)
    if not (os.path.isdir(bert_dir) or os.path.exists(names_file)):
        return None

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backed_up = []
    if os.path.isdir(bert_dir):
        dst = f"{bert_dir}.bak.{stamp}"
        shutil.copytree(bert_dir, dst)
        backed_up.append(os.path.basename(dst))
    if os.path.exists(names_file):
        dst = f"{names_file}.bak.{stamp}"
        shutil.copy2(names_file, dst)
        backed_up.append(os.path.basename(dst))

    logger.info(
        "In-place update - backed up existing classifier before overwrite: %s",
        ", ".join(backed_up),
    )
    return stamp


class BertLabelClassifier:
    """Multilingual BERT multi-label classifier for text → top-K label prediction."""

    def __init__(
        self,
        model,          # transformers AutoModel
        tokenizer,      # transformers AutoTokenizer
        label_names: List[str],
        device: str,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._label_names = label_names
        self._device = device

    # ------------------------------------------------------------------
    # Construction - training
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        train_path: str,
        save_dir: str,
        bert_model: str = _DEFAULT_BERT_MODEL,
    ) -> "BertLabelClassifier":
        """Train multilingual BERT multi-label classifier on training JSONL.

        Supports the same JSONL formats as FrequencyLabelSelector:
          - {"input": "...", "output": {"entities": {label: [mentions]}}}
          - {"entities": {label: [mentions]}}
          - {"entities": [{text, label}]}

        Parameters
        ----------
        train_path : path to training JSONL (e.g. train_merged.jsonl)
        save_dir   : directory to save model + label names
        bert_model : HuggingFace model ID (default: FacebookAI/xlm-roberta-base)
        """
        import torch
        from transformers import AutoTokenizer, AutoModel
        from torch.utils.data import DataLoader, Dataset
        from torch import nn
        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup

        logger.info("BertLabelClassifier.build(): loading data from %s", train_path)

        # Step 1: Scan training data to collect label vocabulary
        label_names, examples = _load_train_data(train_path)
        num_labels = len(label_names)
        label_index = {l: i for i, l in enumerate(label_names)}
        logger.info("Vocabulary: %d labels, %d examples", num_labels, len(examples))

        # Step 2: Split train / val
        import random
        rng = random.Random(42)
        rng.shuffle(examples)
        val_n = max(500, int(len(examples) * _VAL_RATIO))
        val_examples = examples[:val_n]
        train_examples = examples[val_n:]
        logger.info("Split: %d train, %d val", len(train_examples), len(val_examples))

        # Step 3: Load tokenizer + model
        logger.info("Loading tokenizer and model: %s", bert_model)
        tokenizer = AutoTokenizer.from_pretrained(bert_model, use_fast=True)
        bert = AutoModel.from_pretrained(bert_model)

        device = "cuda" if _cuda_available() else "cpu"
        logger.info("Training on device: %s", device)

        # Linear classification head
        hidden_size = bert.config.hidden_size
        classifier_head = nn.Linear(hidden_size, num_labels)
        nn.init.xavier_uniform_(classifier_head.weight)
        nn.init.zeros_(classifier_head.bias)

        # Full model = BERT + head
        class _NERLabelModel(nn.Module):
            def __init__(self, bert, head):
                super().__init__()
                self.bert = bert
                self.head = head

            def forward(self, input_ids, attention_mask):
                out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                cls_emb = out.last_hidden_state[:, 0, :]  # [CLS] token
                return self.head(cls_emb)

        model = _NERLabelModel(bert, classifier_head).to(device)

        # Step 4: Compute pos_weight for each label (handles class imbalance)
        logger.info("Computing per-label positive weights...")
        pos_counts = np.zeros(num_labels, dtype=np.float32)
        for _, label_set in train_examples:
            for l in label_set:
                pos_counts[label_index[l]] += 1
        neg_counts = len(train_examples) - pos_counts
        # Clip to avoid division by zero and extreme weights (cap at 100)
        pos_counts = np.clip(pos_counts, 1, None)
        pos_weight = np.clip(neg_counts / pos_counts, 1.0, 100.0)
        pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32).to(device)

        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        # Step 5: Build DataLoader
        train_ds = _LabelDataset(train_examples, tokenizer, label_index, num_labels, _MAX_SEQ_LEN)
        val_ds = _LabelDataset(val_examples, tokenizer, label_index, num_labels, _MAX_SEQ_LEN)
        train_loader = DataLoader(train_ds, batch_size=_BATCH_SIZE, shuffle=True,
                                  num_workers=0, pin_memory=(device == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=_BATCH_SIZE * 2, shuffle=False,
                                num_workers=0, pin_memory=(device == "cuda"))

        # Step 6: Optimizer + scheduler
        optimizer = AdamW(model.parameters(), lr=_LR, weight_decay=0.01)
        total_steps = len(train_loader) * _EPOCHS
        warmup_steps = int(total_steps * 0.06)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        # Step 7: Training loop
        logger.info("Starting training: %d epochs, batch=%d, lr=%g", _EPOCHS, _BATCH_SIZE, _LR)
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        os.makedirs(save_dir, exist_ok=True)
        best_ckpt_path = os.path.join(save_dir, _BERT_MODEL_DIR, "best_state.pt")

        for epoch in range(1, _EPOCHS + 1):
            # --- Train ---
            model.train()
            running_loss = 0.0
            step = 0
            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                targets = batch["labels"].to(device)

                optimizer.zero_grad()
                logits = model(input_ids, attention_mask)
                loss = loss_fn(logits, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                running_loss += loss.item()
                step += 1
                if step % _LOG_STEPS == 0:
                    avg = running_loss / step
                    logger.info("  Epoch %d step %d/%d - train loss: %.4f",
                                epoch, step, len(train_loader), avg)

            avg_train_loss = running_loss / len(train_loader)

            # --- Validate ---
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    targets = batch["labels"].to(device)
                    logits = model(input_ids, attention_mask)
                    val_loss += loss_fn(logits, targets).item()
            avg_val_loss = val_loss / len(val_loader)

            logger.info("Epoch %d - train loss: %.4f, val loss: %.4f",
                        epoch, avg_train_loss, avg_val_loss)

            # Early stopping
            if avg_val_loss < best_val_loss - 1e-4:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                logger.info("  → New best val loss: %.4f (saved)", best_val_loss)
            else:
                patience_counter += 1
                logger.info("  → No improvement (%d/%d patience)", patience_counter, _PATIENCE)
                if patience_counter >= _PATIENCE:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        # Restore best weights
        if best_state is not None:
            model.load_state_dict(best_state)
            logger.info("Restored best model (val loss: %.4f)", best_val_loss)

        # Step 8: Save
        bert_save_dir = os.path.join(save_dir, _BERT_MODEL_DIR)
        os.makedirs(bert_save_dir, exist_ok=True)
        model.bert.save_pretrained(bert_save_dir)
        tokenizer.save_pretrained(bert_save_dir)
        # Save head weights separately
        torch.save(classifier_head.state_dict(),
                   os.path.join(bert_save_dir, "classifier_head.pt"))
        # Save label names
        with open(os.path.join(save_dir, _LABEL_NAMES_FILE), "w", encoding="utf-8") as f:
            json.dump({"label_names": label_names}, f, ensure_ascii=False)

        logger.info("BertLabelClassifier saved to: %s", bert_save_dir)

        # Move model to cpu before wrapping to free GPU for Qwen
        model.to("cpu")
        if _cuda_available():
            import torch
            torch.cuda.empty_cache()
            logger.info("GPU memory released after BERT training.")

        return cls(model, tokenizer, label_names, "cpu")

    # ------------------------------------------------------------------
    # Continued training - expand existing classifier with new labels
    # ------------------------------------------------------------------

    @classmethod
    def build_continued(
        cls,
        train_path: str,
        load_dir: str,
        save_dir: str,
        epochs: int = 2,
        lr: float = 1e-5,
    ) -> "BertLabelClassifier":
        """Continue training an existing classifier on new data, expanding with new labels.

        Loads the existing BERT encoder + head from load_dir, scans train_path for new
        labels not already in the existing vocabulary, expands the head (Xavier init for
        new neurons), then fine-tunes on the new data with a lower LR and fewer epochs.

        Parameters
        ----------
        train_path : path to new training JSONL (e.g. train_cluener_formatted.jsonl)
        load_dir   : directory of existing BertLabelClassifier (e.g. output/runs/open_1k_v1)
        save_dir   : where to save the updated model
        epochs     : fine-tuning epochs (default 2, lower than initial 3)
        lr         : learning rate (default 1e-5, lower than initial 2e-5)
        """
        import torch
        from transformers import AutoTokenizer, AutoModel
        from torch.utils.data import DataLoader
        from torch import nn
        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup

        # Step 1: Load existing model and label vocabulary
        bert_save_dir = os.path.join(load_dir, _BERT_MODEL_DIR)
        label_names_path = os.path.join(load_dir, _LABEL_NAMES_FILE)
        for p in (bert_save_dir, label_names_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Existing BertLabelClassifier not found: {p}\n"
                    "Provide a valid load_dir."
                )

        with open(label_names_path, "r", encoding="utf-8") as f:
            existing_label_names = json.load(f)["label_names"]
        existing_label_set = set(existing_label_names)

        logger.info("Loaded existing classifier: %d labels from %s", len(existing_label_names), load_dir)

        # Step 2: Load new training data, discover new labels
        new_label_names_all, examples = _load_train_data(train_path)
        new_labels = [l for l in new_label_names_all if l not in existing_label_set]
        logger.info(
            "New data: %d examples, %d total labels, %d NEW labels: %s",
            len(examples), len(new_label_names_all), len(new_labels), new_labels,
        )

        # Merged label list: existing labels first (indices preserved), new labels appended
        merged_label_names = existing_label_names + new_labels
        num_labels_old = len(existing_label_names)
        num_labels_new = len(merged_label_names)
        label_index = {l: i for i, l in enumerate(merged_label_names)}

        # Step 3: Load tokenizer + BERT encoder from existing checkpoint
        logger.info("Loading tokenizer and encoder from: %s", bert_save_dir)
        tokenizer = AutoTokenizer.from_pretrained(bert_save_dir, use_fast=True)
        bert = AutoModel.from_pretrained(bert_save_dir)
        hidden_size = bert.config.hidden_size

        # Step 4: Load existing head and expand if new labels exist
        old_head = nn.Linear(hidden_size, num_labels_old)
        head_path = os.path.join(bert_save_dir, "classifier_head.pt")
        old_head.load_state_dict(torch.load(head_path, map_location="cpu"))

        if new_labels:
            # Expand: new head with old weights copied, new neurons Xavier-initialised
            new_head = nn.Linear(hidden_size, num_labels_new)
            with torch.no_grad():
                new_head.weight[:num_labels_old] = old_head.weight
                new_head.bias[:num_labels_old] = old_head.bias
                nn.init.xavier_uniform_(new_head.weight[num_labels_old:].unsqueeze(0))
                nn.init.zeros_(new_head.bias[num_labels_old:])
            classifier_head = new_head
            logger.info(
                "Head expanded: %d → %d neurons (%d new labels)",
                num_labels_old, num_labels_new, len(new_labels),
            )
        else:
            classifier_head = old_head
            logger.info("No new labels - fine-tuning existing head only.")

        # Clean up old head reference before moving to device
        del old_head
        if _cuda_available():
            import torch as _t
            _t.cuda.empty_cache()
            _t.cuda.reset_peak_memory_stats()
            logger.info("GPU memory cleared before moving model to device")

        device = "cuda" if _cuda_available() else "cpu"
        logger.info("Fine-tuning on device: %s", device)

        class _NERLabelModel(nn.Module):
            def __init__(self, bert, head):
                super().__init__()
                self.bert = bert
                self.head = head
            def forward(self, input_ids, attention_mask):
                out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                return self.head(out.last_hidden_state[:, 0, :])

        model = _NERLabelModel(bert, classifier_head).to(device)

        # Step 5: pos_weight on new data only (fine-tuning signal)
        import numpy as np
        pos_counts = np.zeros(num_labels_new, dtype=np.float32)
        for _, label_set in examples:
            for l in label_set:
                if l in label_index:
                    pos_counts[label_index[l]] += 1
        neg_counts = len(examples) - pos_counts
        pos_counts = np.clip(pos_counts, 1, None)
        pos_weight = np.clip(neg_counts / pos_counts, 1.0, 100.0)
        pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32).to(device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        # Step 6: DataLoader
        import random
        rng = random.Random(42)
        rng.shuffle(examples)
        # Cap val at (len-1) so training always has ≥1 sample - gen data can be small.
        val_n = min(max(1, int(len(examples) * _VAL_RATIO)), len(examples) - 1)
        val_examples  = examples[:val_n]
        train_examples = examples[val_n:]
        logger.info("Split: %d train, %d val", len(train_examples), len(val_examples))

        train_ds = _LabelDataset(train_examples, tokenizer, label_index, num_labels_new, _MAX_SEQ_LEN)
        val_ds   = _LabelDataset(val_examples,   tokenizer, label_index, num_labels_new, _MAX_SEQ_LEN)
        train_loader = DataLoader(train_ds, batch_size=_BATCH_SIZE, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=_BATCH_SIZE * 2, shuffle=False, num_workers=0)

        # Step 7: Optimizer + scheduler (lower LR for continued training)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(total_steps * 0.06), total_steps
        )

        # Step 8: Fine-tuning loop
        logger.info("Continued fine-tuning: %d epochs, lr=%g", epochs, lr)
        best_val_loss = float("inf")
        best_state = None

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for step, batch in enumerate(train_loader, 1):
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                targets        = batch["labels"].to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(input_ids, attention_mask), targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += loss.item()
                if step % _LOG_STEPS == 0:
                    logger.info("  Epoch %d step %d/%d - loss: %.4f",
                                epoch, step, len(train_loader), running_loss / step)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                    val_loss += loss_fn(logits, batch["labels"].to(device)).item()
            avg_val = val_loss / len(val_loader)
            logger.info("Epoch %d - train: %.4f, val: %.4f", epoch, running_loss / len(train_loader), avg_val)

            if avg_val < best_val_loss - 1e-4:
                best_val_loss = avg_val
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                logger.info("  → New best val loss: %.4f", best_val_loss)

        if best_state is not None:
            model.load_state_dict(best_state)

        # Step 9: Save
        os.makedirs(save_dir, exist_ok=True)
        # In-place update (save_dir == load_dir): back up the existing classifier
        # first so the previous best model can be restored if this run regresses.
        if os.path.abspath(load_dir) == os.path.abspath(save_dir):
            _backup_existing_classifier(save_dir)
        out_bert_dir = os.path.join(save_dir, _BERT_MODEL_DIR)
        os.makedirs(out_bert_dir, exist_ok=True)
        model.bert.save_pretrained(out_bert_dir)
        tokenizer.save_pretrained(out_bert_dir)
        torch.save(classifier_head.state_dict(), os.path.join(out_bert_dir, "classifier_head.pt"))
        with open(os.path.join(save_dir, _LABEL_NAMES_FILE), "w", encoding="utf-8") as f:
            json.dump({"label_names": merged_label_names}, f, ensure_ascii=False)

        logger.info(
            "BertLabelClassifier (continued) saved to %s - %d labels total (%d new)",
            out_bert_dir, num_labels_new, len(new_labels),
        )

        model.to("cpu")
        if _cuda_available():
            import torch as _t
            _t.cuda.empty_cache()

        return cls(model, tokenizer, merged_label_names, "cpu")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, save_dir: str) -> None:
        """Save model and label names to save_dir (already done in build())."""
        import torch
        bert_save_dir = os.path.join(save_dir, _BERT_MODEL_DIR)
        os.makedirs(bert_save_dir, exist_ok=True)
        self._model.bert.save_pretrained(bert_save_dir)
        self._tokenizer.save_pretrained(bert_save_dir)
        torch.save(self._model.head.state_dict(),
                   os.path.join(bert_save_dir, "classifier_head.pt"))
        with open(os.path.join(save_dir, _LABEL_NAMES_FILE), "w", encoding="utf-8") as f:
            json.dump({"label_names": self._label_names}, f, ensure_ascii=False)
        logger.info("BertLabelClassifier saved to: %s", bert_save_dir)

    @classmethod
    def load(cls, save_dir: str) -> "BertLabelClassifier":
        """Load a previously trained classifier from save_dir."""
        import torch
        from transformers import AutoTokenizer, AutoModel
        from torch import nn

        bert_save_dir = os.path.join(save_dir, _BERT_MODEL_DIR)
        label_names_path = os.path.join(save_dir, _LABEL_NAMES_FILE)

        for p in (bert_save_dir, label_names_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"BertLabelClassifier file not found: {p}\n"
                    "Run BertLabelClassifier.build() first."
                )

        with open(label_names_path, "r", encoding="utf-8") as f:
            label_names = json.load(f)["label_names"]

        tokenizer = AutoTokenizer.from_pretrained(bert_save_dir, use_fast=True)
        bert = AutoModel.from_pretrained(bert_save_dir)
        hidden_size = bert.config.hidden_size
        num_labels = len(label_names)

        head = nn.Linear(hidden_size, num_labels)
        head_path = os.path.join(bert_save_dir, "classifier_head.pt")
        head.load_state_dict(torch.load(head_path, map_location="cpu"))

        class _NERLabelModel(nn.Module):
            def __init__(self, bert, head):
                super().__init__()
                self.bert = bert
                self.head = head

            def forward(self, input_ids, attention_mask):
                out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                cls_emb = out.last_hidden_state[:, 0, :]
                return self.head(cls_emb)

        model = _NERLabelModel(bert, head)
        device = "cuda" if _cuda_available() else "cpu"
        model = model.to(device)
        model.eval()

        logger.info(
            "BertLabelClassifier loaded: %d labels from %s (device=%s)",
            num_labels, save_dir, device,
        )
        return cls(model, tokenizer, label_names, device)

    @classmethod
    def load_cpu(cls, save_dir: str) -> "BertLabelClassifier":
        """Load classifier on CPU only (use when GPU is needed by Qwen).

        XLM-R inference on CPU is ~200ms per batch of 64 - acceptable for
        label retrieval since it runs once per eval batch before Qwen generation.
        """
        import torch
        from transformers import AutoTokenizer, AutoModel
        from torch import nn

        bert_save_dir = os.path.join(save_dir, _BERT_MODEL_DIR)
        label_names_path = os.path.join(save_dir, _LABEL_NAMES_FILE)

        for p in (bert_save_dir, label_names_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"BertLabelClassifier file not found: {p}\n"
                    "Run BertLabelClassifier.build() first."
                )

        with open(label_names_path, "r", encoding="utf-8") as f:
            label_names = json.load(f)["label_names"]

        tokenizer = AutoTokenizer.from_pretrained(bert_save_dir, use_fast=True)
        bert = AutoModel.from_pretrained(bert_save_dir)
        hidden_size = bert.config.hidden_size
        num_labels = len(label_names)

        head = nn.Linear(hidden_size, num_labels)
        head_path = os.path.join(bert_save_dir, "classifier_head.pt")
        head.load_state_dict(torch.load(head_path, map_location="cpu"))

        class _NERLabelModel(nn.Module):
            def __init__(self, bert, head):
                super().__init__()
                self.bert = bert
                self.head = head

            def forward(self, input_ids, attention_mask):
                out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                cls_emb = out.last_hidden_state[:, 0, :]
                return self.head(cls_emb)

        model = _NERLabelModel(bert, head)
        model.eval()

        logger.info(
            "BertLabelClassifier loaded on CPU: %d labels from %s",
            num_labels, save_dir,
        )
        return cls(model, tokenizer, label_names, "cpu")

    @classmethod
    def exists(cls, save_dir: str) -> bool:
        """Return True if a saved classifier exists in save_dir."""
        return (
            os.path.isdir(os.path.join(save_dir, _BERT_MODEL_DIR))
            and os.path.exists(os.path.join(save_dir, _LABEL_NAMES_FILE))
        )

    # ------------------------------------------------------------------
    # Retrieval - same interface as LabelVectorStore / FrequencyLabelSelector
    # ------------------------------------------------------------------

    def retrieve_batch(
        self,
        texts: List[str],
        top_k: int = 15,
        embedder=None,  # ignored - kept for API compatibility
    ) -> List[List[str]]:
        """Return per-text top-K labels predicted by the classifier.

        Parameters
        ----------
        texts    : list of input texts
        top_k    : number of labels to return per text
        embedder : unused - kept for API compatibility

        Returns
        -------
        List of label lists, one per input text.
        """
        import torch

        self._model.eval()
        k = min(top_k, len(self._label_names))
        all_labels: List[List[str]] = []

        with torch.no_grad():
            for i in range(0, len(texts), _BATCH_SIZE * 2):
                batch_texts = texts[i: i + _BATCH_SIZE * 2]
                enc = self._tokenizer(
                    batch_texts,
                    max_length=_MAX_SEQ_LEN,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self._device)
                attention_mask = enc["attention_mask"].to(self._device)

                logits = self._model(input_ids, attention_mask)  # (B, num_labels)
                # Top-K by raw logit (no need to sigmoid for ranking)
                topk_indices = torch.topk(logits, k=k, dim=1).indices.cpu().numpy()

                for row in topk_indices:
                    all_labels.append([self._label_names[idx] for idx in row])

        return all_labels

    def retrieve(
        self,
        query_text: str,
        top_k: int = 15,
        embedder=None,
    ) -> List[str]:
        """Return top-K labels for a single text."""
        return self.retrieve_batch([query_text], top_k=top_k)[0]

    def unload(self) -> None:
        """Move model to CPU and free GPU memory (call before loading Qwen)."""
        import torch
        self._model.to("cpu")
        self._device = "cpu"
        if _cuda_available():
            torch.cuda.empty_cache()
        logger.info("BertLabelClassifier unloaded from GPU.")

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def all_labels(self) -> List[str]:
        return list(self._label_names)

    def __len__(self) -> int:
        return len(self._label_names)

    def __repr__(self) -> str:
        return f"BertLabelClassifier({len(self._label_names)} labels, device={self._device})"


# ------------------------------------------------------------------
# Dataset helper
# ------------------------------------------------------------------

class _LabelDataset:
    """PyTorch dataset: (text, binary label vector) pairs."""

    def __init__(self, examples, tokenizer, label_index, num_labels, max_len):
        self._examples = examples
        self._tokenizer = tokenizer
        self._label_index = label_index
        self._num_labels = num_labels
        self._max_len = max_len

    def __len__(self):
        return len(self._examples)

    def __getitem__(self, idx):
        import torch
        text, label_set = self._examples[idx]
        enc = self._tokenizer(
            text,
            max_length=self._max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        label_vec = torch.zeros(self._num_labels, dtype=torch.float32)
        for l in label_set:
            i = self._label_index.get(l)
            if i is not None:
                label_vec[i] = 1.0
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": label_vec,
        }


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _load_train_data(train_path: str):
    """Read JSONL and return (label_names_sorted_by_freq, examples).

    examples: list of (text, set_of_labels)
    label_names: sorted by frequency descending (consistent with FrequencyLabelSelector)
    """
    from collections import Counter
    counter: Counter = Counter()
    examples = []
    skipped = 0

    with open(train_path, "r", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            # Extract text
            text = obj.get("input") or obj.get("text", "")
            if not text:
                continue

            # Extract entities (multi-format support)
            entities = obj.get("entities")
            if entities is None:
                out = obj.get("output")
                if isinstance(out, dict):
                    entities = out.get("entities")

            label_set: set = set()
            if isinstance(entities, dict):
                for label in entities:
                    label_u = label.upper()
                    label_set.add(label_u)
                    n = len(entities[label]) if isinstance(entities[label], list) else 1
                    counter[label_u] += n
            elif isinstance(entities, list):
                for item in entities:
                    if isinstance(item, dict) and "label" in item:
                        label_u = item["label"].upper()
                        label_set.add(label_u)
                        counter[label_u] += 1

            if label_set:
                examples.append((text, label_set))

    if skipped:
        logger.warning("Skipped %d malformed lines in %s", skipped, train_path)

    # Sort labels by frequency (most common first - consistent with FrequencyLabelSelector)
    label_names = [l for l, _ in counter.most_common()]
    logger.info("Loaded %d examples, %d unique labels (skipped %d lines)",
                len(examples), len(label_names), skipped)
    return label_names, examples


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False
