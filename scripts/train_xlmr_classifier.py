"""
Train XLM-RoBERTa BertLabelClassifier on train_openlabels_4k.jsonl.
Saves to output/runs/xlmr_bert_4k_v1/

Usage:
  python scripts/train_xlmr_classifier.py
"""

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("output/runs/xlmr_bert_4k_v1/train.log", encoding="utf-8"),
    ],
)

from bert_label_classifier import BertLabelClassifier

TRAIN_PATH = "data/train/train_openlabels_4k.jsonl"
SAVE_DIR = "output/runs/xlmr_bert_4k_v1"
BERT_MODEL = "FacebookAI/xlm-roberta-base"

os.makedirs(SAVE_DIR, exist_ok=True)

logger = logging.getLogger(__name__)
logger.info("=" * 60)
logger.info("Training XLM-RoBERTa BertLabelClassifier")
logger.info("  train : %s", TRAIN_PATH)
logger.info("  save  : %s", SAVE_DIR)
logger.info("  model : %s", BERT_MODEL)
logger.info("=" * 60)

classifier = BertLabelClassifier.build(
    train_path=TRAIN_PATH,
    save_dir=SAVE_DIR,
    bert_model=BERT_MODEL,
)

logger.info("Training complete. Classifier: %s", classifier)
logger.info("Saved to: %s", SAVE_DIR)
