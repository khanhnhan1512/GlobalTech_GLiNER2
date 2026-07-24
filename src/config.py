from __future__ import annotations

import datetime
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# Input data - organised under data/test/ and data/train/
TEST_COMPANY_PATH = os.path.join(DATA_DIR, "test", "test_company.jsonl")
TRAIN_COMPANY_PATH = os.path.join(DATA_DIR, "train", "train_company.jsonl")
TRAIN_SYNTHETIC_PATHS: List[str] = []
# To add pre-merged or synthetic training files, append paths here, e.g.:
# TRAIN_SYNTHETIC_PATHS = [os.path.join(DATA_DIR, "train", "train_synthetic_1.jsonl")]

# Per-run paths are derived dynamically inside PipelineConfig based on run_id.
RUNS_DIR = os.path.join(OUTPUT_DIR, "runs")

# ---------------------------------------------------------------------------
# Canonical label schema  (company / gold standard)
# ---------------------------------------------------------------------------

CANONICAL_LABELS: List[str] = [
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "DATETIME",
    "DISEASE",
    "ROLE",
    "QUANTITY",
    "LAW",
    "EVENT",
    "AGE",
    "GENDER",
    "TRANSPORTATION",
]

# Human-readable English descriptions for each label.
STANDARD_DESCRIPTIONS: Dict[str, str] = {
    "PERSON": "Name of a person, individual, or human being",
    "ORGANIZATION": "Name of a company, institution, agency, or official body",
    "LOCATION": "Name of a place, city, country, region, or geographic area",
    "DATETIME": "Date, time, year, month, or temporal expression",
    "DISEASE": "Name of a medical condition, illness, virus, or health disorder",
    "ROLE": "Job title, professional position, or occupational role",
    "QUANTITY": "Numerical amount, measurement, count, or statistical figure",
    "LAW": "Name or identifier of a legal statute, decree, regulation, or policy",
    "EVENT": "Name of an event, meeting, ceremony, competition, or occurrence",
    "AGE": "Age of a person expressed in years or relative terms",
    "GENDER": "Gender identity or sex classification of a person",
    "TRANSPORTATION": "Name of a vehicle, transport route, or means of transport",
}

# ---------------------------------------------------------------------------
# Label normalisation map  (synthetic -> canonical)
#
# Keys are all observed variant spellings from synthetic datasets.
# Values are canonical labels from CANONICAL_LABELS.
# New variants discovered during data_normalize.py are logged as UNKNOWN.
# ---------------------------------------------------------------------------

LABEL_MAP: Dict[str, str] = {
    # --- PERSON ---
    "tên_người": "PERSON",
    "ten_nguoi": "PERSON",
    "người": "PERSON",
    "person": "PERSON",
    "PERSON": "PERSON",
    "họ_tên": "PERSON",
    "ho_ten": "PERSON",
    "tên": "PERSON",
    # --- ORGANIZATION ---
    "tổ_chức": "ORGANIZATION",
    "to_chuc": "ORGANIZATION",
    "công_ty": "ORGANIZATION",
    "cong_ty": "ORGANIZATION",
    "tổ chức": "ORGANIZATION",
    "organization": "ORGANIZATION",
    "ORGANIZATION": "ORGANIZATION",
    "cơ_quan": "ORGANIZATION",
    "co_quan": "ORGANIZATION",
    "đơn_vị": "ORGANIZATION",
    "don_vi": "ORGANIZATION",
    "tên_tổ_chức": "ORGANIZATION",
    "ten_to_chuc": "ORGANIZATION",
    # --- LOCATION ---
    "địa_điểm": "LOCATION",
    "dia_diem": "LOCATION",
    "địa chỉ": "LOCATION",
    "location": "LOCATION",
    "LOCATION": "LOCATION",
    "nơi": "LOCATION",
    "thành_phố": "LOCATION",
    "thanh_pho": "LOCATION",
    "quốc_gia": "LOCATION",
    "quoc_gia": "LOCATION",
    "tỉnh": "LOCATION",
    "tinh": "LOCATION",
    "địa_lý": "LOCATION",
    "dia_ly": "LOCATION",
    # --- DATETIME ---
    "thời_gian": "DATETIME",
    "thoi_gian": "DATETIME",
    "ngày": "DATETIME",
    "ngay": "DATETIME",
    "datetime": "DATETIME",
    "DATETIME": "DATETIME",
    "năm": "DATETIME",
    "nam": "DATETIME",
    "thời điểm": "DATETIME",
    "ngày_tháng": "DATETIME",
    "ngay_thang": "DATETIME",
    "thời_hạn": "DATETIME",
    "thoi_han": "DATETIME",
    # --- DISEASE ---
    "bệnh": "DISEASE",
    "benh": "DISEASE",
    "dịch_bệnh": "DISEASE",
    "dich_benh": "DISEASE",
    "disease": "DISEASE",
    "DISEASE": "DISEASE",
    "bệnh_tật": "DISEASE",
    "benh_tat": "DISEASE",
    "tên_bệnh": "DISEASE",
    "ten_benh": "DISEASE",
    # --- ROLE ---
    "chức_vụ": "ROLE",
    "chuc_vu": "ROLE",
    "vai_trò": "ROLE",
    "vai_tro": "ROLE",
    "role": "ROLE",
    "ROLE": "ROLE",
    "chức_danh": "ROLE",
    "chuc_danh": "ROLE",
    "vị_trí": "ROLE",
    "vi_tri": "ROLE",
    "nghề_nghiệp": "ROLE",
    "nghe_nghiep": "ROLE",
    # --- QUANTITY ---
    "số_lượng": "QUANTITY",
    "so_luong": "QUANTITY",
    "quantity": "QUANTITY",
    "QUANTITY": "QUANTITY",
    "con_số": "QUANTITY",
    "con_so": "QUANTITY",
    "số": "QUANTITY",
    "giá_trị": "QUANTITY",
    "gia_tri": "QUANTITY",
    "phần_trăm": "QUANTITY",
    "phan_tram": "QUANTITY",
    # --- LAW ---
    "luật": "LAW",
    "luat": "LAW",
    "văn_bản": "LAW",
    "van_ban": "LAW",
    "law": "LAW",
    "LAW": "LAW",
    "nghị_định": "LAW",
    "nghi_dinh": "LAW",
    "thông_tư": "LAW",
    "thong_tu": "LAW",
    "quyết_định": "LAW",
    "quyet_dinh": "LAW",
    "điều_khoản": "LAW",
    "dieu_khoan": "LAW",
    "hợp_đồng": "LAW",
    "hop_dong": "LAW",
    # --- EVENT ---
    "sự_kiện": "EVENT",
    "su_kien": "EVENT",
    "event": "EVENT",
    "EVENT": "EVENT",
    "hội_nghị": "EVENT",
    "hoi_nghi": "EVENT",
    "cuộc_họp": "EVENT",
    "cuoc_hop": "EVENT",
    "lễ": "EVENT",
    "le": "EVENT",
    # --- AGE ---
    "tuổi": "AGE",
    "tuoi": "AGE",
    "age": "AGE",
    "AGE": "AGE",
    "độ_tuổi": "AGE",
    "do_tuoi": "AGE",
    # --- GENDER ---
    "giới_tính": "GENDER",
    "gioi_tinh": "GENDER",
    "gender": "GENDER",
    "GENDER": "GENDER",
    "giới": "GENDER",
    "gioi": "GENDER",
    # --- TRANSPORTATION ---
    "phương_tiện": "TRANSPORTATION",
    "phuong_tien": "TRANSPORTATION",
    "transportation": "TRANSPORTATION",
    "TRANSPORTATION": "TRANSPORTATION",
    "giao_thông": "TRANSPORTATION",
    "giao_thong": "TRANSPORTATION",
    "xe": "TRANSPORTATION",
    "tàu": "TRANSPORTATION",
    "tau": "TRANSPORTATION",
    "máy_bay": "TRANSPORTATION",
    "may_bay": "TRANSPORTATION",
    # --- SOFTWARE / IT (map to ORGANIZATION when referring to products/companies) ---
    # These appear in train_synthetic_1.jsonl domain (IT contracts)
    "phần_mềm": "ORGANIZATION",   # software product -> treated as named entity under ORG
    "phan_mem": "ORGANIZATION",
    "hệ_thống": "ORGANIZATION",
    "he_thong": "ORGANIZATION",
    "nền_tảng": "ORGANIZATION",
    "nen_tang": "ORGANIZATION",
    "ứng_dụng": "ORGANIZATION",
    "ung_dung": "ORGANIZATION",
    "dịch_vụ": "ORGANIZATION",
    "dich_vu": "ORGANIZATION",
    # --- gen_v3 / spaCy-style labels (missing from earlier versions) ---
    "TIME": "DATETIME",        # spaCy TIME -> DATETIME
    "DATE": "DATETIME",        # spaCy DATE -> DATETIME
    "MONEY": "QUANTITY",       # monetary amounts -> QUANTITY
    "PERCENT": "QUANTITY",     # percentages -> QUANTITY
    "PERCENTAGE": "QUANTITY",  # alternate spelling
    "CARDINAL": "QUANTITY",    # cardinal numbers -> QUANTITY
    "ORDINAL": "QUANTITY",     # ordinal numbers -> QUANTITY
    "ORG": "ORGANIZATION",     # spaCy ORG -> ORGANIZATION
    "GPE": "LOCATION",         # geopolitical entity -> LOCATION
    "FAC": "LOCATION",         # facility -> LOCATION
    "FACILITY": "LOCATION",    # facility (long form) -> LOCATION
    "LOC": "LOCATION",         # spaCy LOC -> LOCATION
    "NORP": "ORGANIZATION",    # nationality/religious/political group -> ORGANIZATION
    "PRODUCT": "ORGANIZATION", # named product -> ORGANIZATION
    "WORK_OF_ART": "EVENT",    # named works -> EVENT
    "JOB_TITLE": "ROLE",       # job title -> ROLE
    "JOB": "ROLE",             # job -> ROLE
    "TITLE": "ROLE",           # title -> ROLE
    "POSITION": "ROLE",        # position -> ROLE
    "PHONE": "QUANTITY",       # phone numbers -> QUANTITY
    "PHONE_NUMBER": "QUANTITY",
    "EMAIL": "QUANTITY",       # email addresses -> QUANTITY
    "ID": "QUANTITY",          # ID numbers -> QUANTITY
    "ID_CARD": "QUANTITY",
    "ID_NUMBER": "QUANTITY",
    "CARD_ID": "QUANTITY",
    "CARD": "QUANTITY",
    "NUMBER": "QUANTITY",
    "DOCUMENT": "LAW",         # legal documents -> LAW
    "DOCUMENT_ID": "LAW",
    "DOCUMENT_NUMBER": "LAW",
    "DECISION": "LAW",
    "DECISION_NUMBER": "LAW",
    "CONTRACT": "LAW",
    "CONTRACT_NUMBER": "LAW",
    "CODE": "LAW",
    "CASE_ID": "LAW",
    "CASE_NUMBER": "LAW",
    "CASE": "LAW",
    "DRUG": "DISEASE",         # drug/medicine names -> DISEASE context
    "MEDICATION": "DISEASE",
    "MEDICINE": "DISEASE",
    "DISEASE": "DISEASE",
    "PROCEDURE": "DISEASE",    # medical procedures -> DISEASE context
    "TREATMENT": "DISEASE",
    "SYMPTOM": "DISEASE",
    "MEDICAL_CONDITION": "DISEASE",
    "MISC": "ORGANIZATION",    # miscellaneous named entities -> ORGANIZATION fallback
    "LANGUAGE": "ORGANIZATION",
    "NATIONALITY": "ORGANIZATION",
    "COUNTRY": "LOCATION",
    "CITY": "LOCATION",
    "ADDRESS": "LOCATION",
    "ROAD_NAME": "LOCATION",
    "STREET": "LOCATION",
    "URL": "QUANTITY",
    "DURATION": "DATETIME",
    "YEAR": "DATETIME",
    "CURRENCY": "QUANTITY",
    "MONETARY": "QUANTITY",
    "MEASUREMENT": "QUANTITY",
    "MEASURE": "QUANTITY",
    "DISTANCE": "QUANTITY",
    "UNIT": "QUANTITY",
    "DECIMAL": "QUANTITY",
    "AMOUNT": "QUANTITY",
}


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """All tuneable parameters for the evaluation + fine-tuning pipeline."""

    # --- Run identity ---
    run_id: str = field(
        default_factory=lambda: datetime.datetime.now().strftime("run_%Y%m%d_%H%M")
    )
    """Unique ID for this run. Determines the isolated output subdirectory."""

    # --- Data split ---
    val_ratio: float = 0.15
    """Fraction of merged train set held out for trainer validation."""

    random_seed: int = 42

    # --- Label vector store (open-label retrieval) ---
    labels_csv_path: str = ""
    """Path to a CSV file with columns: label, description.
    When set, a LabelVectorStore is built from this CSV at the start of the
    Qwen pipeline and saved to run_dir. At inference, each text gets its own
    top-K labels retrieved from the store instead of the global label list.
    CLI: --labels-csv data/train/labels_dictionary_4k.csv
    """

    label_store_top_k: int = 20
    """Number of labels to retrieve per text from the label vector store.
    Higher values improve recall but make prompts longer (slower inference).
    Recommended: 15-25 for FAISS; 100 for frequency strategy.
    CLI: --label-store-top-k 20
    """

    label_strategy: str = "faiss"
    """Label selection strategy for open-label inference.
    'faiss'     : per-text semantic retrieval via FAISS (original).
                  Recall@20 ~4-5%. Requires --labels-csv.
    'frequency' : static top-K most frequent labels from training data.
                  Recall@100 ~80%. Requires --train-file to count frequencies.
    'bert'      : supervised XLM-RoBERTa multi-label classifier (multilingual, 100 langs).
                  Predicts text-specific top-K labels. Recall@15 ~85-90%.
                  Requires --train-file to train classifier.
    CLI: --label-strategy frequency
    """

    # --- Qwen fine-tuned NER ---
    qwen_enabled: bool = False
    """Enable Qwen fine-tuned NER evaluation."""

    qwen_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    """Base Qwen2.5 model HuggingFace ID for fine-tuning and inference."""

    qwen_epochs: int = 3
    """Number of SFT epochs for Qwen fine-tuning."""

    qwen_batch_size: int = 2
    """Per-device batch size for Qwen fine-tuning."""

    qwen_grad_accum: int = 4
    """Gradient accumulation steps (effective batch = qwen_batch_size * qwen_grad_accum)."""

    qwen_lr: float = 2e-4
    """Learning rate for Qwen SFT."""

    qwen_lora_r: int = 16
    """LoRA rank for Qwen adapter."""

    qwen_lora_alpha: float = 32.0
    """LoRA alpha scaling for Qwen adapter."""

    qwen_lora_dropout: float = 0.05
    """LoRA dropout for Qwen adapter."""

    qwen_lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]
    )
    """Qwen linear layers to attach LoRA adapters to."""

    qwen_max_seq_length: int = 512
    """Max token length for SFT packing / truncation.

    512 is sufficient for train_open_10k.jsonl:
      - p95 text length ~118 words ≈ 170 tokens
      - per-example label list ≈ 150 tokens (positive + ~10 distractors)
      - JSON output ≈ 120 tokens
      - Total p95 ≈ 440 tokens -> 512 covers >99% of examples
    Reduces activation VRAM ~40% vs 1024, enabling batch=2 on RTX 3070 (8 GB).
    Override: cfg.qwen_max_seq_length = 1024 if longer sequences needed.
    """

    qwen_max_train_samples: int = 0
    """Max training examples for Qwen SFT. 0 = use all examples.
    Useful for large datasets (e.g. train_open_10k.jsonl with 268k rows).
    Subsample is random (seeded by random_seed) -> written to train_qwen_sampled.jsonl.
    CLI: --qwen-max-samples 30000
    """

    qwen_inference_batch_size: int = 8
    """Batch size for QwenNERBackend inference."""

    qwen_eval_max_samples: int = 0
    """Max test examples to evaluate for Qwen. 0 = use all.
    Use to get a quick result on large test sets (e.g. --qwen-eval-max-samples 2000).
    Subsample is random (seeded by random_seed).
    CLI: --qwen-eval-max-samples 2000
    """

    qwen_train_num_candidate_labels: int = 0
    """Mod 1 - number of candidate labels placed in each TRAIN prompt
    (= oracle positives + hard negatives), chosen to MATCH the top-K the
    retriever returns at inference time so the two prompt distributions align.

    0 (default) = fall back to ``label_store_top_k`` (the inference top-K), so
    train and inference match automatically without extra flags.

    Hard negatives are mined from the SAME retriever used at inference (the BERT
    classifier when label_strategy='bert'; the FAISS store otherwise). When no
    per-text retriever is available the code falls back to RANDOM distractors
    and logs a warning (distribution will NOT match inference in that case).
    See qwen_train._build_candidate_labels for the exact construction.
    CLI: --qwen-train-num-candidate-labels 20
    """

    qwen_train_hard_negatives: bool = True
    """Mod 1 ablation switch. True (default) = mine hard negatives from the
    inference retriever. False = use RANDOM distractors at the SAME candidate
    count (qwen_train_num_candidate_labels), isolating the *hard-vs-random*
    effect at equal prompt length. CLI: --qwen-no-hard-negatives
    """

    qwen_train_label_dropout: float = 0.0
    """B2NER-style random label dropout (TRAIN only). Probability of dropping
    each individual GOLD label from BOTH the candidate list and the assistant
    target for a training example. 0.0 (default) = OFF (current best model's
    behaviour, unchanged).

    Why: our Mod-1 candidate list always oracle-includes every gold label, so the
    model never sees a text whose entity is NOT requested. At inference the BERT
    retriever sometimes MISSES a gold label -> that entity's type is absent from
    the prompt, and the model should then NOT emit it. Dropout simulates exactly
    that: with prob p a gold label is removed from the prompt AND its mentions are
    removed from the target, teaching "not requested -> don't extract" and
    breaking the residual prompt/answer co-occurrence pattern.

    At least one gold label is always kept (never drops all positives), so every
    example stays a positive example. Applied only to the train split; val is
    untouched so eval_loss stays comparable across ablations. Typical: 0.10-0.15.
    CLI: --qwen-label-dropout 0.1
    """

    qwen_eval_full_label_set: bool = False
    """Unseen-label benchmark: bypass the per-text label router at EVAL and put the
    FULL label set into every prompt. False (default) = normal behaviour.

    Required by the held-out-label protocol (scripts/make_unseen_split.py): the
    BERT retriever is trained on the stripped file, so it only knows the SEEN
    labels and can never propose a held-out one - the UNSEEN group's recall would
    be 0 by construction, measuring the router rather than the model. Training-time
    hard negatives (Mod 1) are NOT affected; this only changes eval-time prompt
    label selection. Safe while the label set fits QwenNERBackend._MAX_PROMPT_LABELS
    (50); our 41 labels do. CLI: --qwen-eval-full-labels
    """

    qwen_use_label_descriptions: bool = True
    """Mod 2 - inject label descriptions into the Qwen prompt (train AND
    inference, byte-for-byte identical via src/qwen_prompt.build_user_message).

    True (default): user message lists ``- LABEL: <description>`` per line.
    False: names-only (``Entity types: A, B, C``).

    Descriptions are loaded from ``labels_csv_path`` (column: label, description)
    and persisted to run_dir at train time so every inference path reproduces
    the exact format the model was trained with. Labels with no description fall
    back to the bare name. Requires labels_csv_path; if empty the code logs a
    warning and falls back to names-only. CLI: --qwen-no-label-descriptions
    """

    qwen_constrained_decoding: bool = False
    """Mod 3 - constrain generation so output is always a valid JSON array and
    every ``label`` is one of the example's candidate labels (enum). Default
    False (opt-in / ablate).

    - vLLM serving path (ner_gateway): sent as ``guided_json`` per request.
    - HF eval path (qwen_ner): per-example logits processor via lm-format-enforcer
      (falls back to unconstrained with a warning if the lib is absent; runs
      effectively batch=1 when on, so it is slower - use for ablation).
    Only the JSON structure + label enum are constrained; the text span is free.
    CLI: --qwen-constrained-decoding
    """

    # --- Shared paths ---
    test_path: str = TEST_COMPANY_PATH
    train_company_path: str = TRAIN_COMPANY_PATH
    train_synthetic_paths: List[str] = field(
        default_factory=lambda: list(TRAIN_SYNTHETIC_PATHS)
    )
    output_dir: str = OUTPUT_DIR

    # --- Per-run paths (auto-derived from run_dir in __post_init__) ---
    merged_train_path: str = ""
    normalize_audit_path: str = ""
    phase_qwen_results_path: str = ""
    phase_qwen_csv_path: str = ""
    comparison_report_path: str = ""
    qwen_adapter_dir: str = ""

    # -----------------------------------------------------------------------
    # Computed helpers
    # -----------------------------------------------------------------------

    @property
    def run_dir(self) -> str:
        """Absolute path of this run's isolated output directory."""
        return os.path.join(self.output_dir, "runs", self.run_id)

    def __post_init__(self) -> None:
        """Derive all per-run paths from run_dir when not explicitly set."""
        rd = self.run_dir
        if not self.merged_train_path:
            self.merged_train_path = os.path.join(rd, "train_merged.jsonl")
        if not self.normalize_audit_path:
            self.normalize_audit_path = os.path.join(rd, "normalize_audit.jsonl")
        if not self.phase_qwen_results_path:
            self.phase_qwen_results_path = os.path.join(rd, "phase_qwen_results.json")
        if not self.phase_qwen_csv_path:
            self.phase_qwen_csv_path = os.path.join(rd, "phase_qwen_results.csv")
        if not self.qwen_adapter_dir:
            self.qwen_adapter_dir = os.path.join(rd, "qwen_adapter")
        if not self.comparison_report_path:
            self.comparison_report_path = os.path.join(rd, "comparison_report.md")

    def ensure_output_dirs(self) -> None:
        """Create all output directories for this run if they do not exist."""
        for path in [
            self.output_dir,
            os.path.join(self.output_dir, "runs"),
            self.run_dir,
        ]:
            os.makedirs(path, exist_ok=True)
