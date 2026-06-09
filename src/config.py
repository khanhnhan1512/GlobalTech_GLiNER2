"""
config.py - Central configuration for the Vietnamese NER pipeline.

All path constants, label maps, and dataclasses live here so that
every other module imports from a single source of truth.
"""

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

# Input data — organised under data/test/ and data/train/
TEST_COMPANY_PATH = os.path.join(DATA_DIR, "test", "test_company.jsonl")
TRAIN_COMPANY_PATH = os.path.join(DATA_DIR, "train", "train_company.jsonl")
TRAIN_SYNTHETIC_PATHS: List[str] = []
# To add pre-merged or synthetic training files, append paths here, e.g.:
# TRAIN_SYNTHETIC_PATHS = [os.path.join(DATA_DIR, "train", "train_synthetic_1.jsonl")]

# Shared output paths (not tied to any specific run)
PHASE1_RESULTS_PATH = os.path.join(OUTPUT_DIR, "phase1_results.json")

# Per-run paths are derived dynamically inside PipelineConfig based on run_id.
# The constants below are kept only as fallback references; prefer cfg.run_dir.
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

# Human-readable English descriptions (used as GLiNER2 schema hints).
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
# Label normalisation map  (synthetic → canonical)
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
    "phần_mềm": "ORGANIZATION",   # software product → treated as named entity under ORG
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
    "TIME": "DATETIME",        # spaCy TIME → DATETIME
    "DATE": "DATETIME",        # spaCy DATE → DATETIME
    "MONEY": "QUANTITY",       # monetary amounts → QUANTITY
    "PERCENT": "QUANTITY",     # percentages → QUANTITY
    "PERCENTAGE": "QUANTITY",  # alternate spelling
    "CARDINAL": "QUANTITY",    # cardinal numbers → QUANTITY
    "ORDINAL": "QUANTITY",     # ordinal numbers → QUANTITY
    "ORG": "ORGANIZATION",     # spaCy ORG → ORGANIZATION
    "GPE": "LOCATION",         # geopolitical entity → LOCATION
    "FAC": "LOCATION",         # facility → LOCATION
    "FACILITY": "LOCATION",    # facility (long form) → LOCATION
    "LOC": "LOCATION",         # spaCy LOC → LOCATION
    "NORP": "ORGANIZATION",    # nationality/religious/political group → ORGANIZATION
    "PRODUCT": "ORGANIZATION", # named product → ORGANIZATION
    "WORK_OF_ART": "EVENT",    # named works → EVENT
    "JOB_TITLE": "ROLE",       # job title → ROLE
    "JOB": "ROLE",             # job → ROLE
    "TITLE": "ROLE",           # title → ROLE
    "POSITION": "ROLE",        # position → ROLE
    "PHONE": "QUANTITY",       # phone numbers → QUANTITY
    "PHONE_NUMBER": "QUANTITY",
    "EMAIL": "QUANTITY",       # email addresses → QUANTITY
    "ID": "QUANTITY",          # ID numbers → QUANTITY
    "ID_CARD": "QUANTITY",
    "ID_NUMBER": "QUANTITY",
    "CARD_ID": "QUANTITY",
    "CARD": "QUANTITY",
    "NUMBER": "QUANTITY",
    "DOCUMENT": "LAW",         # legal documents → LAW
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
    "DRUG": "DISEASE",         # drug/medicine names → DISEASE context
    "MEDICATION": "DISEASE",
    "MEDICINE": "DISEASE",
    "DISEASE": "DISEASE",
    "PROCEDURE": "DISEASE",    # medical procedures → DISEASE context
    "TREATMENT": "DISEASE",
    "SYMPTOM": "DISEASE",
    "MEDICAL_CONDITION": "DISEASE",
    "MISC": "ORGANIZATION",    # miscellaneous named entities → ORGANIZATION fallback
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
    """Unique ID for this run. Determines the isolated output subdirectory.

    Default: auto-generated timestamp (e.g. 'run_20260308_1113').
    Override via CLI: --run-id my_experiment_v1
    """

    # --- Model ---
    model_name: str = "fastino/gliner2-base-v1"
    """HuggingFace repo or local directory for the base GLiNER2 model."""

    # --- Inference ---
    eval_thresholds: List[float] = field(
        default_factory=lambda: [0.3, 0.4, 0.5, 0.6, 0.7]
    )
    """Grid of confidence thresholds to sweep during evaluation."""

    batch_size_inference: int = 4
    """Batch size for batch_extract_entities calls."""

    # --- Training ---
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "encoder", "span_rep", "classifier", "count_embed", "count_pred"
        ]
    )
    save_adapter_only: bool = True

    num_epochs: int = 2
    batch_size_train: int = 2
    encoder_lr: float = 1e-5
    task_lr: float = 5e-4
    fp16: bool = False
    warmup_ratio: float = 0.1
    scheduler_type: str = "linear"
    eval_strategy: str = "steps"
    early_stopping: bool = True
    early_stopping_patience: int = 3

    # --- Data split ---
    val_ratio: float = 0.15
    """Fraction of merged train set held out for trainer validation."""

    random_seed: int = 42

    # --- Report ---
    report_title: str = "Báo cáo Đánh giá Mô hình GLiNER2 trên Tập Dữ liệu Tiếng Việt"
    author: str = "Pipeline Tự động"

    # --- Open label mode ---
    open_label_mode: bool = False
    """If True, labels are derived dynamically from data instead of CANONICAL_LABELS.
    Required when using datasets with variable label schemas (e.g. train_open_v1.jsonl).
    """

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

    # --- Encoder override (Approach A) ---
    encoder_override: str = ""
    """Override the encoder model inside GLiNER2
    (e.g. 'FacebookAI/xlm-roberta-base', 'FacebookAI/xlm-roberta-large').
    When set, builds GLiNER2 from scratch with this encoder and randomly
    initialised heads — fine-tuning is required.
    Leave empty to use the standard GLiNER2 checkpoint.
    """

    # --- Qwen local fine-tuned NER (Approach C) ---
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
      - Total p95 ≈ 440 tokens → 512 covers >99% of examples
    Reduces activation VRAM ~40% vs 1024, enabling batch=2 on RTX 3070 (8 GB).
    Override: cfg.qwen_max_seq_length = 1024 if longer sequences needed.
    """

    qwen_max_train_samples: int = 0
    """Max training examples for Qwen SFT. 0 = use all examples.
    Useful for large datasets (e.g. train_open_10k.jsonl with 268k rows).
    Subsample is random (seeded by random_seed) → written to train_qwen_sampled.jsonl.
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
    """Mod 1 — number of candidate labels placed in each TRAIN prompt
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

    qwen_use_label_descriptions: bool = True
    """Mod 2 — inject label descriptions into the Qwen prompt (train AND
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
    """Mod 3 — constrain generation so output is always a valid JSON array and
    every ``label`` is one of the example's candidate labels (enum). Default
    False (opt-in / ablate).

    - vLLM serving path (ner_gateway): sent as ``guided_json`` per request.
    - HF eval path (qwen_ner): per-example logits processor via lm-format-enforcer
      (falls back to unconstrained with a warning if the lib is absent; runs
      effectively batch=1 when on, so it is slower — use for ablation).
    Only the JSON structure + label enum are constrained; the text span is free.
    CLI: --qwen-constrained-decoding
    """

    # --- LLM NER (Approach B) ---
    llm_enabled: bool = False
    """Enable LLM-based NER evaluation (Phase 1b)."""

    llm_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    """OpenRouter / OpenAI-compatible model identifier."""

    llm_base_url: str = "https://openrouter.ai/api/v1"
    """API base URL for the LLM backend."""

    llm_api_key_env: str = "OPENROUTER_API_KEY"
    """Environment variable name containing the API key."""

    llm_concurrency: int = 10
    """Max concurrent API requests for LLM NER."""

    llm_temperature: float = 0.0
    """Sampling temperature for LLM NER (0.0 = deterministic)."""

    # --- Shared paths (same across all runs) ---
    test_path: str = TEST_COMPANY_PATH
    train_company_path: str = TRAIN_COMPANY_PATH
    train_synthetic_paths: List[str] = field(
        default_factory=lambda: list(TRAIN_SYNTHETIC_PATHS)
    )
    phase1_results_path: str = PHASE1_RESULTS_PATH
    output_dir: str = OUTPUT_DIR

    # --- Per-run paths (auto-derived from run_dir in __post_init__) ---
    # Leave as empty string to use the auto-derived value under run_dir.
    # Set explicitly to override the derived path with a custom location.
    merged_train_path: str = ""
    normalize_audit_path: str = ""
    phase3_results_path: str = ""
    phase3_csv_path: str = ""
    phase1b_llm_results_path: str = ""
    phase_qwen_results_path: str = ""
    phase_qwen_csv_path: str = ""
    comparison_report_path: str = ""
    qwen_adapter_dir: str = ""
    report_path: str = ""
    finetuned_model_dir: str = ""
    lora_adapter_dir: str = ""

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
        if not self.phase3_results_path:
            self.phase3_results_path = os.path.join(rd, "phase3_results.json")
        if not self.phase3_csv_path:
            self.phase3_csv_path = os.path.join(rd, "phase3_results.csv")
        if not self.phase1b_llm_results_path:
            self.phase1b_llm_results_path = os.path.join(rd, "phase1b_llm_results.json")
        if not self.phase_qwen_results_path:
            self.phase_qwen_results_path = os.path.join(rd, "phase_qwen_results.json")
        if not self.phase_qwen_csv_path:
            self.phase_qwen_csv_path = os.path.join(rd, "phase_qwen_results.csv")
        if not self.qwen_adapter_dir:
            self.qwen_adapter_dir = os.path.join(rd, "qwen_adapter")
        if not self.comparison_report_path:
            self.comparison_report_path = os.path.join(rd, "comparison_report.md")
        if not self.report_path:
            self.report_path = os.path.join(rd, "report_vi.md")
        if not self.finetuned_model_dir:
            self.finetuned_model_dir = os.path.join(rd, "finetuned_model")
        if not self.lora_adapter_dir:
            self.lora_adapter_dir = os.path.join(rd, "lora_adapter")

    def ensure_output_dirs(self) -> None:
        """Create all output directories for this run if they do not exist."""
        for path in [
            self.output_dir,
            os.path.join(self.output_dir, "runs"),
            self.run_dir,
            self.finetuned_model_dir,
            self.lora_adapter_dir,
        ]:
            os.makedirs(path, exist_ok=True)
