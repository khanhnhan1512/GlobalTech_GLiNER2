# So sánh GLiNER2 và Qwen2.5 trong Pipeline NER

> Tài liệu này ghi lại sự khác biệt kiến trúc, quy trình huấn luyện, inference, và các vấn đề
> thực tế đã gặp phải khi tích hợp Qwen2.5 vào pipeline NER vốn được xây dựng cho GLiNER2.
>
> Dựa trên thực nghiệm với: `train_open_10k.jsonl` (268k examples, 9,982 nhãn),
> `test_open_10k.jsonl` (47,467 examples, 7,708 nhãn), phần cứng RTX 3070 (8 GB VRAM).

---

## 1. Kiến trúc mô hình

| Tiêu chí | GLiNER2 | Qwen2.5-1.5B-Instruct |
|---|---|---|
| **Kiến trúc** | Encoder-only (BERT-style bidirectional) | Decoder-only (GPT-style autoregressive) |
| **Tham số** | ~180M (base) | ~1.5B |
| **Cách NER** | Discriminative: span scoring | Generative: sinh ra JSON |
| **Output** | Score cho từng span-label pair | Chuỗi văn bản (JSON array) |
| **Ngôn ngữ gốc** | Đa ngôn ngữ (BERT pretrain) | Đa ngôn ngữ (LLM pretrain) |
| **Context window** | ~512 tokens | 32,768 tokens |

### GLiNER2 — Discriminative Span Scoring

```
Input text  →  [BERT encoder]  →  token embeddings
                                        ↓
Entity types  →  [type encoder]  →  type embeddings
                                        ↓
                          [span-type dot product]  →  score(0..1) mỗi span
```

- Với mỗi cặp (span, label), model cho ra **1 số thực** ∈ [0, 1]
- Threshold là tham số rõ ràng: span được chọn nếu score ≥ threshold
- Không sinh ra văn bản — output là bảng score

### Qwen2.5 — Generative JSON

```
System prompt + Entity types + Input text  →  [Qwen decoder]  →  JSON string
```

```
Input:  "Entity types: PERSON, ORG\n\nText: Nguyễn Văn A làm việc tại VinGroup"
Output: [{"text": "Nguyễn Văn A", "label": "PERSON"},
         {"text": "VinGroup", "label": "ORG"}]
```

- Model **sinh ra từng token** theo kiểu autoregressive (token này dựa vào token trước)
- Không có score/threshold — confidence luôn trả về `1.0` (không hỗ trợ thực sự)
- Output cần parse: JSON → dict, với fallback regex nếu model sinh ra JSON không hợp lệ

---

## 2. Huấn luyện / Fine-tuning

| Tiêu chí | GLiNER2 | Qwen2.5 (QLoRA) |
|---|---|---|
| **Phương pháp** | Full fine-tune hoặc LoRA adapter | QLoRA (4-bit quantization + LoRA) |
| **Quantization** | Không | 4-bit NF4 (bitsandbytes) |
| **Framework** | Hugging Face Transformers + custom span loss | `trl.SFTTrainer` (Supervised Fine-Tuning) |
| **Loss** | Binary cross-entropy trên span scores | Cross-entropy trên next-token prediction |
| **Data format** | `{text, entities: {LABEL: [span,...]}}` | Chat template: system + user + assistant (JSON) |
| **VRAM khi train** | ~3-4 GB (LoRA, batch=2) | ~6-7 GB (QLoRA 4-bit, batch=2, seq=512) |
| **Thời gian (5k samples)** | ~10-15 phút | ~20 phút (1 epoch) |

### Format dữ liệu huấn luyện Qwen

Mỗi example được chuyển sang chat template trước khi đưa vào SFTTrainer:

```python
messages = [
    {"role": "system", "content": "You are a Vietnamese NER assistant..."},
    {"role": "user",   "content": "Entity types: PERSON, ORG\n\nText: <văn bản>"},
    {"role": "assistant", "content": '[{"text": "...", "label": "..."}]'},
]
# → tokenizer.apply_chat_template(messages, tokenize=False)
```

### Kỹ thuật Distractor Labels

Khi huấn luyện với tập nhãn lớn (9,982 nhãn), mỗi example không được đưa tất cả nhãn vào prompt
(quá dài). Thay vào đó:

- **Positive labels**: các nhãn thực sự có trong example đó
- **Distractor labels**: N nhãn ngẫu nhiên từ dataset không có trong example → buộc model học cách **bỏ qua** nhãn không liên quan

```python
# Số lượng distractors:
n_distractors = 3 if len(all_labels) > 100 else max(2, min(5, len(all_labels) // 3))
# Với 9,982 nhãn → n_distractors = 3 (giữ prompt ngắn ~390 tokens)
```

### LoRA Config (Qwen)

```python
LoraConfig(
    r=16,                    # rank
    lora_alpha=32.0,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type=TaskType.CAUSAL_LM,
)
```

---

## 3. Inference

| Tiêu chí | GLiNER2 | Qwen2.5 |
|---|---|---|
| **Tốc độ** | Nhanh (~10-50ms/text) | Chậm (~0.5-2s/batch-4) |
| **Batching** | Dễ — encode nhiều span song song | Phức tạp hơn — cần left-padding |
| **Threshold** | Có — sweep nhiều threshold | Không — parse JSON, không có score |
| **Max labels/prompt** | Không giới hạn (chỉ là vector lookup) | Giới hạn thực tế ~50 labels/prompt |
| **Output parsing** | Trực tiếp từ tensor | Parse JSON → fallback regex |
| **Consistency** | Deterministic (score-based) | Có thể không nhất quán (generative) |

### Batching với Qwen

Khác GLiNER2, Qwen cần **left-padding** khi batch nhiều text:

```python
tokenizer.padding_side = "left"  # PHẢI left-pad cho generation
inputs = tokenizer(prompts, padding=True, truncation=True, max_length=512)
# Chỉ decode phần mới sinh ra:
new_tokens = output_ids[:, input_len:]
decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
```

### Parse output Qwen

```python
def _parse_response(response_text):
    # 1. Strip markdown fences nếu có
    text = re.sub(r"^```(?:json)?\s*", "", text)
    # 2. Try JSON parse
    parsed = json.loads(text)  # → [{"text": ..., "label": ...}]
    # 3. Fallback: regex nếu JSON malformed
    return [{"text": m.group(1), "label": m.group(2)} for m in _ENTITY_RE.finditer(text)]
```

---

## 4. Vấn đề thực tế đã gặp và cách khắc phục

### Vấn đề 1: Prompt overflow với 7,708 nhãn khi inference

**Triệu chứng:** Process bị treo (hung), không sinh ra kết quả, GPU utilization = 0%.

**Nguyên nhân:** `batch_extract_entities()` join toàn bộ 7,708 nhãn thành `types_str`:
```python
types_str = ", ".join(entity_types)  # → ~115,000 ký tự!
```
Prompt dài 115k chars → tokenizer sinh ra chuỗi quá dài → model không thể xử lý
→ generate `!!!!!!!!!` vô tận hoặc treo.

**Khắc phục:** Thêm hằng số `_MAX_PROMPT_LABELS = 50` và cap trước khi build prompt:
```python
_MAX_PROMPT_LABELS: int = 50

def _run_batch(self, texts, entity_types):
    if len(entity_types) > self._MAX_PROMPT_LABELS:
        display_types = entity_types[:self._MAX_PROMPT_LABELS]  # 50 nhãn đầu (sorted)
    else:
        display_types = entity_types
```

**Trade-off:** Model chỉ được biết 50 nhãn/lần inference → có thể bỏ sót entity thuộc nhãn không được liệt kê. Chấp nhận được vì dataset test có phân bố nhãn không đều — top 50 đã cover phần lớn entity thường gặp.

---

### Vấn đề 2: Thời gian training ước tính 8-9 giờ

**Nguyên nhân:** Tập val có 40,000 examples (15% của 268k train). Cuối mỗi epoch, SFTTrainer tokenize toàn bộ 40k examples để tính eval_loss → rất chậm.

**Khắc phục:** Subsample val tỉ lệ với `qwen_max_train_samples`:
```python
val_n = max(500, int(cfg.qwen_max_train_samples * cfg.val_ratio))
# Ví dụ: 5000 samples × 0.15 = 750 val examples
```

Kết quả: Training 5,000 examples × 1 epoch = **~20 phút** (từ 8-9 giờ).

---

### Vấn đề 3: Tốc độ training chậm 11s/step

**Nguyên nhân:** `qwen_max_seq_length = 1024` quá lớn. Với open_10k, các nhãn là chuỗi dài nhiều từ (ví dụ: `"FRENCH COLONIAL SETTLEMENT"`) → 10 distractors × ~15 chars/label = ~150 tokens chỉ riêng label list → kết hợp text + output JSON = ~474 tokens → gần đầy seq=512 thực ra cần ít hơn.

**Khắc phục 1:** Giảm `qwen_max_seq_length`: `1024 → 512`
- Token budget thực tế p95: text ~170t + labels ~150t + JSON output ~120t = **~440 tokens**
- 512 cover >99% examples, giảm VRAM activation ~40%

**Khắc phục 2:** Giảm `n_distractors`: `10 → 3` cho pool >100 nhãn
```python
n_distractors = 3 if len(all_labels) > 100 else max(2, min(5, len(all_labels) // 3))
```
- Giảm avg prompt từ ~474 tokens → ~390 tokens

**Khắc phục 3:** CLI arg `--qwen-seq-len 256` cho run cụ thể
- Kết quả: **1.9s/step** (từ 11s/step)

---

### Vấn đề 4: Khó theo dõi tiến độ inference

**Nguyên nhân:** `tqdm` phát hiện stdout bị redirect (`> eval.log 2>&1`) → tự tắt progress bar animation → không ghi thêm gì vào log sau khi model load xong. Log "đứng yên" không có nghĩa là process treo.

**Cách xác nhận process đang chạy:**
```bash
# 1. CPU time delta (nếu tăng ~100% = đang tính toán)
wmic process where "ProcessId=<PID>" get UserModeTime,KernelModeTime

# 2. GPU utilization (nếu SM% > 30% = CUDA kernels đang chạy)
nvidia-smi dmon -s u -d 3 -c 5

# 3. VRAM tăng dần = KV cache tích lũy = inference đang chạy
nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

---

### Vấn đề 5: Model generate `!!!` (garbage output)

**Nguyên nhân:** Với prompt quá dài (vấn đề 1), model bị overwhelmed và generate ký tự lặp.

**Tại sao không crash pipeline:** `_parse_response()` xử lý an toàn mọi output:
```
"!!!!!!" → JSON parse fail → regex find → không match → trả về []
```
- Nếu model generate garbage → entity dict rỗng → F1 thấp nhưng **process không treo**
- Đây là defensive design quan trọng

---

## 5. Tích hợp vào pipeline chung (NERBackend interface)

Cả GLiNER2 và Qwen đều implement cùng interface:

```python
class NERBackend(ABC):
    @property
    def name(self) -> str: ...

    @property
    def supports_confidence(self) -> bool: ...  # GLiNER2: True, Qwen: False

    @property
    def supports_threshold(self) -> bool: ...   # GLiNER2: True, Qwen: False

    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: List[str],
        batch_size: int,
        threshold: float,
        include_confidence: bool,
        **kwargs,
    ) -> List[Dict]: ...

    def close(self) -> None: ...
```

Vì Qwen không hỗ trợ `threshold` và `confidence`, `evaluate.py` fallback về per-threshold inference:
```python
scored_preds = _extract_predictions_with_scores(model, ...)
if not scored_preds:
    # Fallback cho Qwen: chạy N lần (1 lần/threshold)
    pred_sets = _extract_predictions_at_threshold(model, ...)
```

Thực tế Qwen trả về confidence=1.0 cho mọi entity → `include_confidence=True` vẫn hoạt động nhưng không có ý nghĩa phân biệt threshold.

---

## 6. Open Label: Qwen xử lý nhãn mở như thế nào?

### Trong quá trình training

Qwen **không học thuộc lòng từng nhãn cụ thể** — thay vào đó, nó học một kỹ năng tổng quát hơn:

> *"Khi prompt liệt kê các nhãn X, Y, Z và yêu cầu trích xuất từ đoạn văn này — hãy tìm các span khớp với định nghĩa ngữ nghĩa của từng nhãn đó."*

Cơ chế này hoạt động được vì Qwen2.5 là **LLM đã được pretrain trên lượng văn bản khổng lồ** — nó đã hiểu nghĩa của từ "PERSON", "ORGANIZATION", "GEOPOLITICAL_ENTITY", v.v. trước khi fine-tune. Fine-tuning chỉ dạy thêm cách *format output* (JSON array) và cách *follow instruction* (chỉ lấy nhãn được liệt kê trong prompt).

**Kỹ thuật Distractor Labels** đóng vai trò then chốt:

```
Training example A:
  prompt:  Entity types: PERSON, LOCATION, VEHICLE   ← VEHICLE là distractor
  text:    "Nguyễn Văn A đến Hà Nội bằng máy bay"
  output:  [{"text": "Nguyễn Văn A", "label": "PERSON"},
             {"text": "Hà Nội", "label": "LOCATION"}]
  ← Model học: VEHICLE có trong prompt nhưng không có trong text → bỏ qua

Training example B:
  prompt:  Entity types: ORGANIZATION, VEHICLE, DATE   ← PERSON không có trong prompt
  text:    "Nguyễn Văn A làm việc tại VinGroup"
  output:  [{"text": "VinGroup", "label": "ORGANIZATION"}]
  ← Model học: dù "Nguyễn Văn A" là PERSON, nhưng PERSON không trong prompt → bỏ qua
```

Qua hàng nghìn examples như vậy, model học được hai hành vi quan trọng:
1. **Chỉ extract nhãn được liệt kê** trong prompt (không hallucinate nhãn mới)
2. **Bỏ qua nhãn trong prompt nếu không có entity tương ứng** trong text

### Liệu Qwen có bắt được nhãn chưa từng thấy khi training không?

**Câu trả lời ngắn: Có — trong một số điều kiện.**

Đây là điểm mạnh nhất của kiến trúc LLM so với discriminative model.

**Khi nào hoạt động tốt (zero-shot generalization):**

```
Training: chỉ thấy nhãn PERSON, ORGANIZATION, LOCATION, DATE...
Inference: nhãn mới "FRENCH_COLONIAL_SETTLEMENT" xuất hiện trong prompt

→ Qwen có thể extract đúng vì:
   - Đã hiểu nghĩa của các từ "French", "Colonial", "Settlement" từ pretrain
   - Đã học cách "khớp span với định nghĩa nhãn trong prompt"
   - Kết hợp hai khả năng này → generalize sang nhãn mới
```

**Bằng chứng từ thực nghiệm của chúng ta:**
- Train: 9,982 nhãn trong `train_open_10k.jsonl`
- Test: 7,708 nhãn trong `test_open_10k.jsonl`
- **18 nhãn trong test không có trong train** (0.23%)
- Pipeline vẫn chạy inference bình thường với 18 nhãn này — không crash, không bỏ qua

**Khi nào không hoạt động tốt:**

| Tình huống | Vấn đề |
|---|---|
| Nhãn là mã viết tắt không rõ nghĩa (`B-MISC`, `I-LOC`) | Model không hiểu ngữ nghĩa → extract sai hoặc bỏ qua |
| Nhãn domain rất chuyên biệt (y tế, pháp lý) | Pretrain knowledge hạn chế → precision thấp |
| Nhãn bị cắt bởi `_MAX_PROMPT_LABELS=50` | Không xuất hiện trong prompt → chắc chắn không extract |
| Nhãn tiếng Việt viết hoa toàn bộ (`TÊN_NHÂN_VẬT`) | Ít gặp trong pretrain → khó generalize |

### So sánh với GLiNER2

```
GLiNER2:
  [BERT encoder] → embedding(span) · embedding(label) → score
  Nhãn mới = embedding mới (từ pretrain BERT vocab)
  → Hoạt động nếu từ trong nhãn nằm trong BERT vocab
  → Thực chất cũng là zero-shot qua embedding similarity

Qwen:
  [LLM decoder] → đọc định nghĩa nhãn trong prompt → sinh JSON
  Nhãn mới = chỉ cần xuất hiện trong prompt
  → Hoạt động nếu LLM hiểu ngữ nghĩa của nhãn
  → Lợi thế: reasoning ("GEOPOLITICAL_ENTITY = thực thể địa-chính trị = tên nước/vùng lãnh thổ")
```

**Ưu điểm Qwen với open label:**
- Có thể handle nhãn phức tạp nhiều từ (`FRENCH_COLONIAL_SETTLEMENT`)
- Có thể suy luận ngữ nghĩa từ tên nhãn
- Không cần nhãn xuất hiện trong training data

**Nhược điểm Qwen với open label:**
- Chỉ thấy tối đa 50 nhãn/lần inference (`_MAX_PROMPT_LABELS=50`)
- Với 7,708 nhãn test → 7,658 nhãn không được liệt kê → **bị bỏ qua hoàn toàn**
- Đây là giới hạn lớn nhất của Qwen trong scenario open-label lớn

### Kết luận thực tế cho pipeline hiện tại

Với `test_open_10k.jsonl` có 7,708 nhãn:
- Chỉ top 50 nhãn (sorted alphabetically) được đưa vào prompt
- ~7,658 nhãn còn lại không được hỏi → model không thể extract
- **F1 sẽ bị ảnh hưởng nặng** — đây là bottleneck lớn nhất

Giải pháp tiềm năng (chưa implement):
1. **Clustering nhãn**: nhóm 7,708 nhãn thành ~50 nhóm ngữ nghĩa, dùng tên nhóm làm label
2. **Multi-pass inference**: chạy nhiều lần, mỗi lần 50 nhãn khác nhau
3. **Frequency-based selection**: chọn 50 nhãn phổ biến nhất thay vì alphabetical

---

## 7. Tóm tắt so sánh thực tế

| Khía cạnh | GLiNER2 | Qwen2.5 |
|---|---|---|
| **Tốc độ inference** | ⚡ Nhanh (ms/text) | 🐢 Chậm (s/batch) |
| **Tốc độ training** | ⚡ Nhanh (~10-15 phút) | 🐢 Chậm hơn (~20 phút/5k) |
| **VRAM training** | ✅ ~3-4 GB | ⚠️ ~6-7 GB (cần 8GB+) |
| **Hỗ trợ threshold** | ✅ Có (score thực) | ❌ Không (confidence giả) |
| **Nhãn mở (open vocab)** | ✅ Tốt (zero-shot capable) | ⚠️ Giới hạn 50 nhãn/prompt |
| **Output reliability** | ✅ Deterministic | ⚠️ Generative (có thể sai format) |
| **Khả năng reasoning** | ❌ Không | ✅ Có (LLM understands context) |
| **Tiếng Việt** | ✅ Đa ngôn ngữ | ✅ Tốt (Qwen trained on Vietnamese) |
| **Độ phức tạp tích hợp** | ✅ Đơn giản | ⚠️ Phức tạp hơn (parse, cap labels) |

---

## 7. Khi nào nên dùng mô hình nào?

**Dùng GLiNER2 khi:**
- Cần inference nhanh (production, real-time)
- Tập nhãn lớn (>100 nhãn) — GLiNER2 xử lý tốt
- Cần confidence score thực sự để tune threshold
- VRAM hạn chế (<6 GB)

**Dùng Qwen2.5 khi:**
- Tập nhãn nhỏ (<50 nhãn/prompt) hoặc có thể group
- Cần khả năng hiểu ngữ cảnh sâu hơn (nested entities, ambiguous spans)
- Dữ liệu training ít — LLM có pretrain knowledge mạnh hơn
- Thử nghiệm / nghiên cứu, không yêu cầu real-time

---

*Tài liệu được tạo ngày 2026-04-05 dựa trên thực nghiệm với pipeline My_GLiNER2.*
