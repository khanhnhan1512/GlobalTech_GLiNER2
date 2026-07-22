# Hướng dẫn cài đặt và test B²NER

## 1. Trạng thái đã chuẩn bị

Mã nguồn chính thức đã được tải vào thư mục `B2NER/` từ:

<https://github.com/UmeanNever/B2NER>

Môi trường đã tạo:

- Đường dẫn: `B2NER/.conda`
- Python: 3.11.15
- PyTorch: 2.3.1 CPU
- Transformers: 4.42.3
- Datasets: 2.20.0
- PEFT: 0.12.0
- Các thư viện đánh giá và xử lý dữ liệu đã được cài.

Máy hiện tại có NVIDIA GeForce RTX 3050 Laptop 6 GB. Repo gốc dùng 8 × A100 40 GB và script Bash/Linux. Vì vậy:

- Có thể chạy ngay kiểm tra code, evaluator, đọc dữ liệu và chấm sample predictions.
- Không nên chạy các script train/eval `.sh` nguyên bản trên Windows.
- Không đủ VRAM để chạy InternLM2.5-7B ở FP16; train LoRA theo cấu hình paper cũng không khả thi trên máy này.
- Inference 7B định lượng 4-bit có thể thử bằng WSL2/Linux, nhưng 6 GB VRAM rất sát giới hạn và cần cấu hình khác repo gốc.

## 2. Test nhanh nhất

Mở PowerShell tại thư mục `Coling-main`:

```powershell
cd .\B2NER
powershell -ExecutionPolicy Bypass -File .\scripts\smoke_test_windows.ps1
```

Script sẽ:

1. kiểm tra import dependency;
2. compile toàn bộ file Python;
3. chạy evaluator trên dự đoán mẫu B²NER-7B;
4. ghi report vào `sample_predictions/B2NER-7B/report/`.

Nếu chỉ muốn kiểm tra môi trường và syntax, bỏ qua evaluator:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\smoke_test_windows.ps1 -SkipEvaluator
```

Kết thúc thành công phải có dòng:

```text
B2NER smoke test: PASS
```

## 3. Kết quả evaluator đã xác minh

Lệnh đã chạy:

```powershell
cd .\B2NER\src
..\.conda\python.exe calculate_f1.py --root ..\sample_predictions\B2NER-7B
```

Kết quả trung bình tái tạo từ sample predictions đi kèm repo:

| Nhóm | F1 |
|---|---:|
| 7 dataset tiếng Anh | 0,696985 ≈ 69,70% |
| 7 dataset tiếng Trung | 0,598463 ≈ 59,85% |

Một số giá trị có thể khác bảng paper do sample checkpoint/adapter phát hành và cách tác giả tổng hợp nhiều run.

Report chi tiết:

- `B2NER/sample_predictions/B2NER-7B/report/report_NER_en.tsv`
- `B2NER/sample_predictions/B2NER-7B/report/report_NER_zh.tsv`

## 4. Kích hoạt môi trường thủ công

Từ PowerShell:

```powershell
conda activate .\B2NER\.conda
python --version
```

Nếu PowerShell chưa được `conda init`, không cần kích hoạt; gọi Python bằng đường dẫn tuyệt đối tương đối:

```powershell
.\B2NER\.conda\python.exe --version
```

Kiểm tra phiên bản:

```powershell
cd .\B2NER
.\.conda\python.exe -c "import torch, transformers, datasets, peft; print(torch.__version__); print(transformers.__version__); print(datasets.__version__); print(peft.__version__)"
```

## 5. Tạo lại môi trường từ đầu

Không cần chạy mục này nếu môi trường hiện tại vẫn tồn tại.

```powershell
cd .\B2NER
conda create --prefix .\.conda python=3.11 pip -y
.\.conda\python.exe -m pip install -r requirements-windows-test.txt
conda install --prefix .\.conda python-xxhash -y
```

`python-xxhash` được cài bằng Conda vì Windows Application Control trên máy đã chặn DLL của wheel `xxhash` từ pip.

File `requirements.txt` gốc chứa `deepspeed` và `fairscale`, phù hợp Linux multi-GPU nhưng không phù hợp test trên Windows. File `requirements-windows-test.txt` đã loại hai package này và bổ sung `pandas`, dependency mà evaluator sử dụng nhưng requirements gốc không khai báo.

## 6. Chấm một file prediction khác

File phải có tên `predict_eval_predictions.jsonl` và giữ schema giống sample của repo. Ví dụ:

```powershell
cd .\B2NER\src
..\.conda\python.exe calculate_f1.py --root "D:\duong-dan\thu-muc-ket-qua"
```

Nếu truyền trực tiếp một file thay vì thư mục, script gốc sẽ lỗi vì nó luôn ghép thêm tên `predict_eval_predictions.jsonl`. Hãy đặt file vào một thư mục riêng rồi truyền thư mục đó.

Các trường quan trọng trong mỗi dòng JSONL gồm:

```json
{
  "Task": "NER",
  "Dataset": "ten_dataset",
  "Language": "en",
  "Instance": {
    "sentence": "input text",
    "label": "person: Alice"
  },
  "Prediction": "person: Alice"
}
```

Nên sao chép một dòng thực trong `sample_predictions/B2NER-7B/predict_eval_predictions.jsonl` làm khuôn vì evaluator còn dùng các trường bổ sung khi tạo audit report.

## 7. Tải dữ liệu B²NERD

Dataset chính thức:

<https://huggingface.co/datasets/Umean/B2NERD>

Ba phiên bản:

- `B2NERD`: khoảng 52.000 mẫu đã chuẩn hóa và pruning; nên dùng cho OOD/Open NER.
- `B2NERD_all`: khoảng 1,4 triệu mẫu đã chuẩn hóa nhưng chưa pruning; dùng cho supervised/in-domain.
- `B2NERD_raw`: nhãn gốc chưa chuẩn hóa; dùng để nghiên cứu ablation.

Nếu tải bằng Hugging Face CLI:

```powershell
cd .\B2NER
.\.conda\Scripts\huggingface-cli.exe download Umean/B2NERD --repo-type dataset --local-dir .\data\B2NERD
```

Dataset khá lớn. Chỉ tải khi cần train hoặc batch evaluation; smoke test không cần dataset vì repo đã kèm sample predictions.

## 8. Model và adapter chính thức

- Adapter 7B: <https://huggingface.co/Umean/B2NER-Internlm2.5-7B-LoRA>
- Adapter 20B: <https://huggingface.co/Umean/B2NER-Internlm2-20B-LoRA>

Adapter LoRA nhỏ, nhưng vẫn cần backbone tương ứng. Phải kiểm tra `adapter_config.json` và bảo đảm `base_model_name_or_path` trỏ đúng phiên bản backbone. Adapter cũ và trọng số InternLM cập nhật có thể không tương thích.

Không nên tải model 20B trên máy hiện tại. Với 7B:

- FP16 thường cần khoảng 14 GB chỉ cho trọng số.
- 4-bit thường cần khoảng 4-6 GB cho trọng số, chưa tính KV cache và overhead.
- RTX 3050 6 GB có thể hết bộ nhớ ngay cả ở 4-bit khi prompt dài.

## 9. Nếu có máy Linux nhiều GPU

Môi trường gần paper:

```bash
conda create -n b2ner python=3.11 -y
conda activate b2ner
pip install -r requirements.txt
```

Trước khi chạy script của tác giả, phải sửa:

- `MODEL_NAME_OR_PATH`
- `LORA_WEIGHT_PATH`
- `DATA_DIR`
- `OUTPUT_DIR`
- số GPU trong `deepspeed --include`
- batch size và gradient accumulation

Các script `.sh` có vòng lặp đợi đủ GPU `0..7` và có đường dẫn `/mnt/data/user/...` của máy tác giả. Nếu chạy nguyên bản trên máy không có 8 GPU, script có thể chờ vô hạn. Hãy xóa/comment khối `while true` ở đầu và sửa mọi đường dẫn trước.

Batch inference mẫu:

```bash
bash ./scripts/eval_lora_internlm2.sh
```

Train LoRA song ngữ:

```bash
bash ./scripts/train_lora_internlm2_bilingual_full.sh
```

Đây không phải lệnh dành cho laptop 6 GB VRAM.

## 10. Quy trình test được khuyến nghị

1. Chạy `smoke_test_windows.ps1 -SkipEvaluator` để xác minh môi trường.
2. Chạy đầy đủ `smoke_test_windows.ps1` để xác minh evaluator.
3. Mở hai file TSV trong thư mục `report/` và so sánh F1.
4. Chỉ tải B²NERD khi muốn kiểm tra pipeline dữ liệu.
5. Dùng máy Linux GPU lớn hoặc cloud cho inference backbone 7B/20B.
6. Chỉ train khi đã sửa script, kiểm tra một batch nhỏ và xác nhận output schema.

## 11. Lỗi thường gặp

### `CUDA available: False`

Môi trường Windows hiện cài PyTorch CPU. Điều này không ảnh hưởng evaluator. Muốn chạy GPU cần cài đúng wheel CUDA và kiểm tra lại compatibility với driver; vẫn phải giải quyết giới hạn VRAM 6 GB.

### `Application Control policy has blocked xxhash`

Chạy:

```powershell
conda install --prefix .\.conda python-xxhash -y
```

### Không tìm thấy `deepspeed`

Đây là chủ ý trong môi trường Windows test. DeepSpeed dùng cho Linux multi-GPU; evaluator và kiểm tra dữ liệu không cần nó.

### Script `.sh` không chạy trong PowerShell

Các script chính là Bash. Dùng WSL2/Linux hoặc chuyển từng lệnh sang PowerShell. Không chạy trực tiếp nếu chưa xóa vòng đợi 8 GPU và sửa đường dẫn của tác giả.

### Out of memory

Giảm `max_source_length`, `max_target_length`, batch size và dùng quantization/offload. Tuy nhiên với 6 GB, mô hình 7B vẫn có thể không ổn định; lựa chọn thực tế hơn là GPU cloud 16-24 GB trở lên.
