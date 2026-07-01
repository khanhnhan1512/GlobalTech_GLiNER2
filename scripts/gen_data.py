import os
import json
import time
import httpx
from openai import OpenAI
from tqdm import tqdm

# ==========================================
# CẤU HÌNH HỆ THỐNG (KHÔNG SỬA KHU VỰC NÀY)
# ==========================================
# Bọc thép Proxy ở cấp độ môi trường
os.environ['NO_PROXY'] = '127.0.0.1,localhost,0.0.0.0'
os.environ['no_proxy'] = '127.0.0.1,localhost,0.0.0.0'

def generate_ner_data(label: str, description: str, language: str, num_samples: int, port: int = 8005, output_dir: str = "../data/generated"):
    """
    Hàm tự động gọi API vLLM để sinh dữ liệu NER (Hỗ trợ Đa ngôn ngữ, Mô tả động & Chống Proxy).
    """
    # Chuẩn hóa đầu vào ngôn ngữ
    lang_code = language.strip().lower()
    if lang_code not in ["vi", "zh"]:
        print("❌ Lỗi: Tham số language chỉ được nhập 'vi' (Tiếng Việt) hoặc 'zh' (Tiếng Trung).")
        return

    os.makedirs(output_dir, exist_ok=True)
    # Tự động đặt tên file có gắn mác ngôn ngữ và tên nhãn
    output_file = os.path.join(output_dir, f"synthetic_{lang_code}_{label.lower()}.jsonl")
    
    # Kết nối API với khiên chống Proxy cấp độ thư viện httpx
    custom_http_client = httpx.Client(proxy=None, trust_env=False)
    client = OpenAI(
        api_key="EMPTY", 
        base_url=f"http://127.0.0.1:{port}/v1", 
        http_client=custom_http_client
    )
    
    try:
        model_name = client.models.list().data[0].id
    except Exception as e:
        print(f"❌ Không thể kết nối tới server vLLM trên port {port}. Lỗi: {e}")
        print("👉 Hãy đảm bảo lệnh host vLLM đang được chạy!")
        return

    print(f"\n🚀 Bắt đầu sinh {num_samples} mẫu [{label}] bằng tiếng {'Việt' if lang_code == 'vi' else 'Trung'}...")
    print(f"🤖 Model đang dùng: {model_name}")

    # Cấu hình Prompt theo ngôn ngữ
    if lang_code == "vi":
        system_prompt = "You are a strict Vietnamese NLP data generator. Output ONLY valid JSON objects separated by newlines (JSONL). NO markdown formatting, NO explanation, NO code blocks. JUST pure JSON lines."
        user_prompt_template = "Hãy sinh ra {count} câu tiếng Việt khác nhau và tự nhiên, chứa thực thể '{label}'. CHỈ TRẢ VỀ ĐỊNH DẠNG JSONL:\n{{\"input\": \"...\", \"output\": {{\"entities\": {{\"{label}\": [\"...\"]}}}}}}"
    else:
        system_prompt = "You are a strict Chinese NLP data generator. Output ONLY valid JSON objects separated by newlines (JSONL). NO markdown formatting, NO explanation, NO code blocks. JUST pure JSON lines."
        user_prompt_template = "Hãy sinh ra {count} câu tiếng Trung khác nhau và tự nhiên, chứa thực thể '{label}'. CHỈ TRẢ VỀ ĐỊNH DẠNG JSONL:\n{{\"input\": \"...\", \"output\": {{\"entities\": {{\"{label}\": [\"...\"]}}}}}}"

    # Quá trình sinh và lưu dữ liệu (Batching)
    batch_size = 10
    iterations_needed = (num_samples // batch_size) + (1 if num_samples % batch_size != 0 else 0)
    total_generated = 0
    
    with open(output_file, "w", encoding="utf-8") as fout:
        pbar = tqdm(total=num_samples, desc=f"Generating {label} ({lang_code.upper()})")
        
        for _ in range(iterations_needed):
            if total_generated >= num_samples:
                break
                
            current_request_size = min(batch_size, num_samples - total_generated)
            user_prompt = user_prompt_template.format(count=current_request_size, label=label)
            
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.8, # Độ đa dạng của câu
                    max_tokens=4000,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )

                content = response.choices[0].message.content
                if not content:
                    continue
                raw_text = content.strip()
                
                # BỘ LỌC ĐẶC TRỊ: Xóa markdown ```json nếu model sinh thừa
                clean_text = raw_text.replace('```json', '').replace('```', '').strip()
                
                for line in clean_text.split('\n'):
                    if total_generated >= num_samples:
                        break
                        
                    line = line.strip()
                    if line.startswith('{') and line.endswith('}'):
                        try:
                            json_obj = json.loads(line)

                            if "output" not in json_obj or "entities" not in json_obj["output"]:
                                continue

                            # Chỉ giữ lại entities của target label, bỏ các label phụ do LLM tự sinh
                            # để tránh description không khớp khi merge với training data cũ
                            target_mentions = {
                                k: v for k, v in json_obj["output"]["entities"].items()
                                if k.upper() == label.upper()
                            }
                            if not target_mentions:
                                continue  # Bỏ qua nếu không có mention nào của target label

                            json_obj["output"]["entities"] = target_mentions
                            json_obj["output"]["entity_descriptions"] = {label: description}

                            fout.write(json.dumps(json_obj, ensure_ascii=False) + "\n")
                            total_generated += 1
                            pbar.update(1)
                        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                            continue # Bỏ qua câu lỗi định dạng
                            
            except Exception as e:
                print(f"\n⚠️ Lỗi API (đang thử lại sau 2 giây...): {e}")
                time.sleep(2)
                
        pbar.close()
        
    print(f"🎉 HOÀN TẤT! Đã lưu {total_generated} mẫu vào file: {output_file}")


# ==========================================
# KHU VỰC DÀNH CHO ANH NHÂN ĐIỀN THAM SỐ
# ==========================================
if __name__ == "__main__":
    
    # 1. Điền tên Label muốn sinh (Ví dụ: "POSITION", "SOFTWARE", "WEAPON"...)
    NHAN_LABEL = "POSITION"
    
    # 2. BẮT BUỘC: Viết mô tả rõ ràng cho nhãn này để mô hình học đúng ngữ nghĩa
    NHAN_MO_TA = "Chức vụ, chức danh, nghề nghiệp, vị trí công tác (Job Title, Position)"
    
    # 3. Điền ngôn ngữ: Nhập "vi" (Tiếng Việt) hoặc "zh" (Tiếng Trung)
    NHAN_NGON_NGU = "vi"
    
    # 4. Điền số lượng câu muốn sinh
    NHAN_SO_LUONG = 50
    
    # Gọi hàm chạy
    generate_ner_data(
        label=NHAN_LABEL, 
        description=NHAN_MO_TA, 
        language=NHAN_NGON_NGU, 
        num_samples=NHAN_SO_LUONG, 
        port=8005 # Port đang chạy model Qwen 3B
    )