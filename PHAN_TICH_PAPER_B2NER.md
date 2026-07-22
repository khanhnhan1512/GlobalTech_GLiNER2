# Đọc và phân tích paper B²NER: học taxonomy thực thể phổ quát cho Open NER

## 1. Thông tin paper

- **Tên:** *Beyond Boundaries: Learning a Universal Entity Taxonomy across Datasets and Languages for Open Named Entity Recognition*
- **Tác giả:** Yuming Yang và cộng sự, chủ yếu từ Đại học Phục Đán, Honor Device và Pengcheng Laboratory.
- **Công bố:** Proceedings of COLING 2025, trang 10902-10923.
- **Tài liệu gốc:** `2025.coling-main.725.pdf`.
- **Mã nguồn/dữ liệu do tác giả công bố:** <https://github.com/UmeanNever/B2NER>

Tên gọi trong paper dễ gây nhầm, nên cần phân biệt:

- **B²NERD** (*Beyond-Boundary NER Dataset*): tập dữ liệu đã được chuẩn hóa và rút gọn.
- **B²NERD_all**: toàn bộ dữ liệu sau khi chuẩn hóa định nghĩa nhãn nhưng trước khi cắt tỉa.
- **B²NER**: mô hình LLM được instruction-tune trên B²NERD; phiên bản chính dùng InternLM2-7B hoặc InternLM2-20B.

---

## 2. Tóm tắt ngắn

Paper giải quyết **Open Named Entity Recognition (Open NER)**: mô hình phải nhận diện những loại thực thể bất kỳ, trong cả miền dữ liệu đã thấy và chưa thấy. Theo tác giả, chỉ gộp nhiều bộ NER rồi fine-tune LLM chưa đủ vì hai vấn đề:

1. **Nhãn giữa các bộ dữ liệu không đồng nhất.** Cùng tên `LOC` nhưng mỗi bộ có thể định nghĩa khác nhau; ngược lại, hai nhãn khác tên đôi khi lại chỉ cùng một khái niệm.
2. **Dữ liệu bị dư thừa và mất cân bằng.** Các loại phổ biến có rất nhiều câu gần giống nhau, còn các loại hiếm có ít mẫu. Thêm dữ liệu một cách cơ học có thể làm mô hình học “dấu vân tay” của từng dataset thay vì học khái niệm thực thể.

Giải pháp gồm hai bước:

1. Phát hiện và xử lý xung đột định nghĩa, sau đó đặt lại tên nhãn bằng ngôn ngữ tự nhiên để xây dựng một **taxonomy phổ quát gồm hơn 400 loại thực thể**.
2. Cắt tỉa dữ liệu theo cả **độ đa dạng loại thực thể** và **độ đa dạng ngữ nghĩa**, giảm hơn 1,4 triệu mẫu huấn luyện thô xuống 51.907 mẫu.

Sau đó, tác giả instruction-tune LLM với các kỹ thuật regularization nhằm ngăn mô hình ghi nhớ tập nhãn cố định của từng dataset. Trên các benchmark ngoài miền tiếng Anh, tiếng Trung và đa ngôn ngữ, B²NER vượt baseline, GPT-4 và phần lớn hệ thống trước đó. Kết quả chính cho thấy chất lượng tổ chức dữ liệu có thể quan trọng hơn số lượng dữ liệu thuần túy.

---

## 3. Bài toán và động cơ nghiên cứu

### 3.1 NER truyền thống và Open NER khác nhau thế nào?

NER truyền thống thường giả định một bộ nhãn đóng, chẳng hạn `PERSON`, `LOCATION`, `ORGANIZATION`. Mô hình được huấn luyện và kiểm tra trong cùng một miền, với cùng quy ước gán nhãn.

Open NER đặt yêu cầu rộng hơn:

- Văn bản có thể đến từ một miền bất kỳ: tin tức, y sinh, luật, nhà hàng, âm nhạc, khoa học…
- Người dùng có thể yêu cầu một tập loại bất kỳ, kể cả loại chưa xuất hiện trong huấn luyện.
- Mô hình phải hiểu tên loại bằng ngôn ngữ tự nhiên và chỉ xuất những thực thể được yêu cầu.

Ví dụ, một lời nhắc có thể yêu cầu tìm `Writer`, `Movie Genre`, `Time Period`; lời nhắc khác lại yêu cầu `Protein Name` và `Location`. Vì vậy Open NER không chỉ là phân loại token theo một bảng nhãn cố định mà gần với **thực hiện chỉ dẫn có điều kiện trên ontology/taxonomy**.

### 3.2 Vì sao gộp nhiều dataset không giải quyết được vấn đề?

Giả sử hai dataset đều có nhãn `LOC`:

- CoNLL-2003 gộp cả thực thể địa chính trị như quốc gia hoặc thành phố vào `LOC`.
- OntoNotes tách thực thể địa chính trị thành `GPE`; `LOC` chủ yếu dành cho địa điểm không mang tính địa chính trị như dãy núi hoặc vùng nước.

Nếu trộn hai nguồn mà vẫn gọi cả hai nhãn là `LOC`, cùng một đầu vào có thể nhận tín hiệu giám sát mâu thuẫn. Kết quả cross-dataset trong phụ lục minh họa mức xung đột rất mạnh:

| Huấn luyện → kiểm tra | Precision | Recall | F1 |
|---|---:|---:|---:|
| CoNLL → OntoNotes cho `LOC` | 4,64 | 65,05 | 8,66 |
| OntoNotes → CoNLL cho `LOC` | 64,52 | 1,20 | 2,35 |

Đây không đơn giản là domain shift. Precision thấp ở chiều đầu phản ánh mô hình gọi nhiều `GPE` của OntoNotes là `LOC`; recall cực thấp ở chiều ngược lại phản ánh mô hình OntoNotes bỏ qua các `GPE` mà CoNLL xem là `LOC`.

Paper lập luận rằng thêm tên dataset vào prompt chỉ giúp mô hình ghi nhớ quy ước cục bộ. Khi gặp dataset chưa biết, “khóa định tuyến” này không tồn tại. Viết guideline dài cho từng loại có thể hữu ích nhưng tốn công và khó để LLM tuân thủ ổn định. Do đó, tác giả chọn sửa trực tiếp lớp dữ liệu và hệ thống nhãn.

---

## 4. Dữ liệu

### 4.1 Thu thập và chia tập

Tác giả thu thập 54 dataset NER tiếng Anh và tiếng Trung thuộc 16 miền lớn. Có 40 dataset dùng cho huấn luyện và 14 dataset được giữ lại để đánh giá ngoài miền.

| Split | Ngôn ngữ | Số dataset | Số loại | B²NERD | Dữ liệu thô/B²NERD_all |
|---|---|---:|---:|---:|---:|
| Train | Anh | 19 | 119 | 25.403 | 838.648 |
| Train | Trung | 21 | 222 | 26.504 | 580.513 |
| **Train tổng** |  | **40** | **341** | **51.907** | **1.419.161** |
| Test | Anh | 7 | 85 | - | 6.466 |
| Test | Trung | 7 | 60 | - | 14.257 |

Như vậy tập cuối chỉ còn khoảng **3,66%** số mẫu huấn luyện thô, tức giảm khoảng **96,34%**. Đây là một điểm nổi bật: paper không mở rộng dữ liệu mà nén dữ liệu có chủ đích.

Đối với tiếng Trung, nhóm ban đầu tìm thấy 35 dataset công khai (khoảng một nửa chưa từng được dùng trong các công trình trước), sau đó:

- loại các tập trùng lặp cao;
- kiểm tra thủ công độ nhất quán chú thích ở cấp dataset;
- loại các tập có chất lượng nội bộ thấp;
- dịch các mã nhãn khó hiểu như `PER`, `HCCX`, `1` sang tên tiếng Trung tự nhiên, có GPT-4 hỗ trợ, rồi tiếp tục chuẩn hóa ở bước sau.

### 4.2 Hai dạng dữ liệu đầu ra

- **B²NERD_all** giữ toàn bộ dữ liệu đã chuẩn hóa, phù hợp khi cần khai thác đầy đủ từng dataset.
- **B²NERD** là phiên bản nhỏ, cân bằng và đa dạng hơn, được dùng để tối ưu khả năng khái quát hóa ngoài miền.

Sự phân biệt này quan trọng: lợi ích của paper đến từ cả **chuẩn hóa taxonomy** lẫn **chọn dữ liệu**, không chỉ từ một bộ sưu tập lớn.

---

## 5. Phương pháp

## 5.1 Bước 1 - Chuẩn hóa định nghĩa và xây taxonomy phổ quát

### Phát hiện xung đột tự động

Paper kết hợp hai nguồn bằng chứng:

1. **Cross-dataset validation dựa trên mô hình.** Với các cặp dataset có tên loại tương tự, nhóm train BERT-CRF trên một tập rồi kiểm tra loại tương ứng ở tập kia. F1 thấp là tín hiệu hai định nghĩa có thể không tương thích. (Phụ lục A.2, Figure 6 cho thấy kết quả cross-validation tương tự cho cả PER và ORG, không riêng LOC.)
2. **Sàng lọc theo luật.** Nhóm tìm cùng một mention xuất hiện ở hai dataset nhưng nhận nhãn khác nhau, rồi phân loại lỗi thành sai loại, không được trích xuất, hoặc chỉ trích xuất một phần. Những trường hợp mention nằm trong một thực thể lớn hơn được loại trừ để tránh kết luận sai đối với flat NER.

Các phép kiểm tra tự động chỉ tạo danh sách ứng viên xung đột; quyết định cuối cùng vẫn do con người thực hiện.

### Giải quyết xung đột

Nhóm chuyên gia phân biệt bốn nguồn không nhất quán chính:

1. **Khác phạm vi loại:** một nhãn bao phủ tập thực thể rộng/hẹp khác nhau, như `LOC` có hoặc không có `GPE`.
2. **Khác biên thực thể:** một dataset đánh dấu tên sản phẩm, dataset khác có thể đánh dấu cả mô tả sản phẩm.
3. **Khác kiểu mention:** nhiều tập chỉ đánh dấu tên riêng như “Jack Smith”; ACE còn có nominal/pronominal mention như “a hunter”, “he”. Nhóm thứ hai được tách thành `General Mention of Person`.
4. **Khác mức hạt/nhãn chồng lấn:** một nhãn “other” ở taxonomy này có thể không tương đương nhãn cha ở taxonomy khác; vì vậy cần tên như `Person -> Others` thay vì `Person`.

### Đặt lại tên nhãn

Tên nhãn là một phần của cả prompt lẫn đáp án, nên nó đóng vai trò như mô tả tác vụ. Tác giả dùng bốn nguyên tắc:

- **Natural:** tên bằng ngôn ngữ tự nhiên, tránh acronym khó hiểu.
- **Unambiguous:** phân biệt rõ các khái niệm gần nhau, ví dụ `Item Name` và `Item Description`.
- **Structured:** dùng quan hệ cha-con như `Location -> Scene`, giúp giải đa nghĩa và biểu diễn độ hạt.
- **Flexible:** chấp nhận tên ghép như `Person or Group` khi một loại thực sự bao phủ nhiều nhóm.

Kết quả là taxonomy hơn 400 loại, thuộc hơn 10 nhóm lớn như Person, Location, Organization, Object, Creative Work, Measure, Time, Education, Biomedical và Other.

### Vai trò con người

Bốn sinh viên có kinh nghiệm NER được tuyển làm chuyên gia; một người có nền tảng y sinh. Quy trình gồm khoảng 3 giờ đào tạo, 12 giờ xử lý khoảng 120 loại/người và 5 giờ thảo luận chung, tổng cộng khoảng 80 giờ. Họ nhận kết quả phát hiện xung đột, dữ liệu mẫu, guideline và gợi ý tên do LLM tạo; nhưng tên cuối cùng do con người quyết định. Tác giả còn dùng giải trình lựa chọn, các loại phổ biến và thảo luận nhóm như kiểm tra chú ý/chất lượng.

Điều này cho thấy “taxonomy phổ quát” không được học hoàn toàn tự động. Đóng góp thực chất là một quy trình **human-in-the-loop có hỗ trợ bởi mô hình**.

## 5.2 Bước 2 - Cắt tỉa dữ liệu có xét đa dạng

Mục tiêu là chọn tối đa `k` mẫu đa dạng cho mỗi loại thực thể. Mỗi loại `t_i` có một pool `S_i`. Với mẫu mới `x`, xác suất thêm nó vào pool liên quan là:

$$
p(S_i \leftarrow S_i \cup \{x\}) = 1 - \max_{y \in S_i} \operatorname{sim}(x,y)
$$

Trong triển khai:

$$
\operatorname{sim}(x,y)=\operatorname{cosine}(e_x,e_y)+b
$$

với embedding câu do **AnglE** tạo. Mẫu càng giống mẫu gần nhất đã có thì xác suất được nhận càng thấp. Paper dùng `k = 400`, `b = 0`; đồng thời thêm tối đa `k/5` mẫu âm cho mỗi dataset.

Một mẫu có thể chứa nhiều loại. Nếu được chọn cho một pool, toàn bộ mention trong mẫu vẫn được giữ, giúp tận dụng dữ liệu. Trong thực tế, cùng một loại ở hai dataset tạm thời được coi là hai pool khác nhau để cắt tỉa hiệu quả theo dataset; sau đó các mẫu duy nhất từ mọi pool được hợp nhất.

### Trực giác

Phương pháp tối ưu hai dạng phủ:

- **Phủ loại:** quota theo loại ngăn loại phổ biến chiếm toàn bộ ngân sách.
- **Phủ ngữ nghĩa:** giảm xác suất chọn câu giống câu đã có, hạn chế lặp nội dung.

Nó không chứng minh tìm được tập con tối ưu toàn cục; đây là heuristic online, phụ thuộc thứ tự duyệt ngẫu nhiên và chất lượng embedding. Tuy nhiên, ablation và đường data-scaling cho thấy heuristic này tốt hơn lấy mẫu ngẫu nhiên theo loại và random down-sampling.

## 5.3 Instruction tuning và regularization

Mẫu lệnh chính có dạng:

```text
Given the label set of entities, please recognize all the entities in the text.
The answer format should be "entity label: entity; entity label: entity".

Label Set: [Type A, Type B, ...]
Text: [Text]
Answer: [Answer]
```

Nếu mọi mẫu từ một dataset luôn dùng cùng tập nhãn theo cùng thứ tự, LLM có thể nhận diện dataset qua mẫu đồng xuất hiện nhãn. Paper áp dụng:

- **Dynamic label set:** thay đổi ngẫu nhiên số lượng và thứ tự loại trong prompt, nhưng vẫn giữ các loại thật sự xuất hiện trong mẫu.
- **Random label dropout:** bỏ ngẫu nhiên một số loại khỏi cả prompt và đáp án, buộc mô hình chú ý vào nhãn được yêu cầu.

Đây là regularization ở cấp instruction: nó phá tương quan giả giữa “hình dạng prompt” và “dataset nguồn”.

## 5.4 Huấn luyện

- Backbone chính: InternLM2-7B và 20B; paper cũng thử Baichuan2-7B và Llama2-7B.
- Fine-tune ngoài miền bằng LoRA trên module `wqkv`, rank 32, dropout 0,05.
- Learning rate `3e-4`, warmup ratio `0,02`, cosine scheduler.
- Batch size 128, context tối đa 4096 token, 5 epoch.
- DeepSpeed ZeRO Stage 2; một lần chạy mất khoảng 8 giờ trên một node 8 × A100 40GB.
- Ngoài B²NERD, thí nghiệm chính còn trộn Pile-NER để so sánh công bằng với công trình trước. Ablation cho thấy bỏ Pile-NER chỉ giảm OOD trung bình 0,2 F1.
- Thí nghiệm in-domain dùng full-parameter tuning, learning rate `2e-5` và tắt regularization nói trên.

---

## 6. Thiết kế đánh giá

### 6.1 Benchmark

Ba nhóm ngoài miền được dùng:

1. **Tiếng Anh:** 7 dataset thuộc CrossNER và MIT; có cả tập chỉ chứa loại chưa thấy và tập trộn loại đã/chưa thấy.
2. **Tiếng Trung:** 7 dataset giữ lại, phủ luật, toán, địa chỉ, Cluener, y tế, Weibo và OntoNotes.
3. **Đa ngôn ngữ:** MultiCoNER22; đánh giá tiếng Anh, Trung, Đức, Tây Ban Nha, Hà Lan và Nga. Mọi mẫu MultiCoNER22/23 được loại khỏi train để giữ OOD nghiêm ngặt.

Ngoài ra có đánh giá supervised in-domain trên 20 dataset tiếng Anh và 6 dataset tiếng Trung.

### 6.2 Chỉ số

Paper dùng **strict span-based micro-F1**: một dự đoán chỉ đúng khi cả biên mention và loại thực thể khớp chính xác. Thí nghiệm được chạy bốn lần rồi lấy trung bình.

### 6.3 Baseline

Các hệ thống gồm InstructUIE, UniNER, GoLLIE, KnowCoder, GNER, các SoTA tiếng Trung, GLiNER, ChatGPT/GPT-4 và một baseline tự huấn luyện. Baseline tự huấn luyện dùng cùng backbone và nguồn dữ liệu với B²NER nhưng không chuẩn hóa dataset; vì vậy đây là đối chứng quan trọng nhất để cô lập lợi ích của phương pháp.

GPT-4 được đánh giá bằng bản `gpt-4-0613`, cùng instruction và tên nhãn đã chuẩn hóa; tác giả sửa lỗi định dạng đầu ra trước khi chấm.

---

## 7. Kết quả chính

### 7.1 Ngoài miền tiếng Anh

| Mô hình | OOD F1 trung bình |
|---|---:|
| Baseline-7B | 50,3 |
| GPT-4 | 60,1 |
| GNER-11B | 69,1 |
| **B²NER-7B** | **69,8** |
| **B²NER-20B** | **72,1** |

B²NER-7B hơn baseline cùng nền **19,5 điểm**, hơn GPT-4 **9,7 điểm** và nhỉnh hơn GNER-11B 0,7 điểm dù nhỏ hơn. B²NER-20B hơn GPT-4 12,0 điểm. Tốc độ được báo cáo là 16,1 instance/s cho B²NER-7B, so với 4,0 của GNER-7B; tác giả quy lợi thế này cho kiểu output ngắn, chỉ sinh các thực thể liên quan.

Mô hình 7B chỉ học dữ liệu Trung nhưng không học dữ liệu Anh vẫn đạt 61,3 F1 tiếng Anh, cao hơn nhẹ GPT-4 trong thiết lập này. Đây là bằng chứng đáng chú ý cho transfer xuyên ngôn ngữ, dù backbone vốn đã được pretrain đa ngôn ngữ nên không thể quy toàn bộ hiệu ứng cho taxonomy.

### 7.2 Ngoài miền tiếng Trung

| Mô hình | OOD F1 trung bình trên mọi tập |
|---|---:|
| Baseline-7B | 52,5 |
| GPT-4 | 55,5 |
| B²NER-7B chỉ tiếng Trung | 57,9 |
| **B²NER-7B song ngữ** | **60,3** |
| **B²NER-20B** | **62,3** |

B²NER-7B hơn baseline 7,8 điểm và GPT-4 4,8 điểm; B²NER-20B hơn GPT-4 6,8 điểm. Huấn luyện song ngữ cũng tốt hơn huấn luyện chỉ một ngôn ngữ, gợi ý taxonomy chung giúp chia sẻ cấu trúc loại giữa hai ngôn ngữ.

Paper nói B²NER-7B hơn “SoTA trước” trung bình 18,6 điểm trong cột trung bình SoTA. Cần đọc con số này thận trọng vì các giá trị SoTA trong bảng đến từ nhiều paper và không có kết quả cho mọi dataset; đây không phải một hệ thống duy nhất được chạy đồng nhất trên toàn benchmark.

### 7.3 Đa ngôn ngữ

| Mô hình | Trung bình 4 ngôn ngữ cross-lingual | Trung bình 6 ngôn ngữ |
|---|---:|---:|
| Baseline | 28,2 | 30,9 |
| ChatGPT | 33,7 | 31,8 |
| GLiNER | 38,5 | 36,6 |
| **B²NER-7B** | **39,9** | **43,3** |

Mô hình không có dữ liệu train đích cho Đức, Tây Ban Nha, Hà Lan và Nga nhưng nâng trung bình cross-lingual từ 28,2 lên 39,9. B²NER tốt nhất trong các phương pháp không giám sát ở 5/6 ngôn ngữ, nhưng vẫn cách supervised baseline khá xa: 43,3 so với 60,2 trung bình toàn bộ. Vì vậy paper chứng minh transfer có ích, chưa chứng minh Open NER đã tiệm cận mô hình có giám sát tại ngôn ngữ đích.

### 7.4 In-domain

| Mô hình | Anh (20 tập) | Trung (6 tập) | Trung bình |
|---|---:|---:|---:|
| BERT chuyên biệt | 80,09 | 84,74 | 82,42 |
| B²NER-7B | 83,85 | 85,11 | 84,48 |

B²NER vẫn cạnh tranh trong miền. Trên tiếng Anh, nó hơn InstructUIE-11B nhưng kém UniNER-7B khoảng 0,93 điểm; trên tiếng Trung tốt nhất ở 4/6 dataset. Kết quả này hỗ trợ luận điểm rằng tối ưu OOD không phải đánh đổi nghiêm trọng hiệu năng in-domain.

---

## 8. Ablation: thành phần nào thực sự quan trọng?

| Biến thể B²NER-7B | EN | ZH | OOD trung bình | Giảm |
|---|---:|---:|---:|---:|
| Đầy đủ | 69,8 | 60,3 | **65,1** | - |
| Không chuẩn hóa định nghĩa | 62,4 | 58,5 | 60,5 | -4,6 |
| Dùng tên dataset thay cho chuẩn hóa | 60,5 | 57,0 | 58,8 | -6,3 |
| Không cắt tỉa dữ liệu | 66,2 | 56,6 | 61,4 | -3,7 |
| Không regularization | 68,5 | 59,7 | 64,1 | -1,0 |
| Không cả ba (baseline) | 50,3 | 52,5 | 51,4 | -13,7 |
| Không Pile-NER | 69,5 | 60,2 | 64,9 | -0,2 |

Diễn giải:

- **Chuẩn hóa định nghĩa** là thành phần đơn lẻ mạnh nhất trong các thao tác dữ liệu chính.
- **Data pruning** cũng đóng góp lớn; dùng toàn bộ dữ liệu không tốt hơn tập con đa dạng.
- **Regularization prompt** có tác dụng nhỏ hơn nhưng nhất quán.
- Tổn thất 13,7 điểm khi bỏ mọi thành phần lớn hơn tổng một số ablation đơn lẻ, cho thấy các kỹ thuật có thể bổ trợ nhau và baseline nằm trong một chế độ học khác hẳn.
- Thêm tên dataset làm kết quả còn tệ hơn chỉ bỏ chuẩn hóa, hỗ trợ lập luận rằng cơ chế này khuyến khích học pattern cục bộ.
- Khi dùng nhãn chưa chuẩn hóa cho GPT-4, OOD trung bình giảm từ 57,8 xuống 51,8. Do đó, tên nhãn rõ nghĩa giúp cả mô hình fine-tune lẫn mô hình đóng.

Trong phân tích data scaling, cả ba cách lấy mẫu đều đạt đỉnh ở quy mô trung bình; thêm dữ liệu quá mức làm hiệu năng giảm. Diversity-aware sampling đạt đỉnh cao nhất và cần ít mẫu hơn. Biến thể threshold cứng kém hơn chiến lược xác suất; offset `b = 0` cho đỉnh tốt nhất, dù offset cao nén dữ liệu mạnh hơn.

### 8.1 Thí nghiệm bổ sung trong phụ lục (Table 12–14)

**Backbone khác nhau (Table 12, Appendix B.2).** Áp dụng cùng B²NERD lên các backbone khác nhau, đánh giá OOD:

| Backbone (B²NER, LoRA) | EN | ZH | OOD TB |
|---|---:|---:|---:|
| InternLM2-7B | 69,8 | 60,3 | **65,1** |
| Baichuan2-7B | 67,9 | 57,9 | 62,9 |
| Llama2-7B | 66,7 | 42,6 | 54,7 |
| GPT-4 (tham chiếu) | 60,1 | 55,5 | 57,8 |

Mọi backbone đều vượt GPT-4 ở OOD trung bình, **trừ Llama2-7B ở tiếng Trung** (chỉ 42,6 — kéo trung bình xuống 54,7, có thể do Llama2 pretrain ít dữ liệu tiếng Trung). Điều này củng cố luận điểm lợi ích đến từ **dữ liệu B²NERD**, không phụ thuộc một backbone cụ thể; InternLM2 tốt nhất nhờ cân bằng Anh–Trung.

**Tương thích với in-context learning (Table 13, Appendix B.3).** Phương pháp trực giao với việc thêm guideline hoặc few-shot; thử trên tiếng Trung (mô hình "chỉ tiếng Trung"):

| Mô hình (only Chinese) | 0-shot | + guidelines | 3-shot |
|---|---:|---:|---:|
| Baseline | 52,5 | 56,5 | 58,4 |
| B²NER | 57,9 | 62,3 | 62,6 |

Điểm đáng chú ý: **Baseline có guideline (56,5) vẫn thua B²NER 0-shot (57,9)** — chuẩn hóa dữ liệu mạnh hơn việc gắn guideline lúc inference. Đồng thời B²NER còn cải thiện thêm khi kèm guideline/few-shot, cho thấy hai hướng bổ sung nhau chứ không loại trừ.

**Two-stage vs mixed training (Table 14, Appendix B.6).** Huấn luyện tuần tự (Pile-NER trước, rồi B²NERD) đạt 69,7 OOD tiếng Anh, gần như bằng huấn luyện trộn đồng thời (69,8). Trong bối cảnh LoRA của họ, hai chiến lược tương đương — khác với một số công trình trước ưu tiên two-stage.

---

## 9. Phân tích sâu và giải thích cơ chế

### 9.1 Paper đang sửa “label semantics”, không chỉ data quality

Trong generative NER, nhãn không phải chỉ số vô nghĩa mà là chuỗi token mang nghĩa. `LOC` hoặc `HCCX` truyền ít thông tin hơn `Geo-political Entity` hay `General Mention of Person`. Việc đổi tên nhãn đồng thời:

- giảm xung đột supervision;
- cung cấp mô tả ngắn của nhiệm vụ;
- tận dụng hiểu biết ngôn ngữ có sẵn trong LLM;
- cho phép zero-shot đối với nhãn mới có tên tự diễn giải.

Vì vậy B²NERD nằm giữa ontology engineering và dataset curation. Đây là lý do một thao tác tưởng như “đổi nhãn” có thể tạo chênh lệch F1 lớn.

### 9.2 Vì sao ít dữ liệu hơn lại tốt hơn?

Nếu một loại phổ biến có hàng trăm nghìn câu gần nhau, gradient của nó lặp lại nhiều lần và lấn át loại hiếm. Mô hình dễ học các shortcut như miền, văn phong, tập nhãn đồng xuất hiện. Quota theo loại làm phẳng ảnh hưởng này; lọc tương đồng làm mỗi bước cập nhật mang thêm thông tin mới. Hiệu quả giống một dạng **coreset selection** cho instruction tuning.

Tuy nhiên, paper chưa đo trực tiếp entropy, độ phủ concept hay độ lặp gradient. Giải thích “dữ liệu dư thừa gây overfit” được hậu thuẫn bằng đường scaling và ablation, nhưng vẫn là diễn giải hợp lý hơn là bằng chứng nhân quả hoàn chỉnh.

### 9.3 Taxonomy có thật sự “phổ quát” không?

“Phổ quát” ở đây nên hiểu là **hợp nhất được 54 dataset đã thu thập và có quy tắc mở rộng**, không phải một ontology hoàn chỉnh cho mọi miền trên thế giới. Taxonomy hơn 400 loại là rộng, song vẫn được xây từ hai ngôn ngữ và tập miền hữu hạn. Khi thêm dataset mới, chuyên gia vẫn có thể phải:

- xác định loại mới có đồng nghĩa với loại cũ không;
- tách scope hoặc granularity;
- đặt tên và kiểm tra xung đột;
- quyết định quy ước flat/nested.

Do đó đây là nền móng thực dụng, chưa phải lời giải cuối cùng cho ontology alignment tự động.

### 9.4 OOD ở đây có hai lớp khó

Benchmark chứa:

- **Unseen entity type:** loại chưa xuất hiện trong train, đo khả năng hiểu tên nhãn và chuyển kiến thức.
- **Common + unseen:** có loại quen lẫn loại mới nhưng dataset/miền chưa thấy, đo domain shift và khác biệt guideline.

Strict F1 còn phạt cả sai biên và khác quy ước. Ví dụ câu “any restaurants open right now”, mô hình dự đoán `right now` trong khi ground truth lấy `open right now`; hoặc “hamburger” được mô hình xem là `Cuisine Type` nhưng dataset xem là `Dish or Beverage Name`. Dự đoán có thể hợp lý về ngữ nghĩa nhưng vẫn bị tính sai. Điều này giải thích vì sao ngay mô hình 20B chỉ đạt 72,1 tiếng Anh và 62,3 tiếng Trung.

---

## 10. Điểm mạnh

1. **Đặt đúng vấn đề:** paper nhận ra nút thắt không chỉ nằm ở kiến trúc mô hình mà ở sự bất nhất của dữ liệu NER.
2. **Đối chứng tốt với baseline cùng nền:** chênh lệch so với baseline cùng backbone/nguồn dữ liệu thuyết phục hơn chênh lệch với GPT-4.
3. **Ablation tương đối đầy đủ:** tách ảnh hưởng của chuẩn hóa, pruning, regularization, Pile-NER và tên dataset.
4. **Đánh giá rộng:** tiếng Anh, tiếng Trung, cross-lingual, unseen types, mixed types và in-domain.
5. **Hiệu quả dữ liệu cao:** giữ khoảng 3,66% dữ liệu thô nhưng đạt kết quả tốt hơn dùng toàn bộ.
6. **Có tính thực dụng:** template đầu ra ngắn, inference nhanh; taxonomy và quy trình có thể tái sử dụng.
7. **Không che giấu vai trò con người:** phụ lục mô tả annotator, thời gian, kiểm soát chất lượng và LLM chỉ là công cụ phụ trợ.

---

## 11. Hạn chế và các điểm cần thận trọng

### 11.1 Benchmark OOD vẫn mang quy ước riêng

Dataset giữ lại có guideline và biên chú thích riêng mà một mô hình zero-shot không thể suy ra chỉ từ tên nhãn. Strict F1 đôi lúc đo mức tuân thủ quy ước dataset hơn là hiểu thực thể. Chính tác giả thừa nhận benchmark OOD hiện tại có thể sắp chạm trần và cần benchmark Open NER chuyên dụng.

### 11.2 Khả năng nhiễm dữ liệu

Các dataset công khai có thể đã xuất hiện trong pretraining của LLM, đặc biệt GPT-4 và các backbone mở. Việc “hold out khỏi fine-tuning” không đảm bảo mô hình chưa từng thấy dữ liệu. Paper nêu quan ngại này nhưng không có phép kiểm tra contamination chi tiết.

### 11.3 So sánh GPT-4 không còn đại diện cho mọi mô hình đóng

Paper dùng `gpt-4-0613`, một snapshot cụ thể, và sửa lỗi định dạng đầu ra. Kết luận hợp lệ là mô hình của họ vượt **GPT-4-0613 trong protocol này**, không phải vượt mọi phiên bản GPT-4 hay mọi LLM thương mại. Ngoài ra, model B²NER được fine-tune chuyên biệt còn GPT-4 được zero-shot; đây là so sánh năng lực hệ thống, không phải so sánh công bằng về lượng giám sát.

### 11.4 “Universal taxonomy” cần lao động chuyên gia

Khoảng 80 giờ là hợp lý cho 400+ loại nhưng vẫn là chi phí thủ công. Khả năng mở rộng lên hàng nghìn loại, nhiều ngôn ngữ ít tài nguyên hoặc các miền cực chuyên sâu chưa được chứng minh. Bốn annotator cũng là quy mô nhỏ; paper không báo inter-annotator agreement định lượng.

### 11.5 Độ đa dạng được đo chưa đầy đủ

Chiến lược hiện tại cân bằng loại và đo semantic similarity của văn bản trong từng pool một cách tương đối độc lập. Nó chưa tối ưu đồng thời cấu trúc annotation, biên span, tổ hợp nhiều loại và nội dung câu. Tác giả cũng nhận đây là hạn chế và đề xuất một thước đo chung cho cặp `(text, annotation)`.

### 11.6 Phụ thuộc embedding và thứ tự lấy mẫu

Xác suất nhận mẫu phụ thuộc embedding AnglE, độ tương đồng cosine và thứ tự duyệt ngẫu nhiên. Không có phân tích sâu về độ nhạy theo embedding, seed hoặc thuật toán coreset khác. Dù các thí nghiệm được lặp bốn lần, paper không báo độ lệch chuẩn trong các bảng chính.

### 11.7 Flat NER là trọng tâm

Collection chỉ có hai dataset nested NER là ACE2005 và GENIA. Nhóm gán nhãn riêng cho nested dataset để tránh xung đột, nên mô hình hiện chỉ trích xuất nested entity khi gặp đúng loại liên quan. Khả năng khái quát nested NER chưa được kiểm chứng đầy đủ.

### 11.8 Chi phí tái lập mô hình không nhỏ

Dữ liệu đã rút gọn rất mạnh, nhưng huấn luyện chính vẫn cần 8 GPU A100 40GB trong khoảng 8 giờ mỗi run. Tái lập đầy đủ bốn lần, nhiều backbone và ablation đòi hỏi ngân sách đáng kể.

---

## 12. Khả năng tái lập

Để tái lập ở mức hợp lý, nên tách thành bốn pha:

1. **Tái tạo dữ liệu:** tải 54 dataset theo danh sách phụ lục, áp dụng split gốc, khử trùng lặp và loại tập chất lượng thấp.
2. **Tái tạo taxonomy:** chạy BERT-CRF cross-validation, luật tìm mention xung đột, rồi đối chiếu bảng taxonomy và mapping do nhóm công bố. Đây là pha khó tái tạo nhất vì chứa phán đoán chuyên gia.
3. **Tái tạo pruning:** dùng AnglE, `k=400`, `b=0`, quota âm `k/5`; cố định seed và log thứ tự duyệt.
4. **Tái tạo huấn luyện/đánh giá:** InternLM2, cấu hình LoRA và strict micro-F1 như trên; bảo đảm loại MultiCoNER khỏi train và dùng đúng label mapping ở test.

Các kiểm tra nên bổ sung nếu thực nghiệm lại:

- báo mean ± standard deviation thay vì chỉ mean;
- so sánh nhiều sentence embedding và coreset algorithm;
- đo kết quả theo seen/unseen type riêng, không chỉ theo dataset;
- kiểm tra contamination bằng exact/near-duplicate search;
- báo thỏa thuận giữa annotator cho bước taxonomy alignment;
- chấm thêm metric “semantic acceptability” hoặc nhiều ground-truth hợp lệ để giảm phạt các dự đoán hợp lý khác guideline.

---

## 13. Ý nghĩa nghiên cứu

Thông điệp quan trọng nhất của paper không phải “InternLM2 tốt cho NER”, mà là:

> Khi hợp nhất nhiều tác vụ có ontology khác nhau, cần chuẩn hóa ý nghĩa đầu ra và loại bỏ redundancy trước khi tăng quy mô instruction tuning.

Nguyên tắc này có thể mở rộng sang relation extraction, event extraction, intent classification hoặc bất kỳ bài toán nào gộp nhiều dataset với schema không đồng nhất. Một pipeline tốt có thể gồm:

1. phát hiện xung đột schema;
2. căn chỉnh/đặt tên lại nhãn có nghĩa;
3. chọn coreset cân bằng và đa dạng;
4. phá shortcut ở prompt;
5. đánh giá trên schema và miền chưa thấy.

Paper vì thế đóng góp nhiều ở **data-centric AI** và **schema alignment** hơn là phát minh kiến trúc mới.

---

## 14. Kết luận đánh giá

B²NER là một công trình mạnh và thực dụng về Open NER. Bằng chứng thuyết phục nhất là baseline cùng backbone tăng OOD trung bình từ 51,4 lên 65,1 khi áp dụng toàn bộ pipeline, trong khi bỏ Pile-NER gần như không ảnh hưởng. Điều này cho thấy cải thiện chủ yếu đến từ cách tổ chức dữ liệu, không phải chỉ thêm một nguồn train lớn.

Điểm mới đáng giá gồm taxonomy hơn 400 loại, quy trình căn chỉnh định nghĩa có hỗ trợ tự động, pruning theo loại và ngữ nghĩa, cùng regularization cho tập nhãn trong prompt. Tuy vậy, “phổ quát” vẫn bị giới hạn bởi 54 dataset, hai ngôn ngữ nguồn, lao động chuyên gia và benchmark có quy ước riêng. Kết quả với GPT-4 cũng nên được hiểu trong phạm vi snapshot `gpt-4-0613` và protocol zero-shot cụ thể.

Tóm lại, paper chứng minh khá rõ một luận điểm: **đối với Open NER, một tập dữ liệu nhỏ nhưng nhất quán, có nhãn tự diễn giải và đa dạng có thể tốt hơn rất nhiều so với một tập dữ liệu khổng lồ nhưng mâu thuẫn và lặp lại**.

