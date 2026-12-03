# Kế hoạch: Chuẩn hóa văn bản tiếng Việt bằng LLM + QLoRA, từ mạng xã hội đến đa ngành

Ngày lập: 2026-12-03 · Cập nhật: 2026-12-03 (thêm Giai đoạn B và C cho chuẩn hóa theo ngành)

## Tổng quan 3 giai đoạn

| Giai đoạn | Nội dung | Thời lượng | Kết quả chính |
|---|---|---|---|
| **A. ViLexNorm** | Học nền PyTorch/HF + chuẩn hóa mạng xã hội, so với paper EACL 2024 | ~8 tuần | Evaluator mở, kết quả LLM đầu tiên trên ViLexNorm, model v1 + demo |
| **B. Một ngành (kinh doanh)** | Viết tắt chuyên ngành, chọn nghĩa theo ngữ cảnh, từ điển đưa vào prompt | ~2–3 tuần | Tập test kinh doanh tự gán nhãn, model v2 |
| **C. Đa ngành** | Từ điển theo ngành, thử trên ngành model chưa từng thấy | ~3–4 tuần | Chứng minh mở rộng ra ngành mới không cần train lại, model v3 + blog/paper |

Nhịp làm việc: 6 ngày/tuần × 5 giờ/ngày, xuất phát từ người chưa viết PyTorch/HF. Kế hoạch chi tiết giai đoạn A: [docs/superpowers/plans/2026-12-03-vilexnorm-phase-a.md](docs/superpowers/plans/2026-12-03-vilexnorm-phase-a.md).

Nguyên tắc: **xong A mới sang B, xong B mới sang C.** Mỗi giai đoạn kết thúc bằng một bản phát hành dùng được, để portfolio luôn có thứ để trưng bày kể cả khi dừng giữa chừng.

---

## 1. Những điểm chính từ paper ViLexNorm (EACL 2024)

### Dữ liệu
- 10,467 cặp câu từ bình luận Facebook/TikTok. Số câu đếm thực tế: **train 8,372 / dev 1,050 / test 1,045**.
- Câu nào cũng có ít nhất 1 từ cần chuẩn hóa. Câu dưới 4 từ bị loại. Emoji và username đã xóa. Câu thô tục vẫn giữ.
- Số liệu tự đếm (căn chỉnh tạm bằng `difflib` theo khoảng trắng): khoảng **16% âm tiết bị thay đổi**, tức **Acc_LAI khoảng 0.84**. Thay thế 1-n khá phổ biến (train có 1,565 trên 13,681 đoạn sửa), n-1 rất hiếm (11).
  - Từ đó suy ra ERR 0.5774 của paper tương ứng accuracy khoảng **0.93**.
- Các từ có nhiều biến thể nhất: không (53: k, ko, hong, hok, khum…), rồi (50), vậy (34), quá (34), thôi (33).
- Repo `ngxtnhi/ViLexNorm` chỉ gồm `data/{train,dev,test}.csv` (cột `,original,normalized`). **Không có code đánh giá hay code train.**
- License **CC BY-NC-SA 4.0**: không thương mại, sản phẩm phái sinh giữ cùng license.
- Dữ liệu gần như không có từ ngành kinh doanh: `dt` xuất hiện 5 lần và **luôn** thành "điện thoại"; "doanh thu" chỉ có 2 lần, đều viết đầy đủ. Đây là lý do cần Giai đoạn B và C.

### Metric
- **ERR = (Acc_system − Acc_LAI) / (1 − Acc_LAI)**, tính ở mức token. LAI (Leave-As-Is) có ERR = 0. ERR có thể âm.
- Có báo cáo thêm Precision/Recall, ở mức âm tiết và mức từ (tách từ bằng VnCoreNLP).
- Paper căn chỉnh 1-n/n-1 bằng Levenshtein nhưng **không công bố script**.

### Kết quả paper (Table 3)
| Model | Mức | ERR | P | R |
|---|---|---|---|---|
| LSTM | syllable | −4.38 | 0.118 | 0.119 |
| BiGRU + Attention | syllable | −0.25 | 0.835 | 0.837 |
| Transformer (train từ đầu) | syllable | 0.339 | 0.909 | 0.910 |
| **BARTpho-syllable** | syllable | **0.5774** | **0.933** | **0.919** |
| BARTpho-word | word | 0.227 | 0.891 | 0.874 |

BARTpho: 10 epoch, lr 5e-5, seed 42, chạy 1 lần trên T4.

### Khoảng trống paper để lại
1. Không thử LLM, ViT5 hay mBART.
2. Chạy 1 seed, không có khoảng tin cậy.
3. Error analysis chỉ định tính, 4 nhóm lỗi: phương ngữ (dìa, hống), tiếng lóng (hôn = không), từ bị cố tình biến dạng (t.o.i, thieunang), nhập nhằng (mình → mày).
4. Ít văn bản không dấu. Khi bỏ dấu 75–100%, chuẩn hóa làm giảm F1 của task sau.
5. Không có code đánh giá công khai.
6. Chỉ có ngôn ngữ mạng xã hội đời thường, không có viết tắt chuyên ngành.

### Đánh giá downstream trong paper
Dùng BARTpho-syllable chuẩn hóa input, train PhoBERT. Macro-F1: UIT-VSMEC 59.15 → 62.03, ViHSD 65.91 → 66.54, ViSPAM 89.28 → 88.21.

---

## 2. Phần cứng và phân chia công việc

**Máy local:** RTX 3050 Laptop **4GB VRAM**, 7GB RAM (WSL2), 12 nhân CPU.

| Việc | Chạy ở đâu |
|---|---|
| EDA, evaluator, unit test, viết code, debug pipeline trên vài trăm câu | Local |
| QLoRA LLM ~0.5–1.5B (4-bit), inference model nhỏ | Local (vừa đủ, batch nhỏ, gradient checkpointing) |
| Full fine-tune BARTpho-syllable / ViT5-base (~300–400M tham số) | **Kaggle/Colab** (local 4GB rất chật) |
| QLoRA LLM ~3B–8B, chạy nhiều seed, ablation | **Kaggle** (2×T4, ~30 giờ/tuần) hoặc Colab |

Quy trình: viết code và test trên máy local với dữ liệu nhỏ, rồi đẩy lên Kaggle để chạy thật. Code cần chạy được ở cả hai nơi (đường dẫn và config tách riêng).

---

## 3. Giai đoạn A: ViLexNorm (~8 tuần, gồm 2 tuần học nền; chi tiết trong file plan giai đoạn A)

**Câu hỏi:** LLM nhỏ + QLoRA có vượt BARTpho-syllable (ERR 0.5774) không? Đánh đổi về kích thước, chi phí và lỗi sửa quá tay thế nào?

### Tuần 1: Setup và EDA
- [ ] Môi trường local: `torch` (bản CUDA), `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `unsloth`, `pandas`, `pytest`.
- [ ] Notebook Kaggle mẫu chạy được và đọc được dữ liệu.
- [ ] EDA:
  - Phân bố độ dài câu
  - % âm tiết cần sửa
  - Tỉ lệ 1-1 / 1-n / n-1
  - Top biến thể
  - Tỉ lệ câu không dấu
  - Tỉ lệ từ có trong test nhưng chưa thấy trong train (OOV)

### Tuần 2: Evaluator (làm trước tiên)
- [ ] `src/eval.py`:
  - Căn chỉnh `original` với `gold` và `original` với `pred` ở mức token.
  - Mỗi đoạn `replace` là một đơn vị 1-n hoặc n-1.
  - Tính Accuracy, Acc_LAI, ERR, Precision, Recall.
  - Quy ước: phân biệt hoa/thường, giữ nguyên dấu câu. Ghi rõ trong README.
- [ ] `tests/test_eval.py`: LAI → 0, đúng gold → 1, ca 1-n, ca n-1, ca sửa sai làm ERR âm.
- [ ] Bootstrap (1000 lần lấy mẫu lại) để tính khoảng tin cậy 95%.
- [ ] Thiết kế evaluator **đủ tổng quát để dùng lại ở B và C**: nhận thêm danh sách token cần chấm riêng (ví dụ các từ viết tắt nhập nhằng).

### Tuần 3: Tái hiện baseline (Kaggle)
- [ ] `vinai/bartpho-syllable`, 10 epoch, lr 5e-5, 3 seed. **Mục tiêu ERR xấp xỉ 0.58.** Nếu lệch, ghi lại và dùng evaluator của mình cho mọi model.
- [ ] `VietAI/vit5-base`, cùng quy trình.
- [ ] Lưu toàn bộ prediction vào `results/`.

### Tuần 4: LLM zero-shot và few-shot
- [ ] Model instruct ~1.5B (local) và ~7B (Kaggle), zero-shot và 5-shot trên dev.
- [ ] Mục đích: chứng minh cần fine-tune, đo mức sửa quá tay (precision).

### Tuần 5–6: QLoRA SFT
- [ ] Format chat:
  - system: hướng dẫn chuẩn hóa
  - user: `<original>`
  - assistant: `<normalized>`
- [ ] Chỉ tính loss trên phần trả lời. Bắt đầu với r=16, alpha=16–32, lr 2e-4, 2–3 epoch, max_len 256.
- [ ] Greedy decoding.
- [ ] Ablation:
  1. Kích thước model: ~1.5B / ~3B / ~7B
  2. LoRA rank: 8 / 16 / 64
  3. **Output viết lại cả câu so với chỉ xuất danh sách sửa** (`k → không | dthoai → điện thoại`)
  4. QLoRA 4-bit so với LoRA 16-bit (trên model 1.5B)
- [ ] Ghi VRAM, thời gian train, thời gian inference mỗi câu.
- [ ] Fallback: nếu output lệch số âm tiết quá nhiều so với input thì giữ input. Báo cáo kết quả cả có và không có fallback.
- [ ] **Thiết kế prompt có sẵn một ô "Từ điển" để trống** (`Từ điển: (không có)`), để B và C dùng lại cùng format mà không phá model A.

### Tuần 7: Tăng cường dữ liệu
- [ ] Dữ liệu nhiễu tổng hợp từ văn bản chuẩn:
  - Bỏ dấu 25/50/100%
  - Thay từ theo từ điển biến thể **chỉ học từ tập train**
  - Lặp ký tự, viết dính liền, chèn dấu chấm giữa các chữ (`t.o.i`)
- [ ] So sánh có và không có dữ liệu tổng hợp (tỉ lệ 1:1, 1:3). Thêm tập test bỏ dấu.

### Tuần 8: Error analysis
- [ ] 100 lỗi của model tốt nhất và 100 lỗi của BARTpho, gán nhãn theo 4 nhóm của paper, thêm nhóm "sửa quá tay" và "nhãn gold có vấn đề".
- [ ] Biểu đồ ERR theo % token cần sửa trong câu.

### Tuần 9 (tùy chọn): Downstream
- [ ] UIT-VSMEC với PhoBERT-base (2 epoch, lr 5e-5, batch 16, len 256, 3 lần chạy): không chuẩn hóa, BARTpho, model của mình.

### Tuần 10: Phát hành v1
- [ ] Đẩy model lên HF Hub (CC BY-NC-SA 4.0) kèm model card.
- [ ] Demo Gradio trên HF Spaces.
- [ ] README: bảng kết quả (trung bình ± độ lệch chuẩn qua 3 seed, khoảng tin cậy), ablation, error analysis.
- [ ] Bài blog số 1.

---

## 4. Giai đoạn B: Một ngành, kinh doanh (~3–4 tuần)

**Câu hỏi:** Model giai đoạn A sai thế nào với viết tắt kinh doanh? Dữ liệu tổng hợp và từ điển trong prompt sửa được bao nhiêu?

### Tuần B1: Quy tắc gán nhãn và từ điển
- [ ] **Quy tắc gán nhãn** (`docs/annotation-guidelines.md`):
  - Khai triển viết tắt kiểu chat: `dthu`, `lnhuan`, `kh`, `sp`.
  - **Giữ nguyên** viết tắt chính thức hoặc tiếng Anh thông dụng: `VAT`, `KPI`, `CEO`, `B2B`, `COD`.
  - Ca khó (`KH`, `NCC` viết hoa trong văn bản trang trọng): quyết định một lần và ghi rõ.
- [ ] **Từ điển** `domains/kinh_doanh.yaml`, 100–200 mục, mỗi từ viết tắt kèm danh sách nghĩa. Dùng LLM gợi ý, người kiểm tra lại. Ví dụ:
  ```yaml
  dt: [doanh thu, điện thoại, diện tích]
  dthu: [doanh thu]
  ln: [lợi nhuận]
  hđ: [hợp đồng, hóa đơn, hoạt động]
  cp: [chi phí, cổ phần]
  ```

### Tuần B2: Tập test và dữ liệu tổng hợp
- [ ] **Tập test thật 200–300 câu**, nguồn công khai (bình luận người bán, diễn đàn kinh doanh, nhóm công khai). **Ẩn danh hóa** tên, số điện thoại, địa chỉ. Tự gán nhãn theo quy tắc. Lý tưởng là nhờ thêm một người gán 50 câu để đo độ đồng thuận.
- [ ] **Dữ liệu train tổng hợp:** văn bản kinh doanh chuẩn (mục kinh tế trên báo, mô tả sản phẩm), viết tắt theo từ điển + teencode + bỏ dấu.
  - Cố ý tạo **cặp câu đối lập** cho từ nhập nhằng: "dt quý 3 tăng 15%" → doanh thu, "gọi dt cho khách" → điện thoại.
- [ ] Chống rò rỉ dữ liệu: câu test **không** được dùng để tạo dữ liệu tổng hợp.

### Tuần B3–B4: Thí nghiệm
- [ ] So sánh 4 cấu hình trên tập test kinh doanh:
  1. Model A, không có từ điển (dự kiến `dt` → điện thoại)
  2. Model A, có từ điển trong prompt (không train thêm)
  3. Train thêm dữ liệu kinh doanh tổng hợp, không có từ điển
  4. Train thêm dữ liệu kinh doanh tổng hợp, có từ điển
- [ ] Metric:
  - ERR và P/R trên tập kinh doanh
  - **Độ chính xác riêng trên từ viết tắt nhập nhằng**
  - **ERR trên ViLexNorm test** để kiểm tra model có quên kỹ năng giai đoạn A không
- [ ] Phát hành **v2** và cập nhật demo (thêm ô chọn ngành).

---

## 5. Giai đoạn C: Đa ngành, thử trên ngành chưa thấy (~4–5 tuần)

**Câu hỏi:** Nếu model được train để **đọc từ điển trong prompt**, nó có chuẩn hóa tốt ở một ngành **chưa từng thấy khi train** không, khi chỉ được đưa từ điển của ngành đó?

### Ý tưởng chính
- Kỹ năng chuẩn hóa chung nằm trong trọng số model (train một lần).
- Kiến thức ngành nằm trong **từ điển đưa vào prompt** lúc chạy.
- Thêm ngành mới chỉ cần: **từ điển (rẻ) và tập test (đắt nhất)**. Không cần dữ liệu train gán nhãn tay.

### Chọn ngành (4 ngành)
Đề xuất: **kinh doanh** (từ B), **bất động sản**, **y tế**, **giáo dục** hoặc **IT**. Chọn các ngành có nhiều viết tắt trùng nhau giữa các ngành, ví dụ:

| Viết tắt | Kinh doanh | Bất động sản | Y tế |
|---|---|---|---|
| `dt` | doanh thu | diện tích | điều trị |
| `cc` | chứng chỉ | chung cư / chính chủ | cấp cứu |
| `hđ` | hợp đồng / hóa đơn | hợp đồng | — |

### Mỗi ngành cần
| Thành phần | Quy mô | Ghi chú |
|---|---|---|
| Từ điển `domains/<ngành>.yaml` | 100–200 mục | LLM gợi ý, người duyệt |
| Văn bản chuẩn để tạo dữ liệu tổng hợp | vài nghìn câu | Nguồn công khai, kiểm tra license |
| Tập test thật gán nhãn tay | 150–300 câu | Ẩn danh hóa, dùng chung quy tắc gán nhãn |

### Cách train để model học đọc từ điển, không học thuộc
- [ ] Train với dữ liệu tổng hợp của nhiều ngành. Mỗi mẫu có ô `Từ điển:` chứa các mục liên quan đến câu đó.
- [ ] **Nghĩa gây nhiễu:** thêm nghĩa sai (thường lấy từ ngành khác) để model buộc phải dựa vào ngữ cảnh.
- [ ] **Viết tắt tự đặt:** đôi khi đổi hoặc tự tạo từ viết tắt mới (`qlda` = quản lý dự án) để model không thể học thuộc.
- [ ] **Không có trong từ điển:** một số câu có viết tắt lạ nhưng không có trong từ điển. Dạy model **giữ nguyên khi không chắc** (ưu tiên precision).
- [ ] Trộn thêm dữ liệu ViLexNorm (ô từ điển để trống) để model không quên kỹ năng mạng xã hội.

### Thí nghiệm chính: leave-one-domain-out
- [ ] Train trên 3 ngành, test trên ngành thứ 4 (chỉ đưa từ điển của ngành đó vào prompt). Xoay vòng 4 lần.
- [ ] So sánh với:
  - Model A không có từ điển
  - Model A có từ điển nhưng không được train để đọc từ điển
  - Model train có ngành đó (giới hạn trên, để biết còn cách bao xa)
- [ ] Thí nghiệm **không biết ngành:** gộp mọi từ điển, đưa mọi nghĩa của từ viết tắt vào prompt, đo mức sụt giảm so với khi biết đúng ngành.
- [ ] Phân tích lỗi: lỗi do từ điển thiếu, do chọn sai nghĩa, hay do sửa quá tay.

### Phát hành v3
- [ ] Model v3, demo có ô chọn ngành và ô "tự nhập từ điển" để người xem tự thử với ngành của họ.
- [ ] Công bố các tập test ngành (đã ẩn danh hóa) và các từ điển.
- [ ] Bài blog số 2. Nếu kết quả leave-one-domain-out tốt, cân nhắc gửi workshop (VLSP, W-NUT).

---

## 6. Cấu trúc repo

```
vilexnorm-llm/
├── data/                    # script tải dữ liệu, không commit CSV
├── domains/                 # từ điển theo ngành (B, C)
│   ├── kinh_doanh.yaml
│   └── ...
├── docs/annotation-guidelines.md
├── src/
│   ├── data.py              # đọc CSV, tạo prompt (có ô từ điển)
│   ├── eval.py              # ERR, P, R, bootstrap, chấm riêng từ nhập nhằng
│   ├── train_seq2seq.py
│   ├── train_lora.py
│   ├── infer.py
│   ├── augment.py           # nhiễu mạng xã hội + viết tắt theo ngành
│   └── glossary.py          # tra từ điển, ghép nghĩa gây nhiễu
├── configs/                 # yaml từng thí nghiệm (local / kaggle)
├── notebooks/eda.ipynb
├── results/
├── tests/
└── README.md
```

---

## 7. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Không có script đánh giá chính thức | Tự tái hiện BARTpho, chấm mọi model bằng cùng evaluator, công bố evaluator |
| Tập test nhỏ (~1,045 câu; tập test ngành còn nhỏ hơn) | 3 seed + bootstrap CI. Không kết luận khi khoảng tin cậy chồng nhau |
| LLM sửa quá tay | Theo dõi precision, output dạng danh sách sửa, fallback, dạy "giữ nguyên khi không chắc" |
| Dữ liệu bị nhiễm (ViLexNorm công khai từ 2024) | Ghi chú trong README, so sánh zero-shot giữa câu cũ và câu mới |
| Đánh giá trên dữ liệu tổng hợp cho số đẹp giả | **Tập test của B/C luôn là câu thật gán nhãn tay** |
| Quy tắc gán nhãn chưa nhất quán (viết tắt chính thức có giữ nguyên không) | Viết quy tắc trước khi gán nhãn, đo độ đồng thuận trên 50 câu |
| Từ điển sai hoặc thiếu | Phân tích lỗi tách riêng "lỗi do từ điển" và "lỗi do model" |
| Dữ liệu thật chứa thông tin cá nhân | Chỉ dùng nguồn công khai, ẩn danh hóa trước khi commit |
| License NC-SA | Chỉ dùng cho portfolio và nghiên cứu, model phát hành cùng license |
| GPU local 4GB | Local chỉ dùng để code, test và chạy model ≤1.5B. Chạy thật trên Kaggle |
| Phạm vi phình to | Mỗi giai đoạn có bản phát hành riêng, đủ để dừng ở bất kỳ mốc nào |

---

## 8. Việc cần làm ngay (Giai đoạn A, tuần 1)

1. Cài môi trường local (torch CUDA cho RTX 3050) và tạo tài khoản Kaggle bật GPU.
2. Tải dataset và chạy EDA.
3. Viết `src/eval.py` và `tests/test_eval.py` trước khi train bất kỳ model nào.

## Nguồn
- Paper: https://arxiv.org/abs/2401.16403 (EACL 2024: https://aclanthology.org/2024.eacl-long.85)
- Dữ liệu: https://github.com/ngxtnhi/ViLexNorm
- ViSoLex: https://arxiv.org/abs/2501.07020
