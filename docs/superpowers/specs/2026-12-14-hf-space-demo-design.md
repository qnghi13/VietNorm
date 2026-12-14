# Demo HF Space: chuẩn hóa tiếng Việt mạng xã hội (thiết kế)

## Mục đích
Một trang demo công khai để nhà tuyển dụng (trong nước và nước ngoài) bấm vào từ CV/GitHub và thử ngay:
gõ `z anh mua dthoai k` → thấy `vậy anh mua điện thoại không`, với các từ bị sửa được làm nổi bật.
Demo phải chạy lâu dài không tốn tiền (HF Spaces CPU miễn phí) và trông "đẹp hơn Gradio".

Model: **Gemma-4-E2B LoRA r16 s42 → GGUF Q4_K_M**, chạy bằng `llama-server` với cache prompt + `--swa-full`
(chọn theo luật đặt trước: `results/gguf/run3_summary.md`; trung vị 2.77 s trên CPU Kaggle 2 luồng).

## Mục tiêu / không phải mục tiêu / thất bại dù chạy được
- Mục tiêu: một trang, song ngữ (mặc định **tiếng Việt**, nút VI | EN), nhập một câu → kết quả trong vài giây, hiển thị
  từng âm tiết dạng ô, ô bị sửa lật 3D sang mặt sau hiện từ chuẩn; ba thẻ số liệu và link GitHub.
- Không phải mục tiêu (v1): nhiều câu một lúc, chọn ngành / từ điển (giai đoạn B/C — chỉ chừa chỗ trong bố cục và API),
  tài khoản, lưu lịch sử, GPU.
- Thất bại dù chạy được:
  - Prompt trên Space khác prompt lúc train/đánh giá (template, `enable_thinking`, BOS lặp) → output kém hơn số đã báo.
  - Sampling không greedy (llama.cpp mặc định `repeat_penalty=1.1`, `temperature=0.8`).
  - Cache prompt không được dùng lại (thiếu `--swa-full`) → ~5 s/câu thay vì ~2.8 s.
  - Người đầu tiên vào Space đang ngủ thấy lỗi thay vì "đang khởi động".
  - Số liệu trên trang không khớp số trong repo.

## Ràng buộc
- HF Spaces CPU Basic miễn phí: 2 vCPU, 16 GB RAM; Space ngủ sau 48 giờ không có lượt truy cập. Model dùng ~4.3 GB RAM.
- Model và dữ liệu: **CC BY-NC-SA 4.0** (phi thương mại), kèm giấy phép của model gốc Gemma 4 (ghi đúng giấy phép trên trang model của Google); code MIT.
- File GGUF (3.3 GB) đang nằm trong Output của notebook Kaggle lần 3; máy cục bộ WSL 7 GB RAM.
- Câu dev: trung vị 39 ký tự, p99 213, dài nhất 365.

## Cách làm đã chọn (Approaches)
- A. Gradio + theme/CSS riêng — ít việc nhất nhưng vẫn ra dáng Gradio; khó làm ô lật 3D.
- **B. Trang tự viết (HTML/CSS/JS thuần, không bước build) + backend FastAPI nhỏ + `llama-server`, Docker Space — đã chọn.**
  Toàn quyền giao diện; đổi lại phải tự viết Dockerfile và trang.
- C. React/Next — thừa cho một trang, thêm bước build; loại.

Phong cách (chọn qua mockup): **ô chữ lật** (mỗi âm tiết một ô, ô bị sửa lật quanh trục X), **màu hồng–tím**
(`#f472b6` → `#a78bfa` trên nền `#07040c`), **nền lưới neon phối cảnh** chạy chậm ở nửa dưới trang. Mockup:
`.superpowers/brainstorm/.../layout-v2.html` (bản "grid").

## Thiết kế

### Trang (từ trên xuống)
1. Thanh trên: logo chữ gradient "ViLexNorm", nút **VI | EN**, link GitHub ↗.
2. Tiêu đề + một dòng mô tả.
3. Khung kính mờ: ô nhập (một câu, tối đa **300 ký tự**, Enter = chạy), 3–4 câu mẫu dạng chip (bấm là chạy), nút
   "Chuẩn hóa / Normalize".
4. Kết quả: hàng ô âm tiết của **câu gốc**; ô có thay đổi lật sang mặt sau hiện chuỗi mới (có thể nhiều âm tiết, vd.
   `dthoai` → `điện thoại`); ô bị gộp vào ô trước (n-1) lật sang mặt mờ, gạch ngang. Rê chuột/chạm vào ô thấy từ gốc.
   Dòng meta: "N từ được sửa · 2.7 s · CPU 2 nhân", nút sao chép câu kết quả.
5. Ba thẻ số liệu: dev ERR của bản GGUF (0.78) so với BARTpho (0.61); trung vị 2.77 s trên CPU 2 nhân; 3.3 GB
   Gemma-4-E2B LoRA → GGUF 4-bit. Số lấy từ `results/` lúc build, không gõ tay.
6. Chân trang: nguồn dữ liệu (ViLexNorm, EACL 2024), giấy phép, "không lưu câu bạn nhập".

Trạng thái: đang chạy (ô nhấp nháy, nút khóa), Space vừa thức dậy / model đang nạp ("Đang khởi động model, khoảng
1 phút…" — frontend hỏi `/api/health` và tự thử lại), lỗi (thông báo ngắn, không lộ traceback), câu quá dài (chặn ở
client và server). Song ngữ: chuỗi giao diện trong một bảng VI/EN ở JS, lưu lựa chọn trong `localStorage`; câu mẫu
và kết quả luôn là tiếng Việt. Tôn trọng `prefers-reduced-motion` (tắt lưới chạy và hiệu ứng lật).

### Backend
- `POST /api/normalize {text}` → `{original, normalized, tokens: [{src, out, changed}], n_changed, seconds}`;
  `tokens` từ `align.token_outputs(original, normalized)` (đã NFC), `normalized` qua `prompts.postprocess` như mọi
  hàng khác. Một trường `glossary` được chấp nhận nhưng bỏ qua ở v1 (chỗ cho giai đoạn B/C; prompt đã có slot từ điển).
- `GET /api/health` → model đã sẵn sàng chưa. `GET /` → trang tĩnh.
- Prompt: **id token HF** (chat template + `CHAT_TEMPLATE_KWARGS`), giống hệt `vlnorm.gguf score/bench`; payload greedy
  `completion_payload(..., cache_prompt=True)`; ngân sách sinh `max_new_tokens(sentence)`. Tokenizer: file tokenizer
  + chat template của `google/gemma-4-E2B-it`, chép vào repo model của mình (không cần torch, không phụ thuộc quyền truy
  cập repo Google) — *quyết định của Claude*.
- `llama-server`: CPU build llama.cpp **b10999**, `-t 2 -tb 2 -np 1 -c 2048 -cram 0 --swa-full`, chạy trong cùng
  container, chỉ nghe `127.0.0.1`. Một slot: các yêu cầu đến cùng lúc xếp hàng.
- Không ghi log nội dung câu nhập.

### Đóng gói và phát hành
- Code demo nằm trong repo chính, thư mục `demo/` (Dockerfile, `app.py`, `static/`, README có metadata Space). Phần
  dùng chung (dựng prompt, payload, căn chỉnh) import từ `vlnorm`; tách phần dựng prompt khỏi `infer_llm` (hiện kéo
  theo torch) để Space cài `vlnorm` không cần torch.
- Repo model trên HF Hub: GGUF Q4_K_M + model card (giấy phép, nguồn dữ liệu, cách tạo, số dev, giới hạn). Upload
  thẳng từ Kaggle (Output của notebook lần 3 làm Input, token HF qua Kaggle Secrets) để khỏi tải 3.3 GB về máy.
- Docker image tải GGUF lúc build (nạp nhanh hơn khi Space thức dậy) — *quyết định của Claude*.
- Tạo Space/repo model và đẩy code là việc công khai → làm bằng tài khoản HF của người dùng, hỏi trước mỗi bước.

### Kiểm thử
- Unit (fast suite): `/api/normalize` với client llama giả (định dạng response, ô `changed`, giới hạn 300 ký tự, lỗi
  server → 503), dựng prompt Space == prompt `vlnorm.gguf` (cùng id), payload greedy + cache.
- Slow: chạy app thật với `llama-server` + `gemma-3-270m` GGUF (SWA, nhỏ) — health, một câu đầu-cuối, câu thứ hai
  dùng lại tiền tố.
- Thủ công: mở trang local (Chrome, mobile viewport), chuyển VI/EN, reduced-motion; sau khi deploy đo 10 câu mẫu.

## Để lại cho người làm
Câu mẫu cụ thể (lấy từ dev, ưu tiên câu model làm đúng và có nhiều kiểu lỗi: viết tắt, teencode, thiếu dấu — *quyết định của Claude*: demo cho thấy model làm được gì, còn số liệu thật nằm ở thẻ ERR), chữ chính xác của từng chuỗi VI/EN, tên Space/repo model
(hỏi người dùng), favicon/ảnh xem trước khi chia sẻ link (og:image), kích thước ô và breakpoint mobile.
