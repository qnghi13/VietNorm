# Demo v2 và README giai đoạn B: chế độ Kinh doanh (thiết kế)

Ngày: 2026-12-21. Tiếp theo `2026-12-14-zerogpu-space-design.md` (Space `qnghi13/VietNorm`) và
`2026-12-15-da-queries-normalization-design.md` (giai đoạn B, test đã chạy xong).

## Vì sao

Giai đoạn B đã có kết quả test: adapter cấu hình 4 (E2B train thêm dữ liệu DA tổng hợp, từ điển trong prompt) đạt ERR
0,883 trên câu hỏi kinh doanh, so với 0,704 khi chỉ thêm từ điển, và không quên kỹ năng ViLexNorm. Mục tiêu là làm dự
án nổi bật hơn trong CV: người xem (nhà tuyển dụng) đọc README thấy kết quả, và vào demo tự thấy cùng một model đọc
`dt` thành "doanh thu" nhờ từ điển. Người dùng đã xác nhận được phép công khai adapter cấu hình 4 và từ điển
`domains/ban_hang.yaml`.

## Mục tiêu

- Demo có hai chế độ: **Mạng xã hội** (như hiện nay) và **Kinh doanh** (từ điển bán hàng đưa vào prompt).
- Người xem thấy được cơ chế: ở chế độ Kinh doanh, dưới kết quả hiện các mục từ điển đã đưa vào prompt.
- README tiếng Việt và tiếng Anh có mục giai đoạn B với số liệu test; model card ghi adapter mới.

## Không làm

- Không train hay chọn lại cấu hình. Không dùng test để quyết định gì.
- Không có ô cho người xem tự sửa từ điển (thuộc giai đoạn C).
- Không đổi bản GGUF / Docker CPU: vẫn là adapter giai đoạn A, chỉ có chế độ Mạng xã hội.
- Không đưa câu hỏi của cuộc thi lên trang hay README (kể cả câu ngẫu nhiên): mọi câu kinh doanh hiển thị là câu tự đặt.

## Ràng buộc

- Trang không bao giờ hiện số đo trên một cấu hình khác với cấu hình đang chạy (quy tắc của demo hiện tại).
- Câu mẫu dùng kết quả lưu sẵn do chính model đó sinh ra (không tốn lượt GPU của người xem), ghi rõ là lưu sẵn.
- Không ghi log câu nhập. Adapter ghim commit và kiểm tra sha256.
- Không có quy tắc viết tay lúc chạy: chế độ Kinh doanh chỉ khác ở ô `Từ điển:` của prompt và `max_ratio`.

## Các hướng đã cân nhắc

1. **Một adapter (cấu hình 4, seed 42) cho cả hai chế độ** — chọn. Chế độ chỉ đổi ô từ điển. Adapter này chuẩn hóa câu
   mạng xã hội không kém adapter giai đoạn A (ViLexNorm dev 0,796 so với 0,786; test 0,808 so với 0,808), nên một
   model đủ cho cả hai; Space chỉ nạp một adapter như hiện nay.
2. Hai adapter (giai đoạn A cho Mạng xã hội, cấu hình 4 cho Kinh doanh), đổi bằng `set_adapter` của peft — giữ nguyên
   chế độ cũ, nhưng nạp hai adapter, thêm chỗ có thể sai khi đổi giữa hai lượt, mà không được gì về độ chính xác.
3. Chỉ cập nhật README, không đổi demo — rẻ nhất, nhưng mất phần người xem tự thử, là phần thuyết phục nhất.

## Thiết kế

### Model và cấu hình theo chế độ

- Adapter `gemma4-e2b_da_r16_s42` (sha256 `2bcdc79d44f7…`, trong `results/adapter_da.zip`), cùng base và lượng tử
  4-bit NF4 / fp16 như hiện nay. Tải lên repo model hiện có `qnghi13/vilexnorm-gemma4-e2b-gguf`, thư mục `adapter_da/`
  (giữ `adapter/` của giai đoạn A cho các bản cũ đã ghim commit). Space ghim `MODEL_REVISION` mới và `ADAPTER_SHA256`
  mới.
- Mạng xã hội: ô từ điển `(không có)`, `postprocess` mặc định (`max_ratio` 1,5) — đúng cách chấm ViLexNorm của adapter
  này (`infer_llm`, batch 1).
- Kinh doanh: ô từ điển = các mục của `domains/ban_hang.yaml` có khóa xuất hiện trong câu (`match_glossary` +
  `format_glossary`, như `da_eval`), `max_ratio` 2,0 — đúng cách chấm DA.
- Các hàm từ điển chuyển từ `da_eval.py` sang một module nhỏ không import torch (để Space dùng; `da_eval` import lại từ
  đó, hành vi giữ nguyên, test hiện có vẫn chạy). Từ điển được chép vào thư mục Space khi gom (`demo_bundle`).

### Giao thức trang ↔ Python

- Vào: `{"id", "text", "mode"}`, `mode` ∈ `"social"`, `"business"`; thiếu `mode` → `"social"` (trang cũ vẫn chạy).
  Mode lạ → `model_error` (trang không bao giờ gửi; không thêm mã lỗi mới).
- Space cần `pyyaml` để đọc từ điển (gradio đã kéo theo; ghi rõ trong `requirements.txt` nếu chưa có).
- Ra: như cũ, kết quả thêm `glossary`: danh sách `{key, meanings}` đã đưa vào prompt (rỗng ở chế độ Mạng xã hội).
- `gpu_seconds` hiện tính theo độ dài câu nhập. Ở Kinh doanh output dài hơn (mở rộng viết tắt) và prompt có thêm từ
  điển: đo trên Space với câu dài nhất cho phép rồi chỉnh hệ số riêng cho chế độ này nếu cần, để không gặp
  `gpu_timeout`.

### Trang

```
[ Mạng xã hội ]  [ Kinh doanh ]
┌──────────────────────────────────────┐
│ dthu cn q1 th7 tang bn %             │
└──────────────────────────────────────┘
Thử: …4 câu mẫu của chế độ đang chọn…     [Chuẩn hóa]
[ô âm tiết lật như cũ]
Từ điển đã dùng: dthu → doanh thu · cn → công nợ / chi nhánh / chủ nhật
[3 ô số liệu của chế độ đang chọn]
```

- Nút chuyển chế độ ở trên ô nhập, chỉ hiện ở backend `zerogpu`. Đổi chế độ thì đổi placeholder, câu mẫu, ô số liệu,
  xóa kết quả đang hiện. Chế độ mặc định: Mạng xã hội.
- Kinh doanh: không có nút "câu ngẫu nhiên". Dòng "Từ điển đã dùng" hiện cả khi kết quả lưu sẵn; không có mục nào
  khớp thì ghi "không có mục nào khớp — model tự đoán".
- Chữ VI/EN: "Mạng xã hội / Social media", "Kinh doanh / Business".

### Số liệu và câu mẫu (`data.json`, sinh từ `results/` bằng `vlnorm.demo_data`)

- Mạng xã hội (đổi sang adapter mới): ERR ViLexNorm dev của `gemma4-e2b_da_r16_s42` (0,80) so với BARTpho; câu dev
  sửa đúng hoàn toàn 732/1050; model 2B. Câu mẫu: giữ 4 câu hiện có (adapter mới cũng đúng cả 4). 100 câu ngẫu nhiên:
  output của adapter mới (`results/gemma4-e2b_da_r16_s42/dev.jsonl`).
- Kinh doanh: dùng số **test** của đúng cấu hình seed 42 (dev lạc quan vì từ điển dựng từ business dev): ERR 0,88
  (`results/da/gemma4-e2b_da_r16_gloss_s42/test_metrics.json`) so với 0,72 khi chỉ thêm từ điển (cấu hình 2 seed 42);
  viết tắt nhập nhằng đúng 87%; model 2B.
- Câu mẫu Kinh doanh: khoảng 12 câu tự đặt kiểu câu hỏi phân tích shop (viết tắt có trong từ điển, gồm vài viết tắt
  nhập nhằng; không chép hay sửa từ câu của cuộc thi), gold theo `docs/annotation-guidelines.md` do Claude nháp và
  người dùng duyệt trước khi chạy, lưu trong repo. Một
  notebook Kaggle nhỏ chạy cấu hình Kinh doanh (đúng thiết lập của Space: batch 1, 4-bit, fp16, adapter đã kiểm sha)
  trên các câu đó và lưu output vào `results/demo_business/`. Chọn 4 câu model sửa đúng y gold, mỗi câu một kiểu (viết
  tắt nhập nhằng, không dấu, teencode + viết tắt, mốc thời gian `th7`/`T5/2025`). Trang ghi "kết quả lưu sẵn" như câu
  mẫu hiện tại; số liệu thật nằm ở ô số liệu.
- `data.json` mở rộng theo chế độ; backend `cpu` chỉ đọc phần Mạng xã hội và vẫn dùng số GGUF.
- Test kiểm tra `data.json` khớp `results/` (như hiện nay) cho cả hai chế độ.

### README (vi và en) và model card

- Mục mới "Giai đoạn B: câu hỏi phân tích dữ liệu bán hàng" sau "Kết quả chính": vấn đề (`dt` = doanh thu hay điện
  thoại), dữ liệu (625 câu test gán nhãn tay từ một bộ câu hỏi cuộc thi, không công bố câu), 4 cấu hình, bảng test 3
  seed (1 / 2 / 4 = 0,636 / 0,704 / 0,883), tác dụng của từ điển (+0,067, từ điển dựng từ business khác với test), viết
  tắt nhập nhằng 50% → 88%, không quên ViLexNorm (0,808 so với 0,809), một ví dụ tự đặt. Nhắc luật quyết định đặt trước.
- Bảng chính: ghi chú rằng demo giờ dùng adapter giai đoạn B. Phần "Triển khai": hai chế độ. Phần "Tiếp theo": giai
  đoạn C và đánh giá đầu–cuối với DA-Agent.
- `demo/MODEL_CARD.md`: thêm `adapter_da/` (dữ liệu train, cách điền từ điển, kết quả, license CC BY-NC-SA 4.0).

### Thứ tự làm

1. Code + test chạy local (module từ điển, mode trong `space_app`, trang, `demo_data`, `demo_bundle`), câu mẫu Kinh
   doanh + notebook Kaggle.
2. Người dùng chạy notebook, mang kết quả về → sinh `data.json`.
3. Tải `adapter_da/` lên HF (người dùng xác nhận lúc đó), ghim commit, gom Space, thử Space (cả hai chế độ, câu dài
   nhất), README + model card.

## Để builder quyết

Tên module từ điển; cấu trúc cụ thể của `data.json`; chữ hiển thị chính xác; câu mẫu cụ thể; CSS của nút chế độ; hệ
số `gpu_seconds` cho Kinh doanh (sau khi đo).
