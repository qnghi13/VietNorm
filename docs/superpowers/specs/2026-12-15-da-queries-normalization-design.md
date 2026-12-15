# Giai đoạn B: chuẩn hóa câu hỏi gửi DA-Agent (thiết kế)

Ngày: 2026-12-15. Thay cho "Tuần B1–B2" trong `PLAN-vilexnorm.md`: thay vì tự gom bình luận kinh doanh trên mạng, dùng
câu hỏi thật mà người dùng gõ cho một agent phân tích dữ liệu bán hàng (DA-Agent).

## Câu hỏi

1. Model giai đoạn A (train trên ViLexNorm) chuẩn hóa câu hỏi nghiệp vụ tốt đến đâu, và sửa quá tay (tên hàng, mã,
   đơn vị) bao nhiêu?
2. Từ điển ngành đưa vào prompt (không train lại) sửa được bao nhiêu, nhất là viết tắt nhập nhằng (`th` = tháng/thứ,
   `đh` = đơn hàng/đồng hồ, `ck` = chuyển khoản/chiết khấu)?
3. Chuẩn hóa trước khi đưa câu cho DA-Agent có làm agent trả lời đúng hơn không? (đánh giá đầu–cuối)

## Dữ liệu

Nguồn: bộ câu hỏi "DataMate" của một cuộc thi mà người dùng đang tham gia, đặt ở `data/new/` (không commit; `data/`
nằm trong `.gitignore`).

| bộ | dùng? | lý do |
|---|---|---|
| `dataset1` (public test, 1000 câu, 14 business `dev_001`–`dev_014`, có đáp án) | có | |
| `dataset2` (private test của cuộc thi, 500 câu) | **không, vào bất cứ việc gì** | không train, không dev, không test, không lấy từ cho từ điển |

Chia `dataset1` theo **business** (các câu của một shop có cùng mẫu, chia theo câu sẽ rò rỉ). Danh sách business xáo
bằng `random.Random(0).shuffle(sorted(ids))`, lấy dần vào test đến khi đủ ≥ 550 câu:

| phần | business | số câu | dùng để |
|---|---|---|---|
| **test** | dev_002, dev_003, dev_004, dev_006, dev_008, dev_010, dev_011, dev_012 | 625 | gán nhãn **toàn bộ**; ERR + đánh giá agent; chạy mỗi cấu hình cuối đúng một lần |
| **dev** | dev_001, dev_005, dev_007, dev_009, dev_013, dev_014 | 375 | 100 câu ngẫu nhiên (seed 0) gán nhãn để chỉnh prompt / từ điển; 275 câu còn lại làm nguồn dữ liệu tổng hợp |

Gán nhãn toàn bộ 625 câu test thay vì lọc "câu có lỗi": bộ lọc chỉ bắt được teencode đã biết, nên tập đã lọc sẽ
nghiêng về những gì model sẵn giỏi. Toàn bộ tập cũng cho số câu sạch đủ lớn để đo sửa quá tay (ViLexNorm không đo được
vì câu nào cũng có lỗi). Khoảng 625 × 12.5 ≈ 7.800 token, nên khoảng tin cậy ERR hẹp hơn ViLexNorm dev.

**Từ điển chỉ được xây từ:** câu của business dev, rulebook của dataset1, và hiểu biết chung về viết tắt kinh doanh.
Không đọc câu test để thêm mục từ điển. Độ phủ của từ điển trên test (bao nhiêu viết tắt trong test có trong từ điển) là
một kết quả cần báo cáo, không phải thứ để tối ưu.

**Không commit nguyên văn câu hỏi** (của cuộc thi): ví dụ trong tài liệu là câu tự đặt. `results/` của giai đoạn B
chỉ chứa metric và config; prediction nằm ở `data/` hoặc `outputs/`.

## Gán nhãn

- Quy tắc: `docs/annotation-guidelines.md`. Từ điển: `domains/ban_hang.yaml`.
- **Nháp do Claude viết** theo quy tắc, người dùng duyệt từng câu trong CSV (`id, business_id, original, draft, gold,
  note`). Không dùng Gemma (model đang được đánh giá) để viết nháp: người duyệt dễ giữ lại những chỗ "nghe cũng được"
  của nháp, nên nhãn sẽ nghiêng về model viết nháp.
- Hệ quả: **Claude không được làm baseline** trong bảng kết quả. Hàng "LLM lớn zero-shot + từ điển" (nếu có) dùng model
  của hãng khác.
- **Chỉ một người gán nhãn, mọi câu đều có nháp** (`dev.csv` 100 câu, `test.csv` 625 câu; người gán sửa cột `gold`
  rồi đặt `done` = 1).
  - Thứ tự: `dev.csv` trước (cần cho bước chọn cấu hình), `test.csv` gán song song trong lúc chạy dev.
  - **Nhãn test khóa trước khi chạy test**: mọi câu `done` = 1 trước khi chạy cấu hình nào trên test, và không sửa
    gold sau khi đã xem output test của model (nếu không, nhãn sẽ nghiêng về model). Sửa nhãn sau đó chỉ khi phát
    hiện lỗi gán rõ ràng, ghi lại câu nào và lý do.
  - Bản nháp trước có 50 câu test gán mù để đo mức bị nháp kéo theo; người dùng bỏ bước này (15/12/2026) để kịp tiến
    độ. Vì vậy độ tin cậy của nhãn chưa được đo; README ghi rõ: nhãn do một người gán, duyệt từ nháp của Claude,
    chưa đo độ đồng thuận.

## Thí nghiệm

Chọn cấu hình trên 100 câu dev; test chạy một lần cho mỗi cấu hình cuối. Model: Gemma-4-E2B r16 (demo) và Gemma-4-E4B
r16 (tốt nhất), seed 42; cấu hình cuối chạy 3 seed nếu có train.

| # | cấu hình | train thêm? |
|---|---|---|
| 0 | giữ nguyên câu (LAI) | |
| 1 | model giai đoạn A, ô từ điển trống | không |
| 2 | model giai đoạn A, có từ điển trong prompt | không |
| 3 | train thêm dữ liệu tổng hợp nghiệp vụ, không từ điển | có |
| 4 | train thêm dữ liệu tổng hợp nghiệp vụ, có từ điển | có |

Cài đặt cấu hình 1–2 (`vlnorm.da_eval`, notebook `notebooks/kaggle_da.ipynb`):
- Ô `Từ điển:` chỉ chứa các mục có viết tắt xuất hiện trong câu, dạng `dt = doanh thu / điện thoại; th = tháng / thứ`
  (nghĩa hay gặp đứng trước). Câu không khớp mục nào nhận `(không có)` y như lúc train, nên cấu hình 1 và 2 chỉ khác
  nhau ở các câu có khớp (54/100 câu dev). Token khớp khóa cụ thể nhất: `T5/2025` → `t5`, `th7` → `th`.
- `postprocess` dùng ngưỡng độ dài 2,0 thay cho 1,5: mở rộng viết tắt làm chính gold dài 1,6 lần ở 3/100 câu dev,
  ngưỡng 1,5 sẽ trả về câu gốc cho output đúng. Output thô được lưu nên đổi ngưỡng chỉ cần chấm lại.
- Từ điển xây từ chính các business dev, nên mức cải thiện nhờ từ điển trên dev là lạc quan; con số thật là test.

Cấu hình 1–2 làm trước; 3–4 chỉ làm nếu 1–2 cho thấy còn chỗ cải thiện (luật dừng đặt trước khi chạy cấu hình 2 trên test).

Metric:
- ERR, P, R bằng evaluator hiện có (`metrics.score`), trên cả 625 câu và riêng câu có lỗi / câu sạch.
- Sửa quá tay trên câu sạch (số token), và số câu đổi tên hàng / mã / số (đếm tay trên các câu bị sửa quá tay).
- Độ chính xác trên viết tắt nhập nhằng (danh sách viết tắt nhập nhằng cố định trong từ điển trước khi chạy).
- ERR trên ViLexNorm test cho các cấu hình có train thêm (có quên kỹ năng giai đoạn A không).
- **Đầu–cuối:** độ chính xác của DA-Agent trên 625 câu test, câu gốc so với câu đã chuẩn hóa (cấu hình tốt nhất),
  paired bootstrap; báo riêng nhóm câu có lỗi. Không cần nhãn chuẩn hóa cho phép đo này.

## Lưu ý license

Model train trên ViLexNorm theo CC BY-NC-SA 4.0 (phi thương mại). Nếu cuộc thi có giải thưởng hoặc là hoạt động thương
mại, kiểm tra điều khoản trước khi dùng VietNorm trong bài nộp; thí nghiệm nghiên cứu trong repo này không bị ảnh hưởng.
