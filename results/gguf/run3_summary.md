# GGUF trên CPU, lần 3 (`notebooks/kaggle_gguf_cache.ipynb` có `--swa-full`, 2026-12-14): chọn Gemma-4-E2B Q4_K_M

CPU Kaggle Xeon 2.20 GHz (máy khác lần 1–2), 2 luồng, 100 câu dev cố định, llama.cpp b10999. Chấm dev dùng lại lần 2.

| đo | trung vị | p90 | TTFT | token đọc / prompt (trung vị) | sinh t/s | RAM |
|---|---|---|---|---|---|---|
| không cache | 5.58 s | 8.55 s | 3.92 s | 83 / 83 | 7.9 | 4.3 GB |
| **có cache** (`--swa-full`) | **2.77 s** | 5.81 s | 1.07 s | 19 / 83 (100/100 câu dùng lại) | 7.9 | 4.3 GB |

Luật (đặt trước lần 2): dev ERR 0.7809 vs hàng HF 0.7860 (Δ −0.0051 [−0.0198, +0.0095]) ✅; trung vị có cache
2.77 s ≤ 3.0 ✅; câu sinh ra giống khi không cache 95/100 ≥ 95 ✅ → **chọn `gemma4-e2b_r16_s42` Q4_K_M, chạy với cache
prompt** (`decision_cache.json`).

Lưu ý khi viết bài:
- Bước cache được thêm sau khi thấy lần 1 không chọn được gì; luật lần 2–3 đặt trước khi chạy.
- Cả hai biên đều mỏng: độ giống đúng bằng ngưỡng (95/100); trung vị 2.77 s nhưng p90 5.8 s (43/100 câu > 3 s).
- 5 câu khác nhau: không cache đúng hơn ở 3 câu (454, 577, 513), có cache đúng hơn ở 1 (555), cả hai sai ở 1 (649).
  Trên 100 câu này ERR không cache 0.7936, có cache 0.7798 — 100 câu nên rất nhiễu, nhưng ERR của đúng cấu hình demo
  (CPU + cache) chưa được đo trên toàn dev.
- CPU Kaggle mỗi phiên một khác (không cache: 4.00 s lần 1, 3.77 s lần 2, 5.58 s lần 3); máy lần này chậm nhất mà vẫn đạt.
