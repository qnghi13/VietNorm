# GGUF trên CPU, lần 2 (`notebooks/kaggle_gguf_cache.ipynb`, 2026-12-14): cache prompt không có tác dụng

Gemma-4-E2B Q4_K_M, CPU Kaggle (Xeon 2.00 GHz), 2 luồng, 100 câu dev cố định.

| đo | trung vị | p90 | TTFT | token đọc / prompt (trung vị) |
|---|---|---|---|---|
| không cache | 3.77 s | 6.03 s | 2.45 s | 83 / 83 |
| "có cache" | 3.84 s | 6.11 s | 2.47 s | **83 / 83** |

Lần đo "có cache" **không đo được điều nó định đo**: server đọc lại đủ prompt ở mọi câu (`prompt_n == prompt_len`).
Gemma 3/4 dùng sliding-window attention; khi đó llama-server (b10999) chỉ dùng lại tiền tố nếu chạy với `--swa-full`
(`tools/server/server-context.cpp`, nhánh "forcing full prompt re-processing ... SWA"). Vì thế `decision_cache.json` ở đây
(không chọn, câu sinh ra giống 100%) **không phải** kết quả của luật lần 2 mà là một lần đo hỏng; luật được áp lại ở lần 3.

Đã sửa: `bench --cache_prompt` chạy server với `--swa-full` và báo lỗi nếu không câu nào được dùng lại tiền tố
(`check_prefix_reuse`); test tái hiện với `gemma-3-270m` (SWA). Phần chấm dev của lần này hợp lệ (sức khỏe đều 0,
ERR 0.7809, khớp lần 1) và được giữ ở `results/gguf/gemma4-e2b_r16_s42_Q4_K_M/`.
