# GGUF trên CPU, lần 1 (`notebooks/kaggle_gguf.ipynb`, 2026-12-13)

Output của phiên Kaggle bị mất (phiên tương tác hết hạn); chỉ còn bảng in ra từ ô kết quả, chép nguyên văn dưới đây.
Các ô kiểm tra sức khỏe đã qua (ô kết quả chạy sau chúng). Bản build CUDA thiếu `GGML_CUDA_NO_VMM` nên dev được chấm
bằng bản CPU — chậm hơn, cùng kết quả.

```
run                                    MB     ERR        ΔERR vs HF [CI 95%] trung vị    p90  TTFT sinh t/s  RAM MB
gemma4-e2b_r16_s42_Q4_K_M            3258  0.7809  -0.0051 [-0.0198, +0.0095]    4.00s  6.37s  2.56      9.4    4312
gemma4-e2b_r16_s42_Q8_0              4718  0.7809  -0.0051 [-0.0220, +0.0093]    5.79s  9.37s  3.77      6.6    4912
qwen1.5b_edits_r16_s42_Q4_K_M         940  0.7083  -0.0257 [-0.0401, -0.0117]    2.74s  3.48s  2.20     15.6    1675
qwen1.5b_edits_r16_s42_Q8_0          1570  0.7200  -0.0140 [-0.0266, -0.0014]    4.24s  5.46s  3.48     10.9    1715
CPU: Intel(R) Xeon(R) CPU @ 2.00GHz | llama.cpp b10999

Luật: đủ điều kiện: err ≥ hf_err − 0.01 và median_s ≤ 3.0; mỗi model lấy quant nhỏ nhất đủ điều kiện (Q4_K_M < Q8_0); giữa các model lấy ERR cao nhất, chênh < 0.01 thì lấy cái nhanh hơn
Đủ điều kiện: không có
CHỌN: chưa chọn được (không cái nào đủ điều kiện)
```

Đọc kết quả:
- **Qwen-1.5B edits trượt về độ chính xác.** Cả Q8_0 (gần như không lượng tử) cũng sụt 0.014 với CI không chứa 0, nên
  phần sụt chủ yếu không do GGUF; giả thuyết: adapter train trên base 4-bit nf4 nhưng được gộp vào base bf16.
- **Gemma-4-E2B đạt độ chính xác** (−0.005, CI chứa 0) **nhưng trượt độ trễ** (trung vị 4.00 s); TTFT 2.56 s là phần lớn.
  64/83 token prompt (trung vị, 100 câu benchmark) là phần cố định (system prompt + khung chat).
- Bước tiếp theo, thêm **sau khi** thấy kết quả này: đo Gemma Q4_K_M với cache prompt (`notebooks/kaggle_gguf_cache.ipynb`).
