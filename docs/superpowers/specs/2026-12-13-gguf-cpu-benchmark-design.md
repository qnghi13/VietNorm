# GGUF CPU benchmark: chọn model cho demo (thiết kế ngắn)

## Mục đích
Demo phát hành chạy trên HF Spaces CPU miễn phí (2 vCPU, 16 GB RAM). Cần chọn một trong hai ứng viên nhỏ:
- **E2B sentence** (`gemma4-e2b_r16_s42`, dev ERR 0.7860; 3 seed 0.7903 ± 0.0094)
- **Qwen-1.5B edits** (`qwen1.5b_edits_r16_s42`, dev ERR 0.7341; 3 seed 0.7319 ± 0.0021)

Chạy bằng llama.cpp (GGUF), không dùng transformers + bitsandbytes (bnb 4-bit không chạy CPU).

## Mục tiêu / không phải mục tiêu
- Mục tiêu: với mỗi ứng viên × {Q8_0, Q4_K_M}: ERR trên **toàn bộ dev** (chấm bằng evaluator chung) và độ trễ CPU 2 luồng; chọn một (model, quant) theo luật đặt trước.
- Không phải: chạy test (GGUF không phải hàng báo cáo mới), tối ưu kernel, xây Space (bước sau).
- Thất bại dù "chạy được": prompt GGUF khác prompt lúc train (template, thinking, BOS lặp), hoặc sampling không phải greedy (llama.cpp mặc định `repeat_penalty=1.1`, `temperature=0.8`).

## Ràng buộc
- GGUF = adapter s42 gộp vào base đầy đủ rồi lượng tử hóa lại → khác số học với hàng HF (base nf4) → phải chấm lại dev.
- Gộp E2B cần ~10 GB RAM; WSL cục bộ có 7 GB → gộp/chuyển trên Kaggle. Adapter cũng ở Kaggle.
- llama.cpp hỗ trợ Gemma 4 từ b8637; ghim một tag cố định.
- Chỉ dùng dev (quy tắc thí nghiệm).

## Cách tiếp cận
1. **Một notebook Kaggle (GPU session) làm hết** — gộp, chuyển, chấm dev trên GPU (nhanh), đo CPU với 2 luồng. Theo đúng quy trình notebook hiện có. **Chọn.**
2. Gộp trên Kaggle, đo CPU ở máy cục bộ — CPU laptop i5-11400H nhanh hơn vCPU của Spaces, kết quả lạc quan; phải tải file GGUF vài GB về.
3. Đo trực tiếp trên một HF Space — trung thực nhất nhưng cần dựng Space trước khi biết chọn model nào. Để dành kiểm tra lại sau khi đã chọn.

## Thiết kế
- `src/vlnorm/gguf.py` (+ test):
  - prompt = `tokenizer.apply_chat_template(build_messages(...), tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)` của tokenizer HF gốc → giống hệt lúc train; gửi cho llama.cpp dạng completion thô, không thêm BOS lần hai.
  - greedy: `temperature=0, top_k=1, repeat_penalty=1.0`; `max_tokens = infer_llm.max_new_tokens(len(source subwords), format)`; stop = các eos như `infer_llm.stop_token_ids`.
  - raw → `prompts.postprocess` → `io_utils.write_preds`; config ghi file GGUF, quant, sha256, tag llama.cpp.
  - CLI `python -m vlnorm.gguf --gguf <file> --base <hf model> --format ... --split dev --out results/gguf_<model>_<quant>`.
  - benchmark: 100 id trong `results/edits_benchmark/latency_t4.json`, 3 warm-up, `n_threads=2`, CPU only; ghi theo câu: tổng thời gian, thời gian tới token đầu, số token prompt/output; tổng hợp trung vị, p90, tốc độ prefill/decode (token/s), thời gian nạp, RSS, dung lượng file → `results/gguf_benchmark/cpu.json`.
- `notebooks/kaggle_gguf.ipynb`: build llama.cpp (tag ghim, CUDA cho phần chấm dev), cài `llama-cpp-python`; với mỗi ứng viên: `merge_and_unload` (base bf16/fp16) → `convert_hf_to_gguf.py` → `llama-quantize` Q8_0, Q4_K_M; chấm dev; đo CPU; paired bootstrap so với hàng HF s42; in quyết định; zip `results`.

## Luật quyết định (đặt trước khi chạy)
- (model, quant) **đủ điều kiện** nếu: dev ERR ≥ ERR hàng HF s42 − 0.010 **và** trung vị độ trễ (100 câu, 2 luồng) ≤ 3 s.
- Mỗi model: lấy quant nhỏ nhất đủ điều kiện (Q4_K_M trước Q8_0).
- Giữa hai model: ERR dev cao hơn; nếu chênh < 0.010 thì lấy cái nhanh hơn.
- Không cái nào đủ điều kiện → báo lại, chưa chọn.

## Để người xây quyết
Tag llama.cpp cụ thể; cách gửi prompt thô (ví dụ `Llama.create_completion` với token id đã tokenize bằng llama.cpp vocab, kiểm tra trùng token id với tokenizer HF); dtype khi gộp.

## Bổ sung sau lần 1 (2026-12-14)

Lần 1 không chọn được model (`results/gguf/run1_summary.md`): Qwen-1.5B edits sụt ERR quá ngưỡng; Gemma-4-E2B Q4_K_M
đạt độ chính xác nhưng trung vị 4.00 s, phần lớn là đọc prompt, mà 64/83 token prompt là phần cố định. Thêm một lần đo
(**quyết định sau khi thấy kết quả**, ghi rõ khi viết bài): `vlnorm.gguf bench --cache_prompt` dùng lại KV của tiền tố
chung giữa các câu, như một Space thật. Luật lần 2, đặt trước khi chạy `notebooks/kaggle_gguf_cache.ipynb`: chọn Gemma-4-E2B
Q4_K_M nếu dev ERR ≥ hàng HF − 0.010, trung vị có cache ≤ 3.0 s, và ≥ 95/100 câu benchmark sinh ra giống khi không cache.
Không cache được đo lại cùng phiên làm đối chứng.
