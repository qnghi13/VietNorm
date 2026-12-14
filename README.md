# vlnorm: Chuẩn hóa văn bản mạng xã hội tiếng Việt bằng LLM + QLoRA

> 🚧 Đang phát triển. Giai đoạn A: ViLexNorm.

Chuẩn hóa bình luận mạng xã hội tiếng Việt (teencode, viết tắt, thiếu dấu…) về dạng chuẩn, ví dụ
`z anh mua dthoai mới cho em nha` → `vậy anh mua điện thoại mới cho em nha`.
Dự án so sánh BARTpho / ViT5 với LLM nhỏ fine-tune bằng QLoRA trên bộ dữ liệu
[ViLexNorm (EACL 2024)](https://aclanthology.org/2024.eacl-long.85).

## Demo

**[huggingface.co/spaces/qnghi13/VietNorm](https://huggingface.co/spaces/qnghi13/VietNorm)** — Gemma-4-E2B + LoRA
(4-bit, dev ERR 0.786) chạy trên ZeroGPU miễn phí. Câu tự gõ chạy trên GPU thật (khách chưa đăng nhập HF chỉ có vài
lượt mỗi ngày); câu mẫu và "câu ngẫu nhiên" là đầu ra đã chạy sẵn của chính model này trên tập dev. Model:
[qnghi13/vilexnorm-gemma4-e2b-gguf](https://huggingface.co/qnghi13/vilexnorm-gemma4-e2b-gguf) (adapter LoRA + GGUF
Q4_K_M cho CPU). Bản Docker chạy GGUF bằng llama.cpp trên CPU vẫn có trong repo (`--target docker`), nhưng Space
Docker trên CPU miễn phí nay cần tài khoản HF PRO.

## Kết quả

_(sẽ cập nhật)_

## Cài đặt

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -c "from vlnorm.data import download_data; download_data()"
```

## Chạy test

```bash
pytest            # test nhanh (test cần dữ liệu tự bỏ qua nếu chưa tải)
pytest -m slow    # smoke test train model (chậm)
```

## Đánh giá

```bash
python -m vlnorm.lai --split dev --out results/lai          # baseline giữ nguyên câu
python -m vlnorm.evaluate --split dev --pred results/lai/dev.jsonl
```

Metric: ERR = (Acc − Acc_LAI) / (1 − Acc_LAI), tính ở mức âm tiết, sau khi chuẩn hóa Unicode NFC, phân biệt hoa/thường.
Giữ nguyên câu gốc (LAI) đúng 84.35% token trên dev và 83.77% trên test.

## Huấn luyện và chạy model

```bash
# Seq2seq (BARTpho / ViT5): cần GPU ~16GB → chạy trên Kaggle (notebooks/kaggle_seq2seq.ipynb)
python -m vlnorm.train_seq2seq --model vinai/bartpho-syllable --seed 42 --out results/bartpho_s42

# LLM zero-shot / few-shot
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --split dev --few_shot 5 --load_in_4bit --out results/qwen1.5b_5shot

# QLoRA (model 1.5B chạy được trên GPU 4GB; 7B → notebooks/kaggle_llm.ipynb)
python -m vlnorm.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --seed 42 --load_in_4bit --out outputs/qwen1.5b_r16_s42
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qwen1.5b_r16_s42/adapter \
    --split dev --load_in_4bit --out results/qwen1.5b_r16_s42

# Bảng tổng hợp mọi run → results/summary.md
python -m vlnorm.summary
```

Notebook Kaggle (`notebooks/kaggle_*.ipynb`) chạy mỗi job trên một GPU T4 và bỏ qua những run đã có kết quả.

## Cấu trúc

```
src/vlnorm/   data · align · metrics · evaluate · prompts · io_utils · lai          (dữ liệu, metric)
              train_seq2seq · train_lora · infer_llm · hf_utils · jobs · summary  (train, chạy model)
tests/        test cho từng module (`pytest -m slow` cho smoke test train thật)
notebooks/    01_eda (khám phá dữ liệu), kaggle_* (chạy trên Kaggle)
results/      prediction (JSONL) + metrics (JSON) của mọi thí nghiệm
```

## License

- Code: MIT.
- Dữ liệu ViLexNorm và mọi model huấn luyện trên nó: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (không dùng thương mại).
