# vlnorm: Chuẩn hóa văn bản mạng xã hội tiếng Việt bằng LLM + QLoRA

> 🚧 Đang phát triển. Giai đoạn A: ViLexNorm.

Chuẩn hóa bình luận mạng xã hội tiếng Việt (teencode, viết tắt, thiếu dấu…) về dạng chuẩn, ví dụ
`z anh mua dthoai mới cho em nha` → `vậy anh mua điện thoại mới cho em nha`.
Dự án so sánh BARTpho / ViT5 với LLM nhỏ fine-tune bằng QLoRA trên bộ dữ liệu
[ViLexNorm (EACL 2024)](https://aclanthology.org/2024.eacl-long.85).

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

## Cấu trúc

```
src/vlnorm/   data.py · align.py · metrics.py · evaluate.py · prompts.py · io_utils.py · lai.py
tests/        test cho từng module
notebooks/    EDA, notebook Kaggle
results/      prediction (JSONL) + metrics (JSON) của mọi thí nghiệm
```

## License

- Code: MIT.
- Dữ liệu ViLexNorm và mọi model huấn luyện trên nó: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (không dùng thương mại).
