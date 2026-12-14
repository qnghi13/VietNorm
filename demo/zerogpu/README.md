---
title: VietNorm
emoji: 💬
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: cc-by-nc-sa-4.0
short_description: Vietnamese social-media text normalization
models:
  - google/gemma-4-E2B-it
  - qnghi13/vilexnorm-gemma4-e2b-gguf
---

# VietNorm demo

**VI.** Chuẩn hóa câu tiếng Việt kiểu mạng xã hội (`z anh mua dthoai k` → `vậy anh mua điện thoại không`) bằng
Gemma-4-E2B tinh chỉnh LoRA trên ViLexNorm, chạy 4-bit trên ZeroGPU — đúng cấu hình đạt ERR 0.786 trên tập dev.
Câu mẫu và "câu ngẫu nhiên" là kết quả đã chạy sẵn của chính model này trên tập dev (không tốn lượt GPU); câu bạn tự
gõ chạy trên GPU thật. Khách chưa đăng nhập Hugging Face chỉ có vài lượt GPU mỗi ngày.

**EN.** Normalizes Vietnamese social-media text (`z anh mua dthoai k` → `vậy anh mua điện thoại không`) with
Gemma-4-E2B fine-tuned (LoRA) on ViLexNorm, running in 4-bit on ZeroGPU — the configuration that scored ERR 0.786 on
dev. Examples and "random dev sentence" are stored outputs of this same model on the dev set (no GPU run); sentences
you type run live on a GPU. Visitors who are not logged in to Hugging Face get only a few GPU runs a day.

Code, evaluation and the model-selection write-up: https://github.com/qnghi13/VietNorm

Data: ViLexNorm (Nguyen et al., EACL 2024), CC BY-NC-SA 4.0 — the model and this demo are non-commercial.

Nếu dùng lại, vui lòng trích dẫn bài báo của bộ dữ liệu / If you reuse this, please cite the dataset paper:

```bibtex
@inproceedings{nguyen-etal-2024-vilexnorm,
    title = "{V}i{L}ex{N}orm: A Lexical Normalization Corpus for {V}ietnamese Social Media Text",
    author = "Nguyen, Thanh-Nhi  and
      Le, Thanh-Phong  and
      Nguyen, Kiet",
    editor = "Graham, Yvette  and
      Purver, Matthew",
    booktitle = "Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = mar,
    year = "2024",
    address = "St. Julian{'}s, Malta",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.eacl-long.85",
    pages = "1421--1437",
}
```
