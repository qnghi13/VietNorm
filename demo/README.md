---
title: VietNorm
emoji: 💬
colorFrom: pink
colorTo: purple
sdk: docker
app_port: 7860
license: cc-by-nc-sa-4.0
short_description: Vietnamese social-media text normalization on CPU
models:
  - HF_USER/vilexnorm-gemma4-e2b-gguf
---

# VietNorm demo

**VI.** Chuẩn hóa câu tiếng Việt kiểu mạng xã hội (`z anh mua dthoai k` → `vậy anh mua điện thoại không`) bằng
Gemma-4-E2B tinh chỉnh LoRA trên ViLexNorm, lượng tử GGUF Q4_K_M, chạy bằng llama.cpp trên CPU miễn phí 2 nhân.

**EN.** Normalizes Vietnamese social-media text (`z anh mua dthoai k` → `vậy anh mua điện thoại không`) with
Gemma-4-E2B fine-tuned (LoRA) on ViLexNorm, quantized to GGUF Q4_K_M and served by llama.cpp on a free 2-core CPU.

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
