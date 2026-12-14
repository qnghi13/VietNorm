---
title: ViLexNorm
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

# ViLexNorm demo

**VI.** Chuẩn hóa câu tiếng Việt kiểu mạng xã hội (`z anh mua dthoai k` → `vậy anh mua điện thoại không`) bằng
Gemma-4-E2B tinh chỉnh LoRA trên ViLexNorm, lượng tử GGUF Q4_K_M, chạy bằng llama.cpp trên CPU miễn phí 2 nhân.

**EN.** Normalizes Vietnamese social-media text (`z anh mua dthoai k` → `vậy anh mua điện thoại không`) with
Gemma-4-E2B fine-tuned (LoRA) on ViLexNorm, quantized to GGUF Q4_K_M and served by llama.cpp on a free 2-core CPU.

Code, evaluation and the model-selection write-up: https://github.com/qnghi13/VietNorm

Data: ViLexNorm (Nguyen et al., EACL 2024), CC BY-NC-SA 4.0 — the model and this demo are non-commercial.
