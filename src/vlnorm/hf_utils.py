"""Tiện ích quanh Hugging Face dùng chung cho các script train/infer."""

from __future__ import annotations

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedTokenizerFast


# Tham số sinh văn bản dùng cho MỌI model. Ghi đè rõ ràng vì generation_config.json của model có thể đặt
# sẵn giá trị khác: Qwen2.5-Instruct đặt repetition_penalty=1.1, phạt việc chép lại token đã có trong prompt,
# mà chuẩn hóa thì phải chép lại phần lớn câu gốc.
GREEDY_KWARGS = dict(
    do_sample=False,  # greedy: luôn chọn token xác suất cao nhất → kết quả lặp lại được
    num_beams=1,
    repetition_penalty=1.0,  # 1.0 = không phạt
    no_repeat_ngram_size=0,  # 0 = không cấm lặp cụm từ
    temperature=None,  # các tham số lấy mẫu không dùng khi greedy; đặt None để không bị cảnh báo
    top_p=None,
    top_k=None,
)


def compute_dtype() -> torch.dtype:
    """Kiểu số dùng để TÍNH TOÁN. bf16 (RTX 30xx trở lên) ít bị tràn số hơn fp16;
    GPU T4 trên Kaggle không hỗ trợ bf16 nên dùng fp16.

    Phải truyền including_emulation=False: mặc định is_bf16_supported() trả True cả khi GPU chỉ GIẢ LẬP
    được bf16 (như T4) — chạy chậm, và một số kernel (vd của TRL khi train) crash trên T4.
    """
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_causal_lm(name: str, load_in_4bit: bool):
    """Nạp LLM (decoder-only). 4-bit: trọng số lưu dạng NF4 (~0.5 byte/tham số) → model 1.5B chỉ ~1.2GB VRAM."""
    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # NormalFloat4: 16 mức lượng tử đặt theo phân bố chuẩn của trọng số
            bnb_4bit_use_double_quant=True,  # lượng tử cả hằng số scale → tiết kiệm thêm ~0.4 bit/tham số
            bnb_4bit_compute_dtype=compute_dtype(),  # nhân ma trận vẫn làm ở bf16/fp16
        )
        if load_in_4bit
        else None
    )
    return AutoModelForCausalLM.from_pretrained(
        name,
        quantization_config=quant,
        dtype=compute_dtype(),
        device_map={"": 0} if torch.cuda.is_available() else None,  # đặt toàn bộ model lên GPU 0
    )


def load_tokenizer(name: str):
    """Nạp tokenizer; có đường vòng cho repo có tokenizer.json kiểu cũ.

    VietAI/vit5-base ghi `T5Tokenizer` trong config, nhưng tokenizer.json của nó là model BPE.
    Từ transformers v5, T5Tokenizer luôn dựng model Unigram, nên nạp bị lỗi
    ("'dict' object is not an instance of 'Sequence'"). Khi đó ta nạp thẳng tokenizer.json bằng
    thư viện `tokenizers`, giống hành vi T5TokenizerFast ở v4.
    """
    try:
        return AutoTokenizer.from_pretrained(name)
    except TypeError as err:
        if "not an instance of 'Sequence'" not in str(err):
            raise
        return PreTrainedTokenizerFast(
            tokenizer_file=hf_hub_download(name, "tokenizer.json"),
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="<pad>",
        )
