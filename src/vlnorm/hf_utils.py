"""Tiện ích quanh Hugging Face dùng chung cho các script train/infer."""

from __future__ import annotations

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast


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
