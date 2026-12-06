"""Test nạp tokenizer (cần mạng ở lần chạy đầu để tải từ HF Hub, nên đánh dấu slow)."""

import pytest

from vlnorm.hf_utils import GREEDY_KWARGS, load_tokenizer


def test_greedy_kwargs_override_model_defaults():
    # Qwen2.5 mặc định repetition_penalty=1.1 trong generation_config.json: phạt việc chép lại từ
    # đã có trong prompt — sai cho bài chuẩn hóa (phải chép ~84% từ). Phải ghi đè về trung tính.
    assert GREEDY_KWARGS["do_sample"] is False
    assert GREEDY_KWARGS["num_beams"] == 1
    assert GREEDY_KWARGS["repetition_penalty"] == 1.0
    assert GREEDY_KWARGS["no_repeat_ngram_size"] == 0

TEXT = "z anh mua dthoai mới cho em nha"


@pytest.mark.slow
@pytest.mark.parametrize("name", ["VietAI/vit5-base", "vinai/bartpho-syllable"])
def test_tokenizer_roundtrip_vietnamese(name):
    tok = load_tokenizer(name)
    ids = tok(TEXT).input_ids
    assert tok.unk_token_id not in ids  # không có từ nào bị biến thành <unk>
    assert ids[-1] == tok.eos_token_id  # có token kết thúc câu
    assert tok.decode(ids, skip_special_tokens=True).strip() == TEXT
    assert tok.pad_token_id is not None


def test_compute_dtype_ignores_emulated_bf16(monkeypatch):
    # T4 (Kaggle) chỉ GIẢ LẬP được bf16: is_bf16_supported() mặc định vẫn trả True, nhưng kernel bf16
    # của TRL crash trên T4 → phải dùng fp16. Chỉ GPU hỗ trợ bf16 thật (RTX 30xx+) mới được dùng bf16.
    import torch

    from vlnorm.hf_utils import compute_dtype

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert compute_dtype() == torch.float16  # giống T4: chỉ có bf16 giả lập
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert compute_dtype() == torch.bfloat16  # GPU có bf16 thật
