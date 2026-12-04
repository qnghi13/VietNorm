"""Test nạp tokenizer (cần mạng ở lần chạy đầu để tải từ HF Hub, nên đánh dấu slow)."""

import pytest

from vlnorm.hf_utils import load_tokenizer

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
