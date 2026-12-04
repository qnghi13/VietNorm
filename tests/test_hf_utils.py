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
