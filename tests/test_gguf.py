import pytest

from vlnorm.gguf import Completion, completion_payload, n_predict, parse_completion, prompt_ids
from vlnorm.infer_llm import build_conversation
from vlnorm.prompts import CHAT_TEMPLATE_KWARGS

S = "z anh mua dthoai"


@pytest.fixture(scope="module")
def qwen_tok():
    # Tokenizer Qwen2.5 (cần có trong HF cache, như test_edits_budget_fits_every_gold_answer).
    from vlnorm.hf_utils import load_tokenizer

    return load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct")


def test_prompt_ids_match_hf_generation_path(qwen_tok):
    text = qwen_tok.apply_chat_template(
        build_conversation(S, [], "edits"), tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
    )
    assert prompt_ids(qwen_tok, S, "edits") == qwen_tok(text, add_special_tokens=False).input_ids


def test_n_predict_matches_hf_budget(qwen_tok):
    k = len(qwen_tok(S, add_special_tokens=False).input_ids)
    assert n_predict(qwen_tok, S, "sentence") == 2 * k + 16
    assert n_predict(qwen_tok, S, "edits") == 3 * k + 16


def test_payload_is_greedy_and_uncached():
    p = completion_payload([1, 2, 3], 40)
    assert p["prompt"] == [1, 2, 3]
    assert p["n_predict"] == 40
    assert p["temperature"] == 0
    assert p["top_k"] == 1
    assert p["repeat_penalty"] == 1.0  # llama.cpp mặc định 1.1: phạt việc chép token của câu gốc
    assert p["repeat_last_n"] == 0
    assert p["cache_prompt"] is False  # cache prefix làm phần đọc prompt nhanh giả khi đo độ trễ


def test_parse_completion():
    resp = {
        "content": " vậy anh\n",
        "stop_type": "eos",
        "timings": {"prompt_n": 80, "prompt_ms": 400.0, "predicted_n": 10, "predicted_ms": 1000.0},
    }
    assert parse_completion(resp, wall_s=1.5) == Completion("vậy anh", "eos", 80, 400.0, 10, 1000.0, 1.5)
