from pathlib import Path

import pytest

from vlnorm.gguf import (
    Completion,
    check_prefix_reuse,
    completion_payload,
    decide,
    latency_summary,
    n_predict,
    output_agreement,
    parse_args,
    parse_completion,
    special_ids,
    special_leak,
    prompt_ids,
    server_cmd,
)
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
    assert p["return_tokens"] is True  # token đặc biệt không hiện trong content → kiểm tra sinh tràn bằng token id


def test_parse_completion():
    resp = {
        "content": " vậy anh\n",
        "stop_type": "eos",
        "timings": {"prompt_n": 80, "prompt_ms": 400.0, "predicted_n": 10, "predicted_ms": 1000.0},
    }
    assert parse_completion(resp, wall_s=1.5) == Completion("vậy anh", "eos", 80, 400.0, 10, 1000.0, 1.5)


def test_latency_summary():
    comps = [Completion("x", "eos", 100, 500.0, 10, 1000.0, float(w)) for w in range(1, 11)]
    s = latency_summary(comps)
    assert s["n"] == 10
    assert s["median_s"] == 5.5
    assert s["p90_s"] == 9  # nearest-rank: phần tử thứ ceil(0.9·10) = 9
    assert s["median_ttft_s"] == pytest.approx(0.6)  # 500 ms đọc prompt + 1000/10 ms cho token đầu
    assert s["prefill_tok_s"] == pytest.approx(200)
    assert s["decode_tok_s"] == pytest.approx(10)
    assert s["median_prompt_n"] == 100 and s["median_predicted_n"] == 10


def cand(model, quant, err, hf_err, median_s):
    return {"model": model, "quant": quant, "err": err, "hf_err": hf_err, "median_s": median_s}


def test_decide_smallest_eligible_quant():
    r = decide([cand("A", "Q4_K_M", 0.78, 0.786, 2.0), cand("A", "Q8_0", 0.786, 0.786, 2.8)])
    assert r["per_model"]["A"]["quant"] == "Q4_K_M"


def test_decide_drop_too_large_falls_back_to_q8():
    r = decide([cand("A", "Q4_K_M", 0.770, 0.786, 2.0), cand("A", "Q8_0", 0.784, 0.786, 2.8)])
    assert r["per_model"]["A"]["quant"] == "Q8_0"
    assert [c["quant"] for c in r["eligible"]] == ["Q8_0"]


def test_decide_too_slow_excluded():
    r = decide([cand("A", "Q4_K_M", 0.786, 0.786, 3.2), cand("A", "Q8_0", 0.786, 0.786, 4.0)])
    assert "A" not in r["per_model"]
    assert r["choice"] is None


def test_decide_higher_err_wins():
    r = decide([cand("A", "Q4_K_M", 0.78, 0.786, 2.5), cand("B", "Q4_K_M", 0.73, 0.734, 1.2)])
    assert r["choice"]["model"] == "A"


def test_decide_close_err_faster_wins():
    r = decide([cand("A", "Q4_K_M", 0.738, 0.74, 2.5), cand("B", "Q4_K_M", 0.731, 0.734, 1.2)])
    assert r["choice"]["model"] == "B"


def test_decide_none_eligible():
    r = decide([cand("A", "Q4_K_M", 0.78, 0.786, 3.5), cand("B", "Q8_0", 0.73, 0.734, 3.5)])
    assert r["choice"] is None and r["eligible"] == []


def test_server_cmd():
    cmd = server_cmd(Path("/b/llama-server"), Path("m.gguf"), 2, 0, 8081)
    assert cmd == [
        "/b/llama-server", "-m", "m.gguf", "-c", "2048", "-np", "1", "-t", "2", "-tb", "2", "-ngl", "0",
        "-cram", "0",  # tắt cache prompt trong RAM (mặc định 8 GiB): không tái dùng prompt, không làm phình RSS
        "--host", "127.0.0.1", "--port", "8081",
    ]


def test_parse_completion_keeps_tokens():
    resp = {"content": "a", "stop_type": "eos", "tokens": [5, 6, 7],
            "timings": {"prompt_n": 1, "prompt_ms": 1.0, "predicted_n": 3, "predicted_ms": 3.0}}
    assert parse_completion(resp, wall_s=0.1).tokens == [5, 6, 7]


def test_special_leak_ignores_final_stop_token(qwen_tok):
    sp = special_ids(qwen_tok)
    im_end = qwen_tok.convert_tokens_to_ids("<|im_end|>")
    word = qwen_tok("vậy", add_special_tokens=False).input_ids
    assert im_end in sp and not set(word) & sp
    ok = Completion("vậy", "eos", 1, 1.0, 2, 1.0, 0.1, tokens=[*word, im_end])
    runon = Completion("vậy", "eos", 1, 1.0, 4, 1.0, 0.1, tokens=[*word, im_end, *word, im_end])
    assert not special_leak(ok, sp)
    assert special_leak(runon, sp)  # model sinh tiếp sang lượt sau: content không hiện thẻ, nhưng token id thì có


def test_score_config_uses_output_format_key():
    # vlnorm.rescore đọc config["output_format"]: thiếu khóa này thì run edits bị chấm lại như sentence
    args = parse_args(["score", "--gguf", "m.gguf", "--base", "b", "--format", "edits", "--server_bin", "s",
                       "--out", "o"])
    assert args.output_format == "edits"


def test_payload_cache_prompt_is_opt_in():
    # demo thật dùng lại KV của phần prompt cố định (system + khung chat); đo riêng, không phải mặc định
    assert completion_payload([1, 2], 8, cache_prompt=True)["cache_prompt"] is True
    assert completion_payload([1, 2], 8)["cache_prompt"] is False


def test_bench_cache_prompt_flag():
    base = ["bench", "--gguf", "m.gguf", "--base", "b", "--format", "sentence", "--server_bin", "s", "--out", "o.json"]
    assert parse_args(base).cache_prompt is False
    assert parse_args([*base, "--cache_prompt"]).cache_prompt is True


def test_output_agreement_matches_by_id():
    a = [{"id": 1, "text": "x"}, {"id": 2, "text": "y"}, {"id": 3, "text": "z"}, {"id": 4, "text": "w"}]
    b = [{"id": 4, "text": "w"}, {"id": 3, "text": "Z"}, {"id": 2, "text": "y"}, {"id": 1, "text": "x"}]
    assert output_agreement(a, b) == 0.75
    with pytest.raises(ValueError):
        output_agreement(a, b[:3])  # hai lần đo phải cùng tập câu


def test_server_cmd_swa_full_is_opt_in():
    # model SWA (Gemma 3/4): không có --swa-full thì server không dùng lại được tiền tố, cache_prompt vô tác dụng
    assert "--swa-full" in server_cmd(Path("s"), Path("m.gguf"), 2, 0, 8081, swa_full=True)
    assert "--swa-full" not in server_cmd(Path("s"), Path("m.gguf"), 2, 0, 8081)


def test_check_prefix_reuse_fails_loudly_when_cache_unused():
    used = [{"prompt_n": 19, "prompt_len": 83}, {"prompt_n": 83, "prompt_len": 83}]
    assert check_prefix_reuse(used) == 1
    with pytest.raises(RuntimeError, match="không dùng lại"):
        check_prefix_reuse([{"prompt_n": 83, "prompt_len": 83}] * 3)  # lần 2 trên Kaggle: đo "có cache" mà không cache
