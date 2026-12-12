import json
import subprocess
import sys

import pytest

from vlnorm.data import Pair
from vlnorm.infer_llm import config_path, few_shot_messages
from vlnorm.io_utils import read_raws


def test_few_shot_deterministic_and_sized():
    train = [Pair(f"k {i}", f"không {i}") for i in range(50)]
    a = few_shot_messages(train, k=5, seed=0, output_format="sentence")
    assert a == few_shot_messages(train, k=5, seed=0, output_format="sentence")
    assert len(a) == 10 and a[0]["role"] == "user" and a[1]["role"] == "assistant"
    assert a[0]["content"].startswith("Từ điển: (không có)\nCâu: k ")


def test_few_shot_edits_format_answers_are_edits():
    a = few_shot_messages([Pair("k biết", "không biết")], k=1, seed=0, output_format="edits")
    assert a[1]["content"] == "k → không"


def test_test_split_does_not_overwrite_dev_config(tmp_path):
    assert config_path(tmp_path, "dev") == tmp_path / "config.json"  # rescore/summary đọc file này
    assert config_path(tmp_path, "test") == tmp_path / "test_config.json"


def test_zero_shot_is_empty():
    assert few_shot_messages([Pair("a", "b")], k=0, seed=0, output_format="sentence") == []


@pytest.mark.slow
@pytest.mark.data
def test_smoke_qwen_small(tmp_path):
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, "-m", "vlnorm.infer_llm", "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--split", "dev",
         "--few_shot", "2", "--load_in_4bit", "--max_eval", "4", "--batch_size", "4", "--out", str(out)],
        check=True,
    )
    raws = read_raws(out / "dev.jsonl", n_expected=4)
    assert all(r.strip() for r in raws)  # model sinh ra chữ, không rỗng
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["few_shot"] == 2 and config["peak_vram_gb"] < 4.0


def test_stop_tokens_include_tokenizer_end_of_turn():
    from types import SimpleNamespace

    from vlnorm.infer_llm import stop_token_ids

    tok = SimpleNamespace(eos_token_id=248046)  # Qwen3.5: <|im_end|>
    qwen35 = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))  # config: <|endoftext|>
    assert stop_token_ids(qwen35, tok) == [248044, 248046]
    qwen25 = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[151645, 151643]))
    assert stop_token_ids(qwen25, SimpleNamespace(eos_token_id=151645)) == [151643, 151645]  # như cũ
    none = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None))
    assert stop_token_ids(none, tok) == [248046]


def test_chat_generate_regenerates_empty_outputs_without_padding():
    # Gemma-4-E2B: mọi câu bị pad trái trong batch ra rỗng → sinh lại riêng từng câu (batch 1, không pad).
    from vlnorm.infer_llm import chat_generate

    class FakeModel:
        def eval(self):
            pass

    calls = []

    def fake_generate(model, tokenizer, conversations, originals):
        calls.append(list(originals))
        longest = max(len(o) for o in originals)
        return [o.upper() if len(o) == longest else "" for o in originals]  # chỉ câu không bị pad ra chữ

    originals = ["a", "bbb", "cc", "dddd", "e"]
    outputs, regenerated = chat_generate(FakeModel(), None, [[]] * 5, originals, batch_size=3, generate=fake_generate)
    assert outputs == ["A", "BBB", "CC", "DDDD", "E"]  # đúng thứ tự gốc
    assert regenerated == 3  # batch [a, e, cc] → a, e sinh lại; batch [bbb, dddd] → bbb sinh lại
    assert ["a"] in calls and ["e"] in calls and ["bbb"] in calls


def test_chat_generate_keeps_empty_output_of_single_sentence_batch():
    from vlnorm.infer_llm import chat_generate

    class FakeModel:
        def eval(self):
            pass

    calls = []

    def fake_generate(model, tokenizer, conversations, originals):
        calls.append(originals)
        return [""] * len(originals)

    outputs, regenerated = chat_generate(FakeModel(), None, [[]] * 2, ["a", "b"], batch_size=1, generate=fake_generate)
    assert outputs == ["", ""] and regenerated == 0 and len(calls) == 2  # batch 1 không có pad → không sinh lại


def test_max_new_tokens_sentence_unchanged_edits_larger():
    # sentence giữ đúng ngân sách cũ (kết quả cũ không đổi); edits cần nhiều hơn: "k → không | bt → biết"
    # dài hơn cả câu gốc lẫn câu chuẩn khi gần như token nào cũng phải sửa.
    from vlnorm.infer_llm import max_new_tokens

    assert max_new_tokens(10, "sentence") == 36
    assert max_new_tokens(10, "edits") > max_new_tokens(10, "sentence")


@pytest.mark.data
def test_edits_budget_fits_every_gold_answer():
    # Đếm token bằng tokenizer Qwen2.5 (cần có trong HF cache): gold dạng edits + eos phải nằm trong ngân sách.
    from vlnorm.data import load_split
    from vlnorm.hf_utils import load_tokenizer
    from vlnorm.infer_llm import max_new_tokens
    from vlnorm.prompts import format_edits

    tok = load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct")
    n_tok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    for split in ("train", "dev"):
        for p in load_split(split):
            assert n_tok(format_edits(p.original, p.normalized)) + 1 <= max_new_tokens(n_tok(p.original), "edits")
