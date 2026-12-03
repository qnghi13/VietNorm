"""Test cho Task 4 (bạn viết src/vlnorm/prompts.py)."""

import pytest

from vlnorm.align import tokenize
from vlnorm.data import Pair, load_split
from vlnorm.prompts import (
    EDITS_INSTRUCTION,
    SYSTEM_PROMPT,
    apply_edits,
    build_messages,
    build_sft_example,
    format_edits,
    postprocess,
)


def test_glossary_slot_empty_by_default():
    msgs = build_messages("k biết")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[-1]["content"] == "Từ điển: (không có)\nCâu: k biết"


def test_glossary_and_edits_format():
    msgs = build_messages("dt tăng", glossary="dt = doanh thu", output_format="edits")
    assert msgs[0]["content"].endswith(EDITS_INSTRUCTION)
    assert msgs[-1]["content"] == "Từ điển: dt = doanh thu\nCâu: dt tăng"


def test_format_edits():
    assert format_edits("z anh mua dthoai", "vậy anh mua điện thoại") == "z → vậy | dthoai → điện thoại"
    assert format_edits("anh ơi", "anh ơi") == "(không sửa)"


def test_apply_edits_repeated_token_uses_position():
    assert apply_edits("k k biết", "k → không | k → có") == "không có biết"


def test_apply_edits_skips_unmatched():
    assert apply_edits("k biết", "xyz → abc | k → không") == "không biết"


def test_sft_example_has_assistant_answer():
    ex = build_sft_example(Pair("k biết", "không biết"))
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
    assert ex["messages"][-1]["content"] == "không biết"
    ex2 = build_sft_example(Pair("k biết", "không biết"), output_format="edits")
    assert ex2["messages"][-1]["content"] == "k → không"


@pytest.mark.data
def test_edits_roundtrip_dev():
    for o, g in load_split("dev"):
        assert apply_edits(o, format_edits(o, g)) == " ".join(tokenize(g))


def test_postprocess_strips_prefix_and_extra_lines():
    assert postprocess("k biết", "Câu chuẩn hóa: không biết\nGiải thích: ...") == "không biết"


def test_postprocess_edits_format():
    assert postprocess("k biết", "k → không", output_format="edits") == "không biết"


def test_postprocess_falls_back_on_runaway_output():
    assert postprocess("k biết", "không biết " * 10) == "k biết"
    assert postprocess("k biết", "   ") == "k biết"
