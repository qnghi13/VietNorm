"""Test cho Task 2 (bạn viết src/vlnorm/align.py)."""

import unicodedata

import pytest

from vlnorm.align import token_outputs, tokenize
from vlnorm.data import load_split


def test_identity():
    assert token_outputs("anh ơi", "anh ơi") == ["anh", "ơi"]


def test_one_to_many():
    assert token_outputs("z anh mua dthoai", "vậy anh mua điện thoại") == ["vậy", "anh", "mua", "điện thoại"]


def test_many_to_one():
    assert token_outputs("k h ô n g biết", "không biết") == ["không", "", "", "", "", "biết"]


def test_equal_length_replace_is_split_per_token():
    assert token_outputs("k ko biết", "không không biết") == ["không", "không", "biết"]


def test_insertion_attaches_to_previous_token():
    assert token_outputs("đi ăn", "đi ăn cơm") == ["đi", "ăn cơm"]


def test_insertion_at_start_attaches_to_first_token():
    assert token_outputs("ăn cơm", "đi ăn cơm") == ["đi ăn", "cơm"]


def test_deletion_gives_empty():
    # difflib khớp đoạn dài nhất "anh ơi" ở cuối, nên token đầu bị xóa
    assert token_outputs("anh anh ơi", "anh ơi") == ["", "anh", "ơi"]


def test_nfd_equals_nfc():
    nfd = unicodedata.normalize("NFD", "không biết")
    assert token_outputs("k biết", nfd) == ["không", "biết"]


def test_length_always_matches_original():
    assert len(token_outputs("a b c", "")) == 3


@pytest.mark.data
def test_roundtrip_train():
    for o, g in load_split("train"):
        out = token_outputs(o, g)
        assert len(out) == len(tokenize(o))
        assert " ".join(x for x in out if x) == " ".join(tokenize(g))
