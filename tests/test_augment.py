import random
from collections import Counter

import pytest

from vlnorm.augment import (
    apply_case,
    build_variant_lexicon,
    join_syllable,
    rule_coverage,
    rule_variants,
    split_syllable,
    strip_diacritics,
    uses_old_style,
)
from vlnorm.data import Pair


def test_strip_all():
    assert strip_diacritics("Đường đi khó", 1.0, random.Random(0)) == "Duong di kho"


def test_strip_none():
    assert strip_diacritics("Đường đi", 0.0, random.Random(0)) == "Đường đi"


def test_lexicon_from_pairs_only():
    lex = build_variant_lexicon([Pair("k biết", "không biết")])
    assert lex == {"không": Counter({"k": 1})}


def test_lexicon_lowercase_and_strips_punctuation():
    lex = build_variant_lexicon([Pair("K biết, đc", "Không biết, được")])
    assert lex == {"không": Counter({"k": 1}), "được": Counter({"đc": 1})}


@pytest.mark.parametrize(
    "word", ["rồi", "người", "quá", "gì", "giờ", "nghiêng", "được", "của", "hoà", "khuya", "thuý", "gìn", "ạ", "ừ"]
)
def test_split_join_roundtrip(word):
    assert join_syllable(*split_syllable(word)) == word


def test_old_style_tone_placement_kept():
    assert uses_old_style("hòa") and uses_old_style("thúy")
    assert not uses_old_style("hoà") and not uses_old_style("hoàn") and not uses_old_style("rồi")
    assert join_syllable(*split_syllable("hòa"), old_style=True) == "hòa"


def test_split_parts():
    assert split_syllable("người") == ("ng", "ươi", "huyen")
    assert split_syllable("quá") == ("qu", "a", "sac")
    assert split_syllable("gì") == ("g", "i", "huyen")
    assert split_syllable("giờ") == ("gi", "ơ", "huyen")
    assert split_syllable("của") == ("c", "ua", "hoi")


def test_split_nfd_input():
    import unicodedata

    assert split_syllable(unicodedata.normalize("NFD", "người")) == ("ng", "ươi", "huyen")


@pytest.mark.parametrize("word", ["concert", "livestreams", "ok", "abc", "123", "", "rồi,", "xxx"])
def test_not_vietnamese(word):
    assert split_syllable(word) is None


@pytest.mark.parametrize(
    "word, rule, expected",
    [
        ("xin", "đầu:x→s", "sin"),
        ("dỗi", "đầu:d→z", "zỗi"),
        ("quen", "đầu:qu→w", "wen"),
        ("rồi", "đầu:r→g", "gồi"),
        ("gì", "đầu:gi→z", "zì"),
        ("giờ", "đầu:gi→d", "dờ"),
        ("thôi", "vần:ôi→ui", "thui"),
        ("biết", "vần:iê→i", "bít"),
        ("muốn", "vần:uô→u", "mún"),
        ("lỗi", "thanh:ngã→hỏi", "lổi"),
        ("có", "thanh:bỏ", "co"),
        ("rồi", "mũ:ô→o", "ròi"),
        ("bạn", "cuối:n→ng", "bạng"),
        ("thân", "đầu:th→t", "tân"),
    ],
)
def test_rules_produce_real_examples(word, rule, expected):
    assert expected in rule_variants(word, rule)


def test_rule_not_applicable_gives_empty():
    assert rule_variants("mang", "cuối:n→ng") == []  # âm cuối là "ng", không phải "n"
    assert rule_variants("anh", "cuối:n→ng") == []  # "nh" không bị đụng
    assert rule_variants("có", "đầu:x→s") == []
    assert rule_variants("concert", "đầu:x→s") == []


def test_rule_coverage_counts():
    coverage = rule_coverage([Pair("tui dề gòi", "tôi về rồi"), Pair("dề", "về")])
    assert coverage["đầu:v→d"]["matches"] == 2
    assert coverage["vần:ôi→ui"]["matches"] == 1
    assert coverage["đầu:x→s"]["matches"] == 0
    assert "dề→về" in coverage["đầu:v→d"]["examples"]


def test_apply_case():
    assert apply_case("Rồi", "gồi") == "Gồi"
    assert apply_case("KHÔNG", "hông") == "HÔNG"
    assert apply_case("rồi", "gồi") == "gồi"
