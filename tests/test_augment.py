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


# ---------------------------------------------------------------- Task 2: làm nhiễu cả câu

from vlnorm.augment import KINDS, RULES, NoiseConfig, deform_token, generate, noisify_pair, rule_weights  # noqa: E402
from vlnorm.metrics import score  # noqa: E402

ALL_RULES = {rule: 1.0 for rule in RULES}


def test_noisify_keeps_normalized_and_gold_edited_tokens():
    pair = Pair("k biết tôi về rồi", "không biết tôi về rồi")
    out = noisify_pair(pair, NoiseConfig(p_token=1.0), {}, ALL_RULES, random.Random(0))
    assert out.normalized == pair.normalized
    assert out.original.split()[0] == "k"  # token gold đã sửa giữ nguyên nhiễu thật của nó
    assert out.original != pair.original


def test_noisify_forces_one_change_when_p_token_zero():
    pair = Pair("tôi về rồi", "tôi về rồi")
    config = NoiseConfig(p_token=0.0).with_kinds(["rule"])  # "rule" không đổi số token → đếm được từng vị trí
    out = noisify_pair(pair, config, {}, ALL_RULES, random.Random(0))
    assert sum(a != b for a, b in zip(out.original.split(), pair.original.split())) == 1


def test_noisify_skips_non_vietnamese():
    pair = Pair("concert :))) 2024 #vui @an", "concert :))) 2024 #vui @an")
    assert noisify_pair(pair, NoiseConfig(p_token=1.0), {}, ALL_RULES, random.Random(0)) is None


def test_noisify_skips_when_every_token_is_gold_edited():
    pair = Pair("k bít", "không biết")
    assert noisify_pair(pair, NoiseConfig(p_token=1.0), {}, ALL_RULES, random.Random(0)) is None


def test_deform_keeps_punctuation():
    import re

    for seed in range(20):
        assert re.match(r"^rồi{3,6},$", deform_token("rồi,", "elongate", {}, ALL_RULES, random.Random(seed)))
        out = deform_token('"Chết"', "rule", {}, ALL_RULES, random.Random(seed))
        assert out.startswith('"') and out.endswith('"') and out[1].isupper() and out != '"Chết"'


def test_deform_all_caps_and_lexicon():
    lex = {"không": Counter({"k": 3, "hông": 1})}
    for seed in range(10):
        assert deform_token("KHÔNG", "lexicon", lex, ALL_RULES, random.Random(seed)) in {"K", "HÔNG"}
        assert deform_token("KHÔNG", "rule", {}, ALL_RULES, random.Random(seed)).isupper()
    assert deform_token("tôi", "lexicon", lex, ALL_RULES, random.Random(0)) is None


def test_deform_split_and_strip():
    assert deform_token("xác.", "split", {}, ALL_RULES, random.Random(0)) in {"x á c.", "x.á.c."}
    assert deform_token("Được", "strip", {}, ALL_RULES, random.Random(0)) == "Duoc"
    assert deform_token("a", "split", {}, ALL_RULES, random.Random(0)) is None


def test_rule_weights_threshold_and_sqrt():
    cov = {"a": {"matches": 9}, "b": {"matches": 2}, "c": {"matches": 3}}
    assert rule_weights(cov, min_matches=3) == {"a": 3.0, "c": 3 ** 0.5}


def test_noisify_deterministic():
    pair = Pair("hôm nay trời đẹp quá đi chơi thôi", "hôm nay trời đẹp quá đi chơi thôi")
    a = noisify_pair(pair, NoiseConfig(), {}, ALL_RULES, random.Random(7))
    b = noisify_pair(pair, NoiseConfig(), {}, ALL_RULES, random.Random(7))
    assert a == b


TRAIN_LIKE = [
    Pair("k biết tôi về rồi", "không biết tôi về rồi"),
    Pair("dề nhà gòi", "về nhà rồi"),
    Pair("hôm nay trời đẹp quá", "hôm nay trời đẹp quá"),
    Pair("mai đi học hông", "mai đi học không"),
] * 5


def test_with_kinds_only_rules():
    config = NoiseConfig(p_token=0.5).with_kinds(["rule", "tone", "elongate", "split"])
    out, stats = generate(TRAIN_LIKE, config, seed=0)
    assert stats["lexicon"] == stats["strip"] == 0
    assert sum(stats[k] for k in KINDS) > 0
    assert len(out) == stats["pairs"] == len(TRAIN_LIKE) - stats["skipped"]


def test_generate_deterministic_and_keeps_gold():
    a, _ = generate(TRAIN_LIKE, NoiseConfig(), seed=3)
    b, _ = generate(TRAIN_LIKE, NoiseConfig(), seed=3)
    assert a == b
    assert [p.normalized for p in a] == [p.normalized for p in TRAIN_LIKE]


def test_synthetic_split_pairs_are_scorable():
    config = NoiseConfig(p_token=1.0, kind_weights={k: float(k == "split") for k in KINDS})
    out, stats = generate(TRAIN_LIKE, config, seed=0)
    assert stats["split"] > 0
    s = score([p.original for p in out], [p.normalized for p in out], [p.normalized for p in out])
    assert s.accuracy == 1.0 and s.lai_accuracy < 1.0


# ---------------------------------------------------------------- Task 3: CLI

@pytest.mark.data
def test_make_synthetic_cli(tmp_path):
    import json

    from vlnorm.data import load_split
    from vlnorm.make_synthetic import main

    out = tmp_path / "syn.jsonl"
    main(["--seed", "42", "--out", str(out), "--report_dir", str(tmp_path / "rep")])
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 8000 and len(rows) <= len(load_split("train"))
    assert all(set(r) == {"original", "normalized"} for r in rows)
    assert (tmp_path / "rep" / "rule_coverage.md").exists() and (tmp_path / "rep" / "samples.md").exists()
    again = tmp_path / "again.jsonl"
    main(["--seed", "42", "--out", str(again), "--report_dir", str(tmp_path / "rep2")])
    assert again.read_bytes() == out.read_bytes()


@pytest.mark.data
def test_make_synthetic_cli_kinds(tmp_path):
    import json

    from vlnorm.make_synthetic import main

    out = tmp_path / "rule.jsonl"
    main(["--seed", "1", "--out", str(out), "--kinds", "rule,tone,elongate,split", "--report_dir", str(tmp_path)])
    stats = json.loads((tmp_path / "rule.stats.json").read_text(encoding="utf-8"))
    assert stats["lexicon"] == stats["strip"] == 0 and stats["rule"] > 0


def test_deform_nfd_token_tone_on_last_letter():
    import unicodedata

    out = deform_token(unicodedata.normalize("NFD", "có"), "elongate", {}, ALL_RULES, random.Random(0))
    assert unicodedata.is_normalized("NFC", out) and out.startswith("có") and set(out[2:]) == {"ó"}
    assert {deform_token("Hòa", "tone", {}, ALL_RULES, random.Random(s)) for s in range(10)} <= {"Hỏa", "Hõa", "Hóa", "Họa", "Hoa"}


def test_lexicon_drops_forms_train_mostly_keeps():
    # "là" được gold giữ nguyên 9/10 lần, chỉ 1 lần bị viết lại thành "thì" → không phải "kiểu viết nhiễu" của "thì".
    pairs = [Pair("tôi là sv", "tôi là sinh viên")] * 9 + [Pair("là vậy", "thì vậy"), Pair("k biết", "không biết")]
    lex = build_variant_lexicon(pairs, min_edit_rate=0.3)
    assert "thì" not in lex
    assert lex["không"] == Counter({"k": 1})
    assert build_variant_lexicon(pairs)["thì"] == Counter({"là": 1})  # mặc định không lọc


def test_generate_uses_lexicon_filter():
    pairs = [Pair("tôi là người", "tôi là người")] * 30 + [Pair("là vậy", "thì vậy")] + [Pair("thì thôi", "thì thôi")] * 30
    config = NoiseConfig(p_token=1.0, kind_weights={k: float(k == "lexicon") for k in KINDS})
    out, stats = generate(pairs, config, seed=0)
    assert stats["lexicon"] == 0  # "là" bị loại khỏi biến thể của "thì" → không còn gì để thay


# ---------------------------------------------------------------- v2: chặn va chạm từ thật, giới hạn số token nhiễu

from vlnorm.augment import kept_forms  # noqa: E402

# "thi" (thi cử) được gold giữ nguyên 9/10 lần → là từ thật, không phải kiểu viết nhiễu của "thì"
THI_PAIRS = [Pair("đi thi", "đi thi")] * 9 + [Pair("thi thôi", "thì thôi")] + [Pair("k biết", "không biết")] * 3


def test_kept_forms():
    kept = kept_forms(THI_PAIRS + [Pair("con mèo", "con mèo")] * 2, max_edit_rate=0.3, min_seen=3)
    assert "thi" in kept and "đi" in kept
    assert "k" not in kept and "biết" in kept  # train sửa "k" cả 3/3 lần
    assert "con" not in kept and "mèo" not in kept  # gặp dưới min_seen lần → chưa đủ bằng chứng


def _cores(text):
    from vlnorm.augment import split_core

    return [split_core(t)[1].lower() for t in text.split()]


def test_noisify_never_produces_blocked_form():
    pair = Pair("thì thôi về", "thì thôi về")
    config = NoiseConfig(p_token=1.0, kind_weights={k: float(k == "tone") for k in KINDS})
    free = {noisify_pair(pair, config, {}, ALL_RULES, random.Random(s)).original for s in range(60)}
    assert any("thi" in _cores(o) for o in free)  # không chặn thì "thì" → "thi" có xảy ra (test có ý nghĩa)
    for s in range(60):
        out = noisify_pair(pair, config, {}, ALL_RULES, random.Random(s), blocked=frozenset({"thi"}))
        assert out is None or "thi" not in _cores(out.original)


def test_noisify_max_noisy_tokens_one():
    pair = Pair("hôm nay trời đẹp quá đi chơi thôi", "hôm nay trời đẹp quá đi chơi thôi")
    config = NoiseConfig(p_token=1.0, max_noisy_tokens=1).with_kinds(["rule"])
    for s in range(20):
        out = noisify_pair(pair, config, {}, ALL_RULES, random.Random(s))
        assert sum(a != b for a, b in zip(out.original.split(), pair.original.split())) == 1


def test_generate_collision_filter():
    pairs = THI_PAIRS * 3 + [Pair("thì thôi về", "thì thôi về")] * 20
    config = NoiseConfig(p_token=1.0, kind_weights={k: float(k == "tone") for k in KINDS}, collision_max_edit_rate=0.3)
    kept = kept_forms(pairs, 0.3, config.collision_min_seen)
    out, stats = generate(pairs, config, seed=0)
    assert stats["blocked"] > 0
    clean = [p for p in out if p.normalized == "thì thôi về"]  # bỏ các cặp có lỗi thật sẵn (thi→thì, k→không)
    noisy = [c for p in clean for c, o in zip(_cores(p.original), _cores(p.normalized)) if c != o]
    assert noisy and not set(noisy) & kept


@pytest.mark.data
def test_make_synthetic_cli_v2b(tmp_path):
    import json

    from vlnorm.make_synthetic import main

    out = tmp_path / "v2b.jsonl"
    main(["--seed", "42", "--out", str(out), "--collision_max_edit_rate", "0.3", "--max_noisy_tokens", "1"])
    stats = json.loads((tmp_path / "v2b.stats.json").read_text(encoding="utf-8"))
    assert stats["collision_max_edit_rate"] == 0.3 and stats["max_noisy_tokens"] == 1
    assert stats["pairs"] >= 8000 and sum(stats[k] for k in KINDS) == stats["pairs"]  # đúng 1 token nhiễu mỗi cặp
    assert stats["blocked"] > 0
