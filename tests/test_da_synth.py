import random

from vlnorm.da_synth import (
    CleanFilter,
    abbreviate,
    make_s1,
    make_s2,
    near_duplicate,
    reverse_glossary,
    strip_all,
    word_bag,
)
from vlnorm.data import Pair

GLOSSARY = {"dthu": ["doanh thu"], "dt": ["doanh thu", "điện thoại"], "th": ["tháng", "thứ"], "bn": ["bao nhiêu"]}


def test_strip_all():
    assert strip_all("Đơn hàng tháng 7 được bao nhiêu?") == "Don hang thang 7 duoc bao nhieu?"


def test_reverse_glossary():
    rev = reverse_glossary(GLOSSARY)
    assert sorted(rev[("doanh", "thu")]) == ["dt", "dthu"] and rev[("tháng",)] == ["th"]


class AlwaysRng(random.Random):
    """random() luôn 0 → mọi chỗ đều bị thay và viết tắt luôn dính vào số."""

    def random(self):
        return 0.0


def test_abbreviate_keeps_case_punct_and_attaches_numbers():
    out, n = abbreviate("Doanh thu tháng 7/2026 được bao nhiêu?", reverse_glossary(GLOSSARY), AlwaysRng(0))
    assert n == 3
    first, rest = out.split(" ", 1)
    assert first in {"Dthu", "Dt"} and rest == "th7/2026 được bn?"


def test_abbreviate_p0_is_identity():
    s = "Doanh thu tháng 7 bao nhiêu?"
    assert abbreviate(s, reverse_glossary(GLOSSARY), random.Random(0), p=0.0) == (s, 0)


def test_clean_filter():
    train = [Pair("đc k", "được không")] * 3 + [Pair("bán được hàng không", "bán được hàng không")] * 3
    f = CleanFilter(train, rulebook="doanh thu đơn", glossary=GLOSSARY)
    assert f("Bán được hàng không")
    assert f("Doanh thu bán được 7/2026")         # doanh, thu: rulebook; số được bỏ qua
    assert not f("Ban duoc hang khong")            # không dấu
    assert not f("bán đc hàng không")              # đc: train sửa 3/3 lần
    assert not f("Th7/2026 bán được hàng không")   # th: khóa từ điển
    assert not f("bán được sốp")                   # sốp: không có trong train/rulebook


def test_near_duplicate_ignores_diacritics():
    assert near_duplicate(word_bag("doanh thu thang 7"), [word_bag("Doanh thu tháng 7")], 0.9)
    assert not near_duplicate(word_bag("khách nào mua nhiều"), [word_bag("doanh thu tháng 7")], 0.5)


def test_make_s1_strips_original_keeps_target():
    train = [Pair("hôm nay đc k", "hôm nay được không"), Pair("ok", "ok")]
    rows = make_s1(train, 5, random.Random(0))
    assert rows == [{"original": "hom nay dc k", "normalized": "hôm nay được không", "glossary": None, "source": "s1"}]


def test_make_s2_targets_are_clean_and_glossary_matches():
    class IdNoiser:  # teencode giả: thêm "z" cuối câu
        def __call__(self, s, rng):
            return s + " z"

    rows, stats = make_s2(["Doanh thu tháng 7 bao nhiêu?"], GLOSSARY, IdNoiser(), random.Random(0), variants=4)
    assert rows[0] == {"original": "Doanh thu tháng 7 bao nhiêu?", "normalized": "Doanh thu tháng 7 bao nhiêu?",
                       "source": "s2_keep", "glossary": None}
    assert 1 < len(rows) <= 5 and len({r["original"] for r in rows}) == len(rows)
    assert all(r["normalized"] == "Doanh thu tháng 7 bao nhiêu?" for r in rows)
    for r in rows[1:]:
        assert r["source"] in {"s2_strip", "s2_teencode"}
        if any(k in r["original"].lower().split() for k in ("dthu", "dt", "bn")):
            assert r["glossary"] is not None
