"""Test cho Task 3 (bạn viết src/vlnorm/metrics.py)."""

import pytest

from vlnorm.metrics import bootstrap_err, focus_accuracy, score


def test_perfect():
    s = score(["k biết"], ["không biết"], ["không biết"])
    assert (s.accuracy, s.lai_accuracy, s.err, s.precision, s.recall) == (1.0, 0.5, 1.0, 1.0, 1.0)
    assert s.n_tokens == 2


def test_leave_as_is_is_zero():
    s = score(["k biết"], ["không biết"], ["k biết"])
    assert s.err == 0.0 and s.precision == 0.0 and s.recall == 0.0


def test_partial_one_to_many():
    s = score(["z anh mua dthoai"], ["vậy anh mua điện thoại"], ["vậy anh mua điện"])
    assert s.accuracy == 0.75 and s.err == pytest.approx(0.5)
    assert s.precision == 0.5 and s.recall == 0.5


def test_negative_err():
    s = score(["k anh ơi"], ["không anh ơi"], ["k em ơi"])
    assert s.err == pytest.approx(-1.0)


def test_lai_perfect_gives_zero_err():
    assert score(["a b"], ["a b"], ["a b"]).err == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score(["a"], ["a", "b"], ["a"])


def test_llm_adds_words_still_scored():
    s = score(["k biết"], ["không biết"], ["tôi không biết đâu"])
    assert s.n_tokens == 2 and s.accuracy < 1.0


def test_bootstrap_ci_contains_point_and_is_deterministic():
    o, g, p = ["k biết", "ko đi"] * 20, ["không biết", "không đi"] * 20, ["không biết", "ko đi"] * 20
    lo, hi = bootstrap_err(o, g, p, n=200, seed=0)
    assert lo <= score(o, g, p).err <= hi
    assert (lo, hi) == bootstrap_err(o, g, p, n=200, seed=0)


def test_focus_accuracy():
    acc, n = focus_accuracy(
        ["dt k biết", "mua dt"],
        ["doanh thu không biết", "mua điện thoại"],
        ["doanh thu không biết", "mua doanh thu"],
        focus={"dt"},
    )
    assert (acc, n) == (0.5, 2)


def test_focus_accuracy_empty():
    assert focus_accuracy(["a b"], ["a b"], ["a b"], focus={"dt"}) == (0.0, 0)
