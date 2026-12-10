"""Metric ERR / Precision / Recall ở mức âm tiết.

Định nghĩa (với mỗi token gốc i):  o_i = token gốc, g_i = output gold, p_i = output pred
(g_i, p_i lấy từ align.token_outputs)
- đúng:         p_i == g_i               → accuracy
- LAI đúng:     g_i == o_i               → lai_accuracy
- cần sửa:      g_i != o_i
- model đã sửa: p_i != o_i
- TP:           cần sửa VÀ đã sửa VÀ p_i == g_i
- precision = TP / số token đã sửa (0.0 nếu = 0);  recall = TP / số token cần sửa (0.0 nếu = 0)
- ERR = (accuracy - lai_accuracy) / (1 - lai_accuracy);  = 0.0 nếu lai_accuracy == 1
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator, NamedTuple

from vlnorm.align import token_outputs, tokenize


@dataclass
class Scores:
    accuracy: float
    lai_accuracy: float
    err: float
    precision: float
    recall: float
    n_tokens: int


class _Counts(NamedTuple):
    """Các bộ đếm của MỘT câu. Cộng các câu lại là ra số liệu của cả tập."""

    tokens: int
    correct: int
    lai_correct: int
    changed: int
    need: int
    tp: int


def _aligned(originals: list[str], golds: list[str], preds: list[str]) -> Iterator[list[tuple[str, str, str]]]:
    """Mỗi câu → list (o_i, g_i, p_i)."""
    if not (len(originals) == len(golds) == len(preds)):
        raise ValueError(f"Độ dài khác nhau: originals={len(originals)}, golds={len(golds)}, preds={len(preds)}")
    for o, g, p in zip(originals, golds, preds):
        yield list(zip(tokenize(o), token_outputs(o, g), token_outputs(o, p)))


def _sentence_counts(originals: list[str], golds: list[str], preds: list[str]) -> list[_Counts]:
    counts = []
    for triples in _aligned(originals, golds, preds):
        counts.append(
            _Counts(
                tokens=len(triples),
                correct=sum(p == g for _, g, p in triples),
                lai_correct=sum(g == o for o, g, _ in triples),
                changed=sum(p != o for o, _, p in triples),
                need=sum(g != o for o, g, _ in triples),
                tp=sum(g != o and p != o and p == g for o, g, p in triples),
            )
        )
    return counts


def _scores_from_counts(counts: list[_Counts]) -> Scores:
    total = _Counts(*(sum(c[i] for c in counts) for i in range(len(_Counts._fields))))
    if total.tokens == 0:
        raise ValueError("Không có token nào để chấm")
    acc = total.correct / total.tokens
    lai = total.lai_correct / total.tokens
    return Scores(
        accuracy=acc,
        lai_accuracy=lai,
        err=0.0 if lai == 1 else (acc - lai) / (1 - lai),
        precision=total.tp / total.changed if total.changed else 0.0,
        recall=total.tp / total.need if total.need else 0.0,
        n_tokens=total.tokens,
    )


def score(originals: list[str], golds: list[str], preds: list[str]) -> Scores:
    """Chấm toàn bộ tập (gộp token của mọi câu). ValueError nếu 3 list khác độ dài."""
    return _scores_from_counts(_sentence_counts(originals, golds, preds))


def bootstrap_err(
    originals: list[str], golds: list[str], preds: list[str], n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """Khoảng tin cậy 95% của ERR: lấy mẫu lại CÂU (có hoàn lại) n lần, lấy phân vị 2.5% và 97.5%."""
    counts = _sentence_counts(originals, golds, preds)  # căn chỉnh 1 lần, mỗi vòng chỉ cộng số
    rng = random.Random(seed)
    errs = sorted(_scores_from_counts(rng.choices(counts, k=len(counts))).err for _ in range(n))
    return errs[int(0.025 * (n - 1))], errs[int(0.975 * (n - 1))]


def paired_bootstrap(
    originals: list[str], golds: list[str], preds_a: list[str], preds_b: list[str], n: int = 2000, seed: int = 0
) -> dict[str, float]:
    """So hai model trên CÙNG các câu: mỗi vòng lấy mẫu lại một bộ chỉ số câu, dùng chung cho a và b, tính
    ERR_a − ERR_b. Ghép cặp như vậy loại được độ khó riêng của từng câu, nên khoảng tin cậy hẹp hơn nhiều so
    với so hai khoảng tin cậy riêng lẻ.
    Trả về: diff (ERR_a − ERR_b trên toàn tập), lo/hi (CI 95%), p_le_0 (tỉ lệ vòng có hiệu ≤ 0)."""
    counts_a = _sentence_counts(originals, golds, preds_a)
    counts_b = _sentence_counts(originals, golds, preds_b)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        idx = rng.choices(range(len(counts_a)), k=len(counts_a))
        diffs.append(_scores_from_counts([counts_a[i] for i in idx]).err
                     - _scores_from_counts([counts_b[i] for i in idx]).err)
    diffs.sort()
    return {
        "diff": _scores_from_counts(counts_a).err - _scores_from_counts(counts_b).err,
        "lo": diffs[int(0.025 * (n - 1))],
        "hi": diffs[int(0.975 * (n - 1))],
        "p_le_0": sum(d <= 0 for d in diffs) / n,
    }


def focus_accuracy(
    originals: list[str], golds: list[str], preds: list[str], focus: set[str]
) -> tuple[float, int]:
    """Accuracy chỉ trên các token gốc nằm trong `focus`. Trả về (accuracy, số token) hoặc (0.0, 0)."""
    hits = [p == g for triples in _aligned(originals, golds, preds) for o, g, p in triples if o in focus]
    return (sum(hits) / len(hits), len(hits)) if hits else (0.0, 0)
