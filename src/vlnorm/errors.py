"""Task 10: phân tích lỗi ở mức âm tiết, dùng đúng căn chỉnh của metric.

Với mỗi token gốc i: o_i = token gốc, g_i = output gold, p_i = output pred (align.token_outputs).
Token sai khi p_i != g_i, và được xếp loại tự động:
- bo_sot:      cần sửa (g_i != o_i) nhưng model giữ nguyên (p_i == o_i)
- sua_qua_tay: không cần sửa (g_i == o_i) nhưng model lại sửa
- sua_sai:     cần sửa, model có sửa, nhưng sửa ra chuỗi khác gold
Thêm hai cờ cho p_i so với g_i: chỉ khác vị trí đặt dấu thanh (hoà/hòa), chỉ khác hoa/thường.
Metric KHÔNG bỏ qua hai loại này; ở đây chỉ đếm riêng để biết bao nhiêu lỗi là do quy ước.
"""

from __future__ import annotations

import csv
import random
import unicodedata
from pathlib import Path
from typing import NamedTuple

from vlnorm.align import token_outputs, tokenize

# Dấu thanh tiếng Việt ở dạng tách (NFD): huyền, sắc, ngã, hỏi, nặng.
# Dấu của chữ (ă, â, ê, ô, ơ, ư, đ) KHÔNG nằm trong đây.
TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}

BUCKETS = ["0%", "0–10%", "10–20%", "20–30%", ">30%"]
CSV_COLUMNS = ["id", "original", "gold", "pred", "wrong_tokens", "category", "note"]


class TokenError(NamedTuple):
    sent_id: int
    index: int  # vị trí token trong câu gốc
    original: str
    gold: str
    pred: str
    kind: str  # bo_sot | sua_qua_tay | sua_sai
    tone_only: bool
    case_only: bool


def _split_tones(text: str) -> tuple[str, list[str]]:
    decomposed = unicodedata.normalize("NFD", text)
    base = "".join(c for c in decomposed if c not in TONE_MARKS)
    return base, sorted(c for c in decomposed if c in TONE_MARKS)


def tone_placement_only(a: str, b: str) -> bool:
    """a khác b chỉ vì dấu thanh đặt ở nguyên âm khác (cùng chữ, cùng dấu): "hoà"/"hòa", "thuý"/"thúy"."""
    if a == b:
        return False
    base_a, tones_a = _split_tones(a)
    base_b, tones_b = _split_tones(b)
    return base_a == base_b and tones_a == tones_b


def case_only(a: str, b: str) -> bool:
    return a != b and a.lower() == b.lower()


def classify(o: str, g: str, p: str) -> str | None:
    """Loại lỗi của một token, hoặc None nếu đúng."""
    if p == g:
        return None
    if g != o and p == o:
        return "bo_sot"
    if g == o:
        return "sua_qua_tay"
    return "sua_sai"


def token_errors(originals: list[str], golds: list[str], preds: list[str]) -> list[TokenError]:
    errors = []
    for sent_id, (o, g, p) in enumerate(zip(originals, golds, preds, strict=True)):
        for i, (oi, gi, pi) in enumerate(zip(tokenize(o), token_outputs(o, g), token_outputs(o, p))):
            kind = classify(oi, gi, pi)
            if kind is not None:
                errors.append(TokenError(sent_id, i, oi, gi, pi, kind, tone_placement_only(pi, gi), case_only(pi, gi)))
    return errors


def change_bucket(original: str, gold: str) -> str:
    """Nhóm câu theo tỉ lệ token gốc cần sửa (cận trên tính vào nhóm dưới: đúng 10% → "0–10%")."""
    outputs = token_outputs(original, gold)
    if not outputs:
        return "0%"
    ratio = sum(g != o for o, g in zip(tokenize(original), outputs)) / len(outputs)
    if ratio == 0:
        return "0%"
    for upper, name in ((0.10, "0–10%"), (0.20, "10–20%"), (0.30, "20–30%")):
        if ratio <= upper + 1e-9:
            return name
    return ">30%"


def _describe(err: TokenError) -> str:
    gold = err.gold if err.gold else "∅"  # ∅ = token bị gộp/xóa
    pred = err.pred if err.pred else "∅"
    return f"{err.original} → {gold} (pred: {pred})"


def sample_error_rows(
    originals: list[str], golds: list[str], preds: list[str], n: int, seed: int
) -> list[dict]:
    """Lấy ngẫu nhiên (cố định theo seed) tối đa n câu có ít nhất 1 token sai, sắp theo id.
    Cột category và note để trống cho người gán nhãn."""
    by_sentence: dict[int, list[TokenError]] = {}
    for err in token_errors(originals, golds, preds):
        by_sentence.setdefault(err.sent_id, []).append(err)
    ids = sorted(by_sentence)
    chosen = sorted(random.Random(seed).sample(ids, min(n, len(ids))))
    return [
        {
            "id": i,
            "original": originals[i],
            "gold": golds[i],
            "pred": preds[i],
            "wrong_tokens": " || ".join(_describe(e) for e in by_sentence[i]),
            "category": "",
            "note": "",
        }
        for i in chosen
    ]


def write_error_csv(path: Path, rows: list[dict]) -> None:
    """utf-8-sig (có BOM) để Excel / Google Sheets mở đúng tiếng Việt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
