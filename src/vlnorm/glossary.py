"""Từ điển ngành (giai đoạn B): đọc `domains/*.yaml`, tìm các mục có viết tắt xuất hiện trong câu, viết thành nội dung
ô "Từ điển:" của prompt. Không import torch: Space demo (chế độ Kinh doanh) và `da_eval` cùng dùng module này, nên
prompt trên Space giống hệt prompt lúc chấm.
"""

from __future__ import annotations

import re
from pathlib import Path

from vlnorm.align import tokenize

MEANING_SEP = " / "
ENTRY_SEP = "; "
_EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
_LETTERS_DIGITS = re.compile(r"([^\W\d_]+)(\d*)")


def load_glossary(path: str | Path) -> dict[str, list[str]]:
    """domains/*.yaml → {viết tắt chữ thường: [nghĩa, ...]} (nghĩa hay gặp nhất đứng trước)."""
    import unicodedata

    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    nfc = lambda s: unicodedata.normalize("NFC", str(s))  # noqa: E731
    return {nfc(k).lower(): [nfc(m) for m in v] for k, v in raw.items()}


def candidate_keys(token: str) -> list[str]:
    """Các khóa từ điển có thể ứng với một token, cụ thể trước: "T5/2025," → ["t5/2025", "t5", "t"];
    "dt?" → ["dt"]; "th7" → ["th7", "th"]. Phần số không bao giờ bị đổi, chỉ dùng để tìm khóa."""
    t = _EDGE_PUNCT.sub("", token.lower())
    keys = [t] if t else []
    m = _LETTERS_DIGITS.match(t)
    if m:
        letters, digits = m.groups()
        if digits and digits[0] in "0123456789":
            keys.append(letters + digits[0])  # t5/2025 → t5 (khóa t2..t7)
        keys.append(letters)
    return list(dict.fromkeys(keys))


def token_key(token: str, glossary: dict[str, list[str]]) -> str | None:
    """Khóa từ điển cụ thể nhất khớp với token, hoặc None."""
    return next((k for k in candidate_keys(token) if k in glossary), None)


def match_glossary(sentence: str, glossary: dict[str, list[str]]) -> dict[str, list[str]]:
    """Các mục từ điển xuất hiện trong câu, theo thứ tự xuất hiện lần đầu."""
    found: dict[str, list[str]] = {}
    for tok in tokenize(sentence):
        k = token_key(tok, glossary)
        if k is not None and k not in found:
            found[k] = glossary[k]
    return found


def format_glossary(entries: dict[str, list[str]]) -> str | None:
    """{"dt": ["doanh thu", "điện thoại"], "ck": ["chuyển khoản"]} → "dt = doanh thu / điện thoại; ck = chuyển khoản".
    Không có mục nào → None (build_messages điền "(không có)", đúng như lúc train)."""
    if not entries:
        return None
    return ENTRY_SEP.join(f"{k} = {MEANING_SEP.join(v)}" for k, v in entries.items())
