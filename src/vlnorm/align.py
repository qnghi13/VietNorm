"""Căn chỉnh token giữa câu gốc và câu đích (gold hoặc prediction).

Dùng chung cho metric (Task 3), định dạng danh sách sửa (Task 4) và error analysis.
"""

from __future__ import annotations

import difflib
import unicodedata


def tokenize(text: str) -> list[str]:
    """Chuẩn hóa Unicode NFC rồi tách theo khoảng trắng.

    NFC gộp chữ + dấu thành một ký tự ("ô" + dấu sắc → "ố"), để "không" gõ kiểu tổ hợp
    và kiểu tách dấu được coi là cùng một chuỗi.
    """
    return unicodedata.normalize("NFC", text).split()


def token_outputs(original: str, target: str) -> list[str]:
    """Mỗi token của `original` nhận chuỗi nào trong `target`.

    Luôn trả về list dài đúng bằng len(tokenize(original)).
    - 1-1:  "k"      -> "không"
    - 1-n:  "dthoai" -> "điện thoại"   (một phần tử chứa dấu cách)
    - n-1:  token gốc đầu tiên nhận cả chuỗi, các token sau nhận ""
    - chèn: nối vào token gốc ĐỨNG TRƯỚC (hoặc token đầu tiên nếu chèn ở đầu câu)
    """
    src, tgt = tokenize(original), tokenize(target)
    out: list[str] = [""] * len(src)
    insertions: list[tuple[int, str]] = []

    matcher = difflib.SequenceMatcher(a=src, b=tgt, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out[i1:i2] = src[i1:i2]
        elif tag == "replace":
            if i2 - i1 == j2 - j1:  # cùng độ dài: ghép từng cặp 1-1
                out[i1:i2] = tgt[j1:j2]
            else:  # 1-n hoặc n-1: dồn cả đoạn đích vào token gốc đầu tiên
                out[i1] = " ".join(tgt[j1:j2])
        elif tag == "insert":  # xử lý sau, khi mọi token đã có giá trị
            insertions.append((i1, " ".join(tgt[j1:j2])))
        # "delete": các token gốc giữ "" (đã khởi tạo sẵn)

    for i1, text in insertions:
        if not out:  # câu gốc rỗng: không có token nào để gắn vào
            break
        if i1 == 0:
            out[0] = f"{text} {out[0]}".strip()
        else:
            out[i1 - 1] = f"{out[i1 - 1]} {text}".strip()
    return out
