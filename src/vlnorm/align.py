"""Căn chỉnh token giữa câu gốc và câu đích. ── PHẦN BẠN VIẾT (Task 2) ──

Kiểm tra: pytest tests/test_align.py -v
"""

from __future__ import annotations


def tokenize(text: str) -> list[str]:
    """Chuẩn hóa Unicode NFC rồi tách theo khoảng trắng.

    Gợi ý: unicodedata.normalize
    """
    raise NotImplementedError("Task 2: bạn viết hàm này")


def token_outputs(original: str, target: str) -> list[str]:
    """Mỗi token của `original` nhận chuỗi nào trong `target`.

    Luôn trả về list dài đúng bằng len(tokenize(original)).
    - 1-1:  "k"      -> "không"
    - 1-n:  "dthoai" -> "điện thoại"   (một phần tử chứa dấu cách)
    - n-1:  token gốc đầu tiên nhận cả chuỗi, các token sau nhận ""
    - chèn: nối vào token gốc ĐỨNG TRƯỚC (hoặc token đầu tiên nếu chèn ở đầu câu)

    Gợi ý: difflib.SequenceMatcher(a=..., b=..., autojunk=False).get_opcodes()
    Thuật toán chi tiết: docs/superpowers/plans/2026-12-03-vilexnorm-phase-a.md, Task 2, Bước 3.
    """
    raise NotImplementedError("Task 2: bạn viết hàm này")
