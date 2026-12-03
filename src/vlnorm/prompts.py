"""Prompt cho LLM, định dạng 'danh sách sửa', hậu xử lý. ── PHẦN BẠN VIẾT (Task 4) ──

Kiểm tra: pytest tests/test_prompts.py -v
"""

from __future__ import annotations

from vlnorm.data import Pair

SYSTEM_PROMPT = (
    "Bạn là công cụ chuẩn hóa bình luận mạng xã hội tiếng Việt. "
    "Chỉ sửa từ viết tắt, teencode, sai chính tả và thiếu dấu. "
    "Giữ nguyên mọi từ khác, giữ nguyên dấu câu và chữ hoa."
)
EDITS_INSTRUCTION = (
    "Chỉ liệt kê các chỗ sửa theo dạng: gốc → chuẩn, các mục ngăn cách bằng dấu |. "
    "Nếu không cần sửa, trả lời: (không sửa)"
)
NO_EDITS = "(không sửa)"
EDIT_ARROW = " → "
EDIT_SEP = " | "  # không dùng ";" vì dữ liệu có emoticon như ";))))"
STRIP_PREFIXES = ("Câu chuẩn hóa:", "Câu:", "Output:")


def build_messages(original: str, glossary: str | None = None, output_format: str = "sentence") -> list[dict]:
    """[system, user]. User = f"Từ điển: {glossary or '(không có)'}\\nCâu: {original}".
    output_format == "edits" → system prompt nối thêm " " + EDITS_INSTRUCTION.
    """
    raise NotImplementedError("Task 4: bạn viết hàm này")


def format_edits(original: str, normalized: str) -> str:
    """Ví dụ: "z anh mua dthoai" + "vậy anh mua điện thoại" → "z → vậy | dthoai → điện thoại".
    Không có thay đổi → NO_EDITS. Gợi ý: dùng align.token_outputs.
    """
    raise NotImplementedError("Task 4: bạn viết hàm này")


def apply_edits(original: str, edits: str) -> str:
    """Áp các mục sửa từ trái sang phải; mỗi mục tìm token khớp tiếp theo tính từ con trỏ. Bỏ qua mục không khớp."""
    raise NotImplementedError("Task 4: bạn viết hàm này")


def build_sft_example(pair: Pair, output_format: str = "sentence") -> dict:
    """{"messages": [system, user, assistant]}; assistant = câu chuẩn hoặc format_edits(...)."""
    raise NotImplementedError("Task 4: bạn viết hàm này")


def postprocess(original: str, raw: str, output_format: str = "sentence", max_ratio: float = 1.5) -> str:
    """Dòng không rỗng đầu tiên → bỏ STRIP_PREFIXES → (edits: apply_edits) →
    fallback về `original` nếu rỗng hoặc số token ngoài [len/max_ratio, len*max_ratio].
    """
    raise NotImplementedError("Task 4: bạn viết hàm này")
