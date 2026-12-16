"""Prompt cho LLM, định dạng 'danh sách sửa', hậu xử lý output."""

from __future__ import annotations

from vlnorm.align import token_outputs, tokenize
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
OUTPUT_FORMATS = ("sentence", "edits")
# Tham số thêm cho tokenizer.apply_chat_template, dùng chung lúc train và lúc sinh. Template Qwen3.5 từ 4B trở lên
# mặc định BẬT thinking (prompt kết thúc bằng "<think>\n" → model viết cả đoạn suy nghĩ); 0.8B/2B và Gemma 4
# mặc định tắt. Tắt hẳn → prompt có sẵn khối think rỗng, model chỉ trả lời câu. Template không dùng biến này
# (Qwen2.5) thì bỏ qua → prompt không đổi.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def _check_format(output_format: str) -> None:
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"output_format phải là một trong {OUTPUT_FORMATS}, nhận {output_format!r}")


def build_messages(original: str, glossary: str | None = None, output_format: str = "sentence") -> list[dict]:
    """[system, user]. Ô "Từ điển" luôn có mặt để giai đoạn B/C dùng lại cùng format."""
    _check_format(output_format)
    system = SYSTEM_PROMPT if output_format == "sentence" else f"{SYSTEM_PROMPT} {EDITS_INSTRUCTION}"
    user = f"Từ điển: {glossary or '(không có)'}\nCâu: {original}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_conversation(original: str, shots: list[dict], output_format: str) -> list[dict]:
    system, user = build_messages(original, output_format=output_format)
    return [system, *shots, user]


def max_new_tokens(longest: int, output_format: str) -> int:
    """Số token tối đa được sinh, theo số subword của câu gốc dài nhất trong batch.
    sentence: output thường dài ≈ input → cho dư gấp đôi (ngân sách của mọi run cũ, giữ nguyên).
    edits: câu gần như token nào cũng sửa thì "k → không | bt → biết" dài hơn cả câu chuẩn → gấp ba
    (gấp đôi cắt cụt 2 câu train và 1 câu dev). Sinh dừng ở token kết thúc, nên ngân sách lớn không làm chậm."""
    return (3 if output_format == "edits" else 2) * longest + 16


def format_edits(original: str, normalized: str) -> str:
    """"z anh mua dthoai" + "vậy anh mua điện thoại" → "z → vậy | dthoai → điện thoại"."""
    src, out = tokenize(original), token_outputs(original, normalized)
    items: list[str] = []
    i = 0
    while i < len(src):
        j = i + 1
        if out[i]:  # gộp các token sau nhận "" vào cùng đoạn (thay thế n-1)
            while j < len(src) and out[j] == "":
                j += 1
        left = " ".join(src[i:j])
        if out[i] != left:
            items.append(f"{left}{EDIT_ARROW}{out[i]}".rstrip())
        i = j
    return EDIT_SEP.join(items) if items else NO_EDITS


def apply_edits(original: str, edits: str) -> str:
    """Áp các mục sửa từ trái sang phải; mỗi mục tìm đoạn token khớp tiếp theo tính từ con trỏ.
    Mục sai cú pháp hoặc không khớp thì bỏ qua.
    """
    tokens = tokenize(original)
    if edits.strip() == NO_EDITS:
        return " ".join(tokens)
    cursor = 0
    for item in edits.split(EDIT_SEP.strip()):
        if EDIT_ARROW.strip() not in item:
            continue
        left, right = (part.strip() for part in item.split(EDIT_ARROW.strip(), 1))
        left_toks, right_toks = tokenize(left), tokenize(right)
        if not left_toks:
            continue
        for k in range(cursor, len(tokens) - len(left_toks) + 1):
            if tokens[k : k + len(left_toks)] == left_toks:
                tokens[k : k + len(left_toks)] = right_toks
                cursor = k + len(right_toks)
                break
    return " ".join(tokens)


def build_sft_example(pair: Pair, output_format: str = "sentence", glossary: str | None = None) -> dict:
    """{"messages": [system, user, assistant]} để train SFT. `glossary`: nội dung ô "Từ điển" (giai đoạn B)."""
    answer = pair.normalized if output_format == "sentence" else format_edits(pair.original, pair.normalized)
    messages = build_messages(pair.original, glossary=glossary, output_format=output_format)
    return {"messages": messages + [{"role": "assistant", "content": answer}]}


def postprocess(original: str, raw: str, output_format: str = "sentence", max_ratio: float = 1.5) -> str:
    """Làm sạch output thô của LLM; trả về `original` nếu output rỗng hoặc dài/ngắn bất thường.
    Đặt max_ratio=float("inf") để tắt fallback.
    """
    _check_format(output_format)
    line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    for prefix in STRIP_PREFIXES:
        if line.startswith(prefix):
            line = line[len(prefix) :].strip()
            break
    if output_format == "edits":
        line = apply_edits(original, line) if line else ""
    n_orig, n_out = len(tokenize(original)), len(tokenize(line))
    if n_out == 0 or n_out > n_orig * max_ratio or n_out < n_orig / max_ratio:
        return " ".join(tokenize(original))
    return " ".join(tokenize(line))
