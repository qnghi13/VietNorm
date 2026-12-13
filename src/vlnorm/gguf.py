"""Chạy model đã chuyển sang GGUF bằng llama.cpp (`llama-server`) và chấm cùng evaluator với mọi model khác.

Dùng để chọn model cho demo CPU (HF Spaces miễn phí, 2 vCPU). Thiết kế:
docs/superpowers/specs/2026-12-13-gguf-cpu-benchmark-design.md

Hai điều quyết định kết quả có so được với hàng HF hay không:
- **Prompt gửi dưới dạng token id** dựng bằng tokenizer HF gốc + chat template (đúng đường `infer_llm.generate_batch`),
  không gửi chuỗi để llama.cpp tự áp template nhúng trong GGUF. Như vậy prompt giống hệt lúc train (kể cả
  `enable_thinking=False` và `<bos>` mà template Gemma đã có sẵn), không phụ thuộc cách llama.cpp đọc template.
- **Greedy thật**: llama.cpp mặc định `temperature=0.8` và `repeat_penalty=1.1`. Phạt lặp làm model ngại chép token
  của câu gốc (chuẩn hóa chép lại ~84% token) — cùng lý do `hf_utils.GREEDY_KWARGS` tắt `repetition_penalty`.
"""

from __future__ import annotations

from dataclasses import dataclass

from vlnorm.infer_llm import build_conversation, max_new_tokens
from vlnorm.prompts import CHAT_TEMPLATE_KWARGS

GREEDY_PAYLOAD = {
    "temperature": 0,
    "top_k": 1,
    "repeat_penalty": 1.0,
    "repeat_last_n": 0,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "cache_prompt": False,  # không dùng lại prefix của câu trước → đo đủ thời gian đọc prompt
    "seed": 0,
}
# Thẻ chat (Qwen, Gemma cũ, Gemma 4): xuất hiện trong output nghĩa là model sinh tràn sang lượt sau.
MARKERS = ("<|im_start|>", "<|im_end|>", "<start_of_turn>", "<end_of_turn>", "<turn|>", "<|turn>")


@dataclass
class Completion:
    text: str
    stop_type: str  # "eos" (dừng ở token kết thúc), "limit" (chạm n_predict), ...
    prompt_n: int  # số token prompt server đã xử lý
    prompt_ms: float  # thời gian đọc prompt (prefill)
    predicted_n: int  # số token sinh ra
    predicted_ms: float  # thời gian sinh (decode)
    wall_s: float  # thời gian người dùng chờ (đo phía client, gồm cả HTTP)


def prompt_ids(tokenizer, original: str, output_format: str) -> list[int]:
    """Token id của prompt zero-shot, dựng y như infer_llm.generate_batch (chat template rồi tokenize không thêm
    token đặc biệt, vì template đã có sẵn)."""
    text = tokenizer.apply_chat_template(
        build_conversation(original, [], output_format), tokenize=False, add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS,
    )
    return tokenizer(text, add_special_tokens=False).input_ids


def n_predict(tokenizer, original: str, output_format: str) -> int:
    """Ngân sách sinh giống hàng HF: theo số subword (tokenizer HF) của câu gốc."""
    return max_new_tokens(len(tokenizer(original, add_special_tokens=False).input_ids), output_format)


def completion_payload(ids: list[int], n_predict: int) -> dict:
    """Body của POST /completion."""
    return {"prompt": ids, "n_predict": n_predict, **GREEDY_PAYLOAD}


def parse_completion(resp: dict, wall_s: float) -> Completion:
    t = resp["timings"]
    return Completion(
        text=resp["content"].strip(),
        stop_type=resp.get("stop_type", ""),
        prompt_n=t["prompt_n"],
        prompt_ms=t["prompt_ms"],
        predicted_n=t["predicted_n"],
        predicted_ms=t["predicted_ms"],
        wall_s=wall_s,
    )
