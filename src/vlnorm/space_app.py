"""Demo trên HF Space Gradio + ZeroGPU: Gemma-4-E2B 4-bit + LoRA (đúng cấu hình đã chấm dev, ERR 0.786).

Thiết kế: docs/superpowers/specs/2026-12-14-zerogpu-space-design.md. Trang `demo/static` nằm trong một `gr.HTML`; JS
gửi câu qua SỰ KIỆN Gradio (`trigger("submit")`), không qua `server_functions`: chỉ request xếp hàng sự kiện mới mang
header `X-IP-Token` của người xem, thiếu nó thì ZeroGPU tính mọi lượt vào một quota chung cho cả Space.

Giao thức (giá trị của `gr.HTML`): vào `{"id": n, "text": "…"}`; ra `{"id": n, "result": {…}}` hoặc
`{"id": n, "error": "empty" | "too_long" | "quota" | "model_error"}`.

Phần đầu file không import torch / gradio / spaces (test chạy không cần GPU); phần nạp model và Gradio import muộn.
Không ghi log nội dung câu nhập.
"""

import json
import logging
import os
import time
from typing import Callable

from vlnorm.demo_app import InputError, build_result, clean_input
from vlnorm.prompts import postprocess

FORMAT = "sentence"
log = logging.getLogger("vlnorm.space")

# Cách ZeroGPU báo hết lượt / hết quota (thư viện `spaces`): tên lớp lỗi hoặc câu thông báo
_QUOTA_CLASSES = ("ZeroGPUQuotaExceeded", "ZeroGPUIllegalDuration", "ZeroGPUPendingCreditsExceeded")
_QUOTA_WORDS = ("quota", "runs limit", "gpu limit", "requested gpu duration", "zerogpu credits")


def gpu_seconds(text: str) -> int:
    """Số giây xin GPU cho một câu. ZeroGPU kiểm tra quota theo thời gian XIN (nhân hệ số loại GPU: 20 s → 30 s),
    không theo thời gian chạy thật, nên xin sát theo độ dài câu: đo trên Space, câu 170 ký tự xin 9 s, sinh mất 5.7 s."""
    base = float(os.environ.get("DUR_BASE", "4"))
    per_char = float(os.environ.get("DUR_PER_CHAR", "0.03"))
    return max(1, round(base + per_char * len(text)))


def error_code(exc: BaseException) -> str:
    """"quota" nếu là lỗi hết lượt / hết quota của ZeroGPU (kể cả khi bị bọc thành gr.Error), còn lại "model_error"."""
    if type(exc).__name__ in _QUOTA_CLASSES:
        return "quota"
    message = str(exc).lower()
    return "quota" if any(w in message for w in _QUOTA_WORDS) else "model_error"


def handle(value: str, generate: Callable[[str], str]) -> str:
    """Xử lý một sự kiện từ trang. generate(câu đã làm sạch) -> output thô của model (chạy trên GPU)."""
    try:
        req = json.loads(value or "")
        req_id, text = req.get("id"), req.get("text", "")
        if not isinstance(text, str):
            raise ValueError
    except (ValueError, AttributeError):
        return json.dumps({"id": None, "error": "empty"})
    try:
        original = clean_input(text)
    except InputError as e:
        return json.dumps({"id": req_id, "error": str(e)})
    t0 = time.perf_counter()
    try:
        raw = generate(original)
    except Exception as e:  # noqa: BLE001 — mọi lỗi thành mã lỗi cho trang; chi tiết chỉ ở log (không có câu nhập)
        code = error_code(e)
        log.warning("generate lỗi: %s (%s)", code, type(e).__name__)
        return json.dumps({"id": req_id, "error": code})
    seconds = time.perf_counter() - t0
    log.info("xong sau %.2f s (%d ký tự)", seconds, len(original))
    return json.dumps({"id": req_id, "result": build_result(original, postprocess(original, raw, FORMAT), seconds)},
                      ensure_ascii=False)
