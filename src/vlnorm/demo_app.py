"""Backend của demo HF Space: chuẩn hóa một câu bằng model GGUF chạy trong `llama-server` cùng container.

Thiết kế: docs/superpowers/specs/2026-12-14-hf-space-demo-design.md. Prompt dựng y như lúc chấm dev (`vlnorm.serving`:
id token HF + chat template, greedy), có thêm cache prompt: phần system prompt + khung chat giống nhau ở mọi câu nên
server giữ sẵn KV và chỉ đọc phần câu của người dùng (cần `--swa-full` với Gemma 4).

Không import torch (image Space không cài) và không ghi log nội dung câu nhập.

Chạy: `python -m vlnorm.demo_app` với env MODEL_PATH, TOKENIZER_DIR, LLAMA_SERVER, STATIC_DIR, PORT (7860), THREADS (2).
"""

# không dùng `from __future__ import annotations`: FastAPI cần kiểu thật của NormalizeRequest (khai báo trong create_app)
import atexit
import difflib
import logging
import os
import threading
import unicodedata
from pathlib import Path
from typing import Callable

from vlnorm.align import tokenize
from vlnorm.prompts import postprocess
from vlnorm.serving import LlamaServer, n_predict, prompt_ids

MAX_CHARS = 300  # câu dev dài nhất 365 ký tự, 99% dưới 213; dài hơn thì chờ quá lâu trên CPU 2 nhân
FORMAT = "sentence"
log = logging.getLogger("vlnorm.demo")


class InputError(ValueError):
    """Câu nhập rỗng hoặc quá dài."""


def clean_input(text: str) -> str:
    """NFC (dữ liệu train là NFC; vài bàn phím gõ ra NFD) rồi bỏ khoảng trắng hai đầu; kiểm tra độ dài."""
    original = unicodedata.normalize("NFC", text).strip()
    if not original:
        raise InputError("empty")
    if len(original) > MAX_CHARS:
        raise InputError("too_long")
    return original


def _skeleton(s: str) -> str:
    """Bỏ dấu, chữ thường: "điện" → "dien" (để so âm tiết viết tắt với âm tiết chuẩn)."""
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if not unicodedata.combining(c))


def _split_block(src: list[str], tgt: list[str]) -> list[str]:
    """Chia đoạn đích (m âm tiết) cho n âm tiết gốc thành n nhóm liền nhau (có thể rỗng), tối đa tổng độ giống."""
    n, m = len(src), len(tgt)
    sim = lambda a, b: difflib.SequenceMatcher(a=_skeleton(a), b=_skeleton(b), autojunk=False).ratio()  # noqa: E731
    best = {(0, 0): (0.0, [])}  # (i âm tiết gốc đã chia, j âm tiết đích đã dùng) → (điểm, các nhóm)
    for i in range(n):
        for j in range(m + 1):
            if (i, j) not in best:
                continue
            score, groups = best[(i, j)]
            for k in range(j, m + 1) if i < n - 1 else [m]:  # âm tiết gốc cuối nhận phần còn lại
                g = " ".join(tgt[j:k])
                cand = (score + (sim(src[i], g) if g else 0.0), [*groups, g])
                if (i + 1, k) not in best or cand[0] > best[(i + 1, k)][0]:
                    best[(i + 1, k)] = cand
    return best[(n, m)][1]


def display_tokens(original: str, normalized: str) -> list[str]:
    """Như `align.token_outputs` (cùng opcode difflib, cùng quy ước 1-1, 1-n, n-1, chèn) nhưng đoạn thay n→m với
    n ≥ 2, m ≥ 2 được chia theo độ giống từng âm tiết thay vì dồn vào âm tiết đầu: "dthoai k" → ["điện thoại", "không"].
    Chỉ để hiển thị; điểm số vẫn dùng `token_outputs`."""
    src, tgt = tokenize(original), tokenize(normalized)
    out = [""] * len(src)
    insertions = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=src, b=tgt, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            out[i1:i2] = tgt[j1:j2]
        elif tag == "replace" and i2 - i1 >= 2 and j2 - j1 >= 2:
            out[i1:i2] = _split_block(src[i1:i2], tgt[j1:j2])
        elif tag == "replace":
            out[i1] = " ".join(tgt[j1:j2])
        elif tag == "insert":
            insertions.append((i1, " ".join(tgt[j1:j2])))
    for i1, text in insertions:
        if out:
            k = max(i1 - 1, 0)
            out[k] = f"{text} {out[k]}".strip() if i1 == 0 else f"{out[k]} {text}".strip()
    return out


def normalize_one(client, tokenizer, text: str) -> dict:
    """Chuẩn hóa một câu. `client.complete(ids, n_predict, cache_prompt=True) -> serving.Completion`.

    tokens: mỗi âm tiết của câu gốc kèm chuỗi nó trở thành (`display_tokens`); out == "" nghĩa là âm tiết bị gộp
    vào âm tiết trước (vd "x in" → "xin").
    """
    original = clean_input(text)
    comp = client.complete(prompt_ids(tokenizer, original, FORMAT), n_predict(tokenizer, original, FORMAT),
                           cache_prompt=True)
    normalized = postprocess(original, comp.text, FORMAT)
    tokens = [{"src": s, "out": o, "changed": o != s} for s, o in zip(tokenize(original), display_tokens(original, normalized))]
    return {
        "original": original,
        "normalized": normalized,
        "tokens": tokens,
        "n_changed": sum(t["changed"] for t in tokens),
        "seconds": round(comp.wall_s, 2),
        "prompt_tokens": comp.prompt_n,  # số token server thật sự đọc (nhỏ khi cache prompt có tác dụng)
    }


def create_app(get_client: Callable[[], object | None], tokenizer, static_dir: Path | None = None):
    """App FastAPI. get_client() trả None khi model còn đang nạp (Space vừa thức dậy)."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    class NormalizeRequest(BaseModel):
        text: str
        glossary: str | None = None  # giai đoạn B/C: từ điển ngành; v1 nhận nhưng chưa dùng

    app = FastAPI(title="ViLexNorm demo", docs_url=None, redoc_url=None)

    @app.get("/api/health")
    def health() -> dict:
        return {"ready": get_client() is not None}

    @app.post("/api/normalize")
    def normalize(req: NormalizeRequest) -> dict:
        try:
            clean_input(req.text)
        except InputError as e:
            raise HTTPException(422, str(e)) from None
        client = get_client()
        if client is None:
            raise HTTPException(503, "loading")
        try:
            return normalize_one(client, tokenizer, req.text)
        except (OSError, RuntimeError, ValueError):  # URLError/HTTPError là OSError
            log.exception("llama-server lỗi")  # traceback chỉ ở log server, không có câu nhập, không trả cho client
            raise HTTPException(503, "model_error") from None

    if static_dir is not None:
        static_dir = Path(static_dir)

        @app.get("/")
        def index():
            return FileResponse(static_dir / "index.html")

        app.mount("/static", StaticFiles(directory=static_dir), name="static")
    return app


def main() -> None:
    import uvicorn
    from transformers import AutoTokenizer

    logging.basicConfig(level=logging.INFO)
    tokenizer = AutoTokenizer.from_pretrained(os.environ["TOKENIZER_DIR"])
    state: dict = {"client": None}

    def start_server() -> None:
        srv = LlamaServer(Path(os.environ["LLAMA_SERVER"]), Path(os.environ["MODEL_PATH"]),
                          threads=int(os.environ.get("THREADS", "2")), n_gpu_layers=0,
                          port=int(os.environ.get("LLAMA_PORT", "8081")), swa_full=True)
        try:
            srv.__enter__()
        except Exception:  # noqa: BLE001 — health tiếp tục báo ready=false; lý do nằm trong log
            log.exception("không khởi động được llama-server")
            return
        atexit.register(srv.__exit__, None, None, None)
        state["client"] = srv
        log.info("model sẵn sàng sau %.1f s", srv.load_s)
        # Luồng này phải sống cùng app: llama-server nhận SIGTERM khi luồng đã tạo nó kết thúc (PR_SET_PDEATHSIG).
        code = srv.proc.wait()
        state["client"] = None  # server sập → health báo ready=false thay vì trả lỗi khó hiểu
        log.error("llama-server dừng (code %s)", code)

    threading.Thread(target=start_server, daemon=True).start()  # API trả "loading" trong lúc nạp model
    static = os.environ.get("STATIC_DIR")
    app = create_app(lambda: state["client"], tokenizer, Path(static) if static else None)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")), access_log=False)


if __name__ == "__main__":
    main()
