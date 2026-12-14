"""Gọi model GGUF qua `llama-server` với prompt dựng bằng tokenizer HF — phần dùng chung của `vlnorm.gguf`
(chấm điểm, đo độ trễ) và demo (`vlnorm.demo_app`). Không import torch: image của Space không cài torch.

- **Prompt gửi dưới dạng token id** dựng bằng tokenizer HF gốc + chat template (đúng đường `infer_llm.generate_batch`),
  không gửi chuỗi để llama.cpp tự áp template nhúng trong GGUF.
- **Greedy thật**: llama.cpp mặc định `temperature=0.8` và `repeat_penalty=1.1` (xem `GREEDY_PAYLOAD`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from vlnorm.prompts import CHAT_TEMPLATE_KWARGS, build_conversation, max_new_tokens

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


@dataclass
class Completion:
    text: str
    stop_type: str  # "eos" (dừng ở token kết thúc), "limit" (chạm n_predict), ...
    prompt_n: int  # số token prompt server đã xử lý
    prompt_ms: float  # thời gian đọc prompt (prefill)
    predicted_n: int  # số token sinh ra
    predicted_ms: float  # thời gian sinh (decode)
    wall_s: float  # thời gian người dùng chờ (đo phía client, gồm cả HTTP)
    tokens: list[int] = field(default_factory=list)  # id các token đã sinh, gồm cả token dừng cuối cùng


def prompt_text(tokenizer, original: str, output_format: str) -> str:
    """Chuỗi prompt zero-shot sau chat template, y như infer_llm.generate_batch."""
    return tokenizer.apply_chat_template(
        build_conversation(original, [], output_format), tokenize=False, add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS,
    )


def prompt_ids(tokenizer, original: str, output_format: str) -> list[int]:
    """Token id của prompt: tokenize không thêm token đặc biệt, vì template đã có sẵn (vd `<bos>` của Gemma)."""
    return tokenizer(prompt_text(tokenizer, original, output_format), add_special_tokens=False).input_ids


def n_predict(tokenizer, original: str, output_format: str) -> int:
    """Ngân sách sinh giống hàng HF: theo số subword (tokenizer HF) của câu gốc."""
    return max_new_tokens(len(tokenizer(original, add_special_tokens=False).input_ids), output_format)


def completion_payload(ids: list[int], n_predict: int, cache_prompt: bool = False) -> dict:
    """Body của POST /completion.

    cache_prompt=True: server dùng lại KV của tiền tố chung với prompt trước (system prompt + khung chat,
    giống nhau ở mọi câu) và chỉ đọc phần còn lại — cách một demo thật chạy. Mặc định tắt: đo đủ thời gian đọc prompt.
    """
    # return_tokens: server không in token đặc biệt (thẻ chat) vào content, nên kiểm tra sinh tràn phải dựa vào id
    return {"prompt": ids, "n_predict": n_predict, **GREEDY_PAYLOAD, "cache_prompt": cache_prompt,
            "return_tokens": True}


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
        tokens=list(resp.get("tokens", [])),
    )


def server_cmd(binary: Path, gguf: Path, threads: int, n_gpu_layers: int, port: int, ctx: int = 2048,
               swa_full: bool = False) -> list[str]:
    """Lệnh chạy llama-server: một slot (một người dùng), context 2048 (prompt dài nhất dev ~230 token + ngân sách
    sinh), tắt cache prompt trong RAM (`-cram 0`; mặc định 8 GiB, làm phình RSS đo được).

    swa_full: giữ KV đầy đủ cho các lớp sliding-window (Gemma 3/4). Không có cờ này, server không dùng lại được tiền tố
    của prompt trước với model SWA, nên `cache_prompt` vô tác dụng. Model không SWA: server bỏ qua cờ (cảnh báo).
    """
    return [
        str(binary), "-m", str(gguf), "-c", str(ctx), "-np", "1", "-t", str(threads), "-tb", str(threads),
        "-ngl", str(n_gpu_layers), "-cram", "0", "--host", "127.0.0.1", "--port", str(port),
        *(["--swa-full"] if swa_full else []),
    ]


def pdeathsig_preexec():
    """preexec_fn cho Popen (Linux): tiến trình con nhận SIGTERM khi luồng cha kết thúc → không để llama-server mồ côi
    giữ cổng và RAM khi app bị kill. Lưu ý: tính theo LUỒNG đã tạo tiến trình con, nên luồng đó phải sống đủ lâu.

    `prctl` được tìm (dlopen) ngay ở tiến trình cha; trong con chỉ còn một lời gọi C: dlopen giữa fork và exec của
    tiến trình nhiều luồng có thể deadlock. Trả None ngoài Linux hoặc khi không có libc."""
    if not sys.platform.startswith("linux"):
        return None
    import ctypes
    import functools
    import signal

    try:
        prctl = ctypes.CDLL("libc.so.6", use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    return functools.partial(prctl, 1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG


class LlamaServer:
    """Chạy llama-server trong tiến trình con và gọi qua HTTP. Dùng: `with LlamaServer(...) as srv: srv.complete(...)`."""

    def __init__(self, binary: Path, gguf: Path, threads: int, n_gpu_layers: int, port: int,
                 env: dict | None = None, log: Path | None = None, timeout_s: float = 600, swa_full: bool = False):
        self.cmd = server_cmd(binary, gguf, threads, n_gpu_layers, port, swa_full=swa_full)
        self.url = f"http://127.0.0.1:{port}"
        self.env = {**os.environ, **(env or {})}
        self.log = Path(log) if log else Path(tempfile.mkstemp(suffix=".log", prefix="llama-server-")[1])
        self.timeout_s = timeout_s
        self.proc: subprocess.Popen | None = None
        self.load_s = 0.0

    def __enter__(self) -> "LlamaServer":
        self.log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with open(self.log, "w") as f:
            self.proc = subprocess.Popen(self.cmd, stdout=f, stderr=subprocess.STDOUT, env=self.env,
                                         preexec_fn=pdeathsig_preexec())
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server thoát (code {self.proc.returncode}):\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass  # đang nạp model (503) hoặc chưa mở cổng
            if time.perf_counter() - t0 > self.timeout_s:
                self.__exit__(None, None, None)
                raise TimeoutError(f"llama-server chưa sẵn sàng sau {self.timeout_s}s:\n{self._log_tail()}")
            time.sleep(0.5)
        self.load_s = time.perf_counter() - t0
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def _log_tail(self, n: int = 40) -> str:
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-n:])

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def complete(self, ids: list[int], n_predict: int, cache_prompt: bool = False) -> Completion:
        t = time.perf_counter()
        resp = self._post("/completion", completion_payload(ids, n_predict, cache_prompt))
        return parse_completion(resp, time.perf_counter() - t)

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def detokenize(self, ids: list[int]) -> str:
        return self._post("/detokenize", {"tokens": ids})["content"]

    def peak_rss_mb(self) -> float:
        """RAM tối đa tiến trình server đã dùng (VmHWM, Linux)."""
        for line in Path(f"/proc/{self.proc.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        return float("nan")
