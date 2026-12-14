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

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vlnorm.data import load_split
from vlnorm.evaluate import evaluate_file
from vlnorm.hf_utils import load_tokenizer
from vlnorm.infer_llm import build_conversation, max_new_tokens
from vlnorm.io_utils import save_json, write_preds
from vlnorm.prompts import CHAT_TEMPLATE_KWARGS, postprocess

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
QUANT_ORDER = ("Q4_K_M", "Q8_0")  # nhỏ → lớn: mỗi model lấy quant nhỏ nhất đủ điều kiện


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


def special_ids(tokenizer) -> set[int]:
    """Id mọi token đặc biệt của tokenizer HF (thẻ chat, eos, ...)."""
    return {i for i, t in tokenizer.added_tokens_decoder.items() if t.special} | set(tokenizer.all_special_ids)


def special_leak(comp: Completion, specials: set[int]) -> bool:
    """Có token đặc biệt nằm trước token cuối → model không dừng ở cuối lượt mà sinh tiếp (vd sang lượt user).
    Token cuối được bỏ qua vì đó là token dừng bình thường."""
    return any(t in specials for t in comp.tokens[:-1])


def output_agreement(per_a: list[dict], per_b: list[dict]) -> float:
    """Tỉ lệ câu (khớp theo id) mà hai lần đo sinh ra cùng một text, vd. có cache vs không cache."""
    a = {p["id"]: p["text"] for p in per_a}
    b = {p["id"]: p["text"] for p in per_b}
    if a.keys() != b.keys():
        raise ValueError("hai lần đo không cùng tập câu")
    return sum(a[i] == b[i] for i in a) / len(a)


def check_prefix_reuse(per: list[dict]) -> int:
    """Số câu server thật sự dùng lại tiền tố (đọc ít token hơn cả prompt). Không câu nào → lỗi: số đo "có cache"
    khi đó chỉ là đo không cache (lần 2 trên Kaggle, Gemma-4-E2B thiếu --swa-full)."""
    n = sum(p["prompt_n"] < p["prompt_len"] for p in per)
    if n == 0:
        raise RuntimeError("cache_prompt bật nhưng server không dùng lại tiền tố ở câu nào (model SWA thiếu --swa-full?)")
    return n


def latency_summary(comps: list[Completion]) -> dict:
    """Tóm tắt độ trễ. median_s / p90_s là thời gian chờ thật (wall); TTFT ≈ đọc prompt + một bước sinh.
    prefill/decode tok/s tính gộp (tổng token / tổng thời gian) → ước được độ trễ cho câu dài bất kỳ."""
    walls = sorted(c.wall_s for c in comps)
    ttft = [(c.prompt_ms + c.predicted_ms / max(c.predicted_n, 1)) / 1000 for c in comps]
    return {
        "n": len(comps),
        "median_s": statistics.median(walls),
        "p90_s": walls[math.ceil(0.9 * len(walls)) - 1],  # nearest-rank
        "median_ttft_s": statistics.median(ttft),
        "prefill_tok_s": sum(c.prompt_n for c in comps) / sum(c.prompt_ms for c in comps) * 1000,
        "decode_tok_s": sum(c.predicted_n for c in comps) / sum(c.predicted_ms for c in comps) * 1000,
        "median_prompt_n": statistics.median(c.prompt_n for c in comps),
        "median_predicted_n": statistics.median(c.predicted_n for c in comps),
    }


def decide(cands: list[dict], max_drop: float = 0.010, max_median_s: float = 3.0) -> dict:
    """Luật chọn model demo, đặt trước khi chạy (xem spec). Mỗi cand: model, quant, err (dev ERR của GGUF),
    hf_err (dev ERR của hàng HF cùng seed), median_s (trung vị độ trễ CPU 2 luồng)."""
    eps = 1e-9  # so sánh số thực ở đúng ngưỡng (vd 0.786 − 0.010)
    eligible = [c for c in cands if c["err"] >= c["hf_err"] - max_drop - eps and c["median_s"] <= max_median_s + eps]
    per_model: dict[str, dict] = {}
    for quant in reversed(QUANT_ORDER):  # duyệt lớn → nhỏ, quant nhỏ hơn ghi đè
        for c in eligible:
            if c["quant"] == quant:
                per_model[c["model"]] = c
    picks = sorted(per_model.values(), key=lambda c: -c["err"])
    choice = None
    if picks:
        close = [c for c in picks if picks[0]["err"] - c["err"] < max_drop - eps]  # ERR chênh < 0.010 → coi như ngang
        choice = min(close, key=lambda c: c["median_s"])
    rule = (
        f"đủ điều kiện: err ≥ hf_err − {max_drop} và median_s ≤ {max_median_s}; mỗi model lấy quant nhỏ nhất"
        f" đủ điều kiện ({' < '.join(QUANT_ORDER)}); giữa các model lấy ERR cao nhất, chênh < {max_drop} thì lấy"
        " cái nhanh hơn"
    )
    return {"eligible": eligible, "per_model": per_model, "choice": choice, "rule": rule}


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
            self.proc = subprocess.Popen(self.cmd, stdout=f, stderr=subprocess.STDOUT, env=self.env)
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


def merge_adapter(base: str, adapter: Path, out: Path) -> None:
    """Gộp LoRA vào base (bf16, CPU) rồi lưu checkpoint HF đầy đủ cho convert_hf_to_gguf.py.
    Chép thêm mọi file không phải trọng số của base còn thiếu (template, processor config của Gemma 4...)."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)  # CPU: gộp không cần GPU
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()  # W ← W + (alpha/r)·B·A
    out = Path(out)
    model.save_pretrained(out)
    load_tokenizer(base).save_pretrained(out)
    snap = Path(snapshot_download(base, allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"]))
    for f in snap.iterdir():
        if f.is_file() and not (out / f.name).exists() and not f.name.endswith(".index.json"):
            shutil.copy(f, out / f.name)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _score(args) -> None:
    tok = load_tokenizer(args.base)
    pairs = load_split(args.split)[: args.max_eval]
    # log server để ở file tạm (không lẫn vào results/); khi server lỗi, đuôi log nằm trong thông báo lỗi
    with LlamaServer(args.server_bin, args.gguf, args.threads, args.n_gpu_layers, args.port) as srv:
        # Ta gửi id HF → điều bắt buộc là mỗi id mang đúng chuỗi đó trong từ điển GGUF (detokenize khớp).
        # tokenize khớp (llama.cpp tự tách chuỗi giống HF) chỉ để tham khảo: cần khi demo gửi chuỗi thay vì id.
        detok_mismatch = sum(
            srv.detokenize(prompt_ids(tok, p.original, args.output_format))
            != prompt_text(tok, p.original, args.output_format)
            for p in pairs[:20]
        )
        mismatch = sum(
            srv.tokenize(prompt_text(tok, p.original, args.output_format))
            != prompt_ids(tok, p.original, args.output_format)
            for p in pairs[:20]
        )
        t0 = time.time()
        fmt = args.output_format
        comps = [srv.complete(prompt_ids(tok, p.original, fmt), n_predict(tok, p.original, fmt)) for p in pairs]
        seconds = time.time() - t0
    raws = [c.text for c in comps]
    specials = special_ids(tok)
    preds = [postprocess(p.original, raw, args.output_format) for p, raw in zip(pairs, raws)]
    write_preds(args.out / f"{args.split}.jsonl", preds, raws=raws)
    save_json(args.out / "config.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
        "gguf_sha256": sha256(args.gguf),
        "gguf_mb": round(args.gguf.stat().st_size / 2**20, 1),
        "llama_cpp": args.llama_tag,
        "seconds_per_sentence": round(seconds / max(len(pairs), 1), 3),
        "n_hit_limit": sum(c.stop_type == "limit" for c in comps),
        "n_special_leak": sum(special_leak(c, specials) for c in comps),
        "n_empty": sum(not c.text for c in comps),
        "detokenize_mismatch": detok_mismatch,
        "tokenize_mismatch": mismatch,
    })
    if args.max_eval is None:
        metrics = evaluate_file(args.split, args.out / f"{args.split}.jsonl")
        save_json(args.out / f"{args.split}_metrics.json", metrics)
        print(f"{args.split}: ERR={metrics['err']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}")


def _cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""


def _bench(args) -> None:
    tok = load_tokenizer(args.base)
    dev = load_split("dev")
    ids = json.loads(Path(args.ids_from).read_text())["ids"]
    # CPU thật: binary build không CUDA + ẩn GPU (bản CUDA với -ngl 0 vẫn có thể đẩy prompt lớn lên GPU).
    # cache_prompt cần swa_full với model SWA (Gemma 3/4); KV đầy đủ ở context 2048 chỉ tốn thêm ít RAM
    with LlamaServer(args.server_bin, args.gguf, args.threads, 0, args.port, env={"CUDA_VISIBLE_DEVICES": ""},
                     swa_full=args.cache_prompt) as srv:
        prompts = {i: prompt_ids(tok, dev[i].original, args.output_format) for i in ids}

        def run(i: int) -> Completion:
            return srv.complete(prompts[i], n_predict(tok, dev[i].original, args.output_format), args.cache_prompt)

        for i in ids[: args.warmup]:
            run(i)  # khởi động: không tính (với cache: cũng nạp sẵn tiền tố chung, như một Space đã chạy)
        comps = [run(i) for i in ids]
        rss = srv.peak_rss_mb()
    # prompt_n = số token server thật sự đọc; prompt_len = độ dài cả prompt (bằng nhau khi không cache)
    # text: để so câu sinh ra giữa hai lần đo (output_agreement)
    per = [{"id": i, "prompt_len": len(prompts[i]), "text": c.text,
            **{k: v for k, v in asdict(c).items() if k not in ("text", "stop_type", "tokens")}}
           for i, c in zip(ids, comps)]
    n_reused = check_prefix_reuse(per) if args.cache_prompt else 0
    save_json(Path(args.out), {
        "gguf": str(args.gguf),
        "gguf_mb": round(args.gguf.stat().st_size / 2**20, 1),
        "output_format": args.output_format,
        "threads": args.threads,
        "cpu": _cpu_name(),
        "llama_cpp": args.llama_tag,
        "warmup": args.warmup,
        "cache_prompt": args.cache_prompt,
        "swa_full": args.cache_prompt,
        "n_prefix_reused": n_reused,
        "median_prompt_len": statistics.median(p["prompt_len"] for p in per),
        "load_s": round(srv.load_s, 2),
        "peak_rss_mb": round(rss, 1),
        **latency_summary(comps),
        "per_sentence": per,
    })
    s = latency_summary(comps)
    print(f"{args.gguf.name} (cache_prompt={args.cache_prompt}): median {s['median_s']:.2f}s p90 {s['p90_s']:.2f}s TTFT {s['median_ttft_s']:.2f}s"
          f" decode {s['decode_tok_s']:.1f} tok/s RSS {rss:.0f} MB")


def _merge(args) -> None:
    merge_adapter(args.base, args.adapter, args.out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge", help="gộp adapter LoRA vào base → checkpoint HF")
    m.add_argument("--base", required=True)
    m.add_argument("--adapter", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.set_defaults(func=_merge)

    for name, func, help_ in (("score", _score, "sinh + chấm một split"), ("bench", _bench, "đo độ trễ CPU")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--gguf", type=Path, required=True)
        p.add_argument("--base", required=True, help="model HF gốc (lấy tokenizer + chat template)")
        # dest output_format: cùng khóa config với infer_llm (vlnorm.rescore đọc config["output_format"])
        p.add_argument("--format", dest="output_format", choices=("sentence", "edits"), required=True)
        p.add_argument("--server_bin", type=Path, required=True)
        p.add_argument("--port", type=int, default=8080)
        p.add_argument("--llama_tag", default="")
        p.set_defaults(func=func)
        if name == "score":
            p.add_argument("--split", default="dev")
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--n_gpu_layers", type=int, default=99)
            p.add_argument("--threads", type=int, default=os.cpu_count())
            p.add_argument("--max_eval", type=int, default=None)
        else:
            p.add_argument("--threads", type=int, default=2)
            p.add_argument("--ids_from", type=Path, default=Path("results/edits_benchmark/latency_t4.json"))
            p.add_argument("--warmup", type=int, default=3)
            p.add_argument("--cache_prompt", action="store_true",
                           help="dùng lại KV của tiền tố prompt chung giữa các câu (như demo thật)")
            p.add_argument("--out", type=Path, required=True, help="file JSON kết quả")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
