"""Số liệu, câu mẫu và câu dev lưu sẵn cho trang demo, sinh từ `results/` (không gõ tay) → `demo/static/data.json`.

`python -m vlnorm.demo_data --out demo/static/data.json`; `tests/test_demo_data.py` kiểm tra file luôn khớp results.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from vlnorm import REPO_ROOT
from vlnorm.align import token_outputs, tokenize
from vlnorm.data import load_split
from vlnorm.demo_app import build_result
from vlnorm.io_utils import read_preds

RESULTS = REPO_ROOT / "results"
GGUF_RUN = "gemma4-e2b_r16_s42_Q4_K_M"  # bản chạy trong Docker (llama.cpp, CPU)
HF_RUN = "gemma4-e2b_r16_s42"  # bản chạy trên ZeroGPU: base 4-bit + LoRA, đúng cấu hình đã chấm dev
N_SAMPLES = 100
MAX_CHARS = 300

# Câu mẫu trên trang: chọn tay từ example_candidates() (cả bản HF 4-bit lẫn GGUF chuẩn hóa đúng y gold), mỗi câu
# một kiểu lỗi.
EXAMPLE_IDS: tuple[int, ...] = (
    497,  # từ lóng / teencode: "Đáng iu zữ z chừi" → "Đáng yêu dữ vậy trời"
    421,  # viết tắt đại từ: "a tí a tèo a nào e cũng wuý" → "anh tí anh tèo anh nào em cũng quý"
    494,  # thiếu dấu hoàn toàn: "hoc hoi di anh ban" → "học hỏi đi anh bạn"
    12,  # sai chính tả theo âm + viết tắt: "tr đắc ơi, gặp t chắc t ngất luôn" → "trời đất ơi, gặp tôi chắc tôi…"
)


def _stat(value: str, l1: str, l2: str, **vars) -> dict:
    """Một ô số liệu: trang hiển thị value, t(l1, vars), t(l2, vars) — số nào cũng sinh từ results/."""
    return {"value": value, "l1": l1, "l2": l2, "vars": vars}


def _metric(run: str, results: Path) -> dict:
    return json.loads((results / run / "dev_metrics.json").read_text())


def site_stats(results: Path = RESULTS) -> dict:
    """Số liệu theo backend: trang không bao giờ hiện số đo trên một cấu hình khác với cấu hình đang chạy."""
    choice = json.loads((results / "gguf" / "decision_cache.json").read_text())["choice"]
    bartpho = f"{statistics.mean(_metric(f'bartpho_s{s}', results)['err'] for s in (42, 43, 44)):.2f}"
    dev = load_split("dev")
    hf_preds = read_preds(results / HF_RUN / "dev.jsonl", len(dev))
    exact = sum(p == pair.normalized for p, pair in zip(hf_preds, dev))
    return {
        "zerogpu": [
            _stat(f"{_metric(HF_RUN, results)['err']:.2f}", "stats.err.l1", "stats.err.l2", bartpho=bartpho),
            _stat(f"{round(100 * exact / len(dev))}%", "stats.exact.l1", "stats.exact.l2", n=exact, total=len(dev)),
            _stat("2B", "stats.model.l1", "stats.model.l2"),
        ],
        "cpu": [
            _stat(f"{choice['err']:.2f}", "stats.err.l1", "stats.err_gguf.l2", bartpho=bartpho),
            _stat(f"{choice['median_s']:.1f} s", "stats.speed.l1", "stats.speed.l2", threads=2),
            _stat(f"{choice['gguf_mb'] * 2**20 / 1e9:.1f} GB", "stats.size.l1", "stats.size.l2",
                  model="Gemma-4-E2B", quant=choice["quant"]),
        ],
    }


def stored_result(original: str, output: str, gold: str) -> dict:
    """Kết quả lưu sẵn (đầu ra của model trên dev), cùng dạng với kết quả chạy thật, thêm đáp án chuẩn."""
    return {**build_result(original, output, None), "gold": gold, "correct": output == gold, "cached": True}


def example_candidates(results: Path = RESULTS, max_chars: int = 60, min_changed: int = 2) -> list[dict]:
    """Câu dev ngắn mà cả bản HF 4-bit (ZeroGPU) lẫn bản GGUF (Docker) chuẩn hóa đúng y gold, có ít nhất
    `min_changed` âm tiết bị sửa."""
    dev = load_split("dev")
    gguf = read_preds(results / "gguf" / GGUF_RUN / "dev.jsonl", len(dev))
    hf = read_preds(results / HF_RUN / "dev.jsonl", len(dev))
    out = []
    for i, (pair, p_gguf, p_hf) in enumerate(zip(dev, gguf, hf)):
        n_changed = sum(o != s for s, o in zip(tokenize(pair.original), token_outputs(pair.original, pair.normalized)))
        if p_gguf == p_hf == pair.normalized and n_changed >= min_changed and len(pair.original) <= max_chars:
            out.append({"id": i, "original": pair.original, "normalized": pair.normalized, "n_changed": n_changed})
    return out


def sample_ids(seed: int = 0) -> list[int]:
    """N_SAMPLES câu dev ngẫu nhiên (cố định theo seed) có ít nhất một chỗ sửa và không quá MAX_CHARS ký tự."""
    dev = load_split("dev")
    pool = [i for i, p in enumerate(dev) if len(p.original) <= MAX_CHARS and p.normalized != p.original]
    return sorted(random.Random(seed).sample(pool, N_SAMPLES))


def build_data(results: Path = RESULTS) -> dict:
    dev = load_split("dev")
    hf = read_preds(results / HF_RUN / "dev.jsonl", len(dev))

    def stored(i: int) -> dict:
        return stored_result(dev[i].original, hf[i], dev[i].normalized)

    return {
        "stats": site_stats(results),
        "examples": [stored(i) for i in EXAMPLE_IDS],
        "samples": [stored(i) for i in sample_ids()],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Sinh demo/static/data.json từ results/")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "demo" / "static" / "data.json")
    ap.add_argument("--candidates", action="store_true", help="in các câu mẫu ứng viên rồi thoát")
    args = ap.parse_args(argv)
    if args.candidates:
        for c in example_candidates():
            print(f"{c['id']:5d}  [{c['n_changed']}]  {c['original']}  →  {c['normalized']}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_data(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
