"""Số liệu và câu mẫu cho trang demo, sinh từ `results/` (không gõ tay) → `demo/static/data.json`.

`python -m vlnorm.demo_data --out demo/static/data.json`; `tests/test_demo_data.py` kiểm tra file luôn khớp results.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from vlnorm import REPO_ROOT
from vlnorm.align import token_outputs, tokenize
from vlnorm.data import load_split
from vlnorm.io_utils import read_preds

RESULTS = REPO_ROOT / "results"
GGUF_RUN = "gemma4-e2b_r16_s42_Q4_K_M"

# Câu mẫu trên trang: chọn tay từ example_candidates() (bản GGUF chuẩn hóa đúng y gold), mỗi câu một kiểu lỗi.
EXAMPLE_IDS: tuple[int, ...] = (
    497,  # từ lóng / teencode: "Đáng iu zữ z chừi" → "Đáng yêu dữ vậy trời"
    421,  # viết tắt đại từ: "a tí a tèo a nào e cũng wuý" → "anh tí anh tèo anh nào em cũng quý"
    494,  # thiếu dấu hoàn toàn: "hoc hoi di anh ban" → "học hỏi đi anh bạn"
    264,  # biến âm dày đặc (7 âm tiết): "củm ow kác kậu đã ngke…" → "cảm ơn các cậu đã nghe…"
)


def site_stats(results: Path = RESULTS) -> dict:
    choice = json.loads((results / "gguf" / "decision_cache.json").read_text())["choice"]
    bartpho = [json.loads((results / f"bartpho_s{s}" / "dev_metrics.json").read_text())["err"] for s in (42, 43, 44)]
    return {
        "gguf_dev_err": round(choice["err"], 4),
        "bartpho_dev_err": round(statistics.mean(bartpho), 4),
        "median_s": round(choice["median_s"], 2),
        "gguf_gb": round(choice["gguf_mb"] * 2**20 / 1e9, 2),  # gguf_mb là MiB
        "model": "Gemma-4-E2B",
        "quant": choice["quant"],
        "threads": 2,
    }


def example_candidates(results: Path = RESULTS, max_chars: int = 60, min_changed: int = 2) -> list[dict]:
    """Câu dev ngắn mà bản GGUF chuẩn hóa đúng y gold, có ít nhất `min_changed` âm tiết bị sửa."""
    dev = load_split("dev")
    preds = read_preds(results / "gguf" / GGUF_RUN / "dev.jsonl", len(dev))
    out = []
    for i, (pair, pred) in enumerate(zip(dev, preds)):
        n_changed = sum(o != s for s, o in zip(tokenize(pair.original), token_outputs(pair.original, pair.normalized)))
        if pred == pair.normalized and n_changed >= min_changed and len(pair.original) <= max_chars:
            out.append({"id": i, "original": pair.original, "normalized": pair.normalized, "n_changed": n_changed})
    return out


def build_data(results: Path = RESULTS) -> dict:
    dev = load_split("dev")
    return {
        "stats": site_stats(results),
        "examples": [{"original": dev[i].original, "normalized": dev[i].normalized} for i in EXAMPLE_IDS],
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
