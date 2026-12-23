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
from vlnorm.glossary import load_glossary, match_glossary
from vlnorm.io_utils import read_preds

RESULTS = REPO_ROOT / "results"
GGUF_RUN = "gemma4-e2b_r16_s42_Q4_K_M"  # bản chạy trong Docker (llama.cpp, CPU)
# bản chạy trên ZeroGPU: base 4-bit + LoRA giai đoạn B cấu hình 4 seed 42, cho cả hai chế độ
HF_RUN = "gemma4-e2b_da_r16_s42"  # Mạng xã hội: ô từ điển trống, chấm trên ViLexNorm dev
BUSINESS_RUN = "gemma4-e2b_da_r16_gloss_s42"  # Kinh doanh: cùng adapter, ô từ điển điền, chấm trên DA test
BUSINESS_BASELINE_RUN = "gemma4-e2b_r16_gloss_s42"  # cấu hình 2: adapter giai đoạn A + từ điển, chưa train thêm
GLOSSARY = REPO_ROOT / "domains" / "ban_hang.yaml"
BUSINESS_SHEET = REPO_ROOT / "demo" / "business_examples.csv"  # câu tự đặt (không lấy từ câu hỏi cuộc thi)
# Câu mẫu chế độ Kinh doanh: id trong BUSINESS_SHEET, chọn tay trong 9/12 câu model sửa đúng y gold (notebook
# kaggle_demo_business → results/demo_business), mỗi câu một kiểu. Câu sai không chọn: b03/b06 "cn" → công nợ /
# "cũng", b09 trễ → trẻ.
BUSINESS_EXAMPLE_IDS: tuple[str, ...] = (
    "b05",  # viết tắt nhập nhằng: "tong tien ck cua đh hnay la bn" (ck, đh, bn đều có nhiều nghĩa)
    "b01",  # không dấu cả câu: "dt thang nay cua shop tang bao nhieu % ..." (dt = doanh thu)
    "b04",  # teencode + viết tắt: "kh nao mua nhiu nhat thang 9 z"
    "b07",  # mốc thời gian: "ln gộp T5/2025 có cao hơn T4/2025 ko" (T5 = tháng 5, không phải thứ năm)
)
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


def business_stats(results: Path = RESULTS) -> list[dict]:
    """Số liệu chế độ Kinh doanh: số TEST, trung bình 3 seed như README (dev lạc quan: từ điển dựng từ business
    dev). Adapter đang chạy là seed 42 của cấu hình 4; trung bình 3 seed để trang khớp bảng kết quả đã công bố."""
    def mean_test(run: str, get) -> float:
        stem = run.removesuffix("_s42")
        return statistics.mean(get(json.loads((results / "da" / f"{stem}_s{s}" / "test_metrics.json").read_text()))
                               for s in (42, 43, 44))

    err = mean_test(BUSINESS_RUN, lambda m: m["err"])
    base = mean_test(BUSINESS_BASELINE_RUN, lambda m: m["err"])
    ambig = mean_test(BUSINESS_RUN, lambda m: m["glossary_tokens"]["ambiguous"]["accuracy"])
    n = json.loads((results / "da" / BUSINESS_RUN / "test_metrics.json").read_text())["glossary_tokens"]["ambiguous"]["n"]
    return [
        _stat(f"{err:.2f}", "stats.biz_err.l1", "stats.biz_err.l2", base=f"{base:.2f}"),
        _stat(f"{round(100 * ambig)}%", "stats.ambig.l1", "stats.ambig.l2", n=n),
        _stat("2B", "stats.model.l1", "stats.model.l2"),
    ]


def site_stats(results: Path = RESULTS) -> dict:
    """Số liệu theo backend ("zerogpu", "cpu") và chế độ Kinh doanh ("business"): trang không bao giờ hiện số đo trên
    một cấu hình khác với cấu hình đang chạy."""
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
        "business": business_stats(results),
    }


def stored_result(original: str, output: str, gold: str, glossary: dict[str, list[str]] | None = None) -> dict:
    """Kết quả lưu sẵn (đầu ra của model), cùng dạng với kết quả chạy thật, thêm đáp án chuẩn. `glossary`: từ điển
    của chế độ Kinh doanh (các mục khớp câu là các mục đã vào prompt); None = Mạng xã hội, ô từ điển trống."""
    entries = match_glossary(original, glossary) if glossary else {}
    return {**build_result(original, output, None), "gold": gold, "correct": output == gold, "cached": True,
            "glossary": [{"key": k, "meanings": v} for k, v in entries.items()]}


def business_examples(results: Path = RESULTS) -> list[dict]:
    """Câu mẫu chế độ Kinh doanh (BUSINESS_EXAMPLE_IDS), với đầu ra lưu sẵn từ notebook kaggle_demo_business."""
    if not BUSINESS_EXAMPLE_IDS:
        return []
    from vlnorm.da_eval import load_labeled

    ids, pairs = load_labeled(BUSINESS_SHEET)
    run = results / "demo_business" / BUSINESS_RUN
    if json.loads((run / "business_examples_ids.json").read_text()) != ids:
        raise ValueError(f"{run}: thứ tự câu khác {BUSINESS_SHEET}")
    preds = read_preds(run / "business_examples.jsonl", len(pairs))
    glossary = load_glossary(GLOSSARY)
    by_id = {i: (pair, pred) for i, pair, pred in zip(ids, pairs, preds)}
    return [stored_result(by_id[i][0].original, by_id[i][1], by_id[i][0].normalized, glossary)
            for i in BUSINESS_EXAMPLE_IDS]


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
        "business": {"examples": business_examples(results)},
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
