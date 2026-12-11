"""Tạo dữ liệu train tổng hợp (JSONL {"original", "normalized"}) từ tập TRAIN, dùng với `train_lora --extra_train`.

    python -m vlnorm.make_synthetic --seed 42 --out data/synthetic/all_s42.jsonl --report_dir results/augment
    python -m vlnorm.make_synthetic --seed 42 --out data/synthetic/rule_s42.jsonl --kinds rule,tone,elongate,split
    python -m vlnorm.make_synthetic --seed 42 --out data/synthetic/v2a_s42.jsonl --collision_max_edit_rate 0.3
    python -m vlnorm.make_synthetic --seed 42 --out data/synthetic/v2b_s42.jsonl --collision_max_edit_rate 0.3 --max_noisy_tokens 1

Ghi thêm <out>.stats.json (số token bị đổi theo loại nhiễu, cấu hình). Với --report_dir: rule_coverage.md (mỗi
luật khớp bao nhiêu cặp sửa thật trong train, có được dùng không) và samples.md (30 cặp mẫu để đọc bằng mắt).
Seed dữ liệu giữ cố định (42) cho mọi seed train, để dao động giữa các seed chỉ đến từ việc train.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from vlnorm.augment import KINDS, NoiseConfig, build_variant_lexicon, generate, rule_coverage, rule_weights
from vlnorm.data import load_split


def coverage_markdown(coverage: dict[str, dict], weights: dict[str, float], min_matches: int, n_lexicon: int) -> str:
    total = sum(weights.values())
    lines = [
        "# Luật biến dạng: độ khớp với các cặp sửa thật trong train",
        "",
        f"Một luật **khớp** một cặp sửa 1-1 của train khi áp luật lên từ gold ra đúng token gốc (`r→g`: `rồi` → `gồi`). "
        f"Luật khớp dưới {min_matches} cặp bị loại; luật được dùng có trọng số ∝ √(số cặp khớp). "
        f"Từ điển biến thể (loại `lexicon`) có {n_lexicon} từ chuẩn.",
        "",
        "| Luật | Cặp khớp | Dùng | Tỉ lệ bốc | Ví dụ (gốc→gold) |",
        "|---|---:|---|---:|---|",
    ]
    for rule, c in sorted(coverage.items(), key=lambda kv: -kv[1]["matches"]):
        used = rule in weights
        share = f"{weights[rule] / total:.1%}" if used else ""
        lines.append(f"| `{rule}` | {c['matches']} | {'có' if used else 'loại'} | {share} | {', '.join(c['examples'])} |")
    return "\n".join(lines) + "\n"


def samples_markdown(sources: list, synthetic: list, n: int, seed: int) -> str:
    source_of = {}
    for pair in sources:
        source_of.setdefault(pair.normalized, pair.original)
    rng = random.Random(seed)
    lines = ["# Mẫu cặp tổng hợp", "", "| Original thật | Original tổng hợp | Normalized |", "|---|---|---|"]
    for pair in rng.sample(synthetic, min(n, len(synthetic))):
        cells = [source_of.get(pair.normalized, ""), pair.original, pair.normalized]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kinds", default=",".join(KINDS), help=f"các loại nhiễu, cách nhau dấu phẩy; mặc định {','.join(KINDS)}")
    ap.add_argument("--p_token", type=float, default=NoiseConfig.p_token)
    ap.add_argument("--collision_max_edit_rate", type=float, default=NoiseConfig.collision_max_edit_rate,
                    help="v2a: không biến dạng ra cách viết mà train gặp ≥3 lần và sửa dưới tỉ lệ này (từ thật: thi, con); 0 = tắt")
    ap.add_argument("--max_noisy_tokens", type=int, default=None,
                    help="v2b: làm nhiễu đúng N token mỗi câu thay cho xác suất --p_token (giữ mật độ lỗi gần dữ liệu thật)")
    ap.add_argument("--report_dir", type=Path, help="ghi rule_coverage.md và samples.md vào đây")
    args = ap.parse_args(argv)

    train = load_split("train")  # CHỈ train: dev/test không bao giờ được dùng để sinh dữ liệu
    config = NoiseConfig(p_token=args.p_token, collision_max_edit_rate=args.collision_max_edit_rate,
                         max_noisy_tokens=args.max_noisy_tokens).with_kinds(args.kinds.split(","))
    synthetic, stats = generate(train, config, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for pair in synthetic:
            f.write(json.dumps({"original": pair.original, "normalized": pair.normalized}, ensure_ascii=False) + "\n")
    stats_path = args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps({**stats, "seed": args.seed, "p_token": config.p_token,
                                      "collision_max_edit_rate": config.collision_max_edit_rate,
                                      "max_noisy_tokens": config.max_noisy_tokens,
                                      "kind_weights": config.kind_weights}, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    changed = sum(stats[k] for k in KINDS)
    print(f"{stats['pairs']} cặp → {args.out} (bỏ {stats['skipped']} câu không có token làm nhiễu được)")
    print("Token bị đổi theo loại: " + ", ".join(f"{k} {stats[k]} ({stats[k] / changed:.0%})" for k in KINDS))
    if config.collision_max_edit_rate > 0:
        print(f"Biến dạng bị chặn vì ra từ thật train để nguyên: {stats['blocked']}")

    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        coverage = rule_coverage(train)
        weights = rule_weights(coverage, config.min_matches)
        (args.report_dir / "rule_coverage.md").write_text(
            coverage_markdown(coverage, weights, config.min_matches, len(build_variant_lexicon(train, config.lexicon_min_edit_rate))), encoding="utf-8")
        (args.report_dir / "samples.md").write_text(samples_markdown(train, synthetic, 30, args.seed), encoding="utf-8")
        print(f"Báo cáo → {args.report_dir}/rule_coverage.md, samples.md")


if __name__ == "__main__":
    main()
