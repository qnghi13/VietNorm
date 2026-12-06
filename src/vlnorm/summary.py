"""Gộp metrics của mọi run thành bảng results/summary.md.

python -m vlnorm.summary            # đọc results/*/{dev,test}_metrics.json

Run tên `<model>_s<seed>` (vd bartpho_s42, bartpho_s43) được gộp thành một dòng `<model>`
với trung bình ± độ lệch chuẩn qua các seed.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

SEED_SUFFIX = re.compile(r"_s\d+$")


def collect(results_dir: Path, split: str) -> dict[str, dict]:
    """{tên run: metrics} cho mọi results/<run>/<split>_metrics.json."""
    return {
        f.parent.name: json.loads(f.read_text(encoding="utf-8"))
        for f in sorted(Path(results_dir).glob(f"*/{split}_metrics.json"))
    }


def group_runs(runs: dict[str, dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for name, metrics in runs.items():
        groups[SEED_SUFFIX.sub("", name)].append(metrics)

    def mean_std(values: list[float]) -> tuple[float, float]:
        return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0

    rows = []
    for model, ms in sorted(groups.items()):
        err_mean, err_std = mean_std([m["err"] for m in ms])
        rows.append(
            {
                "model": model,
                "n_seeds": len(ms),
                "err_mean": err_mean,
                "err_std": err_std,
                "precision": statistics.fmean(m["precision"] for m in ms),
                "recall": statistics.fmean(m["recall"] for m in ms),
                # 1 seed: khoảng tin cậy bootstrap (độ bất định do mẫu dữ liệu).
                # Nhiều seed: khoảng min–max giữa các seed (độ bất định do seed); CI của riêng 1 seed không đại diện.
                "err_ci": ms[0].get("err_ci") if len(ms) == 1 else None,
                "err_range": [min(m["err"] for m in ms), max(m["err"] for m in ms)] if len(ms) > 1 else None,
            }
        )
    return sorted(rows, key=lambda r: -r["err_mean"])  # tốt nhất lên đầu


def render_markdown(rows: list[dict], split: str) -> str:
    lines = [
        f"### {split}",
        "",
        "| model | seeds | ERR (mean ± std) | 95% CI (bootstrap, 1 seed) | min–max (seeds) | P | R |",
        "|---|---|---|---|---|---|---|",
    ]

    def interval(pair) -> str:
        return f"[{pair[0]:.4f}, {pair[1]:.4f}]" if pair else "—"

    for r in rows:
        lines.append(
            f"| {r['model']} | {r['n_seeds']} | {r['err_mean']:.4f} ± {r['err_std']:.4f} | {interval(r['err_ci'])} "
            f"| {interval(r.get('err_range'))} | {r['precision']:.4f} | {r['recall']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/summary.md"))
    args = ap.parse_args()
    parts = ["# Kết quả\n", "Sinh tự động bằng `python -m vlnorm.summary`. Chọn cấu hình theo dev; test chỉ chạy cấu hình cuối.\n"]
    for split in ("dev", "test"):
        runs = collect(args.results, split)
        if runs:
            parts.append(render_markdown(group_runs(runs), split))
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
