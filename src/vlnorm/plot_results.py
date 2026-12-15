"""Biểu đồ ERR theo model cho README.

python -m vlnorm.plot_results                       # results/*/test_metrics.json → results/test_err{,_en}.png
python -m vlnorm.plot_results --split dev --lang en --out results/dev_err_en.png

Mỗi thanh là một cấu hình (gộp các seed như `vlnorm.summary`): độ dài = ERR trung bình, vạch đen = min–max qua các seed.
Chỉ vẽ các cấu hình có tên trong LABELS (bảng đầy đủ nằm ở results/summary.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vlnorm.summary import collect, group_runs

# tên cấu hình (bỏ _s<seed>) → (nhãn trên biểu đồ, nhóm)
LABELS = {
    "gemma4-e4b_r16": ("Gemma-4-E4B", "llm"),
    "qwen3.5-9b_r16": ("Qwen3.5-9B", "llm"),
    "qwen7b_r16": ("Qwen2.5-7B", "llm"),
    "gemma4-e2b_r16": ("Gemma-4-E2B (demo)", "llm"),
    "qwen1.5b_r16": ("Qwen2.5-1.5B", "llm"),
    "qwen1.5b_edits_r16": ("Qwen2.5-1.5B, edits", "llm"),
    "vit5": ("ViT5-base", "seq2seq"),
    "bartpho": ("BARTpho-syllable", "seq2seq"),
}
# màu: slot 1 và 2 của bảng màu phân loại (đã kiểm tra tách biệt với người mù màu)
COLORS = {"llm": "#257de0", "seq2seq": "#f47230"}
# chữ trên biểu đồ theo ngôn ngữ (README.vi.md dùng vi, README.md dùng en)
TEXTS = {
    "vi": {
        "llm": "LLM + QLoRA 4-bit (r=16)",
        "seq2seq": "seq2seq, fine-tune toàn bộ",
        "xlabel": "ERR (cao hơn là tốt hơn; giữ nguyên câu = 0, hoàn hảo = 1)",
        "title": "ViLexNorm {split}: ERR trung bình ± độ lệch chuẩn qua {n} seed (vạch đen: min–max)",
    },
    "en": {
        "llm": "LLM + QLoRA 4-bit (r=16)",
        "seq2seq": "seq2seq, full fine-tuning",
        "xlabel": "ERR (higher is better; leave-as-is = 0, perfect = 1)",
        "title": "ViLexNorm {split}: mean ERR ± std over {n} seeds (black bar: min–max)",
    },
}
TEXT, MUTED = "#191919", "#666666"


def chart_rows(results_dir: Path, split: str) -> list[dict]:
    """Các dòng của summary có trong LABELS, tốt nhất trước, kèm nhãn và nhóm."""
    rows = []
    for row in group_runs(collect(results_dir, split)):
        if row["model"] in LABELS:
            label, kind = LABELS[row["model"]]
            rows.append({**row, "label": label, "kind": kind})
    return rows


def plot(rows: list[dict], split: str, out: Path, lang: str = "vi") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    t = TEXTS[lang]

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4), dpi=150)
    ys = list(range(len(rows)))[::-1]  # tốt nhất ở trên
    n_seeds = max(r["n_seeds"] for r in rows)  # chỉ ghi số seed ở dòng khác số này
    for y, r in zip(ys, rows):
        ax.barh(y, r["err_mean"], height=0.55, color=COLORS[r["kind"]])
        right = r["err_mean"]
        if r["err_range"]:
            lo, hi = r["err_range"]
            ax.plot([lo, hi], [y, y], color=TEXT, linewidth=1.5, solid_capstyle="butt")
            right = max(right, hi)
        seeds = "" if r["n_seeds"] == n_seeds else f"  ({r['n_seeds']} seed)"
        ax.text(right + 0.01, y, f"{r['err_mean']:.3f} ± {r['err_std']:.3f}{seeds}", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(t["xlabel"])
    ax.set_title(t["title"].format(split=split, n=n_seeds), loc="left", color=TEXT, fontsize=10, pad=24)
    used = [k for k in COLORS if any(r["kind"] == k for r in rows)]
    ax.legend(handles=[Patch(color=COLORS[k], label=t[k]) for k in used],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(used), fontsize=9, handlelength=1.2,
              borderaxespad=0.2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--lang", choices=list(TEXTS), default=None, help="mặc định: vẽ cả hai ngôn ngữ")
    ap.add_argument("--out", default=None, help="cần --lang; mặc định results/<split>_err.png (vi), _err_en.png (en)")
    args = ap.parse_args(argv)
    if args.out and not args.lang:
        ap.error("--out cần --lang")
    rows = chart_rows(Path(args.results), args.split)
    for lang in [args.lang] if args.lang else list(TEXTS):
        suffix = "" if lang == "vi" else f"_{lang}"
        out = Path(args.out or f"{args.results}/{args.split}_err{suffix}.png")
        plot(rows, args.split, out, lang)
        print(f"→ {out}")


if __name__ == "__main__":
    main()
