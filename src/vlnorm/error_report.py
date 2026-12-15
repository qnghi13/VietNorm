"""Task 10: báo cáo lỗi tự động cho nhiều run trên một split.

python -m vlnorm.error_report --split dev
→ results/error_analysis/<split>_report.md (đọc) và <split>_report.json (cho notebook vẽ biểu đồ)

Gồm: số token sai theo loại (bo_sot / sua_qua_tay / sua_sai, kèm số lỗi chỉ do vị trí dấu thanh hoặc hoa/thường),
lỗi có/không gặp trong train, ERR theo nhóm "% token cần sửa trong câu", các lỗi hay gặp nhất của run đầu tiên,
và so sánh run đầu tiên với từng run còn lại (token chỉ một bên sai).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from vlnorm.align import token_outputs, tokenize
from vlnorm.data import Pair, load_split
from vlnorm.errors import BUCKETS, TokenError, case_only, change_bucket, token_errors, tone_placement_only
from vlnorm.io_utils import read_preds
from vlnorm.metrics import score

DEFAULT_RUNS = [
    "gemma4-e4b_r16_s42", "gemma4-e2b_r16_s42", "qwen7b_r16_s42", "qwen1.5b_r16_s42", "vit5_s42", "bartpho_s42",
]
KINDS = ["bo_sot", "sua_qua_tay", "sua_sai"]


AMBIGUOUS_BELOW = 0.7  # cách chuẩn hóa phổ biến nhất trong train chiếm dưới 70% → token mơ hồ
FAMILIARITY = ["la", "mo_ho", "quen"]


def train_targets(train: list[Pair]) -> dict[str, Counter]:
    """Mỗi token gốc trong train được gold biến thành những gì, bao nhiêu lần (kể cả giữ nguyên)."""
    targets: dict[str, Counter] = {}
    for pair in train:
        for o, g in zip(tokenize(pair.original), token_outputs(pair.original, pair.normalized)):
            targets.setdefault(o, Counter())[g] += 1
    return targets


def familiarity(token: str, targets: dict[str, Counter]) -> str:
    """la: chưa gặp trong train · mo_ho: train chuẩn hóa nhiều cách · quen: train chuẩn hóa nhất quán."""
    counts = targets.get(token)
    if not counts:
        return "la"
    return "mo_ho" if counts.most_common(1)[0][1] / sum(counts.values()) < AMBIGUOUS_BELOW else "quen"


def gold_stats(pairs: list[Pair]) -> dict:
    """Trong gold: bao nhiêu token cần sửa, bao nhiêu trong đó chỉ là đổi vị trí dấu thanh hoặc hoa/thường."""
    need = tone = case = 0
    for pair in pairs:
        for o, g in zip(tokenize(pair.original), token_outputs(pair.original, pair.normalized)):
            if g != o:
                need += 1
                tone += tone_placement_only(o, g)
                case += case_only(o, g)
    return {"need": need, "tone_only": tone, "case_only": case}


def run_report(pairs: list[Pair], preds: list[str], targets: dict[str, Counter]) -> dict:
    originals, golds = [p.original for p in pairs], [p.normalized for p in pairs]
    errors = token_errors(originals, golds, preds)
    kinds = Counter(e.kind for e in errors)
    # Lỗi ở token cần sửa (bo_sot, sua_sai): token gốc lạ / mơ hồ / quen theo train?
    need_familiarity = Counter(familiarity(e.original, targets) for e in errors if e.kind != "sua_qua_tay")
    buckets = {}
    for name in BUCKETS:
        idx = [i for i, p in enumerate(pairs) if change_bucket(p.original, p.normalized) == name]
        if not idx:
            continue
        s = score([originals[i] for i in idx], [golds[i] for i in idx], [preds[i] for i in idx])
        # Nhóm 0%: không token nào cần sửa → ERR không xác định (=0 theo định nghĩa); xem accuracy.
        buckets[name] = {"sentences": len(idx), "tokens": s.n_tokens, "err": None if name == "0%" else s.err,
                         "accuracy": s.accuracy}
    return {
        "err": score(originals, golds, preds).err,
        "wrong": len(errors),
        "kinds": {k: kinds[k] for k in KINDS},
        "tone_only": sum(e.tone_only for e in errors),
        "case_only": sum(e.case_only for e in errors),
        "need_errors": sum(need_familiarity.values()),
        "need_familiarity": {f: need_familiarity[f] for f in FAMILIARITY},
        "buckets": buckets,
        "_errors": errors,  # bỏ đi trước khi ghi JSON
    }


def top_errors(errors: list[TokenError], kind: str, k: int) -> list[tuple[str, int]]:
    if kind == "sua_qua_tay":
        keys = [f"{e.original} → {e.pred or '∅'}" for e in errors if e.kind == kind]
    else:
        keys = [f"{e.original} → {e.gold or '∅'} (pred: {e.pred or '∅'})" for e in errors if e.kind == kind]
    return Counter(keys).most_common(k)


def compare(a: list[TokenError], b: list[TokenError]) -> dict:
    ka = {(e.sent_id, e.index) for e in a}
    kb = {(e.sent_id, e.index) for e in b}
    return {"both": len(ka & kb), "only_a": len(ka - kb), "only_b": len(kb - ka)}


def render(split: str, gold: dict, reports: dict[str, dict], comparisons: dict[str, dict], tops: dict) -> str:
    pct = lambda x, n: f"{x} ({100 * x / n:.0f}%)" if n else str(x)  # noqa: E731
    first = next(iter(reports))
    lines = [
        f"# Phân tích lỗi tự động ({split})",
        "",
        f"Sinh bằng `python -m vlnorm.error_report --split {split}`. Token = âm tiết của câu gốc, căn chỉnh như metric.",
        "",
        f"Gold: {gold['need']} token cần sửa; trong đó {gold['tone_only']} token chỉ đổi vị trí dấu thanh "
        f"(hoà → hòa) và {gold['case_only']} token chỉ đổi hoa/thường.",
        "",
        "## Loại lỗi",
        "",
        "- bo_sot: cần sửa mà model giữ nguyên · sua_qua_tay: không cần sửa mà model sửa · sua_sai: sửa nhưng sai",
        "- dấu thanh / hoa-thường: số token sai chỉ vì vị trí dấu thanh / chỉ vì hoa-thường (metric vẫn tính là sai)",
        "- ba cột cuối chia các lỗi bo_sot + sua_sai theo token gốc trong train: lạ = chưa gặp; "
        f"mơ hồ = train chuẩn hóa nhiều cách (cách phổ biến nhất < {AMBIGUOUS_BELOW:.0%}); "
        "quen = train chuẩn hóa nhất quán",
        "",
        "| run | ERR | token sai | bo_sot | sua_qua_tay | sua_sai | dấu thanh | hoa-thường | lạ | mơ hồ | quen |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in reports.items():
        n, k, ne = r["wrong"], r["kinds"], r["need_errors"]
        lines.append(
            f"| {name} | {r['err']:.4f} | {n} | {pct(k['bo_sot'], n)} | {pct(k['sua_qua_tay'], n)} | "
            f"{pct(k['sua_sai'], n)} | {r['tone_only']} | {r['case_only']} | "
            + " | ".join(pct(r["need_familiarity"][f], ne) for f in FAMILIARITY) + " |"
        )
    lines += ["", "## ERR theo % token cần sửa trong câu", "",
              "Nhóm 0%: câu không cần sửa gì, ERR không xác định → ghi accuracy (thấp hơn 1 = model sửa quá tay).", ""]
    names = [b for b in BUCKETS if b in reports[first]["buckets"]]
    lines.append("| run | " + " | ".join(f"{b} (n={reports[first]['buckets'][b]['sentences']} câu)" for b in names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for name, r in reports.items():
        cells = [f"acc {r['buckets'][b]['accuracy']:.4f}" if b == "0%" else f"{r['buckets'][b]['err']:.4f}" for b in names]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"## So sánh {first} với các run khác (số token sai)", "",
              f"| run khác | cả hai sai | chỉ {first} sai | chỉ run khác sai |", "|---|---|---|---|"]
    for name, c in comparisons.items():
        lines.append(f"| {name} | {c['both']} | {c['only_a']} | {c['only_b']} |")
    titles = {"bo_sot": "bỏ sót (gốc → gold)", "sua_sai": "sửa sai (gốc → gold, pred)",
              "sua_qua_tay": "sửa quá tay (gốc → pred)"}
    for kind in ["bo_sot", "sua_sai", "sua_qua_tay"]:
        lines += ["", f"## {first}: lỗi {titles[kind]} hay gặp nhất", "", "| lỗi | số lần |", "|---|---|"]
        lines += [f"| `{key}` | {count} |" for key, count in tops[kind]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run đầu tiên là run được phân tích chi tiết")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", type=Path, default=Path("results/error_analysis"))
    args = ap.parse_args(argv)

    pairs = load_split(args.split)
    targets = train_targets(load_split("train"))
    reports = {
        run: run_report(pairs, read_preds(args.results / run / f"{args.split}.jsonl", len(pairs)), targets)
        for run in args.runs
    }
    first, *others = args.runs
    comparisons = {o: compare(reports[first]["_errors"], reports[o]["_errors"]) for o in others}
    tops = {kind: top_errors(reports[first]["_errors"], kind, args.top) for kind in KINDS}
    gold = gold_stats(pairs)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.split}_report.md").write_text(
        render(args.split, gold, reports, comparisons, tops), encoding="utf-8"
    )
    data = {"split": args.split, "gold": gold, "comparisons": comparisons,
            "runs": {k: {f: v for f, v in r.items() if f != "_errors"} for k, r in reports.items()}}
    (args.out / f"{args.split}_report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {args.out / f'{args.split}_report.md'}")


if __name__ == "__main__":
    main()
