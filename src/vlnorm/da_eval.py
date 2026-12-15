"""Giai đoạn B, cấu hình 1–2: model giai đoạn A (adapter LoRA) chuẩn hóa câu hỏi DA-Agent, có / không có từ điển.

Thiết kế: docs/superpowers/specs/2026-12-15-da-queries-normalization-design.md. Câu hỏi là dữ liệu cuộc thi nên
prediction (có nguyên văn câu) ghi vào outputs/da/<run>/ (không commit); results/da/<run>/ chỉ có metric và config.
results/da lồng một cấp nên vlnorm.summary không trộn vào bảng ViLexNorm.

python -m vlnorm.da_eval run --model google/gemma-4-E2B-it --adapter <adapter> --load_in_4bit --batch_size 1 \\
    --sheet data/labeling/dev.csv --glossary domains/ban_hang.yaml --name gemma4-e2b_r16_gloss_s42
python -m vlnorm.da_eval score --sheet data/labeling/dev.csv --name gemma4-e2b_r16_gloss_s42   # chấm lại khi sửa nhãn
python -m vlnorm.da_eval compare --sheet data/labeling/dev.csv --a gemma4-e2b_r16_gloss_s42 --b gemma4-e2b_r16_s42

Ô "Từ điển:" của prompt (giữ chỗ từ giai đoạn A) chỉ nhận các mục có viết tắt xuất hiện trong câu; câu không khớp mục
nào nhận "(không có)" như lúc train, nên cấu hình 1 và 2 chỉ khác nhau ở các câu đó.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import time
from pathlib import Path

from vlnorm.align import token_outputs, tokenize
from vlnorm.da_data import read_sheet
from vlnorm.data import Pair
from vlnorm.io_utils import read_preds, save_json
from vlnorm.metrics import bootstrap_err, paired_bootstrap, score
from vlnorm.prompts import build_messages

RESULTS_DIR = Path("results/da")
PREDS_DIR = Path("outputs/da")
# postprocess của giai đoạn A trả về câu gốc khi output dài hơn 1,5 lần (bắt vòng lặp lặp từ). Mở rộng viết tắt làm câu
# dài ra: chính gold của 3/100 câu dev dài 1,6 lần ("dthu th7 bnhiu" → "doanh thu tháng 7 bao nhiêu") → nới thành 2.
MAX_RATIO = 2.0
MEANING_SEP = " / "
ENTRY_SEP = "; "
_EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
_LETTERS_DIGITS = re.compile(r"([^\W\d_]+)(\d*)")


# --------------------------------------------------------------------------- từ điển


def load_glossary(path: str | Path) -> dict[str, list[str]]:
    """domains/*.yaml → {viết tắt chữ thường: [nghĩa, ...]} (nghĩa hay gặp nhất đứng trước)."""
    import unicodedata

    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    nfc = lambda s: unicodedata.normalize("NFC", str(s))  # noqa: E731
    return {nfc(k).lower(): [nfc(m) for m in v] for k, v in raw.items()}


def candidate_keys(token: str) -> list[str]:
    """Các khóa từ điển có thể ứng với một token, cụ thể trước: "T5/2025," → ["t5/2025", "t5", "t"];
    "dt?" → ["dt"]; "th7" → ["th7", "th"]. Phần số không bao giờ bị đổi, chỉ dùng để tìm khóa."""
    t = _EDGE_PUNCT.sub("", token.lower())
    keys = [t] if t else []
    m = _LETTERS_DIGITS.match(t)
    if m:
        letters, digits = m.groups()
        if digits and digits[0] in "0123456789":
            keys.append(letters + digits[0])  # t5/2025 → t5 (khóa t2..t7)
        keys.append(letters)
    return list(dict.fromkeys(keys))


def token_key(token: str, glossary: dict[str, list[str]]) -> str | None:
    """Khóa từ điển cụ thể nhất khớp với token, hoặc None."""
    return next((k for k in candidate_keys(token) if k in glossary), None)


def match_glossary(sentence: str, glossary: dict[str, list[str]]) -> dict[str, list[str]]:
    """Các mục từ điển xuất hiện trong câu, theo thứ tự xuất hiện lần đầu."""
    found: dict[str, list[str]] = {}
    for tok in tokenize(sentence):
        k = token_key(tok, glossary)
        if k is not None and k not in found:
            found[k] = glossary[k]
    return found


def format_glossary(entries: dict[str, list[str]]) -> str | None:
    """{"dt": ["doanh thu", "điện thoại"], "ck": ["chuyển khoản"]} → "dt = doanh thu / điện thoại; ck = chuyển khoản".
    Không có mục nào → None (build_messages điền "(không có)", đúng như lúc train)."""
    if not entries:
        return None
    return ENTRY_SEP.join(f"{k} = {MEANING_SEP.join(v)}" for k, v in entries.items())


def build_da_messages(original: str, glossary: dict[str, list[str]] | None) -> list[dict]:
    text = format_glossary(match_glossary(original, glossary)) if glossary else None
    return build_messages(original, glossary=text, output_format="sentence")


# --------------------------------------------------------------------------- nhãn


def load_labeled(sheet: str | Path, allow_unfinished: bool = False) -> tuple[list[str], list[Pair]]:
    """File gán nhãn (da_data) → (ids, [Pair(original, gold)]) theo thứ tự trong file.
    Mặc định mọi dòng phải có done = 1: không chấm trên nhãn chưa duyệt (với test: khóa nhãn trước khi chạy)."""
    import unicodedata

    rows = read_sheet(sheet)
    unfinished = [r["id"] for r in rows if r["done"].strip() != "1"]
    if unfinished and not allow_unfinished:
        raise ValueError(f"{sheet}: {len(unfinished)} câu chưa có done = 1 (ví dụ {unfinished[:3]})")
    empty = [r["id"] for r in rows if not r["gold"].strip()]
    if empty:
        raise ValueError(f"{sheet}: {len(empty)} câu có gold rỗng (ví dụ {empty[:3]})")
    nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731
    return [r["id"] for r in rows], [Pair(nfc(r["original"]), nfc(r["gold"])) for r in rows]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- chấm điểm


def da_scores(pairs: list[Pair], preds: list[str], glossary: dict[str, list[str]] | None = None,
              n_bootstrap: int = 1000, seed: int = 0) -> dict:
    """Metric của spec: ERR/P/R (+ CI 95%) trên toàn tập và riêng câu có lỗi; sửa quá tay (token gold giữ nguyên mà
    model đổi) trên toàn tập và riêng câu sạch; độ chính xác trên token là viết tắt trong từ điển (nhập nhằng ≥ 2
    nghĩa / một nghĩa) mà gold có sửa."""
    originals, golds = [p.original for p in pairs], [p.normalized for p in pairs]
    result = dataclasses.asdict(score(originals, golds, preds))
    if n_bootstrap > 0:
        result["err_ci"] = list(bootstrap_err(originals, golds, preds, n=n_bootstrap, seed=seed))
    result["n_sentences"] = len(pairs)

    noisy = [i for i, p in enumerate(pairs) if tokenize(p.original) != tokenize(p.normalized)]
    noisy_set = set(noisy)
    clean = {i for i in range(len(pairs)) if i not in noisy_set}
    if noisy:
        result["noisy"] = {
            **dataclasses.asdict(score(*([lst[i] for i in noisy] for lst in (originals, golds, preds)))),
            "n_sentences": len(noisy),
        }

    over = {"tokens": 0, "clean_tokens": 0, "clean_sentences": 0}
    gloss = {"ambiguous": [0, 0], "unambiguous": [0, 0]}  # [đúng, tổng]
    need = need_in_glossary = 0
    for i, (o_s, g_s, p_s) in enumerate(zip(originals, golds, preds)):
        triples = list(zip(tokenize(o_s), token_outputs(o_s, g_s), token_outputs(o_s, p_s)))
        n_over = sum(g == o and p != o for o, g, p in triples)
        over["tokens"] += n_over
        if i in clean:
            over["clean_tokens"] += n_over
            over["clean_sentences"] += n_over > 0
        for o, g, p in triples:
            if g == o:
                continue
            need += 1
            k = token_key(o, glossary) if glossary else None
            if k is None:
                continue
            need_in_glossary += 1
            bucket = gloss["ambiguous" if len(glossary[k]) > 1 else "unambiguous"]
            bucket[0] += p == g
            bucket[1] += 1
    result["overcorrection"] = {**over, "n_clean_sentences": len(clean)}
    if glossary:
        result["glossary_tokens"] = {
            name: {"accuracy": c / n if n else None, "n": n} for name, (c, n) in gloss.items()
        }
        result["glossary_coverage"] = need_in_glossary / need if need else None  # token cần sửa có khóa trong từ điển
    return result


# --------------------------------------------------------------------------- CLI


def _paths(name: str, split: str, results_dir: Path, preds_dir: Path) -> dict[str, Path]:
    return {
        "preds": preds_dir / name / f"{split}.jsonl",
        "ids": preds_dir / name / f"{split}_ids.json",
        "metrics": results_dir / name / f"{split}_metrics.json",
        "config": results_dir / name / f"{split}_config.json",
    }


def _load_preds(name: str, split: str, ids: list[str], results_dir: Path, preds_dir: Path) -> list[str]:
    p = _paths(name, split, results_dir, preds_dir)
    saved = json.loads(p["ids"].read_text(encoding="utf-8"))
    if saved != ids:
        raise ValueError(f"{p['ids']}: thứ tự câu khác file gán nhãn hiện tại (file nhãn bị sắp xếp lại?)")
    return read_preds(p["preds"], n_expected=len(ids))


def cmd_score(args: argparse.Namespace) -> dict:
    split = Path(args.sheet).stem
    ids, pairs = load_labeled(args.sheet, args.allow_unfinished)
    p = _paths(args.name, split, args.results_dir, args.preds_dir)
    config = json.loads(p["config"].read_text(encoding="utf-8"))
    glossary = load_glossary(args.glossary or config["glossary"] or "domains/ban_hang.yaml")
    preds = _load_preds(args.name, split, ids, args.results_dir, args.preds_dir)
    metrics = {**da_scores(pairs, preds, glossary), "sheet_sha256": sha256_file(args.sheet)}
    save_json(p["metrics"], metrics)
    print(f"{args.name} {split}: ERR={metrics['err']:.4f} {metrics.get('err_ci')} P={metrics['precision']:.4f} "
          f"R={metrics['recall']:.4f} sửa quá tay={metrics['overcorrection']['tokens']} token")
    return metrics


def cmd_run(args: argparse.Namespace) -> None:
    import torch

    from functools import partial

    from vlnorm.infer_llm import chat_generate, generate_batch, load_for_inference
    from vlnorm.io_utils import write_preds
    from vlnorm.prompts import postprocess

    split = Path(args.sheet).stem
    ids, pairs = load_labeled(args.sheet, args.allow_unfinished)
    ids, pairs = ids[: args.max_eval], pairs[: args.max_eval]
    glossary = load_glossary(args.glossary) if args.glossary else None
    conversations = [build_da_messages(p.original, glossary) for p in pairs]

    model, tokenizer = load_for_inference(args.model, args.adapter, args.load_in_4bit)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    raws, regenerated = chat_generate(model, tokenizer, conversations, [p.original for p in pairs], args.batch_size,
                                      generate=partial(generate_batch, output_format="sentence"))
    seconds = time.time() - t0
    preds = [postprocess(p.original, raw, max_ratio=args.max_ratio) for p, raw in zip(pairs, raws)]

    p = _paths(args.name, split, args.results_dir, args.preds_dir)
    write_preds(p["preds"], preds, raws=raws)
    save_json(p["ids"], ids)  # type: ignore[arg-type]
    save_json(p["config"], {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
        "split": split,
        "n_sentences": len(pairs),
        "sheet_sha256": sha256_file(args.sheet),
        "glossary_sha256": sha256_file(args.glossary) if args.glossary else None,
        "n_with_glossary": sum(bool(match_glossary(p_.original, glossary)) for p_ in pairs) if glossary else 0,
        "infer_seconds": round(seconds, 1),
        "seconds_per_sentence": round(seconds / max(len(pairs), 1), 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "n_regenerated": regenerated,
    })
    if args.max_eval is None:
        cmd_score(argparse.Namespace(**{**vars(args), "glossary": args.glossary}))


def cmd_compare(args: argparse.Namespace) -> dict:
    """Paired bootstrap ERR_a − ERR_b trên cùng các câu."""
    split = Path(args.sheet).stem
    ids, pairs = load_labeled(args.sheet, args.allow_unfinished)
    a = _load_preds(args.a, split, ids, args.results_dir, args.preds_dir)
    b = _load_preds(args.b, split, ids, args.results_dir, args.preds_dir)
    res = paired_bootstrap([p.original for p in pairs], [p.normalized for p in pairs], a, b, n=args.n, seed=0)
    res = {"a": args.a, "b": args.b, "split": split, "n_bootstrap": args.n, **res}
    print(json.dumps(res, ensure_ascii=False))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(s: argparse.ArgumentParser) -> None:
        s.add_argument("--sheet", required=True, help="data/labeling/{dev,test}.csv; tên file là tên split")
        s.add_argument("--allow_unfinished", action="store_true", help="cho chạy khi còn câu chưa done (chỉ để thử)")
        s.add_argument("--results_dir", type=Path, default=RESULTS_DIR)
        s.add_argument("--preds_dir", type=Path, default=PREDS_DIR)

    r = sub.add_parser("run", help="sinh và chấm")
    common(r)
    r.add_argument("--model", required=True)
    r.add_argument("--adapter", type=Path)
    r.add_argument("--glossary", help="domains/ban_hang.yaml (bỏ trống = cấu hình 1, ô từ điển luôn trống)")
    r.add_argument("--name", required=True, help="tên run, ví dụ gemma4-e2b_r16_gloss_s42")
    r.add_argument("--load_in_4bit", action="store_true")
    r.add_argument("--batch_size", type=int, default=16)
    r.add_argument("--max_eval", type=int, help="chỉ chạy N câu đầu (thử nhanh, không chấm)")
    r.add_argument("--max_ratio", type=float, default=MAX_RATIO, help="ngưỡng độ dài của postprocess")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("score", help="chấm lại prediction đã có (vd sau khi sửa nhãn)")
    common(s)
    s.add_argument("--name", required=True)
    s.add_argument("--glossary", help="từ điển cho metric viết tắt; mặc định lấy từ config của run")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("compare", help="paired bootstrap giữa hai run")
    common(c)
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--n", type=int, default=2000)
    c.set_defaults(func=cmd_compare)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
