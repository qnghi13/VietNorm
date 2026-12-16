"""Giai đoạn B, cấu hình 3–4: dữ liệu train tổng hợp (JSONL {"original", "normalized", "glossary", "source"}).

Thiết kế: docs/superpowers/specs/2026-12-15-da-queries-normalization-design.md, mục "Cấu hình 3–4".
- S1: câu ViLexNorm train có dấu, bỏ dấu TOÀN BỘ phía original; normalized giữ nguyên (nhãn luôn đúng).
- S2: câu hỏi nghiệp vụ SẠCH lấy tự động từ các business dev (trừ 100 câu dev đã gán và câu gần trùng chúng), làm
  nhiễu theo dữ liệu: viết tắt ngược theo từ điển (doanh thu → dthu), rồi bỏ dấu toàn câu hoặc teencode theo bảng
  biến thể của ViLexNorm train (augment). normalized = câu sạch; ô từ điển điền như lúc suy luận (da_eval).
Không dùng câu test, dataset2 hay nháp của Claude. Output chứa câu hỏi của cuộc thi → ghi vào data/ (không commit);
chỉ thống kê (<out>.stats.json, không có câu) là commit được.

python -m vlnorm.da_synth --out data/synthetic_da/da_s42.jsonl --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from vlnorm.align import token_outputs, tokenize
from vlnorm.augment import (
    NoiseConfig,
    build_variant_lexicon,
    kept_forms,
    noisify_pair,
    rule_coverage,
    rule_weights,
    strip_diacritics,
)
from vlnorm.da_data import DEV_BUSINESSES, load_questions, read_sheet
from vlnorm.da_eval import format_glossary, load_glossary, match_glossary
from vlnorm.data import Pair, load_split

_EDGE = re.compile(r"^[^\w]+|[^\w]+$")
_LEAD_LETTERS = re.compile(r"[^\W\d_]*")


def core(token: str) -> str:
    return _EDGE.sub("", token.lower())


def has_marks(text: str) -> bool:
    """Có ít nhất một chữ cái ngoài ASCII (dấu tiếng Việt hoặc đ)."""
    return any(ord(c) > 127 for c in text if c.isalpha())


def strip_all(text: str) -> str:
    return strip_diacritics(text, 1.0, random.Random(0))  # ratio 1 → không phụ thuộc rng


# --------------------------------------------------------------------------- câu sạch


class CleanFilter:
    """Câu được coi là sạch (không cần chuẩn hóa) nếu có dấu và mọi từ đều là từ "thật":
    - phần chữ đứng đầu token (Th5/2025 → th) không phải khóa từ điển;
    - train không hay sửa nó (gặp ≥ 3 lần thì phải bị sửa < 30% số lần: loại đc, z, ni);
    - có trong phía normalized của train (≥ 3 lần: 2 lần thì lọt "sốp", train giữ nó nhưng quy tắc gán sửa thành
      "shop") hoặc trong rulebook.
    Trên 100 câu dev đã gán: mọi câu lọt qua đều thật sự sạch."""

    def __init__(self, train: list[Pair], rulebook: str, glossary: dict[str, list[str]], max_edit_rate: float = 0.3,
                 min_normalized: int = 3):
        self.seen, self.edited = Counter(), Counter()
        for p in train:
            for o, g in zip(tokenize(p.original), token_outputs(p.original, p.normalized)):
                self.seen[core(o)] += 1
                self.edited[core(o)] += o != g
        self.normalized = Counter(core(t) for p in train for t in tokenize(p.normalized))
        self.rulebook = {core(t) for t in rulebook.split()}
        self.glossary = set(glossary)
        self.max_edit_rate = max_edit_rate
        self.min_normalized = min_normalized

    def word_ok(self, token: str) -> bool:
        w = _LEAD_LETTERS.match(core(token)).group(0)
        if not w:
            return True  # số, ngày, emoji
        if w in self.glossary:
            return False
        if self.seen[w] >= 3 and self.edited[w] >= self.max_edit_rate * self.seen[w]:
            return False
        return self.normalized[w] >= self.min_normalized or w in self.rulebook

    def __call__(self, sentence: str) -> bool:
        return has_marks(sentence) and all(self.word_ok(t) for t in tokenize(sentence))


def word_bag(text: str) -> set[str]:
    """Tập từ chữ thường, bỏ dấu: để so câu gần trùng bất kể viết có dấu hay không."""
    return set(re.findall(r"\w+", strip_all(text.lower())))


def near_duplicate(bag: set[str], others: list[set[str]], threshold: float) -> bool:
    return any(len(bag & o) / len(bag | o) >= threshold for o in others if bag | o)


# --------------------------------------------------------------------------- làm nhiễu


def reverse_glossary(glossary: dict[str, list[str]]) -> dict[tuple[str, ...], list[str]]:
    """{("doanh", "thu"): ["dthu", "dt"], ("tháng",): ["th", "thg", "t"], ...}"""
    rev: dict[tuple[str, ...], list[str]] = {}
    for key, meanings in glossary.items():
        for m in meanings:
            rev.setdefault(tuple(m.lower().split()), []).append(key)
    return rev


def abbreviate(sentence: str, rev: dict[tuple[str, ...], list[str]], rng: random.Random,
               p: float = 0.5, p_attach: float = 0.5) -> tuple[str, int]:
    """Thay cụm từ có trong từ điển bằng một viết tắt của nó (xác suất p mỗi chỗ), cụm dài trước. Viết hoa chữ đầu
    nếu cụm gốc viết hoa; viết tắt đứng trước một số thì dính vào số với xác suất p_attach (tháng 7/2026 → th7/2026).
    Trả (câu, số chỗ đã thay)."""
    tokens = sentence.split(" ")
    longest = max((len(k) for k in rev), default=1)
    out, i, n = [], 0, 0
    while i < len(tokens):
        for size in range(min(longest, len(tokens) - i), 0, -1):
            words = tuple(core(t) for t in tokens[i : i + size])
            # dấu câu chỉ được đứng ở cuối cụm (không thay "thu, tháng")
            inner_ok = all(core(t) == t.lower() for t in tokens[i : i + size - 1])
            if words in rev and inner_ok and rng.random() < p:
                key = rng.choice(rev[words])
                if tokens[i][:1].isupper():
                    key = key[:1].upper() + key[1:]
                last = tokens[i + size - 1]
                key += last[len(last.rstrip("?.,!:;)")) :]  # giữ dấu câu ở cuối cụm
                nxt = i + size
                if nxt < len(tokens) and tokens[nxt][:1].isdigit() and key[-1].isalpha() and rng.random() < p_attach:
                    key, nxt = key + tokens[nxt], nxt + 1
                out.append(key)
                i, n = nxt, n + 1
                break
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out), n


class Noiser:
    """Teencode / biến dạng chữ theo ViLexNorm train (augment v2a: không biến dạng ra từ thật)."""

    def __init__(self, train: list[Pair], max_noisy_tokens: int = 2):
        self.config = NoiseConfig(collision_max_edit_rate=0.3, max_noisy_tokens=max_noisy_tokens)
        self.lexicon = build_variant_lexicon(train, self.config.lexicon_min_edit_rate)
        self.weights = rule_weights(rule_coverage(train), self.config.min_matches)
        self.blocked = kept_forms(train, self.config.collision_max_edit_rate, self.config.collision_min_seen)

    def __call__(self, sentence: str, rng: random.Random) -> str:
        out = noisify_pair(Pair(sentence, sentence), self.config, self.lexicon, self.weights, rng, self.blocked)
        return sentence if out is None else out.original


# --------------------------------------------------------------------------- sinh


def make_s1(train: list[Pair], n: int, rng: random.Random) -> list[dict]:
    candidates = [p for p in train if has_marks(p.original) and strip_all(p.original) != p.original]
    return [{"original": strip_all(p.original), "normalized": p.normalized, "glossary": None, "source": "s1"}
            for p in rng.sample(candidates, min(n, len(candidates)))]


def make_s2(clean: list[str], glossary: dict[str, list[str]], noiser: Noiser, rng: random.Random,
            variants: int = 5, p_strip: float = 0.4) -> tuple[list[dict], Counter]:
    """Mỗi câu sạch → 1 bản giữ nguyên (dạy không sửa từ đúng, tên hàng) + tối đa `variants` bản nhiễu khác nhau."""
    rev = reverse_glossary(glossary)
    rows, stats = [], Counter()
    for s in clean:
        seen = {s}
        rows.append({"original": s, "normalized": s, "source": "s2_keep"})
        for _ in range(variants * 3):  # vài lần thử thêm vì có bản ra trùng
            if len(seen) > variants:
                break
            v, n_abbr = abbreviate(s, rev, rng)
            kind = "strip" if rng.random() < p_strip else "teencode"
            v = strip_all(v) if kind == "strip" else noiser(v, rng)
            if v in seen:
                continue
            seen.add(v)
            stats[kind] += 1
            stats["abbreviated_spans"] += n_abbr
            rows.append({"original": v, "normalized": s, "source": f"s2_{kind}"})
    for r in rows:
        r["glossary"] = format_glossary(match_glossary(r["original"], glossary))
    return rows, stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--questions", default="data/new/dataset1/questions.jsonl")
    ap.add_argument("--rulebook", default="data/new/dataset1/rulebook.md")
    ap.add_argument("--dev_sheet", default="data/labeling/dev.csv")
    ap.add_argument("--glossary", default="domains/ban_hang.yaml")
    ap.add_argument("--n_s1", type=int, default=1500, help="số câu ViLexNorm train bỏ dấu (~18%% train; dev DA có 19%% câu không dấu)")
    ap.add_argument("--variants", type=int, default=5, help="số bản nhiễu cho mỗi câu sạch S2")
    ap.add_argument("--dup_threshold", type=float, default=0.5, help="bỏ câu nguồn có độ trùng từ ≥ ngưỡng với câu dev")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    train = load_split("train")  # CHỈ train
    glossary = load_glossary(args.glossary)
    dev = read_sheet(args.dev_sheet)
    dev_ids = {r["id"] for r in dev}
    dev_bags = [word_bag(r["original"]) | word_bag(r["gold"]) for r in dev]
    pool = [r["question"] for r in load_questions(args.questions)
            if r["business_id"] in DEV_BUSINESSES and r["id"] not in dev_ids]
    is_clean = CleanFilter(train, Path(args.rulebook).read_text(encoding="utf-8"), glossary)
    clean = [q for q in pool if is_clean(q)]
    kept = [q for q in clean if not near_duplicate(word_bag(q), dev_bags, args.dup_threshold)]

    s1 = make_s1(train, args.n_s1, rng)
    s2, s2_stats = make_s2(kept, glossary, Noiser(train), rng, variants=args.variants)
    rows = s1 + s2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "seed": args.seed, "n_rows": len(rows), "by_source": dict(Counter(r["source"] for r in rows)),
        "pool": len(pool), "clean": len(clean), "clean_after_dedup": len(kept), "dup_threshold": args.dup_threshold,
        "s2_with_glossary": sum(r["glossary"] is not None for r in s2), **{f"s2_{k}": v for k, v in s2_stats.items()},
        "n_s1": args.n_s1, "variants": args.variants,
    }
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
