"""Sinh dữ liệu train tổng hợp: làm nhiễu thêm câu train để model gặp nhiều kiểu viết biến dạng hơn.

Thiết kế: docs/superpowers/specs/2026-12-10-deformation-augmentation-design.md. Ý chính:
- Âm tiết tiếng Việt được tách thành (phụ âm đầu, vần, thanh) để luật biến dạng chỉ đụng đúng chỗ:
  "xin" → đầu "x" → "sin"; "biết" → vần "iêt" → "bít"; "lỗi" → thanh ngã → "lổi".
- Luật là kiến thức viết tay, nhưng chỉ luật nào khớp đủ cặp sửa THẬT trong train mới được dùng (`rule_coverage`).
- Mọi thống kê chỉ lấy từ train; dev/test không bao giờ được đưa vào đây.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

from vlnorm.align import token_outputs, tokenize
from vlnorm.data import Pair

# ---------------------------------------------------------------- tách / ghép âm tiết

# Dấu thanh là ký tự tổ hợp (dạng NFD); dấu mũ/móc (â, ơ, ư...) KHÔNG nằm ở đây, chúng thuộc về vần.
TONE_MARKS = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
TONE_CHARS = {name: mark for mark, name in TONE_MARKS.items()}
TONE_NAMES = {"huyen": "huyền", "sac": "sắc", "hoi": "hỏi", "nga": "ngã", "nang": "nặng"}

ONSETS = sorted("ngh ng gh gi kh ch nh ph th tr qu b c d đ g h k l m n p r s t v x".split(), key=len, reverse=True)
VOWELS = "aăâeêioôơuưy"
RHYME_RE = re.compile(rf"^([{VOWELS}]{{1,3}})(c|ch|m|n|ng|nh|p|t)?$")
LETTERS = set("abcdđeghiklmnopqrstuvxy" + "ăâêôơư")
HAT_VOWELS = "ăâêôơư"  # nguyên âm mang mũ/móc: dấu thanh ưu tiên đặt lên chúng
OPEN_SECOND = ("oa", "oe", "uy")  # vần mở mà kiểu mới đặt dấu ở nguyên âm thứ hai (hoà), kiểu cũ ở thứ nhất (hòa)


def split_syllable(word: str) -> tuple[str, str, str] | None:
    """"người" → ("ng", "ươi", "huyen"). None nếu không phải một âm tiết tiếng Việt (tiếng Anh, số, dấu câu...)."""
    decomposed = unicodedata.normalize("NFD", word.lower())
    tones = [TONE_MARKS[c] for c in decomposed if c in TONE_MARKS]
    if len(tones) > 1:
        return None
    base = unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in TONE_MARKS))
    if not base or not set(base) <= LETTERS:
        return None
    onset = next((o for o in ONSETS if base.startswith(o)), "")
    rhyme = base[len(onset):]
    if onset == "gi" and not any(c in VOWELS for c in rhyme):  # "gì", "gìn": "i" là nguyên âm của vần
        onset, rhyme = "g", base[1:]
    if onset == "qu" and not rhyme:
        return None
    if not RHYME_RE.match(rhyme):
        return None
    return onset, rhyme, tones[0] if tones else ""


def _tone_index(rhyme: str, old_style: bool) -> int:
    """Vị trí (trong vần) của nguyên âm mang dấu thanh."""
    m = RHYME_RE.match(rhyme)
    vowels, coda = (m.group(1), m.group(2)) if m else (rhyme, None)
    hats = [i for i, c in enumerate(vowels) if c in HAT_VOWELS]
    if hats:
        return hats[-1]  # "người" → ơ, "tiếng" → ê, "cứu" → ư
    if coda:
        return len(vowels) - 1  # "hoàn", "thuận"
    if len(vowels) == 3:
        return 1  # "ngoài", "khuỷu"
    if len(vowels) == 2:
        return 0 if old_style or vowels not in OPEN_SECOND else 1
    return 0


def join_syllable(onset: str, rhyme: str, tone: str, old_style: bool = False) -> str:
    """Ngược với split_syllable. Dấu thanh đặt theo kiểu mới ("hoà"), hoặc kiểu cũ ("hòa") nếu old_style."""
    if not tone:
        return onset + rhyme
    i = _tone_index(rhyme, old_style)
    return unicodedata.normalize("NFC", onset + rhyme[: i + 1] + TONE_CHARS[tone] + rhyme[i + 1:])


def uses_old_style(word: str) -> bool:
    """True nếu từ đặt dấu kiểu cũ ở vần mở oa/oe/uy ("hòa", "thúy"). Train dùng cả hai kiểu, nên giữ theo từ gốc."""
    parts = split_syllable(word)
    if parts is None or not parts[2] or parts[1] not in OPEN_SECOND:
        return False
    return unicodedata.normalize("NFC", word.lower()) == join_syllable(*parts, old_style=True)


def apply_case(template: str, word: str) -> str:
    """Chép kiểu hoa/thường của template sang word: "Rồi" → "Gồi", "KHÔNG" → "HÔNG"."""
    if len(template) > 1 and template.isupper():
        return word.upper()
    if template[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def split_core(token: str) -> tuple[str, str, str]:
    """'"Chết!!' → ('"', 'Chết', '!!'): tách dấu câu dính ở đầu/cuối khỏi phần chữ."""
    start = 0
    while start < len(token) and not token[start].isalpha():
        start += 1
    end = len(token)
    while end > start and not token[end - 1].isalpha():
        end -= 1
    return token[:start], token[start:end], token[end:]


# ---------------------------------------------------------------- luật biến dạng
# Mỗi luật: (đầu, vần, thanh) → các (đầu, vần, thanh) mới. Tên luật "<vị trí>:<từ>→<thành>"; vị trí là
# đầu / cuối / vần / mũ / thanh. Danh sách này là ứng viên: rule_coverage quyết định luật nào thật sự được dùng.

Parts = tuple[str, str, str]


def _onset_rule(src: str, dst: str) -> Callable[[str, str, str], list[Parts]]:
    def rule(onset: str, rhyme: str, tone: str) -> list[Parts]:
        if onset == src or (src == "gi" and onset == "g" and rhyme.startswith("i")):  # "gì" → "zì"
            return [(dst, rhyme, tone)]
        return []

    return rule


def _coda_rule(src: str, dst: str) -> Callable[[str, str, str], list[Parts]]:
    def rule(onset: str, rhyme: str, tone: str) -> list[Parts]:
        m = RHYME_RE.match(rhyme)
        if m and m.group(2) == src:
            return [(onset, m.group(1) + dst, tone)]
        if src == "i" and not (m and m.group(2)) and len(rhyme) > 1 and rhyme.endswith("i"):  # "tôi" → "tôy"
            return [(onset, rhyme[:-1] + dst, tone)]
        return []

    return rule


def _rhyme_rule(pattern: str, repl: str) -> Callable[[str, str, str], list[Parts]]:
    regex = re.compile(pattern)

    def rule(onset: str, rhyme: str, tone: str) -> list[Parts]:
        new = regex.sub(repl, rhyme, count=1)
        return [(onset, new, tone)] if new != rhyme else []

    return rule


def _hat_rule(src: str, dst: str) -> Callable[[str, str, str], list[Parts]]:
    def rule(onset: str, rhyme: str, tone: str) -> list[Parts]:
        if src == "đ":
            return [("d" + onset[1:], rhyme, tone)] if onset == "đ" else []
        return [(onset, rhyme.replace(src, dst), tone)] if src in rhyme else []

    return rule


def _tone_rule(src: str | None, dst: str) -> Callable[[str, str, str], list[Parts]]:
    def rule(onset: str, rhyme: str, tone: str) -> list[Parts]:
        if tone and (src is None or tone == src) and tone != dst:
            return [(onset, rhyme, dst)]
        return []

    return rule


ONSET_RULES = [("x", "s"), ("s", "x"), ("ch", "tr"), ("tr", "ch"), ("d", "z"), ("d", "j"), ("gi", "z"), ("gi", "j"),
               ("gi", "d"), ("r", "g"), ("r", "z"), ("r", "d"), ("v", "d"), ("v", "z"), ("qu", "w"), ("ph", "f"),
               ("kh", "k"), ("kh", "h"), ("ngh", "ng"), ("th", "t"), ("nh", "n"), ("l", "n"), ("n", "l")]
CODA_RULES = [("n", "ng"), ("ng", "n"), ("c", "t"), ("t", "c"), ("nh", "n"), ("ch", "t"), ("i", "y")]
RHYME_RULES = [("ôi→ui", r"^ôi$", "ui"), ("ơi→ui", r"^ơi$", "ui"), ("uô→u", r"^uô", "u"), ("ươ→ư", r"^ươ", "ư"),
               ("iê→i", r"^iê", "i"), ("yê→i", r"^yê", "i"), ("ay→ai", r"^ay$", "ai"), ("ê→i", r"^ê", "i"),
               ("ây→i", r"^ây$", "i")]
HAT_RULES = [("â", "a"), ("ă", "a"), ("ê", "e"), ("ô", "o"), ("ơ", "o"), ("ư", "u"), ("đ", "d")]
TONE_RULES = [("nga", "hoi"), ("hoi", "nga"), ("sac", "nang"), ("nang", "sac")]

RULES: dict[str, Callable[[str, str, str], list[Parts]]] = {
    **{f"đầu:{s}→{d}": _onset_rule(s, d) for s, d in ONSET_RULES},
    **{f"cuối:{s}→{d}": _coda_rule(s, d) for s, d in CODA_RULES},
    **{f"vần:{name}": _rhyme_rule(p, r) for name, p, r in RHYME_RULES},
    **{f"mũ:{s}→{d}": _hat_rule(s, d) for s, d in HAT_RULES},
    **{f"thanh:{TONE_NAMES[s]}→{TONE_NAMES[d]}": _tone_rule(s, d) for s, d in TONE_RULES},
    "thanh:bỏ": _tone_rule(None, ""),
}


@lru_cache(maxsize=200_000)
def rule_variants(word: str, rule: str) -> list[str]:
    """Các biến thể (chữ thường) mà luật tạo ra từ một âm tiết chuẩn; [] nếu luật không áp được."""
    word = unicodedata.normalize("NFC", word.lower())
    parts = split_syllable(word)
    if parts is None:
        return []
    old = uses_old_style(word)
    out = []
    for new in RULES[rule](*parts):
        variant = join_syllable(*new, old_style=old)
        if variant != word and variant not in out:
            out.append(variant)
    return out


def _one_to_one_edits(pairs: list[Pair]) -> list[tuple[str, str]]:
    """(gốc, gold) chữ thường, bỏ dấu câu bao quanh, của các token mà gold sửa 1-1 (không tính 1-n)."""
    edits = []
    for pair in pairs:
        for o, g in zip(tokenize(pair.original), token_outputs(pair.original, pair.normalized)):
            if g == o or not g or " " in g:
                continue
            co, cg = split_core(o)[1].lower(), split_core(g)[1].lower()
            if co and cg and co != cg:
                edits.append((co, cg))
    return edits


def _form_counts(pairs: list[Pair]) -> tuple[Counter[str], Counter[str]]:
    """Mỗi cách viết (chữ thường, bỏ dấu câu bao quanh) gặp bao nhiêu lần trong `pairs`, bị gold sửa bao nhiêu lần."""
    seen, edited = Counter(), Counter()
    for pair in pairs:
        for o, g in zip(tokenize(pair.original), token_outputs(pair.original, pair.normalized)):
            core = split_core(o)[1].lower()
            seen[core] += 1
            edited[core] += split_core(g)[1].lower() != core
    return seen, edited


def kept_forms(pairs: list[Pair], max_edit_rate: float, min_seen: int = 3) -> frozenset[str]:
    """Các cách viết mà train (hãy truyền train) gặp ≥ min_seen lần và sửa < max_edit_rate số lần: đó là TỪ THẬT
    ("thi" thi cử: giữ 91/92 lần), không phải kiểu viết nhiễu. Biến dạng ra một từ như vậy ("thì" → "thi") sẽ dạy
    model sửa một từ đúng → sửa quá tay; `_noisify` dùng tập này để chặn."""
    seen, edited = _form_counts(pairs)
    return frozenset(f for f, n in seen.items() if f and n >= min_seen and edited[f] < max_edit_rate * n)


def build_variant_lexicon(pairs: list[Pair], min_edit_rate: float = 0.0) -> dict[str, Counter[str]]:
    """Từ chuẩn → các cách viết nhiễu đã gặp (đếm số lần), CHỈ từ các cặp được truyền vào (hãy truyền train).

    min_edit_rate: chỉ giữ cách viết mà train sửa (thành bất cứ gì) ít nhất tỉ lệ này số lần nó xuất hiện.
    Loại được các chỗ người gán nhãn VIẾT LẠI chứ không phải sửa chính tả: "là" chỉ một lần bị đổi thành "thì",
    còn hàng nghìn lần được giữ nguyên → dùng "là" làm nhiễu cho "thì" sẽ dạy model sửa quá tay.
    """
    lexicon: dict[str, Counter[str]] = {}
    for co, cg in _one_to_one_edits(pairs):
        lexicon.setdefault(cg, Counter())[co] += 1
    if min_edit_rate <= 0:
        return lexicon
    seen, edited = _form_counts(pairs)
    filtered = {}
    for gold, variants in lexicon.items():
        kept = Counter({v: n for v, n in variants.items() if edited[v] >= min_edit_rate * seen[v]})
        if kept:
            filtered[gold] = kept
    return filtered


def rule_coverage(pairs: list[Pair]) -> dict[str, dict]:
    """Mỗi luật giải thích được bao nhiêu cặp sửa thật: luật áp lên gold ra đúng token gốc ("rồi" →r→g→ "gồi")."""
    coverage = {rule: {"matches": 0, "examples": []} for rule in RULES}
    for co, cg in _one_to_one_edits(pairs):
        for rule in RULES:
            if co in rule_variants(cg, rule):
                coverage[rule]["matches"] += 1
                example = f"{co}→{cg}"
                if example not in coverage[rule]["examples"] and len(coverage[rule]["examples"]) < 5:
                    coverage[rule]["examples"].append(example)
    return coverage


def strip_diacritics(text: str, ratio: float, rng: random.Random) -> str:
    """Bỏ mọi dấu (thanh, mũ, móc, đ→d) ở khoảng `ratio` phần các âm tiết."""
    out = []
    for token in text.split(" "):
        if rng.random() < ratio:
            token = "".join(c for c in unicodedata.normalize("NFD", token) if not unicodedata.combining(c))
            token = unicodedata.normalize("NFC", token.replace("đ", "d").replace("Đ", "D"))
        out.append(token)
    return " ".join(out)


# ---------------------------------------------------------------- làm nhiễu câu

KINDS = ("lexicon", "rule", "tone", "strip", "elongate", "split")
DEFAULT_KIND_WEIGHTS = {"lexicon": 0.35, "rule": 0.30, "tone": 0.15, "strip": 0.10, "elongate": 0.07, "split": 0.03}
MAX_TRIES = 5  # số lần bốc lại loại nhiễu khi loại vừa bốc không áp được cho token


@dataclass(frozen=True)
class NoiseConfig:
    p_token: float = 0.15  # xác suất mỗi token đủ điều kiện bị làm nhiễu (~ tỉ lệ token cần sửa trong dữ liệu thật)
    kind_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_KIND_WEIGHTS))
    min_matches: int = 3  # luật khớp ít hơn số cặp sửa thật này trong train thì bị loại
    p_second_rule: float = 0.25  # xác suất áp thêm luật thứ hai, khác vị trí ("rồi" → "gồi" → "gòi")
    lexicon_min_edit_rate: float = 0.3  # xem build_variant_lexicon; 0.3 giữ 97% lượt dùng, 0.5 loại nhầm "dậy→vậy"
    # v2 (mặc định TẮT → dữ liệu giống hệt bản đầu): xem kept_forms; 0.3 = cùng ngưỡng với bộ lọc từ điển
    collision_max_edit_rate: float = 0.0
    collision_min_seen: int = 3
    # None: mỗi token đủ điều kiện bị làm nhiễu với xác suất p_token (bản đầu, mật độ lỗi ~31% so với 16% của câu thật).
    # Số k: bỏ p_token, làm nhiễu đúng k token ngẫu nhiên mỗi câu (k=1 → mật độ ~24%)
    max_noisy_tokens: int | None = None

    def with_kinds(self, kinds) -> NoiseConfig:
        """Chỉ giữ các loại nhiễu có tên trong `kinds` (trọng số các loại khác = 0)."""
        unknown = set(kinds) - set(KINDS)
        if unknown:
            raise ValueError(f"Loại nhiễu không có: {sorted(unknown)}; chọn trong {KINDS}")
        return replace(self, kind_weights={k: w if k in kinds else 0.0 for k, w in self.kind_weights.items()})


def rule_weights(coverage: dict[str, dict], min_matches: int) -> dict[str, float]:
    """Trọng số bốc luật = căn bậc hai số cặp khớp: luật phổ biến không lấn hết luật hiếm
    (kiểu viết hiếm mới là cái model thiếu). Luật dưới ngưỡng bị loại."""
    return {rule: math.sqrt(c["matches"]) for rule, c in coverage.items() if c["matches"] >= min_matches}


def _pick_rule(word: str, weights: dict[str, float], allowed, rng: random.Random) -> tuple[str, str] | None:
    """Bốc một luật (theo trọng số) trong số luật áp được cho `word`; trả (luật, biến thể)."""
    options = [(rule, variants) for rule, w in weights.items() if allowed(rule) and (variants := rule_variants(word, rule))]
    if not options:
        return None
    rule, variants = rng.choices(options, weights=[weights[r] for r, _ in options])[0]
    return rule, rng.choice(variants)


def _deform_core(core: str, kind: str, lexicon, weights, rng: random.Random, p_second_rule: float) -> str | None:
    word = core.lower()
    if kind == "lexicon":
        variants = lexicon.get(word)
        if not variants:
            return None
        return apply_case(core, rng.choices(list(variants), weights=list(variants.values()))[0])
    if kind in ("rule", "tone"):
        is_tone = kind == "tone"
        picked = _pick_rule(word, weights, lambda r: r.startswith("thanh:") == is_tone, rng)
        if picked is None:
            return None
        rule, variant = picked
        if kind == "rule" and rng.random() < p_second_rule:  # luật thứ hai ở vị trí khác
            group = rule.split(":")[0]
            second = _pick_rule(variant, weights, lambda r: r.split(":")[0] != group, rng)
            if second is not None:
                variant = second[1]
        return apply_case(core, variant)
    if kind == "strip":
        return strip_diacritics(core, 1.0, rng)
    if kind == "elongate":
        return core + core[-1] * rng.randint(2, 5)
    if kind == "split":
        return None if len(core) < 2 else rng.choice([" ", "."]).join(core)
    raise ValueError(f"Loại nhiễu không có: {kind}")


def deform_token(token: str, kind: str, lexicon, weights: dict[str, float], rng: random.Random,
                 p_second_rule: float = 0.25) -> str | None:
    """Làm nhiễu MỘT token theo loại `kind`; giữ nguyên dấu câu dính ở đầu/cuối và kiểu hoa/thường.
    None nếu loại này không áp được hoặc không đổi gì."""
    token = unicodedata.normalize("NFC", token)  # dạng NFD: dấu thanh tách rời ở cuối sẽ bị coi là "dấu câu"
    prefix, core, suffix = split_core(token)
    if not core or split_syllable(core) is None:
        return None
    new = _deform_core(core, kind, lexicon, weights, rng, p_second_rule)
    if not new or new == core:
        return None
    return prefix + new + suffix


def _eligible(token: str, gold: str) -> bool:
    """Token được phép làm nhiễu: gold giữ nguyên nó, không phải hashtag/@mention, phần chữ là âm tiết tiếng Việt."""
    if gold != token or "#" in token or "@" in token:
        return False
    core = split_core(token)[1]
    return bool(core) and split_syllable(core) is not None


def _noisify(pair: Pair, config: NoiseConfig, lexicon, weights, rng: random.Random,
             blocked: frozenset[str] = frozenset()) -> tuple[Pair | None, Counter]:
    """Trả (cặp tổng hợp hoặc None, số token bị đổi theo loại nhiễu + "blocked": số biến dạng bị chặn vì ra từ thật)."""
    tokens = tokenize(pair.original)
    golds = token_outputs(pair.original, pair.normalized)
    eligible = [i for i, (t, g) in enumerate(zip(tokens, golds)) if _eligible(t, g)]
    kinds = [k for k in KINDS if config.kind_weights.get(k, 0) > 0]
    used: Counter = Counter()
    if not eligible or not kinds:
        return None, used

    def try_deform(i: int, every_kind: bool = False) -> bool:
        nonlocal rejected
        if every_kind:  # thử lần lượt MỌI loại, thứ tự ngẫu nhiên theo trọng số → chắc chắn đổi được nếu có loại áp được
            left, order = list(kinds), []
            while left:
                order.append(rng.choices(left, weights=[config.kind_weights[k] for k in left])[0])
                left.remove(order[-1])
        else:
            order = rng.choices(kinds, weights=[config.kind_weights[k] for k in kinds], k=MAX_TRIES)
        for kind in order:
            new = deform_token(tokens[i], kind, lexicon, weights, rng, config.p_second_rule)
            if new is None:
                continue
            # chặn biến dạng ra một từ thật train để nguyên; "split" có dấu cách thì model học GỘP, không phải va chạm
            if blocked and " " not in new and split_core(new)[1].lower() in blocked:
                rejected += 1
                continue
            tokens[i] = new
            used[kind] += 1
            return True
        return False

    rejected = 0
    if config.max_noisy_tokens is None:
        for i in eligible:
            if rng.random() < config.p_token:
                try_deform(i)
        want = 0 if used else 1  # câu nào cũng phải có ít nhất một chỗ nhiễu mới, không thì chỉ là bản sao câu train
    else:
        want = config.max_noisy_tokens
    if want:  # chỉ xáo khi cần: giữ nguyên chuỗi số ngẫu nhiên của bản đầu → dữ liệu mặc định không đổi
        order = eligible[:]
        rng.shuffle(order)
        done = 0
        for i in order:
            if try_deform(i, every_kind=True):
                done += 1
                if done == want:
                    break
    if rejected:
        used["blocked"] += rejected
    if not any(used[k] for k in KINDS):
        return None, used
    # normalized giữ NGUYÊN của câu train: đáp án luôn đúng, kể cả khi "split" làm đổi số token
    return Pair(" ".join(tokens), pair.normalized), used


def noisify_pair(pair: Pair, config: NoiseConfig, lexicon, weights: dict[str, float],
                 rng: random.Random, blocked: frozenset[str] = frozenset()) -> Pair | None:
    """Một cặp tổng hợp: original bị làm nhiễu thêm ở các token gold giữ nguyên, normalized không đổi.
    None nếu câu không có token nào làm nhiễu được. `blocked`: các cách viết không được tạo ra (xem kept_forms)."""
    return _noisify(pair, config, lexicon, weights, rng, blocked)[0]


def generate(pairs: list[Pair], config: NoiseConfig, seed: int) -> tuple[list[Pair], dict[str, int]]:
    """Mỗi câu trong `pairs` (hãy truyền train) → tối đa một cặp tổng hợp. Từ điển biến thể và trọng số luật
    cũng dựng từ chính `pairs`. Trả (các cặp, thống kê: số token bị đổi theo loại, số cặp, số câu bị bỏ)."""
    lexicon = build_variant_lexicon(pairs, config.lexicon_min_edit_rate)
    weights = rule_weights(rule_coverage(pairs), config.min_matches)
    blocked = (kept_forms(pairs, config.collision_max_edit_rate, config.collision_min_seen)
               if config.collision_max_edit_rate > 0 else frozenset())
    rng = random.Random(seed)
    out, stats = [], Counter({k: 0 for k in (*KINDS, "blocked")})
    for pair in pairs:
        new, used = _noisify(pair, config, lexicon, weights, rng, blocked)
        if new is not None:
            out.append(new)
            stats.update(used)
    return out, {**stats, "pairs": len(out), "skipped": len(pairs) - len(out)}
