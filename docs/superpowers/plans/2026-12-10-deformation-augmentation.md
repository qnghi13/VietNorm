# Kế hoạch triển khai: dữ liệu tổng hợp biến dạng chữ

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sinh 8372 cặp train tổng hợp, mỗi cặp là (câu original bị làm nhiễu thêm, normalized giữ nguyên), rồi đo trên Kaggle xem cách này có tăng ERR dev của Gemma-4-E2B không, giữ nguyên 1048 bước train.

**Architecture:**
- `augment.py`: tách âm tiết tiếng Việt thành phụ âm đầu / vần / thanh, áp 6 loại nhiễu, đối chiếu luật với train.
- `make_synthetic.py` (CLI): ghi file JSONL và bảng độ khớp.
- `train_lora --max_steps`: giữ số bước train cố định.
- `metrics.paired_bootstrap`: so hai run trên cùng các câu.
- Notebook Kaggle: chạy 2 run.

**Tech Stack:** Python stdlib (`unicodedata`, `random`, `re`), pytest, TRL `SFTConfig`.

**Spec:** `docs/superpowers/specs/2026-12-10-deformation-augmentation-design.md`

**Lệch so với spec:** CLI đặt ở `src/vlnorm/make_synthetic.py` (`python -m vlnorm.make_synthetic`), không ở `scripts/`, theo quy ước mọi entry point của repo là `python -m vlnorm.<module>`.

## Global Constraints

- Chỉ dùng `load_split("train")`, không đụng dev/test, khi dựng từ điển, luật hay câu nguồn.
- `normalized` của cặp tổng hợp đúng bằng `normalized` của câu train gốc.
- Chỉ làm nhiễu token có `token_outputs(original, normalized)[i] == tokenize(original)[i]` và lõi chữ là âm tiết tiếng Việt. Không đụng token có `#` hoặc `@`.
- Mặc định:
  - `p_token = 0.15`;
  - trọng số các loại `lexicon 0.35, rule 0.30, tone 0.15, strip 0.10, elongate 0.07, split 0.03`;
  - `min_matches = 3`;
  - trọng số luật ∝ `sqrt(số cặp khớp)`.
- Tất định theo seed; seed dữ liệu là 42 cho mọi seed train.
- Comment và docstring bằng tiếng Việt.
- **Không có luật đặt dấu thanh sai vị trí:** gold không nhất quán chỗ này (nhãn `dau_thanh_cu_moi`), dạy model đổi vị trí dấu là hại.

## Review Focus

1. **Token viết hoa** (`Rồi`, `KHÔNG`): kết quả giữ kiểu hoa ở chữ đầu, hoặc viết hoa toàn bộ nếu gốc viết hoa toàn bộ. Test ở Task 1.
2. **Token dính dấu câu** (`rồi,`, `"chết"`, `ơi!!!`): dấu câu được gắn lại nguyên vẹn, chỉ phần chữ đổi. Test ở Task 2.
3. **Câu không có token đủ điều kiện** (toàn emoticon, toàn tiếng Anh, hoặc mọi token đều do gold sửa): trả `None`, không sinh cặp trùng câu gốc. Test ở Task 2.
4. **Câu NFD hoặc có dấu thanh kiểu cũ** (`hòa`): tách âm tiết vẫn chạy, và từ bị đổi giữ đúng kiểu đặt dấu của từ gốc. Test ở Task 1.
5. **`gi` / `qu` làm phụ âm đầu** (`gì`, `giờ`, `quá`): tách ra đúng, để `gì→zì` và `quá→wá` sinh được. Test ở Task 1.

---

### Task 1: Tách âm tiết, luật biến dạng, đối chiếu với train

**Files:**
- Create: `src/vlnorm/augment.py`
- Test: `tests/test_augment.py`

**Interfaces:**
- Produces:
  - `split_syllable(word: str) -> tuple[str, str, str] | None`: nhận chữ thường NFC, trả `(onset, rhyme, tone)`.
    - `tone` ∈ `{"", "huyen", "sac", "hoi", "nga", "nang"}`.
    - Trả `None` nếu không phải âm tiết tiếng Việt.
    - `rhyme` giữ dấu mũ/móc nhưng không có dấu thanh.
  - `join_syllable(onset: str, rhyme: str, tone: str, old_style: bool = False) -> str`: đặt dấu thanh theo kiểu mới (`hoà`), hoặc theo kiểu cũ (`hòa`) nếu `old_style`.
  - `uses_old_style(word: str) -> bool`: True nếu vần mở `oa/oe/uy` mang dấu thanh ở nguyên âm đầu. `deform_token` truyền giá trị này vào `join_syllable`, để giữ đúng kiểu của từ gốc. Train dùng cả hai kiểu: cũ 72, mới 170.
  - `is_vietnamese_syllable(word: str) -> bool`
  - `strip_diacritics(text: str, ratio: float, rng: random.Random) -> str`
  - `build_variant_lexicon(pairs: list[Pair]) -> dict[str, Counter[str]]`: key là gold viết thường, chỉ lấy cặp 1-1 khác nhau, bỏ dấu câu bao quanh.
  - `RULES: dict[str, Callable[[str, str, str], list[tuple[str, str, str]]]]`:
    - tên dạng `"đầu:x→s"`, `"cuối:n→ng"`, `"vần:ôi→ui"`, `"mũ:ô→o"`, `"thanh:ngã→hỏi"`, `"thanh:bỏ"`;
    - nhóm `tone` là các luật có tiền tố `"thanh:"`.
  - `rule_variants(word: str, rule: str) -> list[str]`: chữ thường vào, chữ thường ra; rỗng nếu luật không áp được.
  - `rule_coverage(pairs: list[Pair]) -> dict[str, dict]`: `{rule: {"matches": int, "examples": list[str]}}`.
  - `apply_case(template: str, word: str) -> str`

**Bảng luật cần có** (bảng độ khớp sẽ loại những luật dưới ngưỡng):

| Nhóm | Luật |
|---|---|
| Phụ âm đầu | `x↔s`, `ch↔tr`, `d→z`, `d→j`, `gi→z/j/d`, `r→g/z/d`, `v→d/z`, `qu→w`, `ph→f`, `kh→k`, `kh→h`, `ngh→ng`, `th→t`, `nh→n`, `l↔n` |
| Âm cuối | `n↔ng` (không đụng `nh`), `c↔t`, `nh→n`, `ch→t`, `i↔y` (âm cuối) |
| Vần | `ôi→ui`, `ơi→ui`, `uô→u`, `ươ→ư`, `iê→i`, `yê→i`, `ay→ai`, `ê→i` |
| Mũ/móc | `â→a`, `ă→a`, `ê→e`, `ô→o`, `ơ→o`, `ư→u`, `đ→d` |
| Thanh | `ngã↔hỏi`, `sắc→nặng`, `nặng→sắc`, `huyền→ngang`, `bỏ` |

**Cách tách âm tiết** (người viết code không suy ra được từ chữ ký hàm):
1. NFD, lấy ra dấu thanh (U+0300 huyền, U+0301 sắc, U+0309 hỏi, U+0303 ngã, U+0323 nặng), rồi NFC phần còn lại.
2. Lấy phụ âm đầu dài nhất trong `ngh ng gh gi kh ch nh ph th tr qu b c d đ g h k l m n p r s t v x`.
   - Nếu onset là `gi` mà phần còn lại không có nguyên âm thì onset = `g`, vần bắt đầu bằng `i` (`gì`, `gìn`).
3. Vần phải khớp `^[aăâeêioôơuưy]{1,3}(c|ch|m|n|ng|nh|p|t)?$`.

**Cách đặt dấu thanh:** cụm nguyên âm có `ă â ê ô ơ ư` thì đặt lên ký tự cuối trong số đó. Không có mà vần có âm cuối phụ âm thì đặt lên nguyên âm cuối. Vần mở `oa oe uy` thì đặt lên nguyên âm thứ hai (kiểu mới), hoặc nguyên âm đầu nếu `old_style`. Còn lại đặt lên nguyên âm đầu.

Luật `gi→X` áp cả khi onset là `gi` lẫn khi onset là `g` với vần bắt đầu bằng `i` (`gì → zì`).

- [ ] **Bước 1:** Viết test `tests/test_augment.py`:
  - `test_strip_all`, `test_strip_none`, `test_lexicon_from_pairs_only` (như plan Task 9).
  - `test_split_join_roundtrip`: với `["rồi", "người", "quá", "gì", "giờ", "nghiêng", "được", "của", "hoà", "khuya"]`, `join_syllable(*split_syllable(w))` == `w` (kiểu mới). Thêm `join_syllable(*split_syllable("hòa"), old_style=True) == "hòa"` và `uses_old_style("hòa")`, `not uses_old_style("hoà")`.
  - `test_not_vietnamese`: `split_syllable(w) is None` với `["concert", "livestreams", "ok", "abc", "123", ""]`.
  - `test_rules_produce_real_examples`:

    | Từ | Luật | Kết quả có chứa |
    |---|---|---|
    | `"xin"` | `"đầu:x→s"` | `"sin"` |
    | `"dỗi"` | `"đầu:d→z"` | `"zỗi"` |
    | `"quen"` | `"đầu:qu→w"` | `"wen"` |
    | `"rồi"` | `"đầu:r→g"` | `"gồi"` |
    | `"gì"` | `"đầu:gi→z"` | `"zì"` |
    | `"thôi"` | `"vần:ôi→ui"` | `"thui"` |
    | `"biết"` | `"vần:iê→i"` | `"bít"` |
    | `"lỗi"` | `"thanh:ngã→hỏi"` | `"lổi"` |
    | `"mang"` | `"cuối:n→ng"` | `[]` |
  - `test_rule_coverage_counts`: trên `[Pair("tui dề gòi", "tôi về rồi"), Pair("dề", "về")]`, `coverage["đầu:v→d"]["matches"] == 2` và `coverage["vần:ôi→ui"]["matches"] == 1`.
  - `test_apply_case`: `apply_case("Rồi", "gồi") == "Gồi"`, `apply_case("KHÔNG", "hông") == "HÔNG"`.
- [ ] **Bước 2:** `pytest tests/test_augment.py -v` → FAIL (ImportError).
- [ ] **Bước 3:** Viết các hàm trong `augment.py` theo Interfaces.
- [ ] **Bước 4:** `pytest tests/test_augment.py -v` → PASS.
- [ ] **Bước 5:** Commit `feat: augment syllable rules + train coverage`.

### Task 2: Làm nhiễu một cặp, sinh cả tập

**Files:**
- Modify: `src/vlnorm/augment.py`
- Test: `tests/test_augment.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `KINDS = ("lexicon", "rule", "tone", "strip", "elongate", "split")`
  - `@dataclass NoiseConfig`:
    - `p_token: float = 0.15`
    - `kind_weights: dict[str, float]` (mặc định theo Global Constraints)
    - `min_matches: int = 3`
    - `p_second_rule: float = 0.25`
    - `with_kinds(kinds) -> NoiseConfig`: đặt trọng số 0 cho các loại không có tên trong `kinds`.
  - `rule_weights(coverage: dict, min_matches: int) -> dict[str, float]`: `sqrt(matches)`, bỏ luật dưới ngưỡng.
  - `deform_token(token: str, kind: str, lexicon, weights, rng) -> str | None`:
    - tách dấu câu đầu/cuối, đổi phần lõi, áp lại kiểu hoa, gắn lại dấu câu;
    - `None` nếu loại này không áp được hoặc kết quả không khác gốc.
  - `noisify_pair(pair: Pair, config: NoiseConfig, lexicon, weights, rng) -> Pair | None`
  - `generate(pairs: list[Pair], config: NoiseConfig, seed: int) -> tuple[list[Pair], dict[str, int]]`: trả các cặp và số token bị đổi theo từng loại.

**Hành vi của từng loại nhiễu:**

| Loại | Làm gì |
|---|---|
| `rule` | Chọn một luật không thuộc `thanh:` trong số luật áp được, theo trọng số. Với xác suất `p_second_rule`, áp thêm một luật thuộc nhóm vị trí khác (đầu / cuối / vần / mũ / thanh) lên kết quả. Ví dụ `rồi → gồi → gòi`. |
| `tone` | Như `rule` nhưng chỉ dùng luật `thanh:`. |
| `lexicon` | Bốc biến thể theo tần suất. |
| `strip` | `strip_diacritics(core, 1.0)`. |
| `elongate` | Lặp ký tự cuối của lõi thêm 2–5 lần. |
| `split` | 50/50: tách từng chữ bằng dấu cách (`x á c`), hoặc nối bằng dấu chấm (`t.o.i`). |

**Chọn token và loại nhiễu:**
- Bốc loại theo `kind_weights`. Nếu `deform_token` trả `None` thì bốc lại, tối đa 5 lần.
- Nếu không token nào bị đổi, ép đổi một token đủ điều kiện ngẫu nhiên.
- Nếu không có token đủ điều kiện thì trả `None`.

- [ ] **Bước 1:** Viết test:
  - `test_noisify_keeps_normalized_and_gold_edited_tokens`: `Pair("k biết tôi về rồi", "không biết tôi về rồi")` với `p_token=1.0`.
    - `normalized` không đổi;
    - token đầu vẫn là `"k"`;
    - ít nhất một token khác bị đổi.
  - `test_noisify_skips_non_vietnamese`: `Pair("concert :))) 2024 #vui @an", ...)` (gold = original) trả `None`.
  - `test_deform_keeps_punctuation`: với `kind="elongate"`, `deform_token("rồi,", ...)` khớp `^rồi{3,6},$`. `deform_token('"Chết"', "rule", ...)` bắt đầu bằng `'"'`, kết thúc bằng `'"'`, chữ đầu viết hoa.
  - `test_noisify_deterministic`: cùng seed thì ra cùng kết quả.
  - `test_with_kinds_only_rules`: `generate(..., NoiseConfig().with_kinds(["rule", "tone", "elongate", "split"]))` có `stats["lexicon"] == stats["strip"] == 0`.
  - `test_synthetic_pairs_are_scorable`: `metrics.score([p.original for p in out], [p.normalized for p in out], [p.normalized for p in out]).accuracy == 1.0` với các cặp có `split`.
- [ ] **Bước 2:** Chạy → FAIL.
- [ ] **Bước 3:** Viết code.
- [ ] **Bước 4:** Chạy → PASS.
- [ ] **Bước 5:** Commit `feat: noisify pairs and generate synthetic set`.

### Task 3: CLI `make_synthetic`, chạy trên train thật, xem bảng độ khớp

**Files:**
- Create: `src/vlnorm/make_synthetic.py`
- Create (sinh ra rồi commit): `results/augment/rule_coverage.md`, `results/augment/samples.md`
- Test: `tests/test_augment.py`

**Interfaces:**
- Consumes: `generate`, `rule_coverage`, `NoiseConfig`, `build_variant_lexicon`.
- Produces: `python -m vlnorm.make_synthetic --seed 42 --out <jsonl> [--kinds k1,k2,...] [--p_token 0.15] [--report_dir results/augment]`.
  - Ghi JSONL `{"original", "normalized"}`.
  - Ghi `rule_coverage.md`: bảng luật | số cặp khớp | giữ hay loại | trọng số | 5 ví dụ.
  - Ghi `samples.md`: 30 cặp ngẫu nhiên, mỗi cặp có original thật, original tổng hợp, normalized.
  - In ra số cặp và thống kê theo loại.

- [ ] **Bước 1:** Test `@pytest.mark.data test_make_synthetic_cli(tmp_path)`:
  - gọi `main([...])`;
  - số dòng JSONL = số câu train trừ số câu bị bỏ, và ≥ 8000;
  - mỗi dòng có đúng 2 key;
  - chạy 2 lần cùng seed thì file giống hệt nhau.
- [ ] **Bước 2:** Viết code. Chạy test → PASS.
- [ ] **Bước 3:** Chạy thật với `--report_dir results/augment`. Đọc `rule_coverage.md` và `samples.md`:
  - luật vô lý thì sửa hoặc bỏ;
  - trọng số mặc định không hợp lý thì đổi và ghi lý do vào docstring.
- [ ] **Bước 4:** Commit `feat: make_synthetic CLI + rule coverage report`.

### Task 4: `train_lora --max_steps` và `paired_bootstrap`

**Files:**
- Modify: `src/vlnorm/train_lora.py`: tách `SFTConfig(...)` trong `main` thành `sft_config(args, use_bf16: bool) -> SFTConfig`.
- Modify: `src/vlnorm/metrics.py`
- Test: `tests/test_train_lora.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - Cờ `--max_steps N`, mặc định `None` → `SFTConfig(max_steps=-1)`.
  - `train_log.json` có thêm `n_extra` (số cặp tổng hợp). `max_steps` và `extra_train` đã có sẵn qua `vars(args)`.
  - `paired_bootstrap(originals, golds, preds_a, preds_b, n=2000, seed=0) -> dict`:
    - các key: `diff` (ERR_a − ERR_b trên toàn tập), `lo`, `hi` (CI 95%), `p_le_0` (tỉ lệ vòng lặp có hiệu ≤ 0);
    - mỗi vòng dùng cùng một bộ chỉ số câu cho cả a và b.

- [ ] **Bước 1:** Viết test:
  - `test_sft_config_max_steps`: `sft_config(parse_args([... "--max_steps", "1048"]), False).max_steps == 1048`; không có cờ thì `== -1`. `num_train_epochs` vẫn bằng 2.
  - `test_paired_bootstrap_identical_preds_zero`: `diff == lo == hi == 0`.
  - `test_paired_bootstrap_better_model_positive`: a đúng hết, b = LAI → `lo > 0`, `p_le_0 == 0`.
- [ ] **Bước 2:** FAIL → viết code → PASS. Chạy toàn bộ `pytest` để chắc các test cũ không vỡ.
- [ ] **Bước 3:** Commit `feat: train_lora --max_steps, paired bootstrap`.

### Task 5: Notebook Kaggle và CLAUDE.md

**Files:**
- Create: `notebooks/kaggle_augment.ipynb` (dựng theo khuôn `kaggle_llm_new_models_seeds.ipynb`)
- Modify: `CLAUDE.md`

**Nội dung notebook:**
- **Clone:** clone, `assert "def paired_bootstrap" in metrics.py`.
- **Sinh dữ liệu:** `make_synthetic` 2 lần:
  - `data/synthetic/all_s42.jsonl` (mọi loại nhiễu);
  - `data/synthetic/rule_s42.jsonl` (`--kinds rule,tone,elongate,split`).
- **Jobs:** `gemma4-e2b_aug_r16_s42` (GPU0) và `gemma4-e2b_augrule_r16_s42` (GPU1).
  - Train với `--extra_train <file> --max_steps 1048`, chấm dev với `--batch_size 1`.
  - Mỗi job một model, nên 2 job cùng model E2B chạy song song. **Không** xóa cache trong job. Một ô riêng xóa cache sau `run_jobs`.
- **Kiểm tra:** loss / nan / bẩn / rỗng như notebook seeds. Thêm:
  - `paired_bootstrap` của mỗi run với `gemma4-e2b_r16_s42`;
  - `run_report(...)["need_familiarity"]` và `kinds["sua_qua_tay"]` cho cả 3 run;
  - các câu `bien_dang` trong `results/error_analysis/dev_sample_qwen7b_r16_s42.csv`: số token cần sửa trong đó mà mỗi run sửa đúng.
- **Zip:** `results_augment.zip` gồm `results/gemma4-e2b_aug*`, `summary.md`, `logs`.

**CLAUDE.md:** thêm 2–3 câu về `augment` / `make_synthetic`, về `--max_steps` (giữ số bước khi so có/không dữ liệu tổng hợp), và về quy tắc chỉ dùng train.

- [ ] **Bước 1:** Viết notebook bằng script dựng JSON.
- [ ] **Bước 2:** Mô phỏng cục bộ với lệnh giả (không tải model): chuỗi lệnh đúng, ô kiểm tra chạy được trên run s42 sẵn có.
- [ ] **Bước 3:** `pytest` toàn bộ → PASS.
- [ ] **Bước 4:** Commit `feat: Kaggle notebook for deformation augmentation (E2B, fixed 1048 steps)`.
