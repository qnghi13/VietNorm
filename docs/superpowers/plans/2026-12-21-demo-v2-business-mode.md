# Demo v2 (Business mode) + README phase B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a "Kinh doanh" (Business) mode to the VietNorm ZeroGPU Space: one adapter (phase B config 4, seed 42) serves both modes, Business mode fills the prompt's glossary slot and shows the entries used, plus a phase B section in both READMEs.

**Architecture:** The glossary helpers move from `da_eval.py` to a torch-free `vlnorm/glossary.py` that the Space can import. `space_app.handle` takes a `mode` from the page and calls `generate(text, glossary_text)`; the prompt is `prompts.build_messages`, identical to `da_eval` (business) and to `build_conversation(text, [], "sentence")` (social). `demo_data` writes per-mode stats and stored examples into `data.json`; `app.js` adds a mode switch that picks examples, stats and placeholder per mode. Business example outputs come from a short Kaggle run of `da_eval run` on made-up sentences.

**Tech Stack:** Python 3.12, Gradio 6.33.0 `gr.HTML`, `spaces` (ZeroGPU), transformers 5.25.1, peft 0.22.0, bitsandbytes 0.50.2, PyYAML (pulled in by gradio), vanilla JS.

**Spec:** `docs/superpowers/specs/2026-12-21-demo-v2-business-mode-design.md` (and `2026-12-14-zerogpu-space-design.md` for everything not changed).

## Global Constraints

- Adapter `gemma4-e2b_da_r16_s42`, sha256 of `adapter_model.safetensors` = `2bcdc79d44f7845e74dcc600dfb53fb9d472cfcb55046b1bf5bd912e6e2178dc`; local copy `outputs/gemma4-e2b_da_r16_s42/adapter/`; Kaggle copy in the Private dataset `vlnorm-adapters-da` (`adapter_da.zip` → `outputs/gemma4-e2b_da_r16_s42/adapter/`).
- HF model repo `qnghi13/vilexnorm-gemma4-e2b-gguf`, new folder `adapter_da/`; old `adapter/` stays. Space `qnghi13/VietNorm`. Base `google/gemma-4-E2B-it` at the existing `BASE_REVISION`.
- Mode names: code `"social"` / `"business"`; UI "Mạng xã hội" / "Kinh doanh" (vi), "Social media" / "Business" (en). Default `"social"`; missing `mode` → `"social"`; any other value → error `model_error`.
- Social: glossary slot `(không có)`, `postprocess` default `max_ratio` (1.5). Business: entries of `domains/ban_hang.yaml` whose key occurs in the sentence, `max_ratio` 2.0 (= `da_eval.MAX_RATIO`).
- No question text from the competition (`data/new/`) anywhere in the repo, page or README; all business sentences are made up. Never touch `dataset2`.
- The page never shows a number measured on another configuration. Business stats use **test** numbers of seed 42 config 4.
- Never log input text. Every model/page string is set with `textContent`.
- HF uploads (adapter, model card, Space) are outward-facing: ask the user before each one.
- Code comments/docstrings in Vietnamese. "Commit" steps mark checkpoints: commit only when the user asks (they usually say so per batch of work); never push.

## Review Focus

- A Business sentence with no glossary key must get exactly the training prompt (`Từ điển: (không có)`) and the page must say no entry matched — test in Task 2 (`test_business_without_match_uses_empty_slot`).
- Keys glued to digits or punctuation (`th7`, `T5/2025,`, `dt?`) must be matched as in `da_eval` — test in Task 2 (`test_business_glossary_entries_in_result`).
- A page cached before v2 sends no `mode`: must behave as social — test in Task 2 (`test_missing_mode_is_social`).
- Switching mode while a sentence is running must not paint the old mode's result under the new mode: mode buttons are disabled while busy — static test in Task 4 (`test_mode_buttons_locked_while_busy`).
- The longest Business sentence (300 chars, output up to 2× longer) must finish within the requested GPU slot — `gpu_seconds` test in Task 2 plus a measurement on the Space in Task 7.

---

### Task 1: Made-up Business example sentences + Kaggle notebook

Done first so the user can review the gold labels and run Kaggle while Tasks 2–5 are built.

**Files:**
- Create: `demo/business_examples.csv`
- Create: `notebooks/kaggle_demo_business.ipynb` (via a generator script in the scratchpad, like earlier notebooks)
- Test: `tests/test_demo_data.py` (one new test)

**Interfaces:**
- Produces: `demo/business_examples.csv` with columns `id,original,gold,done,note` (UTF-8 with BOM, CRLF, like `data/labeling/*.csv`; `da_data.read_sheet` reads it), ids `b01`…`b12`. Kaggle writes `results/demo_business/gemma4-e2b_da_r16_gloss_s42/business_examples.jsonl` (+ `_ids.json`, `_config.json`, `_metrics.json`) — `da_eval._paths` with `--results_dir results/demo_business --preds_dir results/demo_business`.

- [ ] **Step 1: Write 12 made-up sentences** in the style of a shop owner asking an analytics assistant, each with at least one key from `domains/ban_hang.yaml`. Cover: an ambiguous key in a business context (`dt`, `cn`, `tt`, `ck`, `tb`), a sentence fully without diacritics, teencode + abbreviation, time keys (`th7`, `T5/2025`, `q3` if in the glossary), and one sentence where a product name keeps its brand (guidelines §3). Gold follows `docs/annotation-guidelines.md`; `done=1`; `note` says what the sentence tests. Do not open or paraphrase `data/new/`.

- [ ] **Step 2: Write the test** `test_business_examples_sheet` in `tests/test_demo_static.py` (that file has no `data` marker; `test_demo_data.py` is skipped without ViLexNorm data). Use `vlnorm.da_eval.load_labeled`, `load_glossary`, `match_glossary` (Task 2 keeps them importable from `da_eval`): `ids, pairs = load_labeled(REPO_ROOT / "demo" / "business_examples.csv")` → `len(pairs) == 12`, ids unique, every `original != normalized`, every original ≤ 300 chars and has at least one glossary match, at least 3 originals contain an ambiguous key (entry with ≥ 2 meanings).

- [ ] **Step 3: Run** `pytest tests/test_demo_static.py::test_business_examples_sheet -v` → PASS.

- [ ] **Step 4: Ask the user to review the 12 gold labels** (show original → gold → note as a table). Apply their edits. Gold is frozen after this step.

- [ ] **Step 5: Write the notebook** (one GPU, a few minutes). Cells: clone + `pip install -e . -c constraints-kaggle.txt` (copy from `notebooks/kaggle_da_test.ipynb`); unzip `adapter_da.zip` from `/kaggle/input/vlnorm-adapters-da`; assert the adapter sha256 above and the sha256 of `demo/business_examples.csv` and `domains/ban_hang.yaml` (`aeb6735686c2063fc97b0604477a580b8763d6720f5e56e53f1ef10a9d0a6e68`) pinned in the cell; run

```bash
python -m vlnorm.da_eval run --model google/gemma-4-E2B-it --adapter outputs/gemma4-e2b_da_r16_s42/adapter \
  --load_in_4bit --batch_size 1 --glossary domains/ban_hang.yaml --sheet demo/business_examples.csv \
  --results_dir results/demo_business --preds_dir results/demo_business --name gemma4-e2b_da_r16_gloss_s42
```

then print original / pred / gold / correct per sentence and zip `results/demo_business` → `results_demo_business.zip`. Check cells with `ast.parse`.

- [ ] **Step 6: Commit** `demo/business_examples.csv`, the notebook, the test. Tell the user: push, attach `vlnorm-adapters-da`, GPU T4, Internet on, Run All, bring back `results_demo_business.zip`.

---

### Task 2: Torch-free glossary module + modes in `space_app`

**Files:**
- Create: `src/vlnorm/glossary.py`
- Modify: `src/vlnorm/da_eval.py` (import from `glossary`, keep names importable from `da_eval`)
- Modify: `src/vlnorm/space_app.py`
- Test: `tests/test_space_app.py`, `tests/test_da_eval.py` (existing tests must pass unchanged except the `generate` signature)

**Interfaces:**
- Produces in `vlnorm.glossary`: `load_glossary(path) -> dict[str, list[str]]`, `candidate_keys(token) -> list[str]`, `token_key(token, glossary) -> str | None`, `match_glossary(sentence, glossary) -> dict[str, list[str]]`, `format_glossary(entries) -> str | None`, constants `MEANING_SEP = " / "`, `ENTRY_SEP = "; "` — moved verbatim from `da_eval`. Imports only stdlib, `yaml` (lazy, inside `load_glossary` as now) and `vlnorm.align`.
- Produces in `vlnorm.space_app`:
  - `MODES = ("social", "business")`, `BUSINESS_MAX_RATIO = 2.0`, `ADAPTER_SUBDIR = "adapter_da"`, `ADAPTER_SHA256 = "2bcdc79d…"` (full value above); `MODEL_REVISION` unchanged until Task 7.
  - `gpu_seconds(text: str, glossary: str | None = None) -> int`: social as now (`DUR_BASE` 4 + `DUR_PER_CHAR` 0.03 × chars); business (glossary not None) uses `DUR_PER_CHAR_BUSINESS`, default 0.05.
  - `handle(value: str, generate: Callable[[str, str | None], str], glossary: dict[str, list[str]] | None = None) -> str`. Request `{"id", "text", "mode"?}`. Business: `entries = match_glossary(original, glossary)`, `raw = generate(original, format_glossary(entries))`, `postprocess(..., max_ratio=BUSINESS_MAX_RATIO)`. Social: `generate(original, None)`, default postprocess. Result = `build_result(...)` plus `"mode"` and `"glossary": [{"key": k, "meanings": v}, …]` (`[]` in social). Business with `glossary is None` → `model_error`.
  - `build_demo(generate, static_dir, glossary)`; `default_glossary_path() -> Path` (`<space>/domains/ban_hang.yaml` if present, else `REPO_ROOT/domains/ban_hang.yaml`); `main()` loads it and defines `generate(text, glossary)` = `generate_batch(model, tokenizer, [build_messages(text, glossary=glossary)], [text])[0]` under `@spaces.GPU(duration=gpu_seconds)`.
  - `load_model()` downloads `allow_patterns=[f"{ADAPTER_SUBDIR}/*"]` and reads `<snapshot>/adapter_da`.

- [ ] **Step 1: Write failing tests** in `tests/test_space_app.py` (update `call()` to accept `mode` and pass a small glossary `G = {"dt": ["doanh thu", "điện thoại"], "th": ["tháng"], "ck": ["chuyển khoản"]}`; existing lambdas become `lambda s, g: …`):
  - `test_missing_mode_is_social`: no `mode` key → generate receives `(text, None)`; result `mode == "social"`, `glossary == []`.
  - `test_business_glossary_entries_in_result`: `"dt th7 tang bn"` in business → generate receives glossary text `"dt = doanh thu / điện thoại; th = tháng"`; result `glossary == [{"key": "dt", "meanings": ["doanh thu", "điện thoại"]}, {"key": "th", "meanings": ["tháng"]}]`.
  - `test_business_without_match_uses_empty_slot`: `"hom nay ban dc ko"` in business → generate receives `None`; result `glossary == []`.
  - `test_unknown_mode_is_model_error`: `mode="legal"` → `error == "model_error"`, generate not called.
  - `test_business_allows_longer_output`: generate returns a string 1.8× the input length → business keeps it, social falls back to the original.
  - `test_social_prompt_unchanged`: `build_messages(t) == build_conversation(t, [], "sentence")` for a sample `t`.
  - `test_business_max_ratio_matches_da_eval`: `space_app.BUSINESS_MAX_RATIO == da_eval.MAX_RATIO`.
  - `test_gpu_seconds_bounds`: keep the social asserts; add `gpu_seconds("a" * 300, "dt = doanh thu") == 19` and `gpu_seconds("a" * 10, "x") == 4`.
  - `test_model_sources_pinned`: also assert `"ADAPTER_SUBDIR" in src` and `ADAPTER_SHA256.startswith("2bcdc79d")`.
  - `test_space_app_imports_without_torch`: unchanged (now also covers `vlnorm.glossary`); add `import vlnorm.glossary` to the subprocess code.
  - `test_demo_event_roundtrip`: `build_demo(lambda s, g: s.upper(), STATIC, G)`; send `{"id": 1, "text": "abc", "mode": "business"}` → `result.normalized == "ABC"` and `result.mode == "business"`.

- [ ] **Step 2: Run** `pytest tests/test_space_app.py -v` → the new tests FAIL.
- [ ] **Step 3: Create `glossary.py`** (move the five functions and two constants; `da_eval` does `from vlnorm.glossary import …` so `tests/test_da_eval.py` keeps importing from `da_eval`).
- [ ] **Step 4: Implement the `space_app` changes** above; update the module docstring (protocol gains `mode` and `glossary`; ERR line now refers to `gemma4-e2b_da_r16_s42`, ViLexNorm dev 0.796, DA test 0.876).
- [ ] **Step 5: Run** `pytest tests/test_space_app.py tests/test_da_eval.py -v` → PASS; then `pytest` → all pass.
- [ ] **Step 6: Commit.**

---

### Task 3: `data.json` per mode — social on the new adapter, Business stats

**Files:**
- Modify: `src/vlnorm/demo_data.py`, `demo/static/data.json` (regenerated)
- Test: `tests/test_demo_data.py`

**Interfaces:**
- Consumes: `vlnorm.glossary.load_glossary`, `match_glossary` (Task 2).
- Produces (`data.json`): existing keys unchanged in shape (`stats.zerogpu`, `stats.cpu`, `examples`, `samples`), plus `stats.business` (list of 3 stat cards) and `business.examples` (list of stored results, empty until Task 6). Every stored result (social and business) gains `"glossary"` (list of `{key, meanings}`; social `[]`).
- `HF_RUN = "gemma4-e2b_da_r16_s42"`; `BUSINESS_RUN = "gemma4-e2b_da_r16_gloss_s42"`; `BUSINESS_BASELINE_RUN = "gemma4-e2b_r16_gloss_s42"`; `business_stats(results) -> list[dict]` reads `results/da/<run>/test_metrics.json`.

- [ ] **Step 1: Update/write tests:**
  - `test_site_stats_per_backend`: zerogpu ERR `"0.80"` (0.7959), exact `"70%"` with `{"n": 732, "total": 1050}`; cpu unchanged.
  - `test_business_stats`: three cards: ERR `"0.88"` with l1 `stats.biz_err.l1`, l2 `stats.biz_err.l2`, `vars == {"base": "0.72"}`; ambiguous `"87%"` with `stats.ambig.l1` / `stats.ambig.l2`, `vars == {"n": 224}`; model `"2B"` (`stats.model.l1`/`l2`).
  - `test_examples_are_correct_on_both_rows`: unchanged (the 4 ids are correct for the GGUF row and the new HF row — checked: all True).
  - `test_samples_are_stored_hf_outputs`: also assert every sample has `glossary == []`.
  - `test_data_json_in_sync`: unchanged.
- [ ] **Step 2: Run** `pytest tests/test_demo_data.py -v` → new asserts FAIL.
- [ ] **Step 3: Implement**; `build_data()` adds `stats["business"]` and `"business": {"examples": business_examples(results)}` where `business_examples` returns `[]` when `results/demo_business/...` does not exist yet.
- [ ] **Step 4: Add the four stat keys** (`stats.biz_err.l1`, `stats.biz_err.l2`, `stats.ambig.l1`, `stats.ambig.l2`, wording in Task 4 Step 3) to both languages of `i18n.json`, so `test_stat_keys_from_data_have_translations` keeps passing.
- [ ] **Step 5: Regenerate** `python -m vlnorm.demo_data` and run `pytest tests/test_demo_data.py tests/test_demo_static.py -v` → PASS.
- [ ] **Step 6: Commit.**

---

### Task 4: Page — mode switch, glossary line, per-mode examples/stats

**Files:**
- Modify: `demo/static/index.html`, `demo/static/app.js`, `demo/static/i18n.json`, `demo/static/style.css`
- Test: `tests/test_demo_static.py`

**Interfaces:**
- Consumes: `data.json` shape from Task 3; Python protocol from Task 2 (`{"id","text","mode"}` → result with `mode`, `glossary`).
- Produces: `gradioTransport(...).normalize(text, onStatus, mode)` sends `JSON.stringify({ id, text, mode })`; `fetchTransport` ignores `mode`.

- [ ] **Step 1: Write failing tests** in `tests/test_demo_static.py`:
  - `test_mode_keys_translated`: keys `mode.label`, `mode.social`, `mode.business`, `input.placeholder_business`, `glossary.used`, `glossary.none`, `stats.biz_err.l1`, `stats.biz_err.l2`, `stats.ambig.l1`, `stats.ambig.l2` in both languages; `vi["mode.business"] == "Kinh doanh"`, `en["mode.business"] == "Business"`.
  - `test_mode_switch_markup`: `index.html` has `data-mode="social"`, `data-mode="business"` inside an element with `id="modes"` that carries `hidden`; has `id="glossary"`.
  - `test_gradio_sends_mode`: `app.js` matches `JSON.stringify\(\{\s*id,\s*text,\s*mode\s*\}\)`.
  - `test_mode_buttons_locked_while_busy`: inside `function setBusy` the source contains `#modes button` (buttons disabled while busy).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  - `index.html`: a `<div id="modes" class="modes" role="group" data-i18n-aria="mode.label" hidden>` with two buttons above the form; `<p id="glossary" class="glossary" hidden></p>` between `#tiles` and `#meta`.
  - `app.js`: `mode` state (`"social"`); modes shown only when `backend === "zerogpu"` and `DATA.business` has examples or stats; examples = `DATA.business.examples` in business else `DATA.examples`; stats key = `"business"` in business else `backend`; placeholder key per mode; `#random` hidden in business; switching mode clears tiles, meta, glossary line, status and `last`, keeps the typed text; buttons get `aria-pressed`; `renderGlossary(r)` in business only: `t("glossary.used")` + entries as `key → m1 / m2` joined with ` · `, or `t("glossary.none")` when empty; re-rendered by `applyLang`; `setBusy` also disables `#modes button`.
  - `i18n.json`: the ten keys (vi wording: "Chế độ", "Mạng xã hội", "Kinh doanh", placeholder "vd: dthu th7 cua cn q1 tang bn %", "Từ điển đã dùng:", "không có mục nào khớp — model tự đoán", "ERR trên câu hỏi kinh doanh (test)", "chỉ thêm từ điển, chưa train thêm: {base}", "viết tắt nhập nhằng đoán đúng", "{n} lượt trên tập test"; en equivalents).
  - `style.css`: `.modes` as a two-button segmented control in the page's neon style (reuse `.chip` colors; `aria-pressed="true"` filled); `.glossary` small muted text like `.meta`.
- [ ] **Step 4: Run** `pytest tests/test_demo_static.py tests/test_space_app.py::test_page_parts -v` → PASS.
- [ ] **Step 5: Visual check.** Launch locally with a fake generator (`build_demo(lambda s, g: s.upper(), STATIC, load_glossary(...))`), open with the `playwright-cli` skill at 1280 px and 390 px, VI and EN: switch modes, click a Business chip (if any yet), type `dt th7 tang bn` in Business and check the glossary line, check no layout overlap. Fix and re-check.
- [ ] **Step 6: Commit.**

---

### Task 5: Space bundle carries the glossary

**Files:**
- Modify: `src/vlnorm/demo_bundle.py`
- Test: `tests/test_demo_bundle.py`

**Interfaces:**
- Produces: zerogpu bundle contains `vlnorm/glossary.py` (in `ZEROGPU_MODULES`) and `domains/ban_hang.yaml` (byte-identical to the repo file); Docker bundle unchanged.

- [ ] **Step 1: Extend `test_zerogpu_bundle`**: `(out / "domains" / "ban_hang.yaml").read_bytes() == (REPO_ROOT / "domains" / "ban_hang.yaml").read_bytes()`; `glossary.py` in `files`; the existing import walk then also checks `space_app`'s new import.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `pytest tests/test_demo_bundle.py -v` → PASS.
- [ ] **Step 5: Commit** (Tasks 2–5 can be committed together if the user asks for one commit).

---

### Task 6: Business examples from the Kaggle run (after the user returns `results_demo_business.zip`)

**Files:**
- Modify: `src/vlnorm/demo_data.py`, `demo/static/data.json`
- Add: `results/demo_business/gemma4-e2b_da_r16_gloss_s42/*`
- Test: `tests/test_demo_data.py`

**Interfaces:**
- Produces: `BUSINESS_EXAMPLE_IDS: tuple[str, ...]` (4 sheet ids); `business_examples(results)` returns `stored_result(original, pred, gold)` + `glossary` entries for those ids, in that order.

- [ ] **Step 1:** Extract the zip into a fresh scratch dir, check the config pins (sheet sha, glossary sha, adapter path, `batch_size` 1, `load_in_4bit`, `n_regenerated` 0), copy into `results/demo_business/` with no overwrite.
- [ ] **Step 2:** Pick 4 ids where pred == gold, one per kind (ambiguous key, no diacritics, teencode + abbreviation, time key); if fewer than 4 kinds are correct, report to the user instead of picking wrong ones.
- [ ] **Step 3: Test** `test_business_examples_are_stored_and_correct`: 4 examples, all `correct`, `cached`, `seconds is None`, each has non-empty `glossary`, originals equal the sheet's originals for `BUSINESS_EXAMPLE_IDS`.
- [ ] **Step 4:** Implement, regenerate `data.json`, run `pytest` → all pass. Repeat the visual check of Task 4 for Business chips.
- [ ] **Step 5: Commit.**

---

### Task 7: Upload adapter + model card, pin, deploy Space, measure

**Files:**
- Modify: `demo/MODEL_CARD.md`, `src/vlnorm/space_app.py` (`MODEL_REVISION`, maybe `DUR_PER_CHAR_BUSINESS`)

- [ ] **Step 1: Model card:** add an `adapter_da/` section: what it is (phase B config 4, seed 42; ViLexNorm train + 1,770 synthetic sentences: ViLexNorm stripped of diacritics + clean shop questions noised by reverse-glossary abbreviation), how to use it (glossary slot format `key = m1 / m2; key2 = …` from `domains/ban_hang.yaml`, only keys present in the sentence, `max_ratio` 2.0), results (DA test 0.876 for s42, 3-seed 0.883 ± 0.008; ViLexNorm test 0.808), license CC BY-NC-SA 4.0, sha256.
- [ ] **Step 2: Ask the user**, then upload: `hf upload qnghi13/vilexnorm-gemma4-e2b-gguf outputs/gemma4-e2b_da_r16_s42/adapter adapter_da --commit-message "LoRA adapter (gemma4-e2b_da_r16_s42, phase B config 4)"` and the card as `README.md` (check first how the current card was uploaded and keep that path). Record the commit sha; verify the uploaded `adapter_da/adapter_model.safetensors` sha256 by downloading it at that revision.
- [ ] **Step 3:** Set `MODEL_REVISION` to that commit; `pytest tests/test_space_app.py` → PASS.
- [ ] **Step 4: Ask the user**, then bundle and deploy: `python -m vlnorm.demo_bundle --out build/space_zerogpu` and `hf upload qnghi13/VietNorm build/space_zerogpu . --repo-type space`.
- [ ] **Step 5: Check on the Space** (user's browser or the `playwright-cli` skill): start-up log shows the adapter sha check passing; both modes run a typed sentence; a 300-char Business sentence finishes without `gpu_timeout` (log line `xong sau X s`); if X is within 1 s of `gpu_seconds`, raise `DUR_PER_CHAR_BUSINESS` and redeploy.
- [ ] **Step 6: Commit.**

---

### Task 8: README (vi + en) and CLAUDE.md

**Files:**
- Modify: `README.vi.md`, `README.md`, `CLAUDE.md`

- [ ] **Step 1:** New section after "Main results" / "Kết quả chính": "Phase B: shop-analytics questions" / "Giai đoạn B: câu hỏi phân tích dữ liệu bán hàng" with: the problem (`dt` = doanh thu or điện thoại), data (625 hand-labeled test questions from a competition question set, by business; questions not published; glossary of 72 lines built from other businesses), the four configs (config 3 not run, user's decision), the 3-seed test table (1 / 2 / 4 = 0.636 ± 0.011 / 0.704 ± 0.015 / **0.883 ± 0.008**; 4 − 2 = +0.179, all per-seed CIs > 0), glossary effect +0.067 on unseen businesses (E4B +0.066), ambiguous abbreviations 50% → 88%, over-correction on clean sentences unchanged (~10/197), ViLexNorm test 0.8075 vs 0.8091 (no forgetting), one made-up example, decision rule fixed before the runs. Numbers from `results/da/*/test_metrics.json` and `results/da/compare_test.json`; link the spec.
- [ ] **Step 2:** Main table note: the demo row now uses the phase B adapter (ViLexNorm test 0.808, s42). "Deployment": two modes. "Next": phase C (unseen domains) and end-to-end DA-agent evaluation.
- [ ] **Step 3:** `CLAUDE.md`: demo paragraph — `space_app` modes, `glossary.py`, `adapter_da/` + new sha, `DUR_PER_CHAR_BUSINESS`, business examples from `demo/business_examples.csv` via `kaggle_demo_business.ipynb`.
- [ ] **Step 4:** Check every number against the files with a short script; `pytest` → all pass.
- [ ] **Step 5: Commit.**
