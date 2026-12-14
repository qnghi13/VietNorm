# VietNorm ZeroGPU Space Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the existing VietNorm page from a free Gradio ZeroGPU Space running the scored 4-bit Gemma-4-E2B + LoRA model, with stored examples that spend no GPU runs.

**Architecture:** `demo/static` stays the single page for two backends. `app.js` becomes `startVietNorm(options)` with a pluggable `normalize` transport (fetch for the Docker app, a Gradio event for the Space). New `vlnorm.space_app` holds the torch-free request handling (tested with a fake generator) and the Gradio/ZeroGPU wiring. `vlnorm.demo_data` adds per-backend stats and stored samples; `vlnorm.demo_bundle --target zerogpu` assembles the Space.

**Tech Stack:** Python 3.12, Gradio 6.33.0 (`gr.HTML` with `js_on_load`/`trigger`/`watch`), `spaces` (ZeroGPU, provided by HF), transformers 5.25.1, peft 0.22.0, bitsandbytes 0.50.2, vanilla JS.

**Spec:** `docs/superpowers/specs/2026-12-14-zerogpu-space-design.md` (hosting); page design from `docs/superpowers/specs/2026-12-14-hf-space-demo-design.md`.

## Global Constraints

- Space `qnghi13/VietNorm`; model repo `qnghi13/vilexnorm-gemma4-e2b-gguf` (adapter under `adapter/`); base `google/gemma-4-E2B-it`.
- Model config exactly as scored: 4-bit NF4, double quant, fp16 compute, batch 1, `infer_llm.generate_batch` (greedy, `CHAT_TEMPLATE_KWARGS`), `prompts.postprocess(..., "sentence")`.
- GPU request: `round(4 + 0.03 × characters)` seconds, overridable by env `DUR_BASE`, `DUR_PER_CHAR`.
- `MAX_CHARS = 300` (from `demo_app`); input NFC + strip (`demo_app.clean_input`).
- Never log input text; log only timings and error codes.
- No `innerHTML`/`outerHTML`/`insertAdjacentHTML` in `app.js`; `localStorage` only through `safeGet`/`safeSet`.
- Gradio calls go through events only (never `server_functions`): only queued events carry the visitor's `X-IP-Token`.
- Space README: `sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`, `license: cc-by-nc-sa-4.0`.
- Space requirements pin `transformers==5.25.1`, `tokenizers==0.23.3`, `peft==0.22.0`, `bitsandbytes==0.50.2`, `accelerate==1.16.0` (as `constraints-kaggle.txt`); no torch, no gradio, no spaces (HF installs those).
- Docker/FastAPI path (`demo_app`, `demo/Dockerfile`) keeps passing its tests and the slow smoke test.
- Comments/docstrings in Vietnamese.

## Review Focus

1. Gradio re-renders `gr.HTML` when `props.value` changes: language choice, tiles, input text and status must survive a second and third request (EN stays EN).
2. Two submits in quick succession: each response is matched by `id`; a stale response never overwrites a newer one, and the button state recovers.
3. ZeroGPU errors arrive in several forms ("runs limit", "quota (Xs requested vs. Ys left)", "Space app has reached its GPU limit", illegal duration, `gr.Error` wrapping): all must map to `quota` and the friendly message, never `model_error` or a raw Gradio toast.
4. A 300-character sentence must request ≤ 15 s and the page must still accept exactly 300 characters (server and client agree on the limit).
5. Stored results must be indistinguishable in shape from live ones (tiles, copy button, meta line), and must say they are stored, with the gold answer, so the page never presents a stored output as a live run.

---

### Task 1: Data — per-backend stats, examples correct on both rows, stored samples

**Files:**
- Modify: `src/vlnorm/demo_data.py`, `demo/static/data.json` (regenerated), `tests/test_demo_data.py`

**Interfaces:**
- Consumes: `demo_app.display_tokens(original, normalized) -> list[str]`, `align.tokenize`, `io_utils.read_preds`, `data.load_split`.
- Produces: `HF_RUN = "gemma4-e2b_r16_s42"`; `stored_result(original: str, output: str, gold: str) -> dict` with keys `original, normalized, tokens, n_changed, seconds (None), gold, correct, cached (True)`; `site_stats() -> {"zerogpu": [stat, stat, stat], "cpu": [stat, stat, stat]}` where `stat = {"value": str, "l1": i18n key, "l2": i18n key, "vars": dict}`; `example_candidates()` now requires the HF **and** GGUF outputs to equal gold; `build_data() -> {"stats", "examples": [stored_result…] (4), "samples": [stored_result…] (100)}`.

- [ ] **Step 1: Write the failing tests** (replace `test_site_stats_values`):

```python
def test_site_stats_per_backend():
    from vlnorm.demo_data import site_stats
    s = site_stats()
    z = {x["l1"]: x for x in s["zerogpu"]}
    assert z["stats.err.l1"]["value"] == "0.79" and z["stats.err.l1"]["vars"] == {"bartpho": "0.61"}  # 0.7860 vs 0.6099
    assert z["stats.exact.l1"]["value"] == "69%" and z["stats.exact.l1"]["vars"] == {"n": 725, "total": 1050}
    c = {x["l1"]: x for x in s["cpu"]}
    assert c["stats.err.l1"]["value"] == "0.78" and c["stats.speed.l1"]["value"] == "2.8 s"
    assert len(s["zerogpu"]) == len(s["cpu"]) == 3

def test_examples_are_correct_on_both_rows():
    from vlnorm.demo_data import EXAMPLE_IDS, example_candidates
    ok = {c["id"] for c in example_candidates()}
    assert len(EXAMPLE_IDS) == 4 and set(EXAMPLE_IDS) <= ok and 264 not in EXAMPLE_IDS

def test_samples_are_stored_hf_outputs():
    from vlnorm.demo_data import build_data
    d = build_data()
    assert len(d["samples"]) == 100 and all(s["cached"] and s["seconds"] is None for s in d["samples"])
    assert all(len(s["original"]) <= 300 and s["gold"] != s["original"] for s in d["samples"])
    assert all(" ".join(t["out"] for t in s["tokens"] if t["out"]) == s["normalized"] for s in d["samples"])
    assert {e["correct"] for e in d["examples"]} == {True}
```

Keep `test_data_json_in_sync`.

- [ ] **Step 2: Run** `pytest tests/test_demo_data.py -v` — Expected: FAIL (`stats.exact.l1`, `samples` missing; 264 in `EXAMPLE_IDS`).
- [ ] **Step 3: Implement.** Samples: `random.Random(0).sample` over dev indices with `len(original) <= 300` and `normalized != original`, 100 of them, sorted by id. Pick the replacement for 264 from `--candidates` (same kind: dense deformation, ≥ 4 changed syllables); ledger the choice. `cpu` stats keep the GGUF values (ERR 0.78 vs BARTpho, median 2.8 s on a 2-thread Kaggle CPU, 3.4 GB Q4_K_M). Regenerate `data.json` with `python -m vlnorm.demo_data`.
- [ ] **Step 4: Run** `pytest tests/test_demo_data.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: demo data — per-backend stats, examples correct on HF and GGUF rows, 100 stored dev samples`.

### Task 2: Torch-free Space request handling

**Files:**
- Create: `src/vlnorm/space_app.py`, `tests/test_space_app.py`
- Modify: `src/vlnorm/demo_app.py` (extract `build_result`)

**Interfaces:**
- Consumes: `demo_app.clean_input`, `demo_app.display_tokens`, `demo_app.InputError`, `prompts.postprocess`.
- Produces: `demo_app.build_result(original: str, normalized: str, seconds: float | None) -> dict` (used by `normalize_one` too); `space_app.gpu_seconds(text: str) -> int`; `space_app.error_code(exc: BaseException) -> str` (`"quota"` | `"model_error"`); `space_app.handle(value: str, generate: Callable[[str], str]) -> str` (JSON, protocol below).

Protocol: input `{"id": n, "text": s}`; output `{"id": n, "result": build_result(...)}` or `{"id": n, "error": "empty"|"too_long"|"quota"|"model_error"}`. Malformed JSON → `{"id": null, "error": "empty"}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_space_app.py`:

```python
import json
import pytest
from vlnorm.space_app import error_code, gpu_seconds, handle

def call(text, generate, id_=7):
    return json.loads(handle(json.dumps({"id": id_, "text": text}), generate))

def test_handle_returns_result_with_tiles():
    r = call("z anh mua dthoai k", lambda s: "vậy anh mua điện thoại không")
    assert r["id"] == 7 and r["result"]["normalized"] == "vậy anh mua điện thoại không"
    assert [t["out"] for t in r["result"]["tokens"]][:4] == ["vậy", "anh", "mua", "điện thoại"]
    assert r["result"]["seconds"] >= 0 and "gold" not in r["result"]

def test_handle_input_errors():
    assert call("   ", lambda s: s)["error"] == "empty"
    assert call("a" * 301, lambda s: s)["error"] == "too_long"
    assert call("a" * 300, lambda s: s)["result"]["normalized"] == "a" * 300
    assert json.loads(handle("not json", lambda s: s)) == {"id": None, "error": "empty"}

class ZeroGPUQuotaExceeded(Exception): ...
class ZeroGPUIllegalDuration(Exception): ...

@pytest.mark.parametrize("exc", [
    ZeroGPUQuotaExceeded("You have exceeded your ZeroGPU runs limit"),
    ZeroGPUQuotaExceeded("You have exceeded your free ZeroGPU quota (8s requested vs. 3s left). Try again in 1:00:00"),
    ZeroGPUIllegalDuration("The requested GPU duration (99s) is larger than the maximum allowed"),
    RuntimeError("Space app has reached its GPU limit. Try again later"),
])
def test_quota_errors_map_to_quota(exc):
    assert error_code(exc) == "quota"
    def boom(s): raise exc
    assert call("hello", boom)["error"] == "quota"

def test_other_errors_are_model_error():
    def boom(s): raise RuntimeError("CUDA error: device-side assert")
    assert call("hello", boom)["error"] == "model_error"

def test_gpu_seconds_bounds(monkeypatch):
    assert gpu_seconds("a" * 10) == 4 and gpu_seconds("a" * 300) == 13
    monkeypatch.setenv("DUR_BASE", "2"); monkeypatch.setenv("DUR_PER_CHAR", "0")
    assert gpu_seconds("a" * 300) == 2

def test_space_app_imports_without_torch():
    import subprocess, sys
    code = "import sys; sys.modules['torch'] = None; import vlnorm.space_app"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```

Also add to `tests/test_demo_app.py`: `test_build_result_shape` — `build_result("x in", "xin", 1.234)` gives `tokens == [{"src":"x","out":"xin","changed":True},{"src":"in","out":"","changed":True}]`, `n_changed == 2`, `seconds == 1.23`.

- [ ] **Step 2: Run** `pytest tests/test_space_app.py tests/test_demo_app.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** `error_code`: `"quota"` when the class name or message matches ZeroGPU quota/runs/GPU-limit/duration wording (`ZeroGPUQuotaExceeded`, `ZeroGPUIllegalDuration`, `ZeroGPUPendingCreditsExceeded`, "quota", "runs limit", "GPU limit", "requested GPU duration"), else `"model_error"`. `handle` times `generate` (wall seconds), never logs the text, logs `error` codes. `gpu_seconds` reads env at call time. `space_app` must not import torch/gradio/spaces at module level.
- [ ] **Step 4: Run** the same command — Expected: PASS; then `pytest -q` — Expected: all green.
- [ ] **Step 5: Commit** `feat: space_app request handling (event protocol, quota mapping, GPU request by length) + shared build_result`.

### Task 3: Page — pluggable transport, stored results, ZeroGPU messages

**Files:**
- Modify: `demo/static/app.js`, `demo/static/index.html`, `demo/static/i18n.json`, `demo/static/style.css` (random button, stored badge), `tests/test_demo_static.py`

**Interfaces:**
- Consumes: `data.json` from Task 1; protocol from Task 2.
- Produces (global functions in `app.js`): `startVietNorm({i18n, data, backend, normalize, health, root})`; `fetchTransport()` → `{normalize, health}` for the Docker app; `gradioTransport(props, trigger, watch)` → `normalize(text) -> Promise<{result}|{error}>`. `index.html` wraps the page body between `<!-- vn:body:start -->` and `<!-- vn:body:end -->`, and its standalone script calls `startVietNorm` with `fetchTransport()` and `backend: "cpu"` after fetching `i18n.json`/`data.json` (only when `window.VN_EMBEDDED` is not set).

- [ ] **Step 1: Write the failing tests** (add to `tests/test_demo_static.py`; update `test_stats_labels_say_where_measured` to look up `stats.speed.l2`, `stats.exact.l1`, `status.quota`, `status.gpu`, `btn.random`, `result.stored`, `result.gpu` in both languages):

```python
def test_body_markers_and_transports():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert html.count("<!-- vn:body:start -->") == 1 and html.count("<!-- vn:body:end -->") == 1
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for name in ("function startVietNorm", "function fetchTransport", "function gradioTransport", "trigger(\"submit\")"):
        assert name in js

def test_stats_rendered_from_data():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "gguf_dev_err" not in js and "median_s" not in js  # numbers come from data.stats[backend]

def test_gradio_responses_matched_by_id():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert re.search(r"\.id\s*!==\s*", js)  # stale responses ignored
```

- [ ] **Step 2: Run** `pytest tests/test_demo_static.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement.** `run()` calls `options.normalize(text)`; `fetchTransport` keeps today's 503-loading → `waitUntilReady` → retry logic; `gradioTransport` sets `props.value = JSON.stringify({id, text})`, calls `trigger("submit")`, and resolves when `watch("value")` sees the same `id`. On `zerogpu`: chips and a new "random dev sentence" button render stored results instantly (meta line: stored badge + gold + ✓/✗); typed text shows `status.gpu` while waiting; `quota` → `status.quota` (not an error style), `model_error` → `status.error`. Stats: three boxes rendered from `data.stats[backend]` (`value`, `t(l1, vars)`, `t(l2, vars)`); the meta line uses `result.gpu` ("ZeroGPU") or `result.cpu`. Keep `safeGet`/`safeSet`, reduced-motion, textContent only.
- [ ] **Step 4: Run** `pytest tests/test_demo_static.py tests/test_demo_app.py -v` and `node --check demo/static/app.js` — Expected: PASS. Then the Docker page by hand: `LLAMA_CPP_DIR=~/llama.cpp pytest -m slow tests/test_demo_smoke.py` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: page runs on either backend — pluggable transport, stored examples and random dev samples, ZeroGPU messages`.

### Task 4: Gradio + ZeroGPU wiring

**Files:**
- Modify: `src/vlnorm/space_app.py`, `pyproject.toml` (extra `space = ["gradio==6.33.0"]`, installed into `.venv`), `tests/test_space_app.py`

**Interfaces:**
- Consumes: Task 2 `handle`, `gpu_seconds`; Task 3 `startVietNorm`, `gradioTransport`, body markers; `hf_utils.load_tokenizer`, `infer_llm.generate_batch`, `prompts.build_conversation`.
- Produces: `space_app.page_parts(static_dir: Path) -> dict` with `html` (body between markers), `css` (`style.css` + Gradio overrides), `head` (font links), `js` (`app.js` + `window.VN_EMBEDDED` + start call with inlined i18n/data JSON); `space_app.build_demo(generate, static_dir) -> gr.Blocks` (one `gr.HTML`, `.submit(..., api_name="normalize", concurrency_limit=None)`); `space_app.load_model() -> (model, tokenizer)`; `space_app.main()` (import `spaces`, load, wrap `generate` in `spaces.GPU(duration=gpu_seconds)`, launch with `css`, `head`, `footer_links=[]`).

- [ ] **Step 1: Write the failing tests:**

```python
def test_page_parts():
    from vlnorm.space_app import page_parts
    p = page_parts(STATIC)
    assert 'id="tiles"' in p["html"] and "<script" not in p["html"] and "<head" not in p["html"]
    assert "startVietNorm(" in p["js"] and '"backend": "zerogpu"' in p["js"] and "gradioTransport(props, trigger, watch)" in p["js"]
    assert "Be+Vietnam+Pro" in p["head"] and ".grid-floor" in p["css"]

def test_demo_event_roundtrip():
    gr = pytest.importorskip("gradio")
    from gradio_client import Client
    from vlnorm.space_app import build_demo
    demo = build_demo(lambda s: s.upper(), STATIC)
    _, url, _ = demo.launch(prevent_thread_lock=True, server_port=7899)
    try:
        out = json.loads(Client(url).predict(json.dumps({"id": 1, "text": "abc"}), api_name="/normalize"))
        assert out == {"id": 1, "result": out["result"]} and out["result"]["normalized"] == "ABC"
    finally:
        demo.close()
```

- [ ] **Step 2: Run** `pytest tests/test_space_app.py -v` — Expected: FAIL (`page_parts` missing).
- [ ] **Step 3: Implement.** `load_model` mirrors the measured spike: `BitsAndBytesConfig(load_in_4bit, nf4, double quant, fp16)`, `device_map="cuda"`, `PeftModel.from_pretrained(model, snapshot_download(MODEL_REPO, allow_patterns=["adapter/*"]) / "adapter", torch_device="cpu")`, `eval()`; tokenizer via `load_tokenizer(BASE)` with left padding. `generate(text)` runs `generate_batch` under `torch.inference_mode()` and returns raw text; `handle` does the rest. Gradio CSS hides Gradio's container padding, footer and progress overlay of the HTML block, and lets the page background fill the iframe.
- [ ] **Step 4: Run** `pytest tests/test_space_app.py -v` — Expected: PASS. Then by hand: run `build_demo` with a fake `generate` (sleep 1 s, uppercase; a second fake raising `ZeroGPUQuotaExceeded`) and drive it with `playwright-cli --browser=chromium`: chip → stored tiles without calling `generate`; typed sentence → `status.gpu`, then tiles; switch to EN, run twice more → still EN, tiles intact (Review Focus 1); double click run (Focus 2); quota fake → `status.quota`. Screenshots desktop + mobile in the workspace.
- [ ] **Step 5: Commit** `feat: Gradio ZeroGPU app — custom page in gr.HTML, event transport, 4-bit model + LoRA`.

### Task 5: Space bundle, docs

**Files:**
- Create: `demo/zerogpu/app.py`, `demo/zerogpu/requirements.txt`, `demo/zerogpu/README.md`
- Modify: `src/vlnorm/demo_bundle.py`, `tests/test_demo_bundle.py`, `demo/MODEL_CARD.md`, `README.md`, `CLAUDE.md`

**Interfaces:**
- Consumes: everything above.
- Produces: `demo_bundle.bundle(out, model_repo=None, target="docker"|"zerogpu") -> Path`; CLI `--target`. `zerogpu` output: `app.py`, `requirements.txt`, `README.md`, `static/`, `vlnorm/` with every module reachable from `space_app` imports.

- [ ] **Step 1: Write the failing tests:**

```python
def test_zerogpu_bundle(tmp_path):
    import ast
    from vlnorm.demo_bundle import bundle
    out = bundle(tmp_path / "zg", target="zerogpu")
    files = {p.name for p in (out / "vlnorm").glob("*.py")}
    for f in (out / "vlnorm").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vlnorm."):
                assert node.module.split(".")[1] + ".py" in files, (f.name, node.module)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme and "sdk_version: 6.33.0" in readme and 'python_version: "3.12"' in readme
    req = (out / "requirements.txt").read_text(encoding="utf-8").split()
    assert "transformers==5.25.1" in req and not any(r.startswith(("torch", "gradio", "spaces")) for r in req)
    assert (out / "static" / "app.js").exists() and "space_app" in (out / "app.py").read_text(encoding="utf-8")
```

- [ ] **Step 2: Run** `pytest tests/test_demo_bundle.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement.** Model card: "Files" section (GGUF for llama.cpp; `adapter/` LoRA for transformers + 4-bit base, the configuration scored 0.786) and demo link to the ZeroGPU Space. README: demo link + one line on Docker needing PRO. CLAUDE.md: replace the Demo paragraph's hosting part (ZeroGPU, event-only calls, quota by requested duration, `--target zerogpu`).
- [ ] **Step 4: Run** `pytest -q` — Expected: all green; `python -m vlnorm.demo_bundle --target zerogpu --out build/space_zerogpu`.
- [ ] **Step 5: Commit** `feat: ZeroGPU Space bundle; model card and README point to the live demo`.

## Publishing (after the branch is merged; user runs, ask first)

`hf upload qnghi13/VietNorm build/space_zerogpu . --repo-type space` (replaces the spike); then the user checks 10 sentences on the live Space (logged in and incognito) and I record `results/space_check.md`.
