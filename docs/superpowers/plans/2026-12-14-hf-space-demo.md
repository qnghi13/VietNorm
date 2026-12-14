# Demo HF Space Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Một Docker Space trên HF (CPU miễn phí) phục vụ trang song ngữ "ô chữ lật / lưới neon", chuẩn hóa một câu bằng Gemma-4-E2B GGUF Q4_K_M qua `llama-server` có cache prompt.

**Architecture:** Phần dùng chung với `vlnorm.gguf` (dựng prompt bằng id token HF, payload greedy, `LlamaServer`) tách sang module không cần torch `vlnorm.serving`. Backend FastAPI `vlnorm.demo_app` gọi `llama-server` chạy cùng container; trang tĩnh `demo/static/` (HTML/CSS/JS thuần). `vlnorm.demo_bundle` gom `demo/` + các module cần thiết thành thư mục Space; Dockerfile build llama.cpp b10999 bản CPU và tải GGUF + tokenizer lúc build.

**Tech Stack:** FastAPI + uvicorn, transformers (chỉ tokenizer, không torch), llama.cpp b10999, HTML/CSS/JS thuần, Docker.

**Spec:** `docs/superpowers/specs/2026-12-14-hf-space-demo-design.md`

## Global Constraints

- Prompt gửi `llama-server` là **id token HF** (chat template + `CHAT_TEMPLATE_KWARGS`), giống hệt `vlnorm.gguf score/bench`; payload `completion_payload(ids, n_predict, cache_prompt=True)` (greedy, `repeat_penalty=1.0`).
- `llama-server`: llama.cpp tag **b10999**, CPU, `-t 2 -tb 2 -np 1 -c 2048 -cram 0 --swa-full`, chỉ nghe `127.0.0.1`.
- Đầu ra qua `prompts.postprocess(original, raw, "sentence")`; ô âm tiết từ `align.token_outputs(original, normalized)`; input chuẩn hóa **NFC** trước mọi bước.
- Câu nhập: một câu, sau NFC + strip, 1–**300** ký tự.
- Space nghe cổng **7860**; image và module Space **không cài/không import torch**.
- Giao diện: mặc định **tiếng Việt**, nút VI | EN (lưu `localStorage`); màu `#f472b6` → `#a78bfa` trên nền `#07040c`; ô bị sửa lật quanh trục X; nền lưới neon phối cảnh; `prefers-reduced-motion` tắt mọi chuyển động.
- Số liệu trên trang sinh từ `results/` (không gõ tay): dev ERR GGUF 0.7809, BARTpho dev 0.6099 (trung bình 3 seed), trung vị có cache 2.77 s, file 3.42 GB.
- Không ghi log nội dung câu nhập.
- Model + dữ liệu CC BY-NC-SA 4.0; code MIT. Tạo repo/Space trên HF và đẩy lên là việc của người dùng, hỏi trước.
- Comment/docstring tiếng Việt (quy ước repo).

## Review Focus

1. CPU lúc chạy trên HF khác CPU lúc build image → `llama-server` chết vì lệnh không hỗ trợ (illegal instruction). Mong đợi: build `GGML_NATIVE=OFF` + `GGML_BACKEND_DL=ON` + `GGML_CPU_ALL_VARIANTS=ON`, chọn biến thể lúc chạy (Task 5).
2. Câu nhập hoặc output model chứa HTML (`<img onerror=…>`) → phải hiện nguyên văn, không chạy. Mong đợi: JS chỉ dùng `textContent`, không có `innerHTML` (Task 4, test).
3. Hai người bấm cùng lúc → cả hai đều nhận kết quả đúng (một slot, xếp hàng; cache tiền tố vẫn dùng được). Mong đợi: test chậm gửi 2 yêu cầu song song (Task 5).
4. Space vừa thức dậy, model chưa nạp xong → API trả 503 `loading`, trang hiện "đang khởi động" và tự thử lại, không hiện lỗi (Task 2 test API; Task 4 JS).
5. Tokenizer Gemma 4 trong image không có torch → `apply_chat_template(..., enable_thinking=False)` vẫn chạy và cho cùng id. Mong đợi: test subprocess chặn torch (Task 5).

---

### Task 1: Module phục vụ không cần torch (`vlnorm.serving`)

**Files:**
- Create: `src/vlnorm/serving.py`
- Modify: `src/vlnorm/prompts.py`, `src/vlnorm/infer_llm.py`, `src/vlnorm/gguf.py`
- Test: `tests/test_serving.py`

**Interfaces:**
- Produces (`vlnorm.prompts`): `build_conversation(original: str, shots: list[dict], output_format: str) -> list[dict]`, `max_new_tokens(longest: int, output_format: str) -> int` — chuyển nguyên văn từ `infer_llm`; `infer_llm` import lại hai tên này (mọi `from vlnorm.infer_llm import build_conversation/max_new_tokens` cũ vẫn chạy).
- Produces (`vlnorm.serving`), chuyển nguyên văn từ `gguf.py`: `GREEDY_PAYLOAD`, `Completion`, `prompt_text`, `prompt_ids`, `n_predict`, `completion_payload`, `parse_completion`, `server_cmd`, `LlamaServer`. `gguf.py` import lại các tên này (test cũ `from vlnorm.gguf import …` không đổi). `special_ids`, `special_leak`, `output_agreement`, `check_prefix_reuse`, `latency_summary`, `decide`, `merge_adapter`, CLI ở lại `gguf.py`.

- [ ] **Step 1: Viết test fail**

```python
import subprocess, sys

def test_serving_imports_without_torch():
    code = ("import sys; sys.modules['torch'] = None\n"
            "import vlnorm.serving, vlnorm.prompts, vlnorm.align\n"
            "from vlnorm.prompts import build_conversation, max_new_tokens\n"
            "assert max_new_tokens(10, 'sentence') == 36")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

def test_gguf_reexports_serving():
    import vlnorm.gguf as g, vlnorm.serving as s
    for name in ("prompt_ids", "n_predict", "completion_payload", "LlamaServer", "server_cmd", "Completion"):
        assert getattr(g, name) is getattr(s, name)
```

- [ ] **Step 2:** `pytest tests/test_serving.py -v` → FAIL (`No module named 'vlnorm.serving'`).
- [ ] **Step 3:** Chuyển code như Interfaces; `serving.py` chỉ import stdlib + `vlnorm.prompts`.
- [ ] **Step 4:** `pytest tests/test_serving.py -v` → PASS; `pytest -q` → toàn bộ pass (cũ: 165 passed).
- [ ] **Step 5:** Commit `refactor: torch-free vlnorm.serving (prompt ids, payload, LlamaServer) shared by gguf and the demo`.

### Task 2: Backend demo (`vlnorm.demo_app`)

**Files:**
- Create: `src/vlnorm/demo_app.py`
- Modify: `pyproject.toml` (extra `demo = ["fastapi", "uvicorn", "httpx"]`; cài vào venv: `pip install -e ".[dev,demo]"`)
- Test: `tests/test_demo_app.py`

**Interfaces:**
- Consumes: `vlnorm.serving.{prompt_ids, n_predict, Completion, LlamaServer}`, `prompts.postprocess`, `align.{tokenize, token_outputs}`.
- Produces:
  - `MAX_CHARS = 300`
  - `normalize_one(client, tokenizer, text: str) -> dict` → `{"original", "normalized", "tokens": [{"src", "out", "changed"}], "n_changed", "seconds", "prompt_tokens"}`; `client.complete(ids, n_predict, cache_prompt=True) -> Completion`; `seconds = round(Completion.wall_s, 2)`, `prompt_tokens = Completion.prompt_n`; `out == ""` nghĩa là âm tiết bị gộp vào ô trước; `changed = out != src`.
  - `create_app(get_client: Callable[[], object | None], tokenizer, static_dir: Path | None = None) -> FastAPI`:
    `POST /api/normalize {"text": str, "glossary": str | None}` → 200 dict trên; 422 nếu rỗng hoặc > `MAX_CHARS` (đếm sau NFC + strip); 503 `{"detail": "loading"}` khi `get_client()` là None; 503 `{"detail": "model_error"}` khi client ném `OSError`/`RuntimeError`/`urllib.error.URLError` (không trả traceback). `GET /api/health` → `{"ready": bool}` (200 cả khi chưa sẵn sàng). `GET /` và `/static/*` từ `static_dir`. `glossary` nhận nhưng bỏ qua (v1).
  - `main()`: đọc env `MODEL_PATH`, `TOKENIZER_DIR`, `LLAMA_SERVER`, `STATIC_DIR`, `PORT` (7860), `THREADS` (2); khởi động `LlamaServer(..., swa_full=True)` trong thread nền (API trả `loading` trong lúc nạp), chạy uvicorn `0.0.0.0:PORT`. `python -m vlnorm.demo_app` gọi `main()`.

- [ ] **Step 1: Viết test fail** (client giả ghi lại tham số; tokenizer thật `google/gemma-4-E2B-it` từ HF cache qua `hf_utils.load_tokenizer`, `pytest.skip` nếu không có):
  - `test_normalize_marks_changed_tokens`: client trả `"vậy anh mua điện thoại không"` cho `"z anh mua dthoai k"` → `tokens == [{"src":"z","out":"vậy","changed":True}, {"src":"anh","out":"anh","changed":False}, {"src":"mua","out":"mua","changed":False}, {"src":"dthoai","out":"điện thoại","changed":True}, {"src":"k","out":"không","changed":True}]`, `n_changed == 3`.
  - `test_merged_token_has_empty_out`: client trả `"xin chào"` cho `"x in chào"` → `tokens[1] == {"src":"in","out":"","changed":True}`.
  - `test_request_uses_hf_prompt_ids_with_cache`: ids nhận được `== serving.prompt_ids(tok, text, "sentence")`, `n_predict == serving.n_predict(tok, text, "sentence")`, `cache_prompt is True`.
  - `test_input_is_nfc`: input NFD (`unicodedata.normalize("NFD", "điện thoại")`) → `original` là NFC.
  - `test_length_limits`: `""`, `"   "`, `"a"*301` → 422; `"a"*300` → 200.
  - `test_empty_model_output_falls_back_to_original`: client trả `""` → `normalized == original`, `n_changed == 0`.
  - `test_loading_returns_503_and_health_false`: `get_client` trả None → normalize 503 `loading`, health `{"ready": False}`.
  - `test_llama_failure_returns_503_without_traceback`: client ném `urllib.error.URLError("x")` → 503 `model_error`, body không chứa `"Traceback"`.
  - `test_glossary_accepted_and_ignored`: cùng ids có/không `glossary`.
  - `test_index_served`: `static_dir` tạm có `index.html` → `GET /` trả nội dung đó.
- [ ] **Step 2:** `pytest tests/test_demo_app.py -v` → FAIL (`No module named 'vlnorm.demo_app'`).
- [ ] **Step 3:** Viết `demo_app.py`; endpoint `def` thường (FastAPI chạy trong threadpool; `llama-server` một slot tự xếp hàng); không `logging` nội dung câu.
- [ ] **Step 4:** `pytest tests/test_demo_app.py -v` → PASS; `pytest -q` → pass.
- [ ] **Step 5:** Commit `feat: demo backend (FastAPI) — /api/normalize with HF prompt ids, prompt cache, per-syllable changes`.

### Task 3: Số liệu và câu mẫu cho trang (`vlnorm.demo_data`)

**Files:**
- Create: `src/vlnorm/demo_data.py`, `demo/static/data.json` (sinh ra, commit)
- Test: `tests/test_demo_data.py` (mark `data`)

**Interfaces:**
- Produces:
  - `site_stats(results: Path = REPO_ROOT / "results") -> dict` → `{"gguf_dev_err", "bartpho_dev_err", "median_s", "gguf_gb", "model": "Gemma-4-E2B", "quant": "Q4_K_M", "threads": 2}`: `gguf_dev_err` = `results/gguf/decision_cache.json` `choice.err`; `median_s` = `choice.median_s`; `gguf_gb` = `gguf_mb × 2**20 / 1e9` làm tròn 2; `bartpho_dev_err` = trung bình `err` của `results/bartpho_s{42,43,44}/dev_metrics.json`.
  - `example_candidates(results=…, max_chars: int = 60, min_changed: int = 2) -> list[dict]` → câu dev mà pred GGUF (`results/gguf/gemma4-e2b_r16_s42_Q4_K_M/dev.jsonl`) == gold, ≥ `min_changed` âm tiết đổi, ≤ `max_chars` ký tự: `{"id", "original", "normalized", "n_changed"}`.
  - `EXAMPLE_IDS: tuple[int, ...]` — 4 id chọn tay từ `example_candidates` sao cho đủ kiểu lỗi (viết tắt, teencode, thiếu dấu, từ lóng), không thô tục; ghi lý do ngắn bên cạnh từng id.
  - CLI `python -m vlnorm.demo_data --out demo/static/data.json` → `{"stats": site_stats(), "examples": [{"original", "normalized"} theo EXAMPLE_IDS]}` (JSON UTF-8, `ensure_ascii=False`, indent 1).
- [ ] **Step 1: Viết test fail:**
  - `test_site_stats_values`: `gguf_dev_err == pytest.approx(0.7809, abs=1e-4)`, `bartpho_dev_err == pytest.approx(0.6099, abs=1e-4)`, `median_s == pytest.approx(2.77, abs=0.01)`, `gguf_gb == pytest.approx(3.42, abs=0.01)`.
  - `test_examples_are_correct_on_dev`: mỗi id trong `EXAMPLE_IDS` có trong `example_candidates()`; đúng 4 id.
  - `test_data_json_in_sync`: `json.load(demo/static/data.json)` == dict CLI sinh ra lúc này.
- [ ] **Step 2:** `pytest tests/test_demo_data.py -v` → FAIL (import).
- [ ] **Step 3:** Viết `site_stats`, `example_candidates`; chạy `example_candidates()`, đọc danh sách, chọn 4 id → `EXAMPLE_IDS`; sinh `data.json`.
- [ ] **Step 4:** `pytest tests/test_demo_data.py -v` → PASS; `pytest -q` → pass.
- [ ] **Step 5:** Commit `feat: demo site data — stats from results/ and 4 dev examples the GGUF model gets right`.

### Task 4: Trang (`demo/static/`)

**Files:**
- Create: `demo/static/index.html`, `demo/static/style.css`, `demo/static/app.js`, `demo/static/i18n.json`
- Test: `tests/test_demo_static.py`

**Interfaces:**
- Consumes: API Task 2, `data.json` Task 3.
- Produces: trang theo spec mục "Trang" và mockup `layout-v2.html` bản "grid": thanh trên (logo gradient, VI | EN, GitHub ↗ `https://github.com/qnghi13/VietNorm`), tiêu đề + mô tả, khung kính mờ (ô nhập `maxlength=300`, Enter = chạy, chip câu mẫu từ `data.json`, nút), hàng ô âm tiết (ô `changed` lật `rotateX(180deg)` lần lượt trễ 120 ms; `out == ""` → mặt sau mờ, gạch ngang; `title` = âm tiết gốc), dòng meta (`n_changed`, `seconds`, nút sao chép `normalized`), 3 thẻ số liệu từ `data.json`, chân trang (nguồn dữ liệu, giấy phép, "không lưu câu bạn nhập").
  - Trạng thái: đang chạy (nút khóa, ô nhấp nháy); `503 loading` hoặc `/api/health` `ready=false` → thông báo "đang khởi động model, khoảng 1 phút", hỏi lại `/api/health` mỗi 5 s rồi tự gửi lại; lỗi khác → thông báo ngắn.
  - `i18n.json`: `{"vi": {...}, "en": {...}}` cùng bộ khóa; mọi chữ giao diện qua khóa (phần tử có `data-i18n`); mặc định `vi`; lựa chọn lưu `localStorage["lang"]`; `<html lang>` cập nhật.
  - Mọi chữ từ người dùng/model gán bằng `textContent`; **không dùng `innerHTML`** trong `app.js`.
  - `@media (prefers-reduced-motion: reduce)`: tắt lưới chạy, ô đổi ngay không lật. Breakpoint mobile ≤ 640 px: thẻ số liệu xếp dọc.
- [ ] **Step 1: Viết test fail:**
  - `test_i18n_keys_match`: `set(vi) == set(en)`, không giá trị rỗng; mọi `data-i18n="k"` trong `index.html` có `k` trong `vi`.
  - `test_no_innerhtml`: `"innerHTML" not in app.js` và `"insertAdjacentHTML" not in app.js`.
  - `test_index_links_assets`: `index.html` tham chiếu `style.css`, `app.js` và có `<html lang="vi">`.
- [ ] **Step 2:** `pytest tests/test_demo_static.py -v` → FAIL (thiếu file).
- [ ] **Step 3:** Viết 4 file.
- [ ] **Step 4:** `pytest tests/test_demo_static.py -v` → PASS.
- [ ] **Step 5: Kiểm tra bằng mắt.** Chạy local với model SWA nhỏ:
  `python -c "from huggingface_hub import hf_hub_download as d; print(d('unsloth/gemma-3-270m-it-GGUF','gemma-3-270m-it-Q8_0.gguf'))"` → `MODEL_PATH`; tokenizer `TOKENIZER_DIR=$(python -c "from huggingface_hub import snapshot_download as s; print(s('unsloth/gemma-3-270m-it', allow_patterns=['*.json','*.jinja','*.model']))")`; `LLAMA_SERVER=~/llama.cpp/build/bin/llama-server STATIC_DIR=demo/static python -m vlnorm.demo_app`. Dùng skill playwright-cli chụp `http://127.0.0.1:7860` ở 1280×800 và 390×844, trước/sau bấm một câu mẫu, sau khi bấm EN. Expected: bố cục như mockup; ô lật; chuyển EN đổi hết chữ giao diện; không lỗi console.
- [ ] **Step 6:** Commit `feat: demo page — flip tiles, neon grid, VI/EN, loading/retry states`.

### Task 5: Đóng gói Space (Docker) + model card + notebook upload

**Files:**
- Create: `src/vlnorm/demo_bundle.py`, `demo/Dockerfile`, `demo/README.md` (metadata Space), `demo/MODEL_CARD.md`, `notebooks/kaggle_hf_upload.ipynb`
- Test: `tests/test_demo_bundle.py`, `tests/test_demo_smoke.py` (mark `slow`)

**Interfaces:**
- Consumes: Task 1–4.
- Produces:
  - `bundle(out: Path) -> Path`: tạo `out/` gồm `Dockerfile`, `README.md`, `static/` (từ `demo/`), và `vlnorm/` chỉ gồm `__init__.py, align.py, data.py, prompts.py, serving.py, demo_app.py`. CLI `python -m vlnorm.demo_bundle --out build/space`.
  - `demo/Dockerfile`: stage build `python:3.12-slim` + `build-essential cmake git` → clone llama.cpp `b10999` → `cmake -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF` → `--target llama-server`; stage chạy `python:3.12-slim` + `libgomp1`, copy `llama-server` + các `.so`; `pip install fastapi uvicorn transformers tokenizers jinja2 huggingface_hub` (không torch); `ARG MODEL_REPO MODEL_FILE TOKENIZER_REPO` (mặc định: repo model của người dùng — điền ở Task 6 — `gemma4-e2b-vilexnorm-Q4_K_M.gguf`, cùng repo); `RUN` tải GGUF + tokenizer (`*.json, *.jinja, *.model`) vào `/models`; user uid 1000; `ENV PORT=7860 THREADS=2 …`; `CMD ["python","-m","vlnorm.demo_app"]`.
  - `demo/README.md`: front-matter Space `title: ViLexNorm`, `emoji`, `colorFrom: pink`, `colorTo: purple`, `sdk: docker`, `app_port: 7860`, `license: cc-by-nc-sa-4.0`, `models: [<repo model>]`, `short_description`; thân: một đoạn VI + EN, link GitHub.
  - `demo/MODEL_CARD.md`: cách tạo (LoRA r16 s42 → gộp → GGUF Q4_K_M, llama.cpp b10999), cách chạy (`llama-server --swa-full`, prompt theo chat template với `enable_thinking=False`, greedy), dev ERR 0.7809 (GGUF, chạy GPU) và ghi chú ~5% output khác trên CPU/cache, giấy phép CC BY-NC-SA 4.0 + giấy phép Gemma 4, nguồn ViLexNorm, giới hạn.
  - `notebooks/kaggle_hf_upload.ipynb`: Input = Output notebook lần 3 (`/kaggle/input/**/gemma4-e2b_r16_s42_Q4_K_M.gguf`); token từ Kaggle Secrets `HF_TOKEN`; biến `HF_USER`, `MODEL_REPO` ở ô đầu; `create_repo(exist_ok=True)` public; upload GGUF (đổi tên `gemma4-e2b-vilexnorm-Q4_K_M.gguf`), tokenizer files của `google/gemma-4-E2B-it`, `README.md` = `MODEL_CARD.md` (tải từ GitHub raw); in link repo.
- [ ] **Step 1: Viết test fail:**
  - `test_bundle_contents(tmp_path)`: đủ file trên; không có `gguf.py`, `infer_llm.py`, `hf_utils.py`.
  - `test_bundle_runs_without_torch(tmp_path)`: subprocess `PYTHONPATH=<bundle>`, `sys.modules['torch']=None`, `import vlnorm.demo_app`; nạp tokenizer Gemma-4 từ cache bằng `AutoTokenizer.from_pretrained` và `serving.prompt_ids(tok, "z anh mua dthoai k", "sentence")` == giá trị tính trong tiến trình test (có torch) — skip nếu cache không có tokenizer.
  - `test_space_readme_metadata`: front-matter có `sdk: docker`, `app_port: 7860`, `license: cc-by-nc-sa-4.0`.
  - Slow `test_demo_end_to_end` (`LLAMA_CPP_DIR`, gemma-3-270m như Task 4 Step 5): `main()` trong subprocess cổng 7870 → chờ `/api/health` ready → POST một câu (200, `tokens` đủ) → 2 POST song song (cả hai 200) → POST thêm một câu: `prompt_tokens` < số id prompt đầy đủ (cache dùng lại).
- [ ] **Step 2:** `pytest tests/test_demo_bundle.py -v` → FAIL (import).
- [ ] **Step 3:** Viết `demo_bundle.py`, Dockerfile, README, MODEL_CARD, notebook.
- [ ] **Step 4:** `pytest tests/test_demo_bundle.py -v` → PASS; `LLAMA_CPP_DIR=~/llama.cpp pytest -m slow tests/test_demo_smoke.py -v` → PASS; `pytest -q` → pass.
- [ ] **Step 5: Docker local.** `python -m vlnorm.demo_bundle --out build/space && docker build -t vilexnorm-demo --build-arg MODEL_REPO=unsloth/gemma-3-270m-it-GGUF --build-arg MODEL_FILE=gemma-3-270m-it-Q8_0.gguf --build-arg TOKENIZER_REPO=unsloth/gemma-3-270m-it build/space && docker run --rm -p 7860:7860 vilexnorm-demo`; `curl localhost:7860/api/health` đến khi `ready: true`; POST `{"text":"z anh mua dthoai k"}` → 200. Expected: image không chứa torch (`docker run --rm vilexnorm-demo python -c "import torch"` lỗi); log server liệt kê biến thể CPU được nạp.
- [ ] **Step 6:** Commit `feat: Space packaging — bundle, Dockerfile (llama.cpp b10999 CPU, all CPU variants), Space README, model card, Kaggle upload notebook`.

### Task 6: Phát hành (người dùng làm, hỏi trước từng bước)

- [ ] Hỏi người dùng: tài khoản HF, tên repo model (gợi ý `<user>/gemma4-e2b-vilexnorm-gguf`), tên Space (gợi ý `<user>/vilexnorm`). Điền mặc định `MODEL_REPO`/`TOKENIZER_REPO` trong Dockerfile và `models:` trong Space README; commit.
- [ ] Người dùng push GitHub; chạy `kaggle_hf_upload.ipynb` (Input: Output notebook lần 3; Secret `HF_TOKEN` quyền write). Expected: repo model có GGUF 3.42 GB + tokenizer + README.
- [ ] Người dùng tạo Space (Docker, CPU basic, public) và đẩy `build/space` (`hf upload <space> build/space . --repo-type space` sau `hf auth login`, hoặc để Claude chạy nếu người dùng đồng ý).
- [ ] Sau khi Space chạy: đo 10 lần câu mẫu từ máy người dùng (thời gian hiện trên trang); ghi vào `results/gguf/space_check.md`; thêm link Space vào README repo.

---

## Self-review

- Spec coverage: trang (Task 4), backend + prompt giống chấm điểm (Task 1–2), số liệu từ results (Task 3), đóng gói/tải GGUF lúc build/tokenizer trong repo model (Task 5), upload từ Kaggle + hỏi trước khi công khai (Task 5–6), kiểm thử unit/slow/thủ công (Task 1–5). Không có mục spec nào thiếu task.
- Kiểu/tên nhất quán: `prompt_ids/n_predict/completion_payload/LlamaServer` (Task 1) là thứ Task 2, 5 dùng; `data.json` (Task 3) là thứ Task 4 đọc; `MAX_CHARS=300` khớp `maxlength=300`.
