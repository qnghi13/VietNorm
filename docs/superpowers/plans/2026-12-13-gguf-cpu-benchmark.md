# GGUF CPU benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chuyển hai ứng viên demo (E2B sentence s42, Qwen-1.5B edits s42) sang GGUF Q8_0 / Q4_K_M, chấm lại toàn bộ dev, đo độ trễ CPU 2 luồng, và chọn một (model, quant) theo luật đặt trước.

**Architecture:** Module mới `vlnorm.gguf`: dựng prompt bằng tokenizer HF gốc (token id, giống hệt lúc train), gửi tới `llama-server` (llama.cpp, tag ghim) qua HTTP `/completion` với tham số greedy, rồi đi qua `postprocess` / `write_preds` / `evaluate_file` như mọi model khác. Luật quyết định là một hàm thuần có test. Notebook Kaggle gộp adapter, chuyển, lượng tử hóa, chấm dev trên GPU, đo CPU.

**Tech Stack:** Python 3.12, transformers + peft (gộp adapter), llama.cpp `b10999` (`convert_hf_to_gguf.py`, `llama-quantize`, `llama-server`), urllib (không thêm dependency Python).

**Spec:** [docs/superpowers/specs/2026-12-13-gguf-cpu-benchmark-design.md](../specs/2026-12-13-gguf-cpu-benchmark-design.md)

## Global Constraints

- Ứng viên: `gemma4-e2b_r16_s42` (base `google/gemma-4-E2B-it`, `sentence`) và `qwen1.5b_edits_r16_s42` (base `Qwen/Qwen2.5-1.5B-Instruct`, `edits`). Quant: `Q8_0`, `Q4_K_M`.
- Chỉ dev. Không chạy test.
- Greedy: `temperature=0`, `top_k=1`, `repeat_penalty=1.0`, `repeat_last_n=0`, `presence_penalty=0`, `frequency_penalty=0`, `cache_prompt=False`, `seed=0`.
- `n_predict = infer_llm.max_new_tokens(<số subword HF của câu gốc>, format)` (cùng ngân sách với hàng HF).
- Prompt = `tokenizer.apply_chat_template(build_conversation(original, [], fmt), tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)` rồi `tokenizer(text, add_special_tokens=False).input_ids` — gửi token id, không gửi chuỗi.
- Benchmark: 100 id trong `results/edits_benchmark/latency_t4.json["ids"]`, 3 warm-up (3 id đầu), CPU only, `threads=2`, `-c 2048`, một slot.
- Luật: đủ điều kiện ⇔ `err ≥ hf_err − 0.010` và `median_s ≤ 3.0`; mỗi model lấy quant nhỏ nhất đủ điều kiện (`Q4_K_M` trước `Q8_0`); giữa hai model lấy ERR cao hơn, chênh `< 0.010` thì lấy `median_s` nhỏ hơn; không có thì `choice = None`.
- Kết quả dưới `results/gguf/` (thư mục lồng, để `vlnorm.summary` — glob `results/*/dev_metrics.json` — không lẫn hàng GGUF vào bảng chính).
- Comment/docstring tiếng Việt.

## Review Focus

1. Gemma: chuỗi template đã có `<bos>`; gửi token id thì llama-server không thêm BOS thứ hai → test tích hợp so `/tokenize` của server với id HF và kiểm tra id đầu không lặp BOS.
2. Model không dừng ở cuối lượt (token kết thúc lượt không được GGUF coi là EOG) → output chứa thẻ chat / chạm trần → `score` ghi `n_hit_limit`, `n_marker_leak` vào config; notebook dừng nếu > 1%.
3. Bản CUDA chạy với `-ngl 0` vẫn đẩy prompt lớn lên GPU → bench dùng binary build CPU riêng và `CUDA_VISIBLE_DEVICES=""`.
4. Prefix cache làm prefill nhanh giả → `cache_prompt=False` (test payload).
5. Câu rỗng / output rỗng → `postprocess` đã fallback về câu gốc; `score` ghi `n_empty`.

---

### Task 1: Prompt, payload, đọc response (`vlnorm.gguf`, phần thuần)

**Files:**
- Create: `src/vlnorm/gguf.py`
- Test: `tests/test_gguf.py`

**Interfaces:**
- Consumes: `infer_llm.build_conversation`, `infer_llm.max_new_tokens`, `prompts.CHAT_TEMPLATE_KWARGS`.
- Produces:
  - `GREEDY_PAYLOAD: dict` (các giá trị greedy ở Global Constraints)
  - `MARKERS: tuple[str, ...] = ("<|im_start|>", "<|im_end|>", "<start_of_turn>", "<end_of_turn>", "<turn|>", "<|turn>")`
  - `prompt_ids(tokenizer, original: str, output_format: str) -> list[int]`
  - `n_predict(tokenizer, original: str, output_format: str) -> int`
  - `completion_payload(ids: list[int], n_predict: int) -> dict` → `{"prompt": ids, "n_predict": n_predict, **GREEDY_PAYLOAD}`
  - `@dataclass Completion: text: str; stop_type: str; prompt_n: int; prompt_ms: float; predicted_n: int; predicted_ms: float; wall_s: float`
  - `parse_completion(resp: dict, wall_s: float) -> Completion` (text = `resp["content"].strip()`, các số lấy từ `resp["timings"]`)

- [ ] **Step 1: Viết test (thất bại)** trong `tests/test_gguf.py`, dùng tokenizer `Qwen/Qwen2.5-1.5B-Instruct` qua `hf_utils.load_tokenizer` (đã cache local):
  - `test_prompt_ids_match_hf_generation_path`: `prompt_ids(tok, "z anh mua dthoai", "edits") == tok(tok.apply_chat_template(build_conversation("z anh mua dthoai", [], "edits"), tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS), add_special_tokens=False).input_ids`
  - `test_n_predict_matches_hf_budget`: với `s = "z anh mua dthoai"`, `k = len(tok(s, add_special_tokens=False).input_ids)`: `n_predict(tok, s, "sentence") == 2*k + 16` và `n_predict(tok, s, "edits") == 3*k + 16`
  - `test_payload_is_greedy_and_uncached`: `p = completion_payload([1, 2, 3], 40)`; assert `p["prompt"] == [1, 2, 3]`, `p["n_predict"] == 40`, `p["temperature"] == 0`, `p["top_k"] == 1`, `p["repeat_penalty"] == 1.0`, `p["repeat_last_n"] == 0`, `p["cache_prompt"] is False`
  - `test_parse_completion`: `resp = {"content": " vậy anh\n", "stop_type": "eos", "timings": {"prompt_n": 80, "prompt_ms": 400.0, "predicted_n": 10, "predicted_ms": 1000.0}}` → `Completion("vậy anh", "eos", 80, 400.0, 10, 1000.0, 1.5)` với `wall_s=1.5`

- [ ] **Step 2:** `pytest tests/test_gguf.py -v` → FAIL (`ModuleNotFoundError: vlnorm.gguf`).
- [ ] **Step 3:** Viết các hàm trên trong `src/vlnorm/gguf.py`. Docstring module giải thích vì sao gửi token id (template giống hệt lúc train, không phụ thuộc template nhúng trong GGUF) và vì sao `repeat_penalty=1.0` (cùng lý do `GREEDY_KWARGS`).
- [ ] **Step 4:** `pytest tests/test_gguf.py -v` → PASS.
- [ ] **Step 5:** Commit `feat: vlnorm.gguf builds llama-server requests from the HF prompt ids (greedy, no prompt cache)`.

### Task 2: Tóm tắt độ trễ và luật quyết định

**Files:**
- Modify: `src/vlnorm/gguf.py`
- Test: `tests/test_gguf.py`

**Interfaces:**
- Consumes: `Completion` (Task 1).
- Produces:
  - `latency_summary(comps: list[Completion]) -> dict` với khóa `n`, `median_s` (`statistics.median` của `wall_s`), `p90_s` (nearest-rank: `sorted[ceil(0.9·n) − 1]`), `median_ttft_s` (trung vị của `(prompt_ms + predicted_ms / max(predicted_n, 1)) / 1000`), `prefill_tok_s` (`Σprompt_n / Σprompt_ms · 1000`), `decode_tok_s` (`Σpredicted_n / Σpredicted_ms · 1000`), `median_prompt_n`, `median_predicted_n`
  - `QUANT_ORDER = ("Q4_K_M", "Q8_0")`
  - `decide(cands: list[dict], max_drop: float = 0.010, max_median_s: float = 3.0) -> dict`; mỗi cand có `model`, `quant`, `err`, `hf_err`, `median_s`; trả về `{"eligible": [...], "per_model": {model: cand}, "choice": cand | None, "rule": <chuỗi mô tả luật>}`

- [ ] **Step 1: Viết test (thất bại):**
  - `test_latency_summary`: 10 `Completion` với `wall_s = 1..10`, `prompt_n=100, prompt_ms=500, predicted_n=10, predicted_ms=1000` → `median_s == 5.5`, `p90_s == 9`, `median_ttft_s == 0.6`, `prefill_tok_s == 200`, `decode_tok_s == 10`
  - `test_decide_smallest_eligible_quant`: model A: Q4 (err 0.78, hf 0.786, 2.0 s), Q8 (0.786, hf 0.786, 2.8 s) → `per_model["A"]["quant"] == "Q4_K_M"`
  - `test_decide_drop_too_large_falls_back_to_q8`: A Q4 err 0.770 (hf 0.786 → giảm 0.016) → loại; Q8 err 0.784 → chọn Q8
  - `test_decide_too_slow_excluded`: A Q4 3.2 s, Q8 4.0 s → A không có trong `per_model`
  - `test_decide_higher_err_wins`: A pick err 0.78 (2.5 s), B pick err 0.73 (1.2 s) → `choice["model"] == "A"`
  - `test_decide_close_err_faster_wins`: A 0.738 (2.5 s), B 0.731 (1.2 s) → `choice["model"] == "B"`
  - `test_decide_none_eligible`: mọi cand 3.5 s → `choice is None`
- [ ] **Step 2:** `pytest tests/test_gguf.py -v` → các test mới FAIL.
- [ ] **Step 3:** Viết `latency_summary`, `QUANT_ORDER`, `decide`.
- [ ] **Step 4:** `pytest tests/test_gguf.py -v` → PASS.
- [ ] **Step 5:** Commit `feat: gguf.decide encodes the pre-registered demo-model rule; latency_summary`.

### Task 3: llama-server, CLI `merge` / `score` / `bench`, test tích hợp thật

**Files:**
- Modify: `src/vlnorm/gguf.py`
- Test: `tests/test_gguf.py` (test đơn vị) và `tests/test_gguf_smoke.py` (`@pytest.mark.slow`)

**Interfaces:**
- Consumes: Task 1–2; `hf_utils.load_causal_lm`, `hf_utils.load_tokenizer`, `io_utils.write_preds`, `io_utils.save_json`, `evaluate.evaluate_file`, `prompts.postprocess`, `data.load_split`.
- Produces:
  - `server_cmd(binary: Path, gguf: Path, threads: int, n_gpu_layers: int, port: int, ctx: int = 2048) -> list[str]` → `[binary, "-m", gguf, "-c", ctx, "-np", "1", "-t", threads, "-tb", threads, "-ngl", n_gpu_layers, "--host", "127.0.0.1", "--port", port]` (tất cả `str`)
  - `class LlamaServer` (context manager): `__init__(binary, gguf, threads, n_gpu_layers, port, env: dict | None = None, log: Path | None = None)`; `__enter__` khởi động tiến trình, chờ `GET /health` trả 200 (timeout 600 s, lỗi kèm đuôi log nếu tiến trình chết); `complete(ids, n_predict) -> Completion` (đo `wall_s` bằng `perf_counter` quanh POST `/completion`); `tokenize(text: str) -> list[int]` (POST `/tokenize` với `{"content": text, "add_special": False, "parse_special": True}`); `peak_rss_mb() -> float` (đọc `VmHWM` trong `/proc/<pid>/status`); `__exit__` terminate + wait.
  - `merge_adapter(base: str, adapter: Path, out: Path) -> None`: nạp base bằng `load_causal_lm(base, load_in_4bit=False)` ở bf16 trên CPU, `PeftModel.from_pretrained(...).merge_and_unload()`, `save_pretrained(out)` + tokenizer; rồi chép mọi file không phải trọng số (`*.json`, `*.jinja`, `*.model`, `*.txt`) của snapshot base mà `out` còn thiếu (converter cần các file processor/template của Gemma 4).
  - CLI `python -m vlnorm.gguf merge --base B --adapter A --out DIR`
  - CLI `python -m vlnorm.gguf score --gguf F --base B --format {sentence,edits} --split dev --out DIR --server_bin BIN [--n_gpu_layers 99] [--threads N] [--port 8080] [--max_eval N]` → `DIR/dev.jsonl` (`write_preds`, raw + pred qua `postprocess`), `DIR/config.json` (args, `gguf_sha256`, `gguf_mb`, `llama_cpp` (đọc từ `--llama_tag`), `seconds_per_sentence`, `n_hit_limit` (`stop_type == "limit"`), `n_marker_leak` (raw chứa `MARKERS`), `n_empty`, `tokenize_mismatch` (số câu trong 20 câu đầu mà `server.tokenize(chuỗi template)` ≠ `prompt_ids`)), và `DIR/dev_metrics.json` qua `evaluate_file` khi không có `--max_eval`.
  - CLI `python -m vlnorm.gguf bench --gguf F --base B --format F --server_bin BIN_CPU --threads 2 --ids_from results/edits_benchmark/latency_t4.json --warmup 3 --out FILE.json` → chạy với `env={"CUDA_VISIBLE_DEVICES": ""}`, `n_gpu_layers=0`; ghi `{"gguf", "gguf_mb", "threads", "cpu" (dòng "model name" trong /proc/cpuinfo), "load_s", "peak_rss_mb", **latency_summary, "per_sentence": [{id, wall_s, prompt_n, prompt_ms, predicted_n, predicted_ms}]}`.

- [ ] **Step 1: Test đơn vị (thất bại):** `test_server_cmd` — `server_cmd(Path("/b/llama-server"), Path("m.gguf"), 2, 0, 8081)` bằng đúng list ở Interfaces.
- [ ] **Step 2: Test tích hợp `tests/test_gguf_smoke.py` (slow)**: skip nếu không có env `LLAMA_CPP_DIR` (thư mục llama.cpp đã build CPU). Fixture module-scope: tạo LoRA ngẫu nhiên nhỏ (`LoraConfig(r=4, init_lora_weights=False, target_modules="all-linear")`) trên `Qwen/Qwen2.5-0.5B-Instruct`, lưu vào `tmp_path`, `merge_adapter` → `convert_hf_to_gguf.py --outtype bf16` → `llama-quantize ... Q8_0`. Các test:
  - `test_merge_equals_peft_logits`: logits của model đã gộp và của `PeftModel` trên một prompt: `torch.allclose(atol=1e-2)` (bf16).
  - `test_server_tokenize_matches_hf`: với 5 câu dev, `server.tokenize(template_text) == prompt_ids(...)` và `ids[0] != ids[1]` (không lặp BOS).
  - `test_score_cli_end_to_end`: `main(["score", ..., "--max_eval", "5", "--n_gpu_layers", "0"])` → `dev.jsonl` có 5 bản ghi; config có `n_marker_leak == 0`.
  - `test_bench_cli`: `bench` trên 5 id (file ids tạm) với `--warmup 1` → JSON có `median_s > 0`, `peak_rss_mb > 0`, `len(per_sentence) == 5`.
- [ ] **Step 3:** `pytest tests/test_gguf.py -v` → `test_server_cmd` FAIL.
- [ ] **Step 4:** Viết `server_cmd`, `LlamaServer`, `merge_adapter`, `main` (argparse subcommands).
- [ ] **Step 5:** `pytest` → PASS (fast suite, không hồi quy).
- [ ] **Step 6:** Build llama.cpp CPU local: `git clone --depth 1 -b b10999 https://github.com/ggml-org/llama.cpp ~/llama.cpp && cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF && cmake --build ~/llama.cpp/build -j 8 --target llama-server llama-quantize`; `pip install --no-deps -e ~/llama.cpp/gguf-py` (vào venv). Rồi `LLAMA_CPP_DIR=~/llama.cpp pytest -m slow tests/test_gguf_smoke.py -v` → PASS.
- [ ] **Step 7:** Commit `feat: gguf merge/score/bench CLI over llama-server; slow end-to-end test with Qwen2.5-0.5B`.

### Task 4: Notebook `kaggle_gguf.ipynb` + tài liệu

**Files:**
- Create: `notebooks/kaggle_gguf.ipynb` (sinh bằng script trong scratchpad, như các notebook trước)
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: CLI ở Task 3; `gguf.decide`, `gguf.latency_summary`; `metrics.paired_bootstrap`; `jobs.run_jobs`.
- Produces: `results/gguf/<run>_<quant>/{dev.jsonl,dev_metrics.json,config.json}`, `results/gguf/latency_cpu/<run>_<quant>.json`, `results/gguf/decision.json`; file GGUF đã lượng tử trong `/kaggle/working/gguf/`.

Các ô (theo khuôn `kaggle_edits.ipynb`: markdown đầu ghi Settings GPU T4 x2, Internet On, input = dataset adapter của `gemma4-e2b_r16_s42` và `qwen1.5b_edits_r16_s42`):
1. Clone repo, `pip install -e . -c constraints-kaggle.txt`; assert `src/vlnorm/gguf.py` tồn tại.
2. Build llama.cpp tag `b10999` hai lần: `build-cuda` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`) và `build-cpu` (`-DGGML_CUDA=OFF`), cả hai `-DLLAMA_CURL=OFF`, target `llama-server llama-quantize`; `pip install --no-deps -e llama.cpp/gguf-py`; assert chuỗi `gemma4` có trong `convert_hf_to_gguf.py`. Nếu build CUDA lỗi: in cảnh báo, chấm dev bằng `build-cpu` với `--threads $(nproc)` và `--n_gpu_layers 0`.
3. Tìm adapter (giải nén zip vào `/kaggle/working/adapters_in`, glob `adapter_config.json` có thư mục cha tên `adapter`, như ô 7 của `kaggle_edits`); assert có đủ hai ứng viên.
4. Với từng ứng viên, tuần tự (RAM): `merge` → `/tmp/gguf_work/<run>/merged`, `convert_hf_to_gguf.py --outtype bf16`, `llama-quantize` ra `Q8_0` và `Q4_K_M` vào `/kaggle/working/gguf/<run>_<quant>.gguf`, xóa `merged` và file bf16. Bỏ qua nếu cả hai file quant đã có.
5. Chấm dev: 4 `Job` `python -m vlnorm.gguf score ... --server_bin build-cuda/bin/llama-server --n_gpu_layers 99 --port 8080+i --llama_tag b10999`, `done_marker = results/gguf/<run>_<quant>/dev_metrics.json`, `run_jobs(jobs, N_GPUS)`.
6. Sức khỏe: bảng `n_hit_limit`, `n_marker_leak`, `n_empty`, `tokenize_mismatch`; `assert` mỗi số ≤ 1% của 1051 (tokenize_mismatch phải = 0).
7. Đo CPU: tuần tự (không job nào khác chạy), 4 lần `bench --server_bin build-cpu/bin/llama-server --threads 2`.
8. Phân tích: bảng (run, quant, MB, ERR, ΔERR vs HF s42 + CI paired bootstrap so với `results/<run>/dev.jsonl`, median / p90 / TTFT / decode tok/s, RSS); `decide(...)` với `hf_err` từ `results/<run>/dev_metrics.json` → `results/gguf/decision.json`; in lựa chọn.
9. `zip -qr /kaggle/working/results_gguf.zip results/gguf logs`.

- [ ] **Step 1:** Viết script sinh notebook trong scratchpad, sinh `notebooks/kaggle_gguf.ipynb`.
- [ ] **Step 2:** Kiểm tra: `python -c "import json; json.load(open('notebooks/kaggle_gguf.ipynb'))"` và chạy thử ô 8 cục bộ với dữ liệu giả (4 thư mục `results/gguf/...` copy từ hàng HF + 4 file latency giả trong scratchpad) → in bảng và quyết định, không lỗi.
- [ ] **Step 3:** CLAUDE.md: thêm gạch đầu dòng về `vlnorm.gguf` (gửi token id HF, greedy `repeat_penalty=1.0`, `cache_prompt=False`, `results/gguf/` lồng để tách khỏi summary, binary CPU riêng cho bench) và `notebooks/kaggle_gguf.ipynb`.
- [ ] **Step 4:** `pytest` → PASS.
- [ ] **Step 5:** Commit `feat: kaggle_gguf converts the two demo candidates to GGUF, re-scores dev and benchmarks 2-thread CPU latency`.

Sau đó người dùng `git push` và chạy notebook trên Kaggle; kết quả được phân tích và commit ở lượt sau (ngoài kế hoạch này).
