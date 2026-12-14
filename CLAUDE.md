# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`vlnorm`: Vietnamese social-media lexical normalization (`z anh mua dthoai` → `vậy anh mua điện thoại`) on the ViLexNorm dataset (EACL 2024), comparing seq2seq baselines (BARTpho, ViT5) with small LLMs fine-tuned via QLoRA. It is a learning/portfolio project; the user communicates in Vietnamese, and code comments/docstrings are in Vietnamese.

- Master plan (phases A → B → C): `PLAN-vilexnorm.md`
- Detailed task plan for phase A (Tasks 0–12, interfaces, expected values): `docs/superpowers/plans/2026-12-03-vilexnorm-phase-a.md`

## Commands

```bash
source .venv/bin/activate                       # venv already set up; deps: pip install -e ".[dev]"
python -c "from vlnorm.data import download_data; download_data()"   # data → data/raw/ (gitignored)

pytest                                          # fast suite; `data` tests auto-skip if data missing
pytest tests/test_metrics.py::test_negative_err -v   # single test
pytest -m slow                                  # smoke tests that really train/generate (downloads models, needs GPU)
CUDA_VISIBLE_DEVICES="" pytest -m slow tests/test_train_seq2seq_smoke.py   # tiny-model smoke on CPU

python -m vlnorm.evaluate --split dev --pred results/<run>/dev.jsonl
python -m vlnorm.summary                        # rebuild results/summary.md from results/*/{dev,test}_metrics.json
python -m vlnorm.rescore results/<run> ...      # re-apply postprocess to saved `raw` and re-score (no regeneration)
python -m vlnorm.error_report --split dev       # error analysis → results/error_analysis/<split>_report.{md,json}
python -m vlnorm.sample_errors --split dev --pred results/<run>/dev.jsonl --n 100 --seed 0 --out <csv>   # sentences to hand-label
```

Training/inference entry points (`python -m vlnorm.<module> --help` for all flags): `train_seq2seq`, `infer_llm` (zero/few-shot, or `--adapter` for a LoRA), `train_lora`, `lai` (leave-as-is baseline). `infer_llm --split test` writes `test_config.json` (the dev run's `config.json` in the same run dir is kept); QLoRA test runs use `notebooks/kaggle_llm_test.ipynb` with adapters uploaded as a Kaggle Dataset. `train_lora --save_steps N` checkpoints and auto-resumes from `<out>/checkpoints/` when re-run (checkpoints deleted after training unless `--keep_ckpt`); `notebooks/colab_llm.ipynb` (1 GPU) uses this with everything stored on Google Drive so a disconnected session can just be re-run. Typical run names: `results/<model>_s<seed>` — `summary` groups runs by stripping the `_s<seed>` suffix and reports mean ± std.

There is no linter configured.

## Architecture

Every model, whatever its kind, ends in the same contract: **a predictions JSONL per split** (`{"id", "pred", "raw"}`, ids `0..n-1` in split order, via `io_utils.write_preds`) scored by **one evaluator** (`evaluate.evaluate_file` → `metrics.score`). Keep it that way — comparability across BARTpho / ViT5 / LLM rows depends on it. `raw` keeps the unprocessed model output so `postprocess` changes can be re-scored without regenerating (`vlnorm.rescore`). Seq2seq outputs go through the same `prompts.postprocess` as LLM outputs (fallback to the original on empty/abnormal-length output, e.g. ViT5 repetition loops). `load_split` returns NFC text (a few rows are NFD, and ViT5's tokenizer drops combining tone marks).

Scoring pipeline (`align.py` → `metrics.py`):
- `tokenize` = Unicode **NFC** + whitespace split (syllable level, case-sensitive, punctuation stays attached).
- `token_outputs(original, target)` maps every *original* token to the string it becomes (difflib opcodes): 1-n puts the whole span on one token, n-1 gives the first token the span and `""` to the rest, insertions attach to the previous token. Both gold and prediction are aligned against the original, so a prediction that adds/drops words is still scorable.
- `ERR = (acc − acc_LAI) / (1 − acc_LAI)`; leave-as-is accuracy is 0.8435 (dev) / 0.8377 (test) — a sanity check if metric code changes. The paper's reference is BARTpho-syllable ERR 0.5774 on test; the paper released no eval script, so only numbers from this repo's evaluator are comparable to each other.

Prompting (`prompts.py`): the user turn is always `Từ điển: <glossary or (không có)>\nCâu: <sentence>` — the glossary slot is empty in phase A but reserved for phases B/C (domain glossaries injected at inference), so don't remove it. The "edits" output format uses `EDIT_SEP = " | "` because `;` occurs in the data (emoticons like `;))))`).

HF specifics (`hf_utils.py`) — non-obvious and load-bearing:
- `GREEDY_KWARGS` must be passed to every `generate` call: Qwen2.5-Instruct ships `repetition_penalty=1.1` in its generation config, which penalizes copying input tokens (normalization copies ~84% of tokens). Results before commit `610fbed` were affected.
- `load_tokenizer` works around ViT5 under transformers 5.x (its `tokenizer.json` is BPE while `T5Tokenizer` now builds Unigram).
- `compute_dtype()` picks bf16 only with native support (`is_bf16_supported(including_emulation=False)`), else fp16. The default `including_emulation=True` returns True on Kaggle's T4, which made TRL's training kernel crash. Seq2seq training keeps T5-family models in fp32.

`train_lora.py` feeds TRL a **prompt-completion** dataset with `completion_only_loss=True` (Qwen's chat template lacks the `{% generation %}` markers that `assistant_only_loss` needs); `train_log.json` records `loss_token_fraction` and `first_example_target` to verify the mask.

Newer model families (Qwen3.5, Gemma 4) are multimodal checkpoints; supporting them shaped three load-bearing choices:
- LoRA targets `all-linear` minus `exclude_modules=".*(vision|audio).*"` (`train_lora.lora_config`). On Qwen2.5 this selects exactly the old q,k,v,o,gate,up,down set (same trainable-param count), on Qwen3.5 it also covers the linear-attention projections (18/24 layers), on Gemma 4 it skips the vision/audio towers that `AutoModelForCausalLM` loads (Gemma4ForCausalLM cannot load the `model.language_model.*` checkpoint keys).
- `train_lora.prepare_kbit` wraps peft's `prepare_model_for_kbit_training` but keeps the big frozen tables (every `nn.Embedding` and `lm_head`) in fp16/bf16: in fp32 they OOM'd on a real T4 (Gemma 4 per-layer embeddings ~9–10 GiB; Qwen3.5-9B embedding and lm_head ~3.8 GiB each). A forward hook casts the input-embedding output to fp32, so the computation is bit-identical to peft's under autocast (`test_prepare_same_numbers_as_peft_under_autocast`) and the Qwen2.5 results stay comparable.
- `prompts.CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}` goes to every `apply_chat_template` (inference, and to TRL via a per-example `chat_template_kwargs` column): Qwen3.5 ≥4B templates default to thinking ON (the 9B smoke run produced only "Thinking Process:" text); 0.8B/2B, Gemma 4 and Qwen2.5 render identically with it.
- `infer_llm.chat_generate` regenerates, one at a time (no padding), any output that came back empty from a multi-sentence batch, and records `n_regenerated` in the config: Gemma-4-E2B returns "" for every left-padded row. No earlier run had an empty output, so older results are unaffected.
- `infer_llm.max_new_tokens`: sentence keeps the old budget (2 × source subwords + 16); edits gets 3× because heavily edited sentences produce edit lists longer than the sentence (2× truncated 2 train / 1 dev gold answers). `notebooks/kaggle_edits.ipynb` screens the edits format for the small rows (E2B, Qwen-1.5B, s42) with a pre-registered rule and a controlled batch-1 latency benchmark (`results/edits_benchmark/`).
- `infer_llm.stop_token_ids` stops generation at generation_config eos ∪ tokenizer eos: Qwen3.5 has no generation_config.json and its config eos is `<|endoftext|>`, while chat turns end with `<|im_end|>`.
- `vlnorm.gguf` (CLI `merge` / `score` / `bench`) runs GGUF models through `llama-server` for the CPU demo: prompts are sent as **HF token ids** (chat template + `CHAT_TEMPLATE_KWARGS`, identical to training) rather than letting llama.cpp apply its embedded template; greedy with `repeat_penalty=1.0` (llama.cpp defaults to 1.1 — same trap as `GREEDY_KWARGS`) and `cache_prompt=False`, `-cram 0` so latency includes full prefill. `score` writes `n_hit_limit`, `n_special_leak` (special token before the final stop token, checked on returned token ids because the server does not render control tokens in `content`), `detokenize_mismatch` (hard check: HF ids must decode to the exact prompt) and `tokenize_mismatch` (informational) to the config, with the format under `output_format` so `vlnorm.rescore` works. Results go to the nested `results/gguf/` so `summary` doesn't mix them into the main table. `bench` must use a CPU-only llama.cpp build (a CUDA build with `-ngl 0` can still offload prefill). `bench --cache_prompt` reuses the KV of the prompt prefix shared by all sentences (system prompt + chat frame), as a real Space would; `prompt_n` vs `prompt_len` per sentence shows the reuse. `notebooks/kaggle_gguf.ipynb` converts the two demo candidates (E2B sentence, Qwen-1.5B edits; s42) to Q8_0/Q4_K_M at llama.cpp `b10999`, re-scores dev, benchmarks 2-thread CPU latency and applies the pre-registered rule (`gguf.decide`: ERR drop ≤ 0.010 vs the HF row and median ≤ 3 s). Run 1 chose nothing (`results/gguf/run1_summary.md`: Qwen edits lost ERR after merging, E2B Q4_K_M median 4.0 s); `notebooks/kaggle_gguf_cache.ipynb` re-measures E2B Q4_K_M with `--cache_prompt` under a rule fixed before that run (also ≥95% identical outputs vs no cache). Kaggle's CUDA build needs `-DGGML_CUDA_NO_VMM=ON` (no `libcuda.so` at build time). Slow end-to-end test: `LLAMA_CPP_DIR=~/llama.cpp pytest -m slow tests/test_gguf_smoke.py` (local CPU build at `~/llama.cpp`, `gguf-py` installed with `pip install --no-deps -e ~/llama.cpp/gguf-py`).
`notebooks/kaggle_smoke_new_models.ipynb` checks new models on a real T4 (fp16 overflow, linear-attention kernels, VRAM, clean outputs) before full runs. `notebooks/kaggle_llm_new_models.ipynb` runs the 1-seed dev screening (Qwen3.5-9B, Gemma-4-E4B, Gemma-4-E2B; same recipe as Qwen2.5); `notebooks/kaggle_llm_new_models_seeds.ipynb` adds seeds 43/44 for the two Gemma 4 rows (one job per model running its seeds in sequence, because each job deletes its model's HF cache when it ends; seeds with an existing `dev_metrics.json` are skipped). Full runs on T4 (1048 steps): Qwen3.5-9B 2.9 h, Gemma-4-E4B 1.9 h, Gemma-4-E2B 1.1 h, Qwen2.5-7B ~2.0 h. The 20-step smoke runs overestimated Qwen3.5 ~3× (warm-up of the linear-attention kernels dominates short runs), so don't extrapolate full-run time from smoke sec/step. The release demo targets free HF Spaces CPU, so a small (≤2B) model row is kept alongside the best-accuracy row.

Synthetic training data (`augment.py`, CLI `python -m vlnorm.make_synthetic`; design in `docs/superpowers/specs/2026-12-10-deformation-augmentation-design.md`): each train sentence yields one pair whose `original` gets extra noise only on tokens gold leaves unchanged, and whose `normalized` is the train sentence's own (so the target is always right). Noise kinds: train variant lexicon, syllable-level deformation rules (onset/coda/rhyme/hat/tone, e.g. `x→s`, `iê→i`), tone, strip, elongate, split. A rule is used only if it explains ≥3 real 1-1 edits in train (`results/augment/rule_coverage.md`); weights ∝ √matches. Everything is built from train only — never pass dev/test. Compare with/without synthetic data at the same step budget: `train_lora --extra_train <jsonl> --max_steps 1048` (the baseline's 2 epochs); `notebooks/kaggle_augment.ipynb` runs this for Gemma-4-E2B and compares runs with `metrics.paired_bootstrap`. Run 1 (`gemma4-e2b_aug*_r16_s42`) left ERR flat: recall up, over-correction 90→~127. v2 options (both off by default, so old data regenerates byte-identical): `--collision_max_edit_rate 0.3` never deforms into a form train keeps ≥70% of the time (`thì→thi`; `augment.kept_forms`), `--max_noisy_tokens 1` caps added noise per sentence (edit density 31% → 24%, vs 16% in real train). Outcome: v2a over 3 seeds 0.7915 ± 0.0035 vs baseline 0.7903 ± 0.0094 — fewer errors on unseen tokens and higher recall, offset by more over-correction; by the pre-registered rule augmentation is **not** used, and the final E2B row is plain r16.

## Compute and experiment workflow

- Local GPU is an RTX 3050 Laptop with **4 GB VRAM**: only ≤1.5B models in 4-bit and smoke tests run locally. BARTpho/ViT5 full fine-tuning and 3B–8B models run on **Kaggle (2×T4)** via `notebooks/kaggle_*.ipynb`, which clone the GitHub repo, install with `-c constraints-kaggle.txt` (pins the HF stack to local versions; Kaggle's own torch is kept), and use `vlnorm.jobs.run_jobs` to run **one job per GPU** (not DataParallel, so the effective batch size matches the configured one). Jobs with an existing `done_marker` are skipped, so notebooks can be re-run after interruption.
- `results/` is committed (predictions, metrics, configs); `outputs/` (checkpoints, adapters) and `data/` are not. `train_seq2seq` deletes its checkpoints after writing predictions unless `--keep_ckpt`.
- Experimental rules from the plan: select configurations on **dev only**; run test once per final configuration; seeds 42/43/44 for reported rows. Error analysis that informs next steps (hand-labeled samples) is done on dev for the same reason; test numbers are only for the write-up.
- Dataset and any model trained on it are **CC BY-NC-SA 4.0** (non-commercial); code is MIT.
