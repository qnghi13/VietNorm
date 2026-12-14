# VietNorm demo on a Gradio ZeroGPU Space — design

Supersedes the hosting part of `2026-12-14-hf-space-demo-design.md`. The page design (flip tiles, neon grid, VI/EN,
VI default) and the privacy rule (never log input text) are unchanged.

## Why

Creating the Docker Space failed with HTTP 402: Hugging Face now requires PRO for Docker and Gradio Spaces on the free
CPU tier. Static Spaces and Gradio Spaces on **ZeroGPU** stay free (2 ZeroGPU Spaces per free account). The demo must
cost nothing, so it moves to a Gradio Space on ZeroGPU: `qnghi13/VietNorm`.

Measured with a throwaway Space (2026-12-14/15):

- The scored configuration runs on ZeroGPU: Gemma-4-E2B-it in 4-bit NF4 (double quant, fp16 compute) plus the LoRA
  adapter `gemma4-e2b_r16_s42`, batch 1, greedy. This is the row with dev ERR **0.786**. Outputs were correct.
- Time per sentence: 3.5–12 s in total, of which 1.5–5.7 s is generation and the rest is waiting for ZeroGPU to
  attach a GPU.
- Quota is checked against the **requested** duration times a GPU-size factor (20 s requested → 30 s charged), so the
  request is computed from the sentence: `4 s + 0.03 s × characters` (sentence of 170 characters: 9 s requested,
  5.7 s used).
- Logged-in free accounts ran 10+ sentences. Anonymous visitors hit a **runs limit** after a few calls
  ("You have exceeded your ZeroGPU runs limit"); the exact number is not known.
- A custom page inside `gr.HTML` that calls Python through a **Gradio event** (`trigger('submit')`) carries the
  visitor's `X-IP-Token`, so quota is per visitor. Calls through `server_functions` (`/component_server`) do not get
  that header and would draw on one quota shared by the whole Space; they are not used.

## Goals

- Recruiters can type their own sentence and see the real model correct it, at no cost to anyone.
- Examples never spend GPU runs: they show stored outputs of the same model and configuration.
- When GPU runs are used up, the page says so in plain words and the examples still work. No red Gradio error box.

## Non-goals

- No new model, configuration or training. No bf16 variant (its dev ERR was never measured).
- The FastAPI + llama.cpp Docker path is kept working (for PRO accounts and local runs), not extended.

## Approaches considered

1. **Gradio + ZeroGPU with the custom page in `gr.HTML`** — chosen. Free, live input, the scored 0.786 config.
2. Static Space with stored outputs only — free and instant, but no typed input. Kept as the fallback inside (1).
3. HF PRO for the Docker Space — about 9 USD a month; rejected because the demo must be free.

## Design

**Two backends, one page.** `demo/static` serves both the ZeroGPU Space (`backend: "zerogpu"`) and the Docker app
(`backend: "cpu"`). `app.js` exposes `startVietNorm(options)`, where `options` holds the i18n strings, `data.json`,
the backend name and a `normalize(text)` transport that resolves to `{result}` or `{error}`. The Docker page starts it
itself with a `fetch` transport (`/api/normalize`, `/api/health`). The Gradio app injects the same `app.js` into
`gr.HTML(js_on_load=…)` and starts it with a Gradio-event transport.

**Gradio event protocol.** The page sets `props.value` to `{"id": n, "text": "…"}` and calls `trigger('submit')`;
Python returns `{"id": n, "result": {…}}` or `{"id": n, "error": code}` with code `empty`, `too_long`, `quota` or
`model_error`; the page matches responses by `id` and ignores stale ones.

**Result shape** (both backends, live or stored): `original`, `normalized`, `tokens` (`src`, `out`, `changed`, from
`demo_app.display_tokens`), `n_changed`, `seconds` (null when stored). Stored results add `gold` and `correct`.

**Examples and samples** (`data.json`, generated from `results/`): four example chips correct for both the 4-bit HF
row and the GGUF row; 100 dev sentences (seed 0, at least one gold edit, ≤ 300 characters) with the HF row's output
and the gold answer, for a "random dev sentence" button on the ZeroGPU page. On `zerogpu` the chips and the random
button show stored results; on `cpu` the chips run live, as before.

**Stats** come from `data.json` per backend, so the page never shows a number measured on another configuration:
`zerogpu` shows ERR 0.786 vs BARTpho 0.61, the share of dev sentences fixed exactly (725/1050), and the model
(Gemma-4-E2B + LoRA r16, 4-bit). `cpu` keeps the GGUF numbers.

**Messages:** while a typed sentence runs, "running on a GPU, usually 5–10 s"; on `quota`, "free GPU runs are used up
for today — log in to Hugging Face for more; the examples still work".

**Space contents:** `app.py` (calls `vlnorm.space_app.main`), `requirements.txt` (HF stack pinned to the local
versions), README with `sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`, the static page and the
`vlnorm` modules it imports. Built by `python -m vlnorm.demo_bundle --target zerogpu`. The adapter is read from
`qnghi13/vilexnorm-gemma4-e2b-gguf/adapter/` (loaded on CPU at start-up, as ZeroGPU has no GPU then); the model card
documents it.

## Left to the builder

Gradio CSS needed to hide Gradio's own chrome, the exact wording of the new strings, which dev sentence replaces
example 264 (wrong on the 4-bit HF row), file layout under `demo/`.
