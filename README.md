# VietNorm: Vietnamese social-media text normalization with small LLMs + QLoRA

[Tiếng Việt](README.vi.md) · **English**

[![tests](https://github.com/qnghi13/VietNorm/actions/workflows/tests.yml/badge.svg)](https://github.com/qnghi13/VietNorm/actions/workflows/tests.yml)
[![demo](https://img.shields.io/badge/🤗%20demo-VietNorm-yellow)](https://huggingface.co/spaces/qnghi13/VietNorm)
[![model](https://img.shields.io/badge/🤗%20model-Gemma--4--E2B%20LoRA%20%2B%20GGUF-blue)](https://huggingface.co/qnghi13/vilexnorm-gemma4-e2b-gguf)

This project normalizes Vietnamese social-media comments (teencode, abbreviations, missing diacritics, dialect words)
into standard Vietnamese:

```
z anh mua dthoai mới cho em nha   →   vậy anh mua điện thoại mới cho em nha
("so buy me a new phone, okay?")
```

It compares seq2seq baselines (BARTpho, ViT5) with small LLMs (Qwen2.5, Qwen3.5, Gemma 4) fine-tuned with QLoRA on
[ViLexNorm (EACL 2024)](https://aclanthology.org/2024.eacl-long.85). Every model is scored by one open evaluator. The
smallest model that is good enough is deployed as a free demo.

**Demo:** [huggingface.co/spaces/qnghi13/VietNorm](https://huggingface.co/spaces/qnghi13/VietNorm), with two modes:
Social media and Business (shop-analytics questions, see [Phase B](#phase-b-shop-analytics-questions)).

## Main results

- **Gemma-4-E4B + QLoRA reaches ERR 0.843 ± 0.002 on test** (3 seeds). BARTpho-syllable, the paper's best model,
  reaches 0.643 ± 0.014 when reproduced and scored with the same evaluator.
- **A small model matches a 7B one:** Gemma-4-E2B (~2B effective parameters) scores 0.809, on par with Qwen2.5-7B
  (0.811). It is the model behind the demo (in its phase B version, ViLexNorm test 0.808).
- **Without fine-tuning, LLMs are worse than leaving the text unchanged:** Qwen2.5-7B scores ERR −0.27 zero-shot and
  0.19 five-shot on dev. After QLoRA (2 epochs, ~2 hours on one T4) it reaches 0.78.

![Test ERR by model](results/test_err_en.png)

| model (test, 3 seeds) | training | ERR | precision | recall |
|---|---|---|---|---|
| Gemma-4-E4B-it | QLoRA 4-bit, r=16 | **0.8435 ± 0.0018** | 0.899 | 0.873 |
| Qwen2.5-7B-Instruct | QLoRA 4-bit, r=16 | 0.8108 ± 0.0033 | 0.873 | 0.838 |
| Gemma-4-E2B-it (demo) | QLoRA 4-bit, r=16 | 0.8091 ± 0.0022 | 0.872 | 0.842 |
| Qwen2.5-1.5B-Instruct | QLoRA 4-bit, r=16 | 0.7492 ± 0.0078 | 0.835 | 0.781 |
| ViT5-base | full fine-tuning | 0.6833 ± 0.0119 | 0.790 | 0.759 |
| BARTpho-syllable | full fine-tuning | 0.6429 ± 0.0145 | 0.767 | 0.743 |
| leave-as-is (LAI) | — | 0 | — | — |

The full table (dev, zero/few-shot and ablations) is in [results/summary.md](results/summary.md). Every prediction,
metric and config is committed under [results/](results/).

**Metric.** ERR = (Acc − Acc_LAI) / (1 − Acc_LAI), at syllable level, after Unicode NFC normalization, case-sensitive.
Leaving the text unchanged (LAI) already gets 84.35% of tokens right on dev and 83.77% on test, so ERR measures only
the part that needs fixing: 0 means no better than doing nothing, 1 means perfect. The paper did not release its
scoring script (it reports 0.5774 for BARTpho), so only numbers from this repo's evaluator are comparable with each
other.

**Protocol.** Configurations are selected on dev only. Each final configuration is run on test exactly once, and results
are reported as mean ± std over seeds 42/43/44. Pairs of configurations are compared with a paired bootstrap
([metrics.paired_bootstrap](src/vlnorm/metrics.py)). Decision thresholds (whether to keep a change) are written down
before the run.

## Phase B: shop-analytics questions

Shop owners ask a data-analysis assistant in abbreviated, diacritic-free Vietnamese, and business abbreviations are
ambiguous: is `dt` *doanh thu* ("revenue"), *điện thoại* ("phone") or *diện tích* ("area")? The phase A model never saw
this kind of text. Example (made up):

```
dt thang nay cua shop tang bn %   →   doanh thu tháng này của shop tăng bao nhiêu %
("how many % did the shop's revenue grow this month")
```

**Data.** Questions come from the public question set of a DA-agent competition (not republished here), split by shop:
100 dev and **625 test** questions labeled by hand following the [labeling guidelines](docs/annotation-guidelines.md).
Leaving the test questions unchanged gets only 72% of tokens right (ViLexNorm: 84%), so they are noisier than social-media
comments. The glossary [domains/ban_hang.yaml](domains/ban_hang.yaml) (54 abbreviations, 30 of them ambiguous) is built
from the dev shops only, and only the entries that occur in a sentence go into the prompt's `Từ điển:` (glossary) slot.

**Configurations** (Gemma-4-E2B, chosen on dev with a decision rule written down in advance, then run once on test):

| configuration (test, 3 seeds) | ERR | precision | recall | ambiguous abbreviations right |
|---|---|---|---|---|
| 1. phase A adapter, no glossary | 0.636 ± 0.011 | 0.777 | 0.652 | 39% |
| 2. phase A adapter + glossary in the prompt | 0.704 ± 0.015 | 0.824 | 0.721 | 50% |
| 4. extra synthetic training + glossary (demo) | **0.883 ± 0.008** | 0.895 | 0.913 | 88% |

- **Extra training plus the glossary: +0.179 ERR** over the glossary alone (per seed +0.155 / +0.202 / +0.179, every
  95% CI above 0). Synthetic data ([da_synth.py](src/vlnorm/da_synth.py)): 1,500 ViLexNorm sentences with all diacritics
  stripped, and 270 variants of 45 clean questions picked automatically from the dev shops, abbreviated by reversing
  the glossary, stripped of diacritics or given teencode.
- **The glossary helps on shops it was not built from:** +0.067 ERR (E4B: +0.066).
- **No forgetting of phase A:** ViLexNorm test 0.8075 ± 0.0054 vs 0.8091 ± 0.0022 before the extra training (every
  per-seed CI includes 0). Clean questions changed by mistake did not increase (about 10 of 197).
- Configuration 3 (extra training, no glossary) was not run: configuration 4 had already passed the decision rule on dev.

Details, the decision rule and per-seed results: [phase B design](docs/superpowers/specs/2026-12-15-da-queries-normalization-design.md)
(in Vietnamese); numbers in [results/da/](results/da/).

## What did not help

These matter as much as the results table: each experiment had a decision rule fixed in advance, and negative results
are kept.

- **Synthetic training data** ([augment.py](src/vlnorm/augment.py)). Noise (syllable deformations learned from train,
  stripped diacritics, repeated letters…) was added to tokens that the gold labels leave unchanged. For Gemma-4-E2B,
  dev ERR over 3 seeds was 0.7915 ± 0.0035 with augmentation and 0.7903 ± 0.0094 without. Recall went up and errors on
  unseen tokens went down, but over-correction rose and cancelled the gain, so by the pre-registered rule it is not
  used.
- **Outputting a list of edits** (`k → không | dc → được`) instead of the whole sentence. Gemma-4-E2B dropped from
  0.790 to 0.775 on dev. Qwen-1.5B rose slightly on dev (0.725 → 0.732) but dropped on test.
- **A bigger model is not necessarily better:** Qwen3.5-9B (dev 0.805, 1 seed, 2.9 hours of training) scored below
  Gemma-4-E4B (dev 0.814).

## Error analysis

`python -m vlnorm.error_report --split dev` sorts every wrong token into three kinds: *missed* (needed a fix but was
left unchanged), *over-corrected* (was already correct but got changed) and *wrong fix* (changed, but to the wrong
form). Full report, in Vietnamese: [results/error_analysis/dev_report.md](results/error_analysis/dev_report.md).

| model (dev, seed 42) | wrong tokens | missed | over-corrected | wrong fix |
|---|---|---|---|---|
| Gemma-4-E4B + QLoRA | 408 | 131 | 82 | 195 |
| Gemma-4-E2B + QLoRA | 457 | 146 | 90 | 221 |
| Qwen2.5-7B + QLoRA | 479 | 156 | 92 | 231 |
| Qwen2.5-1.5B + QLoRA | 594 | 222 | 82 | 290 |
| ViT5-base | 715 | 257 | 167 | 291 |
| BARTpho-syllable | 882 | 305 | 261 | 316 |

- LLMs with QLoRA **over-correct much less**: 82 tokens for Gemma-4-E4B against 261 for BARTpho. The seq2seq models
  tend to rewrite words that were already correct.
- Of the best model's missed and wrong-fix errors, 59% are on tokens that train normalizes consistently (one form
  covers ≥ 70% of cases). In other words, the model has not yet learned everything the data already contains. 24% are
  unseen tokens and 18% are ambiguous ones.
- In 100 hand-labeled error sentences from Qwen2.5-7B, the most common causes are deliberately deformed words (23),
  context-dependent ambiguity (22) and **problems with the gold label (16)**. A noticeable share of the remaining
  "errors" is label noise, not model mistakes.

## Deployment

- **ZeroGPU demo** ([space_app.py](src/vlnorm/space_app.py)): Gemma-4-E2B in NF4 + the phase B LoRA on a free Gradio
  ZeroGPU Space, with two modes sharing one adapter: Social media (empty glossary slot) and Business (glossary entries
  that match the sentence; the page lists the entries used). The base model and adapter are pinned to commits and the
  adapter is checked against a sha256. The GPU time
  requested scales with sentence length, and quota or busy errors are shown to the visitor as clear messages.
- **GGUF on CPU** ([gguf.py](src/vlnorm/gguf.py)). The LoRA is merged and quantized to Q4_K_M (3.3 GB) and served with
  `llama-server`, with prompts tokenized by the same HF tokenizer used in training. Dev ERR drops by 0.005 against the
  HF model (the 95% CI includes 0). On a 2-thread CPU, reusing the KV cache of the shared prompt prefix cuts median
  latency from 5.6 s to 2.8 s ([results/gguf/run3_summary.md](results/gguf/run3_summary.md)).

## Setup and reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -c "from vlnorm.data import download_data; download_data()"   # → data/raw/
pytest                                                                 # fast suite; pytest -m slow trains for real
```

Score a prediction file and rebuild the table and chart:

```bash
python -m vlnorm.evaluate --split dev --pred results/gemma4-e2b_r16_s42/dev.jsonl
python -m vlnorm.summary         # → results/summary.md
python -m vlnorm.plot_results    # → results/test_err.png, results/test_err_en.png
```

Train and run models. A 4 GB GPU is enough for models up to 1.5B; larger ones run on Kaggle 2×T4 with
`notebooks/kaggle_*.ipynb`.

```bash
# QLoRA
python -m vlnorm.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --seed 42 --load_in_4bit --out outputs/qwen1.5b_r16_s42
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/qwen1.5b_r16_s42/adapter \
    --split dev --load_in_4bit --out results/qwen1.5b_r16_s42

# Seq2seq (BARTpho / ViT5)
python -m vlnorm.train_seq2seq --model vinai/bartpho-syllable --seed 42 --out results/bartpho_s42

# Zero-shot / few-shot
python -m vlnorm.infer_llm --model Qwen/Qwen2.5-7B-Instruct --split dev --few_shot 5 --load_in_4bit --out results/qwen7b_5shot
```

Every model, seq2seq or LLM, writes the same format (`{"id", "pred", "raw"}` per sentence) and is scored by the same
evaluator. `raw` keeps the model's unprocessed output, so a change to post-processing can be re-scored without
generating again (`python -m vlnorm.rescore`).

## Layout

```
src/vlnorm/   align · metrics · evaluate · summary · plot_results · error_report    scoring, reports
              data · prompts · train_seq2seq · train_lora · infer_llm · augment      data, training, generation
              gguf · serving · space_app · demo_app · demo_bundle                    deployment
tests/        tests per module (CI runs the fast suite; `pytest -m slow` trains for real)
notebooks/    EDA, error analysis, Kaggle notebooks that run the experiments
results/      predictions, metrics and configs of every run
demo/         demo web page, model card, HF Space files
```

Code comments, docstrings and generated reports are in Vietnamese.

## Next

- **End-to-end evaluation:** does normalizing questions first make the DA agent answer more of them correctly?
- **Phase C:** several domains; can a model trained to read the glossary in its prompt normalize a domain it never saw in
  training, given only that domain's glossary?

Plan (in Vietnamese): [PLAN-vilexnorm.md](PLAN-vilexnorm.md).

## License

- Code: MIT.
- The ViLexNorm data and every model trained on it: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  (non-commercial use only).

Dataset paper:

```bibtex
@inproceedings{nguyen-etal-2024-vilexnorm,
    title = "{V}i{L}ex{N}orm: A Lexical Normalization Corpus for {V}ietnamese Social Media Text",
    author = "Nguyen, Thanh-Nhi  and
      Le, Thanh-Phong  and
      Nguyen, Kiet",
    editor = "Graham, Yvette  and
      Purver, Matthew",
    booktitle = "Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = mar,
    year = "2024",
    address = "St. Julian{'}s, Malta",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.eacl-long.85",
    pages = "1421--1437",
}
```
