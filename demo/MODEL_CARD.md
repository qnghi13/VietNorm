---
license: cc-by-nc-sa-4.0
language:
  - vi
base_model: google/gemma-4-E2B-it
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - peft
  - lora
  - lexical-normalization
  - vietnamese
  - social-media
---

# ViLexNorm Gemma-4-E2B (LoRA adapter + GGUF Q4_K_M)

Vietnamese social-media lexical normalization: `z anh mua dthoai k` → `vậy anh mua điện thoại không`.
Gemma-4-E2B-it fine-tuned with QLoRA (r=16, seed 42) on the ViLexNorm train split.

## Files

- `adapter/` — the LoRA adapter (peft). Load `google/gemma-4-E2B-it` in 4-bit NF4 (double quant, fp16 compute) and
  apply it: this is the configuration scored at dev ERR **0.786**, and the one the live demo runs (on ZeroGPU).
- `gemma4-e2b-vilexnorm-Q4_K_M.gguf` — the LoRA merged into the bf16 base, converted and quantized to **Q4_K_M** with
  llama.cpp `b10999`, for CPU inference (dev ERR 0.781).
- `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` — from the base model; prompts must be built with
  this chat template and `enable_thinking=False`, exactly as in training.

- Demo: https://huggingface.co/spaces/HF_USER/VietNorm
- Code, evaluator, all experiments and the model-selection write-up: https://github.com/qnghi13/VietNorm

## Results (ViLexNorm dev, syllable-level ERR, evaluator from the repo above)

| model | dev ERR |
|---|---|
| this GGUF Q4_K_M (scored with llama.cpp on GPU) | **0.781** |
| same adapter, HF transformers 4-bit (seed 42) | 0.786 |
| BARTpho-syllable fine-tuned (mean of 3 seeds) | 0.610 |

ERR = share of errors fixed relative to leaving the text unchanged (0 = do nothing, 1 = perfect). The paper reports no
evaluation script, so only numbers from this repo's evaluator are comparable with each other.

On CPU (2 threads, as on the free Space), 6 of 100 sampled dev sentences come out different from the GPU-scored
outputs (with or without prompt caching), each in a near-tie token; the dev ERR of the exact CPU configuration was not
measured. Median latency on a 2-core Kaggle CPU
with prompt caching: 2.8 s per sentence (p90 5.8 s).

## Usage

The model must see the **same prompt as in training**. Build it with the HF tokenizer and chat template in this repo
(`enable_thinking=False`), send token ids to `llama-server`, greedy decoding, and **no repetition penalty**
(llama.cpp defaults to 1.1, which penalizes copying the input — normalization copies ~84% of tokens):

```python
from transformers import AutoTokenizer
from vlnorm.serving import prompt_ids, n_predict, completion_payload  # github.com/qnghi13/VietNorm

tok = AutoTokenizer.from_pretrained("HF_USER/vilexnorm-gemma4-e2b-gguf")
ids = prompt_ids(tok, "z anh mua dthoai k", "sentence")
payload = completion_payload(ids, n_predict(tok, "z anh mua dthoai k", "sentence"), cache_prompt=True)
# POST payload to http://127.0.0.1:8080/completion
```

```bash
llama-server -m gemma4-e2b-vilexnorm-Q4_K_M.gguf -c 2048 -np 1 -t 2 --swa-full
```

`--swa-full` is needed for prompt caching: Gemma 4 uses sliding-window attention and without it llama-server
re-reads the whole prompt for every sentence.

## Limitations

- One sentence at a time; trained only on informal Vietnamese Facebook-style comments. Other domains (product names,
  technical jargon) were not evaluated and may be over-corrected.
- Errors include over-correcting valid words and missing heavily distorted syllables (error analysis in the repo).
- Non-commercial only (see license).

## License

Trained on ViLexNorm (Nguyen et al., EACL 2024), released under CC BY-NC-SA 4.0; this model is therefore
**CC BY-NC-SA 4.0** (non-commercial, share-alike). Use is also subject to the license of the base model
`google/gemma-4-E2B-it`. Code in the GitHub repo is MIT.

## Citation

This model is trained on the ViLexNorm corpus. If you use it, please cite the dataset paper:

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
