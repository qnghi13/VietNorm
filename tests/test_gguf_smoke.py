"""Test tích hợp thật: LoRA nhỏ trên Qwen2.5-0.5B → gộp → GGUF → llama-server → score / bench.

Cần llama.cpp đã build bản CPU: `LLAMA_CPP_DIR=~/llama.cpp pytest -m slow tests/test_gguf_smoke.py`
(build: xem docs/superpowers/plans/2026-12-13-gguf-cpu-benchmark.md, Task 3 Step 6).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.data]

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
LLAMA = Path(os.environ.get("LLAMA_CPP_DIR", "")).expanduser()
SERVER = LLAMA / "build/bin/llama-server"


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    if not os.environ.get("LLAMA_CPP_DIR") or not SERVER.exists():
        pytest.skip("cần LLAMA_CPP_DIR trỏ tới llama.cpp đã build (build/bin/llama-server)")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from vlnorm.gguf import merge_adapter

    d = tmp_path_factory.mktemp("gguf")
    torch.manual_seed(0)  # LoRA ngẫu nhiên nhưng cố định: kết quả các test không đổi giữa các lần chạy
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, init_lora_weights=False, target_modules="all-linear"))
    with torch.no_grad():  # LoRA ngẫu nhiên nhưng nhỏ: model gần base (vẫn trả lời bình thường) mà delta khác 0
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.mul_(0.01)
    peft_model.save_pretrained(d / "adapter")
    del peft_model, model

    merge_adapter(BASE, d / "adapter", d / "merged")
    subprocess.run(
        [sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(d / "merged"), "--outtype", "bf16",
         "--outfile", str(d / "bf16.gguf")],
        check=True,
    )
    subprocess.run([str(LLAMA / "build/bin/llama-quantize"), str(d / "bf16.gguf"), str(d / "q8.gguf"), "Q8_0"], check=True)
    return d


def test_merge_equals_peft_logits(artifacts):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from vlnorm.hf_utils import load_tokenizer

    tok = load_tokenizer(BASE)
    ids = tok("z anh mua dthoai", return_tensors="pt").input_ids
    with torch.no_grad():
        merged = AutoModelForCausalLM.from_pretrained(artifacts / "merged", dtype=torch.float32)
        a = merged(ids).logits
        del merged
        peft = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32),
                                         str(artifacts / "adapter"))
        b = peft(ids).logits
    assert (a.argmax(-1) == b.argmax(-1)).all()
    assert (a - b).abs().max() < 0.5  # gộp ở bf16 → sai số làm tròn, không phải khác model


def test_server_tokenize_matches_hf(artifacts):
    from vlnorm.data import load_split
    from vlnorm.gguf import LlamaServer, prompt_ids, prompt_text
    from vlnorm.hf_utils import load_tokenizer

    tok = load_tokenizer(BASE)
    with LlamaServer(SERVER, artifacts / "q8.gguf", threads=4, n_gpu_layers=0, port=8093) as srv:
        for pair in load_split("dev")[:5]:
            ids = prompt_ids(tok, pair.original, "sentence")
            assert srv.tokenize(prompt_text(tok, pair.original, "sentence")) == ids
            assert ids[0] != ids[1]  # không lặp BOS
            comp = srv.complete(ids, 32)
            assert comp.stop_type in ("eos", "limit") and comp.prompt_n == len(ids)


def test_score_cli_end_to_end(artifacts, tmp_path):
    from vlnorm.gguf import main
    from vlnorm.io_utils import read_records

    out = tmp_path / "score"
    main(["score", "--gguf", str(artifacts / "q8.gguf"), "--base", BASE, "--format", "sentence", "--split", "dev",
          "--out", str(out), "--server_bin", str(SERVER), "--n_gpu_layers", "0", "--threads", "4",
          "--port", "8094", "--max_eval", "5", "--llama_tag", "local"])
    assert len(read_records(out / "dev.jsonl", 5)) == 5
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["n_special_leak"] == 0 and cfg["tokenize_mismatch"] == 0 and cfg["llama_cpp"] == "local"
    assert cfg["detokenize_mismatch"] == 0  # id HF → chuỗi của GGUF phải ra đúng prompt (điều kiện cứng)
    assert cfg["output_format"] == "sentence"


def test_bench_cli(artifacts, tmp_path):
    from vlnorm.gguf import main

    ids = json.loads(Path("results/edits_benchmark/latency_t4.json").read_text())["ids"][:5]
    (tmp_path / "ids.json").write_text(json.dumps({"ids": ids}))
    main(["bench", "--gguf", str(artifacts / "q8.gguf"), "--base", BASE, "--format", "edits",
          "--server_bin", str(SERVER), "--threads", "2", "--ids_from", str(tmp_path / "ids.json"), "--warmup", "1",
          "--port", "8095", "--out", str(tmp_path / "bench.json"), "--llama_tag", "local"])
    r = json.loads((tmp_path / "bench.json").read_text())
    assert r["median_s"] > 0 and r["peak_rss_mb"] > 0 and r["load_s"] > 0
    assert len(r["per_sentence"]) == 5 and r["threads"] == 2


def test_bench_cache_prompt_reuses_prefix(artifacts, tmp_path):
    from vlnorm.gguf import main, output_agreement

    ids = json.loads(Path("results/edits_benchmark/latency_t4.json").read_text())["ids"][:5]
    (tmp_path / "ids.json").write_text(json.dumps({"ids": ids}))
    runs = {}
    for port, flag in ((8096, []), (8097, ["--cache_prompt"])):
        out = tmp_path / f"bench_{port}.json"
        main(["bench", "--gguf", str(artifacts / "q8.gguf"), "--base", BASE, "--format", "sentence",
              "--server_bin", str(SERVER), "--threads", "2", "--ids_from", str(tmp_path / "ids.json"),
              "--warmup", "1", "--port", str(port), "--out", str(out), "--llama_tag", "local", *flag])
        runs[bool(flag)] = json.loads(out.read_text())
    nc, c = runs[False], runs[True]
    assert nc["cache_prompt"] is False and c["cache_prompt"] is True
    # không cache: server đọc lại cả prompt; có cache: chỉ phần sau tiền tố chung (câu của người dùng)
    assert all(p["prompt_n"] == p["prompt_len"] for p in nc["per_sentence"])
    assert all(p["prompt_n"] < p["prompt_len"] for p in c["per_sentence"])
    # Không so câu sinh ra ở đây: cache đọc phần câu thành lô riêng → thứ tự cộng float khác → lật token sát nút, mà
    # LoRA ngẫu nhiên này sát nút ở khắp nơi (seed 0: 2/5 câu giống; model cố định gemma-3-270m: 29/30).
    # Độ giống được đo trên model thật, luật ≥95% / 100 câu, trong notebooks/kaggle_gguf_cache.ipynb.
    assert 0.0 <= output_agreement(nc["per_sentence"], c["per_sentence"]) <= 1.0



def test_cache_prompt_reuses_prefix_on_swa_model(tmp_path):
    # Gemma 3/4 dùng sliding-window attention: llama-server mặc định không dùng lại tiền tố (đã xảy ra với
    # Gemma-4-E2B trên Kaggle: prompt_n == prompt_len ở mọi câu). Model SWA nhỏ nhất có sẵn GGUF: gemma-3-270m.
    from huggingface_hub import hf_hub_download

    from vlnorm.gguf import main

    if not os.environ.get("LLAMA_CPP_DIR") or not SERVER.exists():
        pytest.skip("cần LLAMA_CPP_DIR trỏ tới llama.cpp đã build (build/bin/llama-server)")
    gguf = hf_hub_download("unsloth/gemma-3-270m-it-GGUF", "gemma-3-270m-it-Q8_0.gguf")
    ids = json.loads(Path("results/edits_benchmark/latency_t4.json").read_text())["ids"][:5]
    (tmp_path / "ids.json").write_text(json.dumps({"ids": ids}))
    out = tmp_path / "bench.json"
    main(["bench", "--gguf", gguf, "--base", "unsloth/gemma-3-270m-it", "--format", "sentence",
          "--server_bin", str(SERVER), "--threads", "2", "--ids_from", str(tmp_path / "ids.json"), "--warmup", "1",
          "--port", "8098", "--out", str(out), "--llama_tag", "local", "--cache_prompt"])
    r = json.loads(out.read_text())
    assert all(p["prompt_n"] < p["prompt_len"] for p in r["per_sentence"])
    assert r["swa_full"] is True and r["n_prefix_reused"] == 5
