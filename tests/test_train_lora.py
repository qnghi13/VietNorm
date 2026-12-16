import json
import subprocess
import sys

import pytest

from vlnorm.data import Pair, load_split
from vlnorm.train_lora import to_prompt_completion


def test_prompt_completion_split():
    row = to_prompt_completion(Pair("k biết", "không biết"), output_format="sentence")
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["completion"] == [{"role": "assistant", "content": "không biết"}]
    # Qwen3.5 ≥4B mặc định bật thinking; TRL truyền cột này vào apply_chat_template
    assert row["chat_template_kwargs"] == {"enable_thinking": False}


def test_prompt_completion_edits():
    row = to_prompt_completion(Pair("k biết", "không biết"), output_format="edits")
    assert row["completion"][0]["content"] == "k → không"


@pytest.mark.slow
@pytest.mark.data
def test_lora_smoke(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "vlnorm.train_lora", "--model", "Qwen/Qwen2.5-0.5B-Instruct",
         "--epochs", "1", "--max_train", "16", "--batch_size", "4", "--grad_accum", "1",
         "--load_in_4bit", "--out", str(tmp_path)],
        check=True,
    )
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    log = json.loads((tmp_path / "train_log.json").read_text(encoding="utf-8"))
    assert log["peak_vram_gb"] < 4.0
    assert log["precision"] in {"bf16", "fp16"}  # T4 phải ra fp16 (xem test_compute_dtype_ignores_emulated_bf16)
    # Loss chỉ tính trên câu trả lời: phần lớn token (system + câu hỏi) bị che.
    assert 0 < log["loss_token_fraction"] < 0.5
    # Phần KHÔNG bị che của ví dụ đầu tiên chính là câu chuẩn hóa (cộng token kết thúc lượt).
    assert log["first_example_target"].startswith(load_split("train")[0].normalized)


# Giả lập T4: không có bf16 thật, nhưng is_bf16_supported() mặc định (tính cả giả lập) vẫn trả True.
T4_SIM = (
    "import sys, runpy, torch; "
    "torch.cuda.is_bf16_supported = lambda including_emulation=True: including_emulation; "
    "sys.argv = ['train_lora'] + sys.argv[1:]; "
    "runpy.run_module('vlnorm.train_lora', run_name='__main__')"
)


@pytest.mark.slow
@pytest.mark.data
def test_smoke_fp16_path_like_t4(tmp_path):
    # Trên T4, train ở fp16 với GradScaler. TRL ép trọng số LoRA sang bf16, GradScaler không xử lý được
    # gradient bf16 → train_lora phải đưa trọng số LoRA về fp32.
    subprocess.run(
        [sys.executable, "-c", T4_SIM, "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--epochs", "1",
         "--max_train", "16", "--batch_size", "4", "--grad_accum", "1", "--load_in_4bit", "--out", str(tmp_path)],
        check=True,
    )
    log = json.loads((tmp_path / "train_log.json").read_text(encoding="utf-8"))
    assert log["precision"] == "fp16" and log["adapter_dtype"] == "torch.float32"


@pytest.mark.slow
@pytest.mark.data
def test_resume_from_checkpoint_like_colab_disconnect(tmp_path):
    # Lần 1 dừng ở bước 4 (giả lập mất kết nối, giữ checkpoint); lần 2 phải train tiếp từ bước 4 đến bước 8,
    # trên đường fp16 như T4 (trọng số LoRA nạp lại từ checkpoint vẫn phải chạy được với GradScaler).
    common = [sys.executable, "-c", T4_SIM, "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--max_train", "32",
              "--batch_size", "4", "--grad_accum", "1", "--load_in_4bit", "--save_steps", "4", "--out", str(tmp_path)]
    subprocess.run(common + ["--epochs", "0.5", "--keep_ckpt"], check=True)
    assert (tmp_path / "checkpoints" / "checkpoint-4").is_dir()
    subprocess.run(common + ["--epochs", "1"], check=True)
    log = json.loads((tmp_path / "train_log.json").read_text(encoding="utf-8"))
    assert log["resumed_from_step"] == 4
    assert log["log_history"][-1]["step"] == 8
    assert not (tmp_path / "checkpoints").exists()  # xong thì xóa checkpoint (không --keep_ckpt)


def _tiny_qwen2():
    """Model Qwen2 tí hon khởi tạo ngẫu nhiên từ cấu hình: không tải gì, chạy trên CPU trong vài giây."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1)
    return Qwen2ForCausalLM(config).to(torch.float16)


def test_lora_targets_same_linear_layers_as_before_on_qwen2():
    # Kết quả Qwen2.5 cũ dùng danh sách q,k,v,o,gate,up,down; "all-linear" phải ra đúng các lớp đó.
    from peft import get_peft_model

    from vlnorm.train_lora import lora_config, lora_modules

    model = get_peft_model(_tiny_qwen2(), lora_config(r=16, alpha=32, dropout=0.05))
    targets = model.peft_config["default"].target_modules
    assert len(targets) == 2 * 7  # 2 lớp × 7 phép chiếu
    assert lora_modules(model) == [
        "down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]
    assert sorted({name.split(".")[-1] for name in targets}) == [
        "down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]


def test_lora_excludes_vision_and_audio_towers():
    import re

    from vlnorm.train_lora import LORA_EXCLUDE

    # peft so khớp exclude_modules (chuỗi) bằng re.fullmatch với tên đầy đủ của module
    assert re.fullmatch(LORA_EXCLUDE, "model.vision_tower.encoder.layers.0.mlp.up_proj.linear")
    assert re.fullmatch(LORA_EXCLUDE, "model.audio_tower.layers.3.self_attn.q_proj.linear")
    assert re.fullmatch(LORA_EXCLUDE, "model.embed_vision.embedding_projection")
    assert not re.fullmatch(LORA_EXCLUDE, "model.language_model.layers.0.self_attn.q_proj")
    assert not re.fullmatch(LORA_EXCLUDE, "model.layers.5.linear_attn.in_proj_qkv")


def test_prepare_keeps_big_tables_in_half_precision():
    # Gemma 4 (bảng embedding theo từng lớp) và Qwen3.5-9B (embedding/lm_head 248k từ) bị OOM trên T4 khi peft
    # ép các bảng này lên fp32.
    import torch

    from vlnorm.train_lora import prepare_kbit

    model = _tiny_qwen2()
    model.model.per_layer_embed = torch.nn.Embedding(64, 8).to(torch.float16)  # giả lập bảng phụ
    model = prepare_kbit(model)
    assert model.model.per_layer_embed.weight.dtype == torch.float16
    assert model.model.embed_tokens.weight.dtype == torch.float16
    assert model.lm_head.weight.dtype == torch.float16
    assert model.model.norm.weight.dtype == torch.float32  # các tham số nhỏ khác: như peft
    assert not any(p.requires_grad for p in model.parameters())  # model gốc bị đóng băng hết
    out = model.get_input_embeddings()(torch.tensor([[1, 2]]))
    assert out.dtype == torch.float32  # như peft: dòng residual chảy qua các lớp ở fp32


def test_prepare_tied_embeddings_stay_tied():
    import torch

    from vlnorm.train_lora import prepare_kbit

    model = _tiny_qwen2()
    model.config.tie_word_embeddings = True
    model.tie_weights()
    model = prepare_kbit(model)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.lm_head.weight.dtype == torch.float16


def test_prepare_same_numbers_as_peft_under_autocast():
    # Kết quả Qwen2.5 cũ train bằng hàm của peft: cách mới phải cho đúng các con số đó (logits, loss, gradient LoRA).
    import copy

    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training

    from vlnorm.train_lora import lora_config, prepare_kbit

    torch.manual_seed(0)
    base = _tiny_qwen2()
    ids = torch.randint(0, 64, (2, 7))
    results = []
    for prepare in (prepare_kbit, prepare_model_for_kbit_training):
        torch.manual_seed(1)  # khởi tạo LoRA giống nhau
        model = get_peft_model(prepare(copy.deepcopy(base)), lora_config(r=4, alpha=8, dropout=0.0))
        with torch.no_grad():  # B = 0 lúc khởi tạo; cho khác 0 để LoRA thật sự tham gia tính toán
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.randn_like(p) * 0.1)
        model.train()
        with torch.autocast("cpu", dtype=torch.float16):
            out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
        results.append((out.logits.detach(), out.loss.detach(), grads))
    (logits, loss, grads), (ref_logits, ref_loss, ref_grads) = results
    assert torch.equal(logits, ref_logits)
    assert torch.equal(loss, ref_loss)
    assert grads.keys() == ref_grads.keys() and len(grads) > 0
    assert all(torch.equal(grads[n], ref_grads[n]) for n in grads)


def test_sft_config_max_steps():
    from vlnorm.train_lora import parse_args, sft_config

    base = ["--model", "x", "--out", "/tmp/x"]
    config = sft_config(parse_args(base + ["--max_steps", "1048"]), use_bf16=False)
    assert config.max_steps == 1048 and config.num_train_epochs == 2
    assert sft_config(parse_args(base), use_bf16=False).max_steps == -1  # mặc định: train theo số epoch như cũ


def test_prompt_completion_glossary_slot():
    row = to_prompt_completion(Pair("dthu bn", "doanh thu bao nhiêu"), "sentence", glossary="dthu = doanh thu")
    assert row["prompt"][1]["content"] == "Từ điển: dthu = doanh thu\nCâu: dthu bn"
    # không truyền glossary → prompt giai đoạn A, không đổi
    assert to_prompt_completion(Pair("k", "không"), "sentence")["prompt"][1]["content"] == "Từ điển: (không có)\nCâu: k"


def test_read_extra_glossary_field(tmp_path):
    from vlnorm.train_lora import read_extra

    p = tmp_path / "x.jsonl"
    rows = [{"original": "dthu", "normalized": "doanh thu", "glossary": "dthu = doanh thu"},
            {"original": "k", "normalized": "không", "glossary": None},
            {"original": "ko", "normalized": "không"}]  # file cũ không có trường glossary
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    assert [g for _, g in read_extra(p)] == ["dthu = doanh thu", None, None]
    assert [g for _, g in read_extra(p, use_glossary=False)] == [None, None, None]
    assert read_extra(p)[0][0] == Pair("dthu", "doanh thu")
