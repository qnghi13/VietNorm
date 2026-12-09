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

    from vlnorm.train_lora import lora_config

    model = get_peft_model(_tiny_qwen2(), lora_config(r=16, alpha=32, dropout=0.05))
    targets = model.peft_config["default"].target_modules
    assert len(targets) == 2 * 7  # 2 lớp × 7 phép chiếu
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


def test_prepare_keeps_auxiliary_embeddings_in_half_precision():
    # Gemma 4 có bảng embedding theo từng lớp (hàng tỷ tham số): ép lên fp32 thì không vừa T4.
    import torch

    from vlnorm.train_lora import prepare_kbit

    model = _tiny_qwen2()
    model.model.per_layer_embed = torch.nn.Embedding(64, 8).to(torch.float16)  # giả lập bảng phụ
    model = prepare_kbit(model)
    assert model.model.per_layer_embed.weight.dtype == torch.float16  # bảng phụ: giữ nguyên
    assert model.model.embed_tokens.weight.dtype == torch.float32  # embedding đầu vào: như peft
    assert model.model.norm.weight.dtype == torch.float32  # các tham số khác: như peft
    assert not any(p.requires_grad for p in model.parameters())  # model gốc bị đóng băng hết


def test_prepare_unchanged_for_qwen2_without_aux_embeddings():
    import torch
    from peft import prepare_model_for_kbit_training

    from vlnorm.train_lora import prepare_kbit

    ours, ref = prepare_kbit(_tiny_qwen2()), prepare_model_for_kbit_training(_tiny_qwen2())
    assert [(n, p.dtype) for n, p in ours.named_parameters()] == [(n, p.dtype) for n, p in ref.named_parameters()]
    assert all(p.dtype == torch.float32 for p in ours.parameters())
