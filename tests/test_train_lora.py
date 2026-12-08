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
