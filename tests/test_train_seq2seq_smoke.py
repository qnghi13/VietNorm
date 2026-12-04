"""Smoke test Task 5: chạy pipeline train seq2seq end-to-end với model tí hon (vài giây).

Không kiểm tra chất lượng (model tí hon, tokenizer tiếng Anh) mà kiểm tra pipeline:
train chạy được → file prediction đúng format, đúng số dòng → evaluate đọc được.
"""

import json
import subprocess
import sys

import pytest

from vlnorm.io_utils import read_preds


@pytest.mark.slow
@pytest.mark.data
def test_smoke_writes_predictions(tmp_path):
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, "-m", "vlnorm.train_seq2seq", "--model", "google/t5-efficient-tiny",
         "--epochs", "1", "--max_train", "32", "--max_eval", "8", "--batch_size", "8",
         "--out", str(out), "--ckpt_dir", str(tmp_path / "ckpt")],
        check=True,
    )
    lines = (out / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8 and json.loads(lines[0])["id"] == 0
    assert len(read_preds(out / "test.jsonl", n_expected=8)) == 8
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["model"] == "google/t5-efficient-tiny" and config["seed"] == 42
    assert not (tmp_path / "ckpt" / "run").exists()  # checkpoint tự xóa khi không có --keep_ckpt
