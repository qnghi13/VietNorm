"""Tải và đọc dữ liệu ViLexNorm (https://github.com/ngxtnhi/ViLexNorm, CC BY-NC-SA 4.0)."""

from __future__ import annotations

import csv
import unicodedata
import urllib.request
from pathlib import Path
from typing import NamedTuple

from vlnorm import DATA_DIR

SPLITS = ("train", "dev", "test")
DATA_URL = "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/{split}.csv"


class Pair(NamedTuple):
    original: str
    normalized: str


def download_data(data_dir: Path = DATA_DIR) -> None:
    """Tải train/dev/test CSV vào `data_dir`. Bỏ qua file đã có."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dest = data_dir / f"{split}.csv"
        if dest.exists():
            continue
        tmp = dest.with_suffix(".csv.part")
        with urllib.request.urlopen(DATA_URL.format(split=split), timeout=60) as resp:
            tmp.write_bytes(resp.read())
        tmp.rename(dest)  # chỉ đổi tên khi tải xong, tránh file dở dang
        print(f"Đã tải {dest}")


def load_split(split: str, data_dir: Path = DATA_DIR) -> list[Pair]:
    """Đọc một split. Thứ tự dòng chính là `id` (0..n-1) dùng trong file prediction.

    Chuẩn hóa Unicode về NFC: vài câu lưu dấu tách rời (NFD), mà tokenizer ViT5 làm rơi dấu thanh với dạng đó
    ("nếu" → "nêu"). Bộ chấm điểm vốn đã NFC nên điểm không đổi; đây là để model nhận đúng chữ.
    """
    if split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS}, nhận được {split!r}")
    path = Path(data_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Chạy: python -c 'from vlnorm.data import download_data; download_data()'"
        )
    # newline="" để module csv tự xử lý field có dấu phẩy / xuống dòng trong ngoặc kép.
    with open(path, encoding="utf-8", newline="") as f:
        return [Pair(_nfc(row["original"]), _nfc(row["normalized"])) for row in csv.DictReader(f)]


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)
