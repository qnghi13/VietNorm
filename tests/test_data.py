import shutil

import pytest

from tests.conftest import FIXTURES
from vlnorm.data import Pair, load_split


def test_tricky_csv_parsed(tmp_path):
    shutil.copy(FIXTURES / "tricky.csv", tmp_path / "train.csv")
    pairs = load_split("train", data_dir=tmp_path)
    assert len(pairs) == 3
    assert pairs[0] == Pair("thích anh k", "thích anh không")
    assert pairs[1] == Pair("a, b k", "a, b không")
    assert "\n" in pairs[2].original


def test_bad_split_raises(tmp_path):
    with pytest.raises(ValueError):
        load_split("validation", data_dir=tmp_path)


def test_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_split("train", data_dir=tmp_path)


@pytest.mark.data
def test_real_split_sizes():
    assert [len(load_split(s)) for s in ("train", "dev", "test")] == [8372, 1050, 1045]


def test_load_split_normalizes_to_nfc(tmp_path):
    # Vài câu trong dữ liệu lưu dấu ở dạng tách rời (NFD); tokenizer ViT5 làm rơi dấu thanh với dạng này.
    import unicodedata

    nfd = unicodedata.normalize("NFD", "nếu sống ở phố")
    (tmp_path / "dev.csv").write_text(f",original,normalized\n0,{nfd},{nfd}\n", encoding="utf-8")
    pair = load_split("dev", data_dir=tmp_path)[0]
    assert pair.original == unicodedata.normalize("NFC", nfd) == pair.normalized
