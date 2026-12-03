import json

import pytest

from vlnorm.io_utils import read_preds, read_raws, write_preds


def test_roundtrip_keeps_unicode(tmp_path):
    f = tmp_path / "p.jsonl"
    write_preds(f, ["không biết", "điện thoại"], raws=["Câu: không biết", "điện thoại"])
    assert read_preds(f, n_expected=2) == ["không biết", "điện thoại"]
    assert read_raws(f, n_expected=2) == ["Câu: không biết", "điện thoại"]
    assert "không" in f.read_text(encoding="utf-8")  # không bị escape thành \u...


def test_read_preds_rejects_missing_line(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text('{"id": 0, "pred": "a", "raw": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_preds(f, n_expected=2)


def test_read_preds_rejects_wrong_ids(tmp_path):
    f = tmp_path / "p.jsonl"
    rows = [{"id": 1, "pred": "a", "raw": "a"}, {"id": 0, "pred": "b", "raw": "b"}]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="id"):
        read_preds(f, n_expected=2)


def test_write_preds_rejects_raws_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        write_preds(tmp_path / "p.jsonl", ["a", "b"], raws=["a"])
