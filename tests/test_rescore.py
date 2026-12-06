import json

import pytest

from vlnorm.data import load_split
from vlnorm.io_utils import read_records, write_preds
from vlnorm.rescore import rescore_run


@pytest.mark.data
def test_rescore_applies_postprocess_and_keeps_raw(tmp_path):
    dev = load_split("dev")
    raws = [p.normalized for p in dev]
    raws[0] = " ".join(["đéo"] * 200)  # output lặp vô nghĩa → postprocess phải trả về câu gốc
    write_preds(tmp_path / "dev.jsonl", raws)  # file seq2seq cũ: raw == pred, chưa qua postprocess
    rescore_run(tmp_path, n_bootstrap=0)
    records = read_records(tmp_path / "dev.jsonl", n_expected=len(dev))
    assert records[0]["raw"] == raws[0]
    assert records[0]["pred"] == " ".join(dev[0].original.split())
    assert records[1]["pred"] == " ".join(dev[1].normalized.split())
    metrics = json.loads((tmp_path / "dev_metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "dev" and metrics["err"] > 0.9
    assert not (tmp_path / "test_metrics.json").exists()  # chỉ chấm split nào có file prediction
