import json

import pytest

from vlnorm import REPO_ROOT

pytestmark = pytest.mark.data  # câu mẫu kiểm tra trên dev thật

DATA_JSON = REPO_ROOT / "demo" / "static" / "data.json"


def test_site_stats_per_backend():
    from vlnorm.demo_data import site_stats

    s = site_stats()
    z = {x["l1"]: x for x in s["zerogpu"]}
    # adapter giai đoạn B (gemma4-e2b_da_r16_s42) chạy cả hai chế độ: ViLexNorm dev 0.7959 vs BARTpho 0.6099
    assert z["stats.err.l1"]["value"] == "0.80" and z["stats.err.l1"]["vars"] == {"bartpho": "0.61"}
    assert z["stats.exact.l1"]["value"] == "70%" and z["stats.exact.l1"]["vars"] == {"n": 732, "total": 1050}
    c = {x["l1"]: x for x in s["cpu"]}
    assert c["stats.err.l1"]["value"] == "0.78" and c["stats.speed.l1"]["value"] == "2.8 s"
    assert len(s["zerogpu"]) == len(s["cpu"]) == 3


def test_examples_are_correct_on_both_rows():
    from vlnorm.demo_data import EXAMPLE_IDS, example_candidates

    ok = {c["id"] for c in example_candidates()}
    assert len(EXAMPLE_IDS) == 4 and set(EXAMPLE_IDS) <= ok and 264 not in EXAMPLE_IDS


def test_samples_are_stored_hf_outputs():
    from vlnorm.demo_data import build_data

    d = build_data()
    assert len(d["samples"]) == 100 and all(s["cached"] and s["seconds"] is None for s in d["samples"])
    assert all(len(s["original"]) <= 300 and s["gold"] != s["original"] for s in d["samples"])
    assert all(" ".join(t["out"] for t in s["tokens"] if t["out"]) == s["normalized"] for s in d["samples"])
    assert all(s["glossary"] == [] for s in d["samples"] + d["examples"])  # Mạng xã hội: ô từ điển trống
    assert {e["correct"] for e in d["examples"]} == {True}


def test_data_json_in_sync():
    from vlnorm.demo_data import build_data

    assert json.loads(DATA_JSON.read_text(encoding="utf-8")) == build_data()


def test_business_stats():
    # số test của cấu hình chế độ Kinh doanh (cấu hình 4), trung bình 3 seed; dev lạc quan vì từ điển dựng từ business dev
    from vlnorm.demo_data import site_stats

    b = {x["l1"]: x for x in site_stats()["business"]}
    assert b["stats.biz_err.l1"]["value"] == "0.88" and b["stats.biz_err.l1"]["l2"] == "stats.biz_err.l2"
    # trung bình 3 seed như README: cấu hình 2 (chỉ thêm từ điển) 0.704, nhập nhằng đúng 88% (seed 42 riêng: 0.72, 87%)
    assert b["stats.biz_err.l1"]["vars"] == {"base": "0.70"}
    assert b["stats.ambig.l1"]["value"] == "88%" and b["stats.ambig.l1"]["vars"] == {"n": 224}
    assert b["stats.model.l1"]["value"] == "2B" and len(b) == 3


def test_business_examples_are_stored_and_correct():
    # câu mẫu Kinh doanh: đầu ra lưu sẵn từ notebook kaggle_demo_business, chỉ chọn câu model làm đúng y gold
    from vlnorm.da_data import read_sheet
    from vlnorm.demo_data import BUSINESS_EXAMPLE_IDS, build_data

    sheet = {r["id"]: r["original"] for r in read_sheet(REPO_ROOT / "demo" / "business_examples.csv")}
    ex = build_data()["business"]["examples"]
    assert len(ex) == len(BUSINESS_EXAMPLE_IDS) == 4
    assert [e["original"] for e in ex] == [sheet[i] for i in BUSINESS_EXAMPLE_IDS]
    assert all(e["correct"] and e["cached"] and e["seconds"] is None and e["glossary"] for e in ex)
