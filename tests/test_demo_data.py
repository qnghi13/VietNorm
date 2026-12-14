import json

import pytest

from vlnorm import REPO_ROOT

pytestmark = pytest.mark.data  # câu mẫu kiểm tra trên dev thật

DATA_JSON = REPO_ROOT / "demo" / "static" / "data.json"


def test_site_stats_per_backend():
    from vlnorm.demo_data import site_stats

    s = site_stats()
    z = {x["l1"]: x for x in s["zerogpu"]}
    assert z["stats.err.l1"]["value"] == "0.79" and z["stats.err.l1"]["vars"] == {"bartpho": "0.61"}  # 0.7860 vs 0.6099
    assert z["stats.exact.l1"]["value"] == "69%" and z["stats.exact.l1"]["vars"] == {"n": 725, "total": 1050}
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
    assert {e["correct"] for e in d["examples"]} == {True}


def test_data_json_in_sync():
    from vlnorm.demo_data import build_data

    assert json.loads(DATA_JSON.read_text(encoding="utf-8")) == build_data()
