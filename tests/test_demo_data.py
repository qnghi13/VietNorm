import json

import pytest

from vlnorm import REPO_ROOT

pytestmark = pytest.mark.data  # câu mẫu kiểm tra trên dev thật

DATA_JSON = REPO_ROOT / "demo" / "static" / "data.json"


def test_site_stats_values():
    from vlnorm.demo_data import site_stats

    s = site_stats()
    assert s["gguf_dev_err"] == pytest.approx(0.7809, abs=1e-4)  # results/gguf/decision_cache.json
    assert s["bartpho_dev_err"] == pytest.approx(0.6099, abs=1e-4)  # trung bình 3 seed
    assert s["median_s"] == pytest.approx(2.77, abs=0.01)
    assert s["gguf_gb"] == pytest.approx(3.42, abs=0.01)
    assert (s["model"], s["quant"], s["threads"]) == ("Gemma-4-E2B", "Q4_K_M", 2)


def test_examples_are_correct_on_dev():
    from vlnorm.demo_data import EXAMPLE_IDS, example_candidates

    ok = {c["id"] for c in example_candidates()}
    assert len(EXAMPLE_IDS) == 4 and set(EXAMPLE_IDS) <= ok


def test_data_json_in_sync():
    from vlnorm.demo_data import build_data

    assert json.loads(DATA_JSON.read_text(encoding="utf-8")) == build_data()
