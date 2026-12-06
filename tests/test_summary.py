import json

import pytest

from vlnorm.summary import collect, group_runs, render_markdown


def _m(err, p=0.9, r=0.8):
    return {"err": err, "precision": p, "recall": r, "err_ci": [err - 0.05, err + 0.05]}


def test_group_strips_seed_suffix_and_averages():
    rows = group_runs({"bartpho_s42": _m(0.5), "bartpho_s43": _m(0.6), "lai": _m(0.0, 0.0, 0.0)})
    by_name = {r["model"]: r for r in rows}
    assert by_name["bartpho"]["n_seeds"] == 2
    assert by_name["bartpho"]["err_mean"] == pytest.approx(0.55)
    assert by_name["bartpho"]["err_std"] == pytest.approx(0.070711, abs=1e-6)  # độ lệch chuẩn mẫu
    assert by_name["lai"]["n_seeds"] == 1 and by_name["lai"]["err_std"] == 0.0


def test_collect_reads_metrics_files(tmp_path):
    (tmp_path / "vit5_s42").mkdir()
    (tmp_path / "vit5_s42" / "test_metrics.json").write_text(json.dumps(_m(0.4)), encoding="utf-8")
    (tmp_path / "vit5_s42" / "dev_metrics.json").write_text(json.dumps(_m(0.45)), encoding="utf-8")
    assert collect(tmp_path, "test") == {"vit5_s42": _m(0.4)}


def test_render_markdown_has_header_and_row():
    md = render_markdown(group_runs({"bartpho_s42": _m(0.5)}), split="test")
    assert "| model |" in md and "| bartpho |" in md and "0.5000" in md


def test_multi_seed_rows_show_seed_range_not_first_seed_ci():
    rows = group_runs({"vit5_s42": _m(0.60), "vit5_s43": _m(0.70), "lai": _m(0.0, 0.0, 0.0)})
    by_name = {r["model"]: r for r in rows}
    assert by_name["vit5"]["err_ci"] is None  # CI bootstrap của 1 seed không đại diện cho cả nhóm
    assert by_name["vit5"]["err_range"] == pytest.approx([0.60, 0.70])
    assert by_name["lai"]["err_ci"] == pytest.approx([-0.05, 0.05]) and by_name["lai"]["err_range"] is None
    md = render_markdown(rows, split="dev")
    assert "min–max (seeds)" in md and "[0.6000, 0.7000]" in md
