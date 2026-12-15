import json

from vlnorm.plot_results import chart_rows, main


def _write(root, run, err):
    (root / run).mkdir()
    (root / run / "test_metrics.json").write_text(
        json.dumps({"err": err, "precision": 0.9, "recall": 0.8}), encoding="utf-8"
    )


def test_chart_rows_keep_known_models_best_first_and_skip_lai(tmp_path):
    for run, err in [("bartpho_s42", 0.60), ("bartpho_s43", 0.62), ("gemma4-e4b_r16_s42", 0.84), ("lai", 0.0)]:
        _write(tmp_path, run, err)
    rows = chart_rows(tmp_path, "test")
    assert [r["label"] for r in rows] == ["Gemma-4-E4B", "BARTpho-syllable"]
    assert rows[0]["kind"] == "llm" and rows[1]["kind"] == "seq2seq"
    assert rows[1]["err_range"] == [0.60, 0.62]


PNG = b"\x89PNG\r\n\x1a\n"


def test_main_writes_png(tmp_path):
    _write(tmp_path, "vit5_s42", 0.68)
    out = tmp_path / "chart.png"
    main(["--results", str(tmp_path), "--split", "test", "--lang", "en", "--out", str(out)])
    assert out.read_bytes()[:8] == PNG


def test_main_default_writes_both_languages(tmp_path):
    _write(tmp_path, "vit5_s42", 0.68)
    main(["--results", str(tmp_path), "--split", "test"])
    assert (tmp_path / "test_err.png").read_bytes()[:8] == PNG
    assert (tmp_path / "test_err_en.png").read_bytes()[:8] == PNG
