import json
from pathlib import Path

import pytest

from vlnorm import da_eval
from vlnorm.da_data import COLUMNS, _write
from vlnorm.da_eval import (
    build_da_messages,
    candidate_keys,
    da_scores,
    format_glossary,
    load_glossary,
    load_labeled,
    match_glossary,
)
from vlnorm.data import Pair
from vlnorm.io_utils import write_preds
from vlnorm.prompts import build_messages

GLOSSARY = {"dthu": ["doanh thu"], "dt": ["doanh thu", "điện thoại"], "th": ["tháng", "thứ"],
            "t5": ["thứ năm", "tháng 5"], "đh": ["đơn hàng", "đại học"]}


def test_candidate_keys_specific_first():
    assert candidate_keys("T5/2025,") == ["t5/2025", "t5", "t"]
    assert candidate_keys("dt?") == ["dt"]
    assert candidate_keys("th7") == ["th7", "th"]
    assert candidate_keys("ĐH") == ["đh"]
    assert candidate_keys("2tr") == ["2tr"] and candidate_keys("...") == []


def test_match_and_format_glossary():
    m = match_glossary("T5/2025 dthu đc nhiêu, so vs th4 và Th3?", GLOSSARY)
    assert list(m) == ["t5", "dthu", "th"]  # t5 cụ thể hơn t; th chỉ ghi một lần
    assert format_glossary(m) == "t5 = thứ năm / tháng 5; dthu = doanh thu; th = tháng / thứ"
    assert format_glossary({}) is None


def test_prompt_without_match_is_the_training_prompt():
    plain = build_messages("hôm nay bán đc mấy món")
    assert build_da_messages("hôm nay bán đc mấy món", GLOSSARY) == plain
    assert build_da_messages("dt hôm nay", None) == build_messages("dt hôm nay")
    assert "Từ điển: dt = doanh thu / điện thoại\nCâu: dt hôm nay" in build_da_messages("dt hôm nay", GLOSSARY)[1]["content"]


def test_load_glossary_lowercases_keys(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("# chú thích\nDT: [doanh thu, điện thoại]\nđh: [đơn hàng]\n", encoding="utf-8")
    assert load_glossary(p) == {"dt": ["doanh thu", "điện thoại"], "đh": ["đơn hàng"]}


def test_real_glossary_loads():
    g = load_glossary(Path(__file__).parents[1] / "domains" / "ban_hang.yaml")
    assert g["dt"][0] == "doanh thu" and all(k == k.lower() and v for k, v in g.items())


def _sheet(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    _write(path, [dict(zip(COLUMNS, (f"q{i}", "dev_001", o, g, g, done, ""))) for i, (o, g, done) in enumerate(rows)])
    return path


def test_load_labeled_requires_done(tmp_path):
    p = _sheet(tmp_path / "dev.csv", [("dt bn", "doanh thu bao nhiêu", "1"), ("ok", "ok", "")])
    with pytest.raises(ValueError, match="chưa có done"):
        load_labeled(p)
    ids, pairs = load_labeled(p, allow_unfinished=True)
    assert ids == ["q0", "q1"] and pairs[0] == Pair("dt bn", "doanh thu bao nhiêu")


def test_da_scores_overcorrection_and_glossary_tokens():
    pairs = [Pair("dt th5 tăng ko", "doanh thu tháng5 tăng không"), Pair("shop bán gì", "shop bán gì")]
    preds = ["điện thoại tháng5 tăng không", "shop bán gì vậy"]
    r = da_scores(pairs, preds, GLOSSARY, n_bootstrap=0)
    assert r["n_sentences"] == 2 and r["noisy"]["n_sentences"] == 1
    # "gì" → "gì vậy" ở câu sạch: 1 token sửa quá tay
    assert r["overcorrection"] == {"tokens": 1, "clean_tokens": 1, "clean_sentences": 1, "n_clean_sentences": 1}
    # dt (2 nghĩa) sai, th5 → khóa th (2 nghĩa) đúng; "ko" không có trong từ điển
    assert r["glossary_tokens"]["ambiguous"] == {"accuracy": 0.5, "n": 2}
    assert r["glossary_tokens"]["unambiguous"] == {"accuracy": None, "n": 0}
    assert r["glossary_coverage"] == pytest.approx(2 / 3)


def _fake_run(tmp_path: Path, name: str, sheet: Path, preds: list[str], ids: list[str], glossary=None) -> None:
    out = tmp_path / "outputs" / name
    write_preds(out / "dev.jsonl", preds)
    (out / "dev_ids.json").write_text(json.dumps(ids))
    cfg = tmp_path / "results" / name / "dev_config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps({"glossary": glossary}))


def _dirs(tmp_path: Path) -> list[str]:
    return ["--results_dir", str(tmp_path / "results"), "--preds_dir", str(tmp_path / "outputs")]


def test_score_and_compare_cli(tmp_path, capsys):
    sheet = _sheet(tmp_path / "dev.csv", [("dthu bn", "doanh thu bao nhiêu", "1"), ("ok", "ok", "1")])
    _fake_run(tmp_path, "a", sheet, ["doanh thu bao nhiêu", "ok"], ["q0", "q1"])
    _fake_run(tmp_path, "b", sheet, ["dthu bn", "ok"], ["q0", "q1"])
    da_eval.main(["score", "--sheet", str(sheet), "--name", "a", *_dirs(tmp_path)])
    m = json.loads((tmp_path / "results" / "a" / "dev_metrics.json").read_text())
    assert m["err"] == 1.0 and len(m["sheet_sha256"]) == 64 and "glossary_tokens" in m
    capsys.readouterr()
    da_eval.main(["compare", "--sheet", str(sheet), "--a", "a", "--b", "b", "--n", "50", *_dirs(tmp_path)])
    assert json.loads(capsys.readouterr().out)["diff"] == 1.0


def test_score_refuses_reordered_sheet(tmp_path):
    sheet = _sheet(tmp_path / "dev.csv", [("a", "a", "1"), ("b", "b", "1")])
    _fake_run(tmp_path, "x", sheet, ["a", "b"], ["q1", "q0"])
    with pytest.raises(ValueError, match="thứ tự"):
        da_eval.main(["score", "--sheet", str(sheet), "--name", "x", *_dirs(tmp_path)])


def test_run_writes_preds_outside_results(tmp_path, monkeypatch):
    import vlnorm.infer_llm as infer_llm

    sheet = _sheet(tmp_path / "dev.csv", [("dthu hnay", "doanh thu hôm nay", "1"), ("ok", "ok", "1")])
    gloss = tmp_path / "g.yaml"
    gloss.write_text("dthu: [doanh thu]\n", encoding="utf-8")
    seen = {}

    def fake_generate(model, tok, conversations, originals, batch_size, generate):
        seen["user"] = [c[1]["content"] for c in conversations]
        return ["doanh thu hôm nay", "ok"], 0

    monkeypatch.setattr(infer_llm, "load_for_inference", lambda *a: (None, None))
    monkeypatch.setattr(infer_llm, "chat_generate", fake_generate)
    da_eval.main(["run", "--model", "m", "--sheet", str(sheet), "--glossary", str(gloss), "--name", "r",
                  "--batch_size", "1", *_dirs(tmp_path)])
    assert seen["user"] == ["Từ điển: dthu = doanh thu\nCâu: dthu hnay", "Từ điển: (không có)\nCâu: ok"]
    cfg = json.loads((tmp_path / "results" / "r" / "dev_config.json").read_text())
    assert cfg["n_with_glossary"] == 1 and cfg["split"] == "dev" and len(cfg["glossary_sha256"]) == 64
    # nguyên văn câu hỏi chỉ nằm trong outputs/, results/ chỉ có metric + config
    results_text = "".join(p.read_text() for p in (tmp_path / "results").rglob("*.json"))
    assert "hnay" not in results_text
    assert (tmp_path / "outputs" / "r" / "dev.jsonl").exists()
    m = json.loads((tmp_path / "results" / "r" / "dev_metrics.json").read_text())
    assert m["err"] == 1.0
