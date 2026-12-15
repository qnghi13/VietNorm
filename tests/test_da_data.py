import csv
import json
import unicodedata

import pytest

from vlnorm.da_data import (
    DEV_BUSINESSES,
    TEST_BUSINESSES,
    load_questions,
    make_sheets,
    read_sheet,
    split_businesses,
)


def _rows(counts: dict[str, int]) -> list[dict]:
    return [
        {"id": f"q_{b}_{i}", "business_id": b, "question": f"câu {i} của {b}", "as_of_date": "2026-01-01"}
        for b, n in counts.items()
        for i in range(n)
    ]


def test_split_fills_test_to_minimum_and_is_deterministic():
    rows = _rows({f"b{i}": 10 for i in range(10)})
    test, dev = split_businesses(rows, min_test=35, seed=0)
    assert not set(test) & set(dev) and set(test) | set(dev) == {f"b{i}" for i in range(10)}
    assert sum(10 for _ in test) >= 35 and sum(10 for _ in test[:-1]) < 35  # dừng ngay khi đủ
    assert split_businesses(rows, min_test=35, seed=0) == (test, dev)


def test_split_constants_match_the_spec():
    # spec 2026-12-15: 14 business dev_001..dev_014, test 625 câu
    counts = {"dev_001": 87, "dev_002": 41, "dev_003": 129, "dev_004": 96, "dev_005": 87, "dev_006": 111,
              "dev_007": 60, "dev_008": 99, "dev_009": 21, "dev_010": 59, "dev_011": 40, "dev_012": 50,
              "dev_013": 57, "dev_014": 63}
    test, dev = split_businesses(_rows(counts))
    assert sorted(test) == TEST_BUSINESSES and sorted(dev) == DEV_BUSINESSES


def test_load_questions_nfc(tmp_path):
    p = tmp_path / "q.jsonl"
    nfd = unicodedata.normalize("NFD", "Doanh thu hôm nay")
    p.write_text(json.dumps({"id": "a", "business_id": "b", "question": nfd, "as_of_date": "x"}) + "\n", encoding="utf-8")
    assert load_questions(p)[0]["question"] == "Doanh thu hôm nay"


def test_make_sheets_hides_blind_drafts(tmp_path):
    rows = _rows({b: 2 for b in TEST_BUSINESSES + DEV_BUSINESSES})
    drafts = {r["id"]: r["question"].upper() for r in rows}
    out = make_sheets(rows, drafts, tmp_path, n_dev=3, n_blind=4)
    blind = read_sheet(out["blind"])
    rest = read_sheet(out["test_rest"])
    dev = read_sheet(out["dev"])
    hidden = read_sheet(out["blind_drafts"])
    assert len(blind) == 4 and all(r["draft"] == "" and r["gold"] == "" and r["done"] == "" for r in blind)
    assert len(blind) + len(rest) == 2 * len(TEST_BUSINESSES)
    assert not {r["id"] for r in blind} & {r["id"] for r in rest}
    # gold điền sẵn bằng nháp (chỉ sửa câu sai), done để trống cho tới khi duyệt
    assert all(r["draft"] == r["gold"] == drafts[r["id"]] and r["done"] == "" for r in rest + dev)
    assert len(dev) == 3 and all(r["business_id"] in DEV_BUSINESSES for r in dev)
    assert {r["id"] for r in hidden} == {r["id"] for r in blind}
    assert all(r["draft"] == drafts[r["id"]] for r in hidden)


def test_make_sheets_requires_every_draft(tmp_path):
    rows = _rows({b: 1 for b in TEST_BUSINESSES + DEV_BUSINESSES})
    with pytest.raises(ValueError, match="thiếu nháp"):
        make_sheets(rows, {}, tmp_path, n_dev=2, n_blind=2)


def test_make_sheets_refuses_to_overwrite(tmp_path):
    rows = _rows({b: 2 for b in TEST_BUSINESSES + DEV_BUSINESSES})
    drafts = {r["id"]: r["question"] for r in rows}
    make_sheets(rows, drafts, tmp_path, n_dev=2, n_blind=2)
    with pytest.raises(FileExistsError):
        make_sheets(rows, drafts, tmp_path, n_dev=2, n_blind=2)


def test_sheet_opens_in_excel_with_bom(tmp_path):
    rows = _rows({b: 2 for b in TEST_BUSINESSES + DEV_BUSINESSES})
    out = make_sheets(rows, {r["id"]: r["question"] for r in rows}, tmp_path, n_dev=2, n_blind=2)
    assert out["dev"].read_bytes()[:3] == b"\xef\xbb\xbf"
    with open(out["dev"], encoding="utf-8-sig", newline="") as f:
        assert next(csv.reader(f)) == ["id", "business_id", "original", "draft", "gold", "done", "note"]


def test_notes_go_to_drafted_sheets_but_not_blind(tmp_path):
    rows = _rows({b: 2 for b in TEST_BUSINESSES + DEV_BUSINESSES})
    drafts = {r["id"]: r["question"] for r in rows}
    notes = {r["id"]: "khó: th" for r in rows}
    out = make_sheets(rows, drafts, tmp_path, notes=notes, n_dev=2, n_blind=2)
    assert all(r["note"] == "" for r in read_sheet(out["blind"]))
    assert all(r["note"] == "khó: th" for r in read_sheet(out["blind_drafts"]) + read_sheet(out["test_rest"]))
