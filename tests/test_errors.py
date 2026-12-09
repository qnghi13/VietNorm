import csv

from vlnorm.errors import (
    case_only,
    change_bucket,
    classify,
    sample_error_rows,
    token_errors,
    tone_placement_only,
)


def test_tone_placement_only():
    assert tone_placement_only("hoà", "hòa")  # kiểu cũ / kiểu mới, cùng dấu huyền
    assert tone_placement_only("thuý", "thúy")
    assert tone_placement_only("Hoà bình", "Hòa bình")  # g_i có thể nhiều âm tiết
    assert not tone_placement_only("má", "mà")  # khác dấu thanh → lỗi thật
    assert not tone_placement_only("hoà", "hoa")  # thiếu dấu → lỗi thật
    assert not tone_placement_only("hòa", "hòa")  # giống nhau → không phải lỗi


def test_case_only():
    assert case_only("Hà", "hà")
    assert not case_only("hà", "hà")
    assert not case_only("Ha", "hà")


def test_classify():
    assert classify("k", "không", "không") is None  # đúng
    assert classify("k", "không", "k") == "bo_sot"  # cần sửa mà giữ nguyên
    assert classify("ok", "ok", "được") == "sua_qua_tay"  # không cần sửa mà lại sửa
    assert classify("k", "không", "khi") == "sua_sai"  # có sửa nhưng sửa sai


def test_token_errors_aligned_to_original():
    errs = token_errors(["k bt dau"], ["không biết đâu"], ["không bt đâu"])
    assert [(e.sent_id, e.index, e.original, e.gold, e.pred, e.kind) for e in errs] == [
        (0, 1, "bt", "biết", "bt", "bo_sot")
    ]


def test_token_errors_flags_tone_placement():
    (err,) = token_errors(["hoà"], ["hoà"], ["hòa"])
    assert err.kind == "sua_qua_tay" and err.tone_only and not err.case_only


def test_change_bucket():
    assert change_bucket("a b c d", "a b c d") == "0%"
    ten = [f"t{i}" for i in range(10)]
    assert change_bucket(" ".join(ten), " ".join(["x"] + ten[1:])) == "0–10%"  # 1/10 = 10%
    assert change_bucket("a b c d", "x b c d") == "20–30%"  # 25%
    assert change_bucket("a b", "x y") == ">30%"


def test_sample_error_rows_only_wrong_sentences_and_deterministic():
    originals = ["k bt", "ok", "dc r", "a"]
    golds = ["không biết", "ok", "được rồi", "a"]
    preds = ["không biết", "ok", "dc rồi", "b"]  # câu 0, 1 đúng hết; câu 2, 3 có lỗi
    rows = sample_error_rows(originals, golds, preds, n=10, seed=0)
    assert [r["id"] for r in rows] == [2, 3]  # chỉ câu có lỗi, sắp theo id
    assert rows[0]["wrong_tokens"] == "dc → được (pred: dc)"
    assert rows[0]["category"] == "" and rows[0]["note"] == ""
    assert sample_error_rows(originals, golds, preds, n=1, seed=0) == sample_error_rows(
        originals, golds, preds, n=1, seed=0
    )
    assert len(sample_error_rows(originals, golds, preds, n=1, seed=0)) == 1


def test_sample_error_rows_csv_columns(tmp_path):
    from vlnorm.errors import write_error_csv

    path = tmp_path / "x.csv"
    write_error_csv(path, sample_error_rows(["k"], ["không"], ["k"], n=5, seed=0))
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["id", "original", "gold", "pred", "wrong_tokens", "category", "note"]
        assert len(list(reader)) == 1


def test_familiarity_groups_from_train():
    from vlnorm.data import Pair
    from vlnorm.error_report import familiarity, train_targets

    train = [Pair("k bt", "không biết"), Pair("k bt", "không biết"), Pair("m đi", "mày đi"), Pair("m đi", "mình đi")]
    targets = train_targets(train)
    assert familiarity("xyz", targets) == "la"  # chưa gặp trong train
    assert familiarity("m", targets) == "mo_ho"  # mày 50% / mình 50%
    assert familiarity("k", targets) == "quen"  # luôn → không
