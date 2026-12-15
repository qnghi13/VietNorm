"""Giai đoạn B: câu hỏi gửi DA-Agent (bộ public test dataset1), chia dev/test và tạo file gán nhãn.

Thiết kế: docs/superpowers/specs/2026-12-15-da-queries-normalization-design.md. Quy tắc gán: docs/annotation-guidelines.md.
Chỉ dùng dataset1; dataset2 (private test của cuộc thi) không dùng vào việc gì. Câu hỏi và file gán nhãn nằm trong
data/ (không commit).

python -m vlnorm.da_data sheets --questions data/new/dataset1/questions.jsonl \\
    --drafts <drafts.jsonl ngoài data/labeling> --out data/labeling
→ test_blind.csv          50 câu test gán TRƯỚC, không có nháp
  test_rest.csv           các câu test còn lại, gold điền sẵn bằng nháp
  dev.csv                 100 câu dev, gold điền sẵn bằng nháp
  HIDDEN_test_blind_drafts.csv   nháp của 50 câu gán mù: KHÔNG mở trước khi gán xong test_blind.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

# Kết quả của split_businesses(dataset1) với min_test=550, seed=0 (test giữ đúng danh sách này, xem test_da_data)
TEST_BUSINESSES = ["dev_002", "dev_003", "dev_004", "dev_006", "dev_008", "dev_010", "dev_011", "dev_012"]
DEV_BUSINESSES = ["dev_001", "dev_005", "dev_007", "dev_009", "dev_013", "dev_014"]

COLUMNS = ["id", "business_id", "original", "draft", "gold", "done", "note"]
SHEETS = {
    "blind": "test_blind.csv",
    "test_rest": "test_rest.csv",
    "dev": "dev.csv",
    "blind_drafts": "HIDDEN_test_blind_drafts.csv",
}


def load_questions(path: str | Path) -> list[dict]:
    """Đọc questions.jsonl; câu hỏi chuẩn hóa NFC (như load_split của ViLexNorm)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                r["question"] = unicodedata.normalize("NFC", r["question"])
                rows.append(r)
    return rows


def split_businesses(rows: list[dict], min_test: int = 550, seed: int = 0) -> tuple[list[str], list[str]]:
    """Chia business (không chia câu: câu của một shop cùng mẫu). Xáo danh sách business đã sắp xếp bằng seed, lấy dần
    vào test tới khi đủ min_test câu; phần còn lại là dev."""
    counts = Counter(r["business_id"] for r in rows)
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    test, n = [], 0
    for b in order:
        if n >= min_test:
            break
        test.append(b)
        n += counts[b]
    return test, sorted(b for b in counts if b not in test)


def _write(path: Path, rows: list[dict]) -> None:
    # utf-8-sig: Excel mở đúng tiếng Việt
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_sheet(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_sheets(
    rows: list[dict],
    drafts: dict[str, str],
    out_dir: str | Path,
    notes: dict[str, str] | None = None,
    n_dev: int = 100,
    n_blind: int = 50,
    seed_dev: int = 0,
    seed_blind: int = 1,
) -> dict[str, Path]:
    """Tạo các file gán nhãn (xem docstring module). Không ghi đè file đã có: nhãn gán tay không được mất."""
    test = [r for r in rows if r["business_id"] in TEST_BUSINESSES]
    dev = random.Random(seed_dev).sample([r for r in rows if r["business_id"] in DEV_BUSINESSES], n_dev)
    blind_ids = {r["id"] for r in random.Random(seed_blind).sample(test, n_blind)}

    missing = [r["id"] for r in test + dev if r["id"] not in drafts]
    if missing:
        raise ValueError(f"thiếu nháp cho {len(missing)} câu, ví dụ {missing[:3]}")

    out_dir = Path(out_dir)
    paths = {k: out_dir / name for k, name in SHEETS.items()}
    existing = [p for p in paths.values() if p.exists()]
    if existing:
        raise FileExistsError(f"đã có {existing[0]}: không ghi đè file gán nhãn")
    out_dir.mkdir(parents=True, exist_ok=True)

    notes = notes or {}

    def row(r: dict, draft: str, gold: str, note: str) -> dict:
        return {"id": r["id"], "business_id": r["business_id"], "original": r["question"],
                "draft": draft, "gold": gold, "done": "", "note": note}

    def drafted(r: dict) -> dict:  # gold điền sẵn bằng nháp; ghi chú của nháp ("khó: …") vào cột note
        return row(r, drafts[r["id"]], drafts[r["id"]], notes.get(r["id"], ""))

    _write(paths["blind"], [row(r, "", "", "") for r in test if r["id"] in blind_ids])  # không lộ cả ghi chú
    _write(paths["blind_drafts"], [drafted(r) for r in test if r["id"] in blind_ids])
    _write(paths["test_rest"], [drafted(r) for r in test if r["id"] not in blind_ids])
    _write(paths["dev"], [drafted(r) for r in dev])
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheets", help="tạo file gán nhãn")
    s.add_argument("--questions", default="data/new/dataset1/questions.jsonl")
    s.add_argument("--drafts", required=True, help='JSONL {"id", "draft", "note"?}; chứa nháp của câu gán mù, để ngoài data/labeling')
    s.add_argument("--out", default="data/labeling")
    args = ap.parse_args(argv)

    rows = load_questions(args.questions)
    with open(args.drafts, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    drafts = {d["id"]: unicodedata.normalize("NFC", d["draft"]) for d in items}
    notes = {d["id"]: d["note"] for d in items if d.get("note")}
    for name, path in make_sheets(rows, drafts, args.out, notes=notes).items():
        print(f"→ {path} ({len(read_sheet(path))} câu)")


if __name__ == "__main__":
    main()
