"""Đọc/ghi file prediction JSONL theo format chung của repo.

Mỗi dòng: {"id": int, "pred": str, "raw": str}
- id: thứ tự câu trong split (0..n-1)
- pred: câu đã chuẩn hóa (sau postprocess) — thứ được chấm điểm
- raw: output thô của model (để chấm lại khi đổi postprocess)
"""

from __future__ import annotations

import json
from pathlib import Path


def write_preds(path: Path, preds: list[str], raws: list[str] | None = None) -> None:
    path = Path(path)
    if raws is not None and len(raws) != len(preds):
        raise ValueError(f"preds có {len(preds)} dòng nhưng raws có {len(raws)} dòng")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, pred in enumerate(preds):
            raw = raws[i] if raws is not None else pred
            f.write(json.dumps({"id": i, "pred": pred, "raw": raw}, ensure_ascii=False) + "\n")


def read_records(path: Path, n_expected: int) -> list[dict]:
    """Đọc toàn bộ record. Báo lỗi nếu thiếu/thừa dòng hoặc id không đúng 0..n-1."""
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) != n_expected:
        raise ValueError(f"{path}: có {len(records)} dòng, cần {n_expected}")
    ids = [r.get("id") for r in records]
    if ids != list(range(n_expected)):
        bad = next(i for i, x in enumerate(ids) if x != i)
        raise ValueError(f"{path}: id ở dòng {bad} là {ids[bad]!r}, cần {bad} (id phải là 0..n-1 theo thứ tự)")
    for r in records:
        if not isinstance(r.get("pred"), str):
            raise ValueError(f"{path}: id {r['id']} thiếu trường 'pred' kiểu chuỗi")
    return records


def read_preds(path: Path, n_expected: int) -> list[str]:
    return [r["pred"] for r in read_records(path, n_expected)]


def read_raws(path: Path, n_expected: int) -> list[str]:
    return [r.get("raw", r["pred"]) for r in read_records(path, n_expected)]


def save_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
