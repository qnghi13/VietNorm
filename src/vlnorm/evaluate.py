"""CLI chấm điểm một file prediction.

python -m vlnorm.evaluate --split dev --pred results/<run>/dev.jsonl
→ in JSON và ghi results/<run>/dev_metrics.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from vlnorm.data import load_split
from vlnorm.io_utils import read_preds, save_json
from vlnorm.metrics import bootstrap_err, score


def evaluate_file(split: str, pred_path: Path, n_bootstrap: int = 1000, seed: int = 0) -> dict:
    pairs = load_split(split)
    originals = [p.original for p in pairs]
    golds = [p.normalized for p in pairs]
    preds = read_preds(pred_path, n_expected=len(pairs))
    result = dataclasses.asdict(score(originals, golds, preds))
    if n_bootstrap > 0:
        result["err_ci"] = list(bootstrap_err(originals, golds, preds, n=n_bootstrap, seed=seed))
    result["split"] = split
    result["pred_file"] = str(pred_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="mặc định: <thư mục pred>/<split>_metrics.json")
    ap.add_argument("--bootstrap", type=int, default=1000, help="0 để tắt khoảng tin cậy")
    args = ap.parse_args()

    result = evaluate_file(args.split, args.pred, n_bootstrap=args.bootstrap)
    out = args.out or args.pred.parent / f"{args.split}_metrics.json"
    save_json(out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
