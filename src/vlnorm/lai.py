"""Baseline Leave-As-Is: giữ nguyên câu gốc. ERR của nó luôn bằng 0.

python -m vlnorm.lai --split dev --out results/lai
"""

import argparse
from pathlib import Path

from vlnorm.data import load_split
from vlnorm.io_utils import write_preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--out", type=Path, default=Path("results/lai"))
    args = ap.parse_args()
    pairs = load_split(args.split)
    write_preds(args.out / f"{args.split}.jsonl", [p.original for p in pairs])
    print(f"Đã ghi {len(pairs)} dòng vào {args.out / f'{args.split}.jsonl'}")


if __name__ == "__main__":
    main()
