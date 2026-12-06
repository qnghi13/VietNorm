"""Áp lại postprocess lên output thô (`raw`) đã lưu rồi chấm điểm lại, không cần sinh lại.

python -m vlnorm.rescore results/bartpho_s42 results/vit5_s42 ...

Dùng khi đổi prompts.postprocess, hoặc cho file seq2seq cũ (trước khi seq2seq dùng postprocess:
khi đó raw == pred = output thô của model). `output_format` lấy từ <run>/config.json (mặc định "sentence").
Ghi đè <run>/<split>.jsonl và <run>/<split>_metrics.json cho mỗi split có file prediction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vlnorm.data import load_split
from vlnorm.evaluate import evaluate_file
from vlnorm.io_utils import read_raws, save_json, write_preds
from vlnorm.prompts import postprocess


def rescore_run(run_dir: Path, n_bootstrap: int = 1000) -> dict[str, dict]:
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    output_format = config.get("output_format", "sentence")
    results = {}
    for split in ("dev", "test"):
        pred_path = run_dir / f"{split}.jsonl"
        if not pred_path.exists():
            continue
        pairs = load_split(split)
        raws = read_raws(pred_path, n_expected=len(pairs))
        preds = [postprocess(p.original, raw, output_format) for p, raw in zip(pairs, raws)]
        write_preds(pred_path, preds, raws=raws)
        metrics = evaluate_file(split, pred_path, n_bootstrap=n_bootstrap)
        save_json(run_dir / f"{split}_metrics.json", metrics)
        results[split] = metrics
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    for run in args.runs:
        for split, m in rescore_run(run).items():
            print(f"{run.name} {split}: ERR={m['err']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}")


if __name__ == "__main__":
    main()
