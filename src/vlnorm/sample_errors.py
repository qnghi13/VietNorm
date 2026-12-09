"""Task 10: lấy mẫu câu có lỗi ra CSV để gán nhãn tay (cột category, note).

python -m vlnorm.sample_errors --split dev --pred results/qwen7b_r16_s42/dev.jsonl --n 100 --seed 0 \
    --out results/error_analysis/dev_sample_qwen7b_r16_s42.csv

Nhãn category dùng một trong: phuong_ngu, tieng_long, bien_dang, nhap_nhang, sua_qua_tay, bo_sot, gold_sai,
dau_thanh_cu_moi (xem LABELS).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vlnorm.data import load_split
from vlnorm.errors import sample_error_rows, write_error_csv
from vlnorm.io_utils import read_preds

LABELS = {
    "phuong_ngu": "từ địa phương (vd: hông → không, dzậy → vậy)",
    "tieng_long": "tiếng lóng, teencode, viết tắt mạng (vd: ib, cmt, j)",
    "bien_dang": "biến dạng chính tả cố ý (kéo dài, thay chữ: đi iiii, bít → biết)",
    "nhap_nhang": "có nhiều cách chuẩn hóa hợp lý; pred cũng chấp nhận được",
    "sua_qua_tay": "model sửa token không cần sửa (đổi từ, thêm/bớt từ)",
    "bo_sot": "model bỏ qua token cần sửa",
    "gold_sai": "nhãn gold sai hoặc thiếu nhất quán; pred đúng hơn",
    "dau_thanh_cu_moi": "chỉ khác vị trí dấu thanh (hoà / hòa)",
    "loi_sinh": "model sinh bậy: lẫn chữ nước ngoài, lặp hoặc bịa thêm chữ không có trong câu",
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    pairs = load_split(args.split)
    preds = read_preds(args.pred, n_expected=len(pairs))
    rows = sample_error_rows([p.original for p in pairs], [p.normalized for p in pairs], preds, args.n, args.seed)
    write_error_csv(args.out, rows)
    print(f"{len(rows)} câu có lỗi → {args.out}")


if __name__ == "__main__":
    main()
