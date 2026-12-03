"""vlnorm: chuẩn hóa văn bản mạng xã hội tiếng Việt."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Trên Kaggle đặt VLNORM_DATA_DIR=/kaggle/working/data/raw (thư mục repo có thể chỉ đọc).
DATA_DIR = Path(os.environ.get("VLNORM_DATA_DIR", REPO_ROOT / "data" / "raw"))
