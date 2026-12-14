"""Gom thư mục để đẩy lên HF Space (Docker): `demo/` + các module `vlnorm` mà demo cần (không kéo theo torch).

`python -m vlnorm.demo_bundle --out build/space --model_repo <user>/<repo>` rồi đẩy `build/space` lên Space.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from vlnorm import REPO_ROOT

DEMO = REPO_ROOT / "demo"
PKG = Path(__file__).resolve().parent
# Chỉ các module thuần Python: serving/prompts/align/data không import torch (test_demo_bundle kiểm tra)
MODULES = ("__init__.py", "align.py", "data.py", "prompts.py", "serving.py", "demo_app.py")
PLACEHOLDER_REPO = "HF_USER/vilexnorm-gemma4-e2b-gguf"  # thay bằng repo model thật khi bundle


def bundle(out: Path, model_repo: str | None = None) -> Path:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(DEMO / "static", out / "static")
    for name in ("Dockerfile", "README.md"):
        text = (DEMO / name).read_text(encoding="utf-8")
        if model_repo:
            text = text.replace(PLACEHOLDER_REPO, model_repo)
        (out / name).write_text(text, encoding="utf-8")
    (out / "vlnorm").mkdir()
    for name in MODULES:
        shutil.copy2(PKG / name, out / "vlnorm" / name)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Gom thư mục HF Space cho demo")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "space")
    ap.add_argument("--model_repo", default=None, help="repo model GGUF trên HF Hub, vd user/vilexnorm-gemma4-e2b-gguf")
    args = ap.parse_args(argv)
    out = bundle(args.out, args.model_repo)
    if not args.model_repo:
        print(f"⚠ chưa có --model_repo: Dockerfile vẫn trỏ tới {PLACEHOLDER_REPO} (chỉ dùng để build thử với --build-arg)")
    print("đã gom:", out)


if __name__ == "__main__":
    main()
