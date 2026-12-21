"""Gom thư mục để đẩy lên HF Space: trang `demo/static` + các module `vlnorm` mà Space cần.

- `--target zerogpu` (mặc định, Space hiện tại): Gradio + ZeroGPU, `demo/zerogpu/` (app.py, requirements, README).
  `python -m vlnorm.demo_bundle --out build/space_zerogpu` rồi `hf upload <user>/VietNorm build/space_zerogpu .
  --repo-type space`.
- `--target docker`: FastAPI + llama.cpp trên CPU (cần HF PRO từ 12/2026), không kéo theo torch.
  `python -m vlnorm.demo_bundle --target docker --out build/space --model_repo <user>/<repo>`.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from vlnorm import REPO_ROOT

DEMO = REPO_ROOT / "demo"
PKG = Path(__file__).resolve().parent
# Docker: chỉ các module thuần Python — serving/prompts/align/data không import torch (test_demo_bundle kiểm tra)
MODULES = ("__init__.py", "align.py", "data.py", "prompts.py", "serving.py", "demo_app.py")
# ZeroGPU: thêm phần nạp model (hf_utils, infer_llm và các module nó import); test kiểm tra đủ mọi import vlnorm.*
ZEROGPU_MODULES = (*MODULES, "space_app.py", "glossary.py", "hf_utils.py", "infer_llm.py", "evaluate.py", "io_utils.py",
                   "metrics.py")
GLOSSARY = REPO_ROOT / "domains" / "ban_hang.yaml"
PLACEHOLDER_REPO = "HF_USER/vilexnorm-gemma4-e2b-gguf"  # thay bằng repo model thật khi bundle


def bundle(out: Path, model_repo: str | None = None, target: str = "docker") -> Path:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(DEMO / "static", out / "static")
    if target == "zerogpu":
        for name in ("app.py", "requirements.txt", "README.md"):
            shutil.copy2(DEMO / "zerogpu" / name, out / name)
        (out / "vlnorm").mkdir()
        for name in ZEROGPU_MODULES:
            shutil.copy2(PKG / name, out / "vlnorm" / name)
        (out / "domains").mkdir()  # từ điển của chế độ Kinh doanh (space_app.default_glossary_path)
        shutil.copy2(GLOSSARY, out / "domains" / GLOSSARY.name)
        return out
    if target != "docker":
        raise ValueError(f"target không hợp lệ: {target}")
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
    ap.add_argument("--target", choices=("zerogpu", "docker"), default="zerogpu")
    ap.add_argument("--out", type=Path, default=None, help="mặc định build/space_zerogpu hoặc build/space")
    ap.add_argument("--model_repo", default=None, help="(docker) repo model GGUF trên HF Hub")
    args = ap.parse_args(argv)
    out_dir = args.out or REPO_ROOT / "build" / ("space_zerogpu" if args.target == "zerogpu" else "space")
    out = bundle(out_dir, args.model_repo, args.target)
    if args.target == "docker" and not args.model_repo:
        print(f"⚠ chưa có --model_repo: Dockerfile vẫn trỏ tới {PLACEHOLDER_REPO} (chỉ dùng để build thử với --build-arg)")
    print("đã gom:", out)


if __name__ == "__main__":
    main()
