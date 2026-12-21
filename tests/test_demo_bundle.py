import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlnorm.demo_bundle import PLACEHOLDER_REPO, bundle

SENTENCE = "z anh mua dthoai k"


def _gemma_tok_dir() -> Path | None:
    snaps = sorted((Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots").glob("*/"))
    return snaps[-1] if snaps and (snaps[-1] / "tokenizer.json").exists() else None


def test_bundle_contents(tmp_path):
    out = bundle(tmp_path / "space", model_repo="u/m")
    for f in ("Dockerfile", "README.md", "static/index.html", "static/app.js", "static/data.json",
              "vlnorm/__init__.py", "vlnorm/serving.py", "vlnorm/demo_app.py", "vlnorm/prompts.py"):
        assert (out / f).exists(), f
    for f in ("gguf.py", "infer_llm.py", "hf_utils.py", "train_lora.py"):
        assert not (out / "vlnorm" / f).exists(), f  # kéo theo torch


def test_bundle_fills_model_repo(tmp_path):
    out = bundle(tmp_path / "space", model_repo="someone/vilexnorm-gguf")
    assert "ARG MODEL_REPO=someone/vilexnorm-gguf" in (out / "Dockerfile").read_text()
    assert "- someone/vilexnorm-gguf" in (out / "README.md").read_text()
    assert PLACEHOLDER_REPO not in (out / "Dockerfile").read_text() + (out / "README.md").read_text()


def test_space_readme_metadata(tmp_path):
    head = (bundle(tmp_path / "space", model_repo="u/m") / "README.md").read_text().split("---")[1]
    for line in ("sdk: docker", "app_port: 7860", "license: cc-by-nc-sa-4.0"):
        assert line in head


def test_bundle_runs_without_torch(tmp_path):
    tok_dir = _gemma_tok_dir()
    if tok_dir is None:
        pytest.skip("không có tokenizer Gemma 4 trong HF cache")
    from transformers import AutoTokenizer

    from vlnorm.serving import prompt_ids

    want = prompt_ids(AutoTokenizer.from_pretrained(tok_dir), SENTENCE, "sentence")
    out = bundle(tmp_path / "space", model_repo="u/m")
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import vlnorm, vlnorm.demo_app\n"
        f"assert vlnorm.__file__.startswith({str(out)!r}), vlnorm.__file__\n"
        "from transformers import AutoTokenizer\n"
        "from vlnorm.serving import prompt_ids\n"
        f"print(prompt_ids(AutoTokenizer.from_pretrained({str(tok_dir)!r}), {SENTENCE!r}, 'sentence'))"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(out)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == str(want)  # image không torch dựng đúng prompt như lúc chấm dev


def test_zerogpu_bundle(tmp_path):
    import ast

    from vlnorm.demo_bundle import bundle

    out = bundle(tmp_path / "zg", target="zerogpu")
    files = {p.name for p in (out / "vlnorm").glob("*.py")}
    for f in (out / "vlnorm").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vlnorm."):
                assert node.module.split(".")[1] + ".py" in files, (f.name, node.module)
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme and "sdk_version: 6.33.0" in readme and 'python_version: "3.12"' in readme
    req = (out / "requirements.txt").read_text(encoding="utf-8").split()
    assert "transformers==5.25.1" in req and not any(r.startswith(("torch", "gradio", "spaces")) for r in req)
    assert (out / "static" / "app.js").exists() and "space_app" in (out / "app.py").read_text(encoding="utf-8")
    assert not (out / "Dockerfile").exists()
    # chế độ Kinh doanh: space_app đọc từ điển ở <space>/domains/ban_hang.yaml (đúng file đã chấm)
    from vlnorm import REPO_ROOT

    assert "glossary.py" in files
    assert (out / "domains" / "ban_hang.yaml").read_bytes() == (REPO_ROOT / "domains" / "ban_hang.yaml").read_bytes()


def test_zerogpu_requirements_match_constraints():
    from vlnorm import REPO_ROOT

    pins = {l.split("==")[0]: l for l in (REPO_ROOT / "constraints-kaggle.txt").read_text().split() if "==" in l}
    for req in (REPO_ROOT / "demo" / "zerogpu" / "requirements.txt").read_text().split():
        assert req == pins[req.split("==")[0]], req  # Space chạy đúng phiên bản HF stack đã train/chấm điểm
