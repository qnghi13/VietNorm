"""Demo chạy thật: `python -m vlnorm.demo_app` + llama-server + gemma-3-270m (model SWA nhỏ, chưa tinh chỉnh nên câu
ra vô nghĩa — test chỉ kiểm tra đường ống, không kiểm tra chất lượng).

`LLAMA_CPP_DIR=~/llama.cpp pytest -m slow tests/test_demo_smoke.py`
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vlnorm import REPO_ROOT

pytestmark = pytest.mark.slow

LLAMA = Path(os.environ.get("LLAMA_CPP_DIR", "")).expanduser()
SERVER = LLAMA / "build/bin/llama-server"
PORT, LLAMA_PORT = 7870, 8187


def _get(url: str, timeout: float = 5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _post(text: str) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/normalize", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("LLAMA_CPP_DIR") or not SERVER.exists():
        pytest.skip("cần LLAMA_CPP_DIR trỏ tới llama.cpp đã build (build/bin/llama-server)")
    from huggingface_hub import hf_hub_download, snapshot_download

    env = {
        **os.environ,
        "MODEL_PATH": hf_hub_download("unsloth/gemma-3-270m-it-GGUF", "gemma-3-270m-it-Q8_0.gguf"),
        "TOKENIZER_DIR": snapshot_download("unsloth/gemma-3-270m-it", allow_patterns=["*.json", "*.jinja", "*.model"]),
        "LLAMA_SERVER": str(SERVER), "STATIC_DIR": str(REPO_ROOT / "demo" / "static"),
        "PORT": str(PORT), "LLAMA_PORT": str(LLAMA_PORT), "THREADS": "2",
    }
    proc = subprocess.Popen([sys.executable, "-m", "vlnorm.demo_app"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 180
    while True:
        try:
            if _get(f"http://127.0.0.1:{PORT}/api/health")["ready"]:
                break
        except OSError:
            pass
        assert proc.poll() is None and time.time() < deadline, "demo_app không sẵn sàng"
        time.sleep(1)
    yield {"proc": proc, "tok_dir": env["TOKENIZER_DIR"]}
    if proc.poll() is None:
        proc.kill()


def test_index_and_one_sentence(app):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=5) as r:
        assert b"ViLexNorm" in r.read()
    status, body = _post("z anh mua dthoai k")
    assert status == 200 and len(body["tokens"]) == 5


def test_two_concurrent_requests(app):
    with ThreadPoolExecutor(2) as ex:
        results = list(ex.map(_post, ["hoc hoi di anh ban", "a tí a tèo a nào e cũng wuý"]))
    assert [s for s, _ in results] == [200, 200]  # một slot: yêu cầu thứ hai xếp hàng, không lỗi


def test_prompt_prefix_is_reused(app):
    from transformers import AutoTokenizer

    from vlnorm.serving import prompt_ids

    text = "Đáng iu zữ z chừi"
    status, body = _post(text)
    full = len(prompt_ids(AutoTokenizer.from_pretrained(app["tok_dir"]), text, "sentence"))
    assert status == 200 and body["prompt_tokens"] < full  # system prompt + khung chat lấy từ cache


def test_llama_server_dies_with_app(app):
    # Space: app chết thì llama-server cũng phải chết (không để tiến trình mồ côi giữ cổng / RAM)
    app["proc"].send_signal(signal.SIGKILL)
    app["proc"].wait(10)
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            _get(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=1)
        except OSError:
            return
        time.sleep(0.5)
    pytest.fail("llama-server vẫn chạy sau khi demo_app bị kill")
