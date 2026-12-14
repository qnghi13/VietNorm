import json
import re

import pytest

from vlnorm.space_app import error_code, gpu_seconds, handle


def call(text, generate, id_=7):
    return json.loads(handle(json.dumps({"id": id_, "text": text}), generate))


def test_handle_returns_result_with_tiles():
    r = call("z anh mua dthoai k", lambda s: "vậy anh mua điện thoại không")
    assert r["id"] == 7 and r["result"]["normalized"] == "vậy anh mua điện thoại không"
    assert [t["out"] for t in r["result"]["tokens"]][:4] == ["vậy", "anh", "mua", "điện thoại"]
    assert r["result"]["seconds"] >= 0 and "gold" not in r["result"]


def test_handle_input_errors():
    assert call("   ", lambda s: s)["error"] == "empty"
    assert call("a" * 301, lambda s: s)["error"] == "too_long"
    assert call("a" * 300, lambda s: s)["result"]["normalized"] == "a" * 300
    assert json.loads(handle("not json", lambda s: s)) == {"id": None, "error": "empty"}


class ZeroGPUQuotaExceeded(Exception): ...


class ZeroGPUIllegalDuration(Exception): ...


@pytest.mark.parametrize("exc", [
    ZeroGPUQuotaExceeded("You have exceeded your ZeroGPU runs limit"),
    ZeroGPUQuotaExceeded("You have exceeded your free ZeroGPU quota (8s requested vs. 3s left). Try again in 1:00:00"),
    ZeroGPUIllegalDuration("The requested GPU duration (99s) is larger than the maximum allowed"),
    RuntimeError("Space app has reached its GPU limit. Try again later"),
])
def test_quota_errors_map_to_quota(exc):
    assert error_code(exc) == "quota"

    def boom(s):
        raise exc

    assert call("hello", boom)["error"] == "quota"


def test_other_errors_are_model_error():
    def boom(s):
        raise RuntimeError("CUDA error: device-side assert")

    assert call("hello", boom)["error"] == "model_error"


def test_gpu_seconds_bounds(monkeypatch):
    assert gpu_seconds("a" * 10) == 4 and gpu_seconds("a" * 300) == 13
    monkeypatch.setenv("DUR_BASE", "2")
    monkeypatch.setenv("DUR_PER_CHAR", "0")
    assert gpu_seconds("a" * 300) == 2


def test_space_app_imports_without_torch():
    import subprocess
    import sys

    code = "import sys; sys.modules['torch'] = None; sys.modules['gradio'] = None; import vlnorm.space_app"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


STATIC = __import__("vlnorm").REPO_ROOT / "demo" / "static"


def test_page_parts():
    from vlnorm.space_app import page_parts

    p = page_parts(STATIC)
    assert 'id="tiles"' in p["html"] and "<script" not in p["html"] and not re.search(r"<head[\s>]", p["html"])
    assert "${" not in p["html"] and "{{" not in p["html"] and "`" not in p["html"]  # html_template là template JS
    assert "startVietNorm(" in p["js"] and '"backend": "zerogpu"' in p["js"]
    assert "gradioTransport(props, trigger, watch)" in p["js"] and p["js"].index("VN_EMBEDDED") < p["js"].index("function startVietNorm")
    assert "Be+Vietnam+Pro" in p["head"] and ".grid-floor" in p["css"]


def test_demo_event_roundtrip():
    pytest.importorskip("gradio")
    from gradio_client import Client

    from vlnorm.space_app import build_demo

    demo = build_demo(lambda s: s.upper(), STATIC)
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
    try:
        out = json.loads(Client(url, verbose=False).predict(json.dumps({"id": 1, "text": "abc"}), api_name="/normalize"))
        assert out == {"id": 1, "result": out["result"]} and out["result"]["normalized"] == "ABC"
    finally:
        demo.close()
