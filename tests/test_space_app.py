import json
import re

import pytest

from vlnorm.space_app import error_code, gpu_seconds, handle

G = {"dt": ["doanh thu", "điện thoại"], "th": ["tháng"], "ck": ["chuyển khoản"]}


def call(text, generate, id_=7, mode=None, glossary=G):
    req = {"id": id_, "text": text, **({"mode": mode} if mode is not None else {})}
    return json.loads(handle(json.dumps(req), generate, glossary))


class Recorder:
    """generate giả: ghi lại (câu, ô từ điển) nhận được, trả output cố định hoặc câu gốc."""

    def __init__(self, output=None):
        self.calls, self.output = [], output

    def __call__(self, text, glossary):
        self.calls.append((text, glossary))
        return text if self.output is None else self.output


def test_handle_returns_result_with_tiles():
    r = call("z anh mua dthoai k", lambda s, g: "vậy anh mua điện thoại không")
    assert r["id"] == 7 and r["result"]["normalized"] == "vậy anh mua điện thoại không"
    assert [t["out"] for t in r["result"]["tokens"]][:4] == ["vậy", "anh", "mua", "điện thoại"]
    assert r["result"]["seconds"] >= 0 and "gold" not in r["result"]


def test_handle_input_errors():
    assert call("   ", lambda s, g: s)["error"] == "empty"
    assert call("a" * 301, lambda s, g: s)["error"] == "too_long"
    assert call("a" * 300, lambda s, g: s)["result"]["normalized"] == "a" * 300
    assert json.loads(handle("not json", lambda s, g: s, G)) == {"id": None, "error": "empty"}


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

    def boom(s, g):
        raise exc

    assert call("hello", boom)["error"] == "quota"


def test_other_errors_are_model_error():
    def boom(s, g):
        raise RuntimeError("CUDA error: device-side assert")

    assert call("hello", boom)["error"] == "model_error"


class ZeroGPUTaskAborted(Exception): ...


class ZeroGPUQueueTimeout(Exception): ...


class ZeroGPUClientError(Exception): ...


@pytest.mark.parametrize("exc, code", [
    # chạy quá thời gian GPU đã xin: thử lại y hệt cũng hỏng, nên không phải "model không phản hồi"
    (ZeroGPUTaskAborted("GPU task aborted"), "gpu_timeout"),
    # hết GPU trong pool: lỗi tạm thời của ZeroGPU, không phải của model
    (ZeroGPUQueueTimeout("No GPU was available after 60s. Retry later"), "busy"),
    (ZeroGPUClientError("No GPU was available"), "busy"),
    (RuntimeError("No GPU was available after 60s"), "busy"),
])
def test_gpu_errors_map_to_their_own_codes(exc, code):
    assert error_code(exc) == code

    def boom(s, g):
        raise exc

    assert call("hello", boom)["error"] == code


def test_logging_does_not_enable_library_info(monkeypatch):
    # spaces gửi X-IP-Token của người xem trong query của POST /schedule; httpx ghi URL đầy đủ ở mức INFO
    import logging

    from vlnorm.space_app import setup_logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.WARNING)
    project = logging.getLogger("vlnorm")
    monkeypatch.setattr(project, "handlers", [])
    monkeypatch.setattr(project, "level", logging.NOTSET)
    monkeypatch.setattr(project, "propagate", True)
    setup_logging()
    assert root.level == logging.WARNING
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)
    assert logging.getLogger("vlnorm.space").isEnabledFor(logging.INFO)


def test_model_sources_pinned():
    import inspect

    from vlnorm import space_app

    assert re.fullmatch(r"[0-9a-f]{40}", space_app.BASE_REVISION)
    assert re.fullmatch(r"[0-9a-f]{40}", space_app.MODEL_REVISION)
    assert re.fullmatch(r"[0-9a-f]{64}", space_app.ADAPTER_SHA256)
    assert space_app.ADAPTER_SHA256.startswith("2bcdc79d") and space_app.ADAPTER_SUBDIR == "adapter_da"
    src = inspect.getsource(space_app.load_model)
    assert src.count("revision=BASE_REVISION") == 2  # tokenizer và model
    assert "revision=MODEL_REVISION" in src and "check_adapter(" in src and "ADAPTER_SUBDIR" in src


def test_check_adapter(tmp_path):
    import hashlib

    from vlnorm.space_app import check_adapter

    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    check_adapter(tmp_path, hashlib.sha256(b"weights").hexdigest())
    with pytest.raises(ValueError, match="sha256"):
        check_adapter(tmp_path, hashlib.sha256(b"other").hexdigest())


def test_gpu_seconds_bounds(monkeypatch):
    assert gpu_seconds("a" * 10) == 4 and gpu_seconds("a" * 300) == 13
    # Kinh doanh: output dài hơn (mở rộng viết tắt) → xin nhiều hơn theo số ký tự (DUR_PER_CHAR_BUSINESS 0.08).
    # Đo trên Space: câu 286 ký tự (16 mục từ điển) mất 19.5 s tính cả lúc chờ GPU, vừa lọt slot 18 s của mức 0.05.
    assert gpu_seconds("a" * 300, "dt = doanh thu") == 28 and gpu_seconds("a" * 10, "x") == 5
    monkeypatch.setenv("DUR_BASE", "2")
    monkeypatch.setenv("DUR_PER_CHAR", "0")
    assert gpu_seconds("a" * 300) == 2


def test_space_app_imports_without_torch():
    import subprocess
    import sys

    code = "import sys; sys.modules['torch'] = None; sys.modules['gradio'] = None; import vlnorm.space_app, vlnorm.glossary"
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
    # CSS reset của Gradio (".gradio-container-x button", "... h1") nạp SAU css của trang trên Space thật: mọi quy tắc
    # của trang phải mang #vn-root để luôn thắng (trước đây tiêu đề còn 14px, nút "Chuẩn hóa" mất nền)
    assert "#vn-root .go {" in p["css"] and "#vn-root .hero h1 {" in p["css"] and "#vn-root .chip {" in p["css"]
    assert not re.search(r"^\.(go|chip|hero) ", p["css"], re.M)


def test_scope_css():
    from vlnorm.space_app import scope_css

    css = ("/* chú thích { } */\n:root { --a: 1; }\n* { box-sizing: border-box; }\nhtml, body { margin: 0; }\n"
           ".a, .b:hover { color: red; }\n@keyframes k { to { opacity: 0; } }\n@media (max-width: 640px) {\n  .a { x: 1; }\n}\n")
    out = scope_css(css)
    assert ":root { --a: 1; }" in out and "html, body { margin: 0; }" in out
    assert "#vn-root * { box-sizing: border-box; }" in out
    assert "#vn-root .a, #vn-root .b:hover { color: red; }" in out
    assert "@keyframes k { to { opacity: 0; } }" in out  # khung hình giữ nguyên
    assert "@media (max-width: 640px) {" in out and "#vn-root .a { x: 1; }" in out
    assert "chú thích" not in out


def test_demo_event_roundtrip():
    pytest.importorskip("gradio")
    from gradio_client import Client

    from vlnorm.space_app import build_demo

    demo = build_demo(lambda s, g: s.upper(), STATIC, G)
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
    try:
        req = json.dumps({"id": 1, "text": "abc", "mode": "business"})
        out = json.loads(Client(url, verbose=False).predict(req, api_name="/normalize"))
        assert out == {"id": 1, "result": out["result"]} and out["result"]["normalized"] == "ABC"
        assert out["result"]["mode"] == "business"
    finally:
        demo.close()


# ---------------------------------------------------------------- chế độ Mạng xã hội / Kinh doanh


def test_missing_mode_is_social():
    # trang cũ (trước v2) không gửi mode: chạy như Mạng xã hội, ô từ điển trống như lúc train
    gen = Recorder()
    r = call("dt th7 tang bn", gen)["result"]
    assert gen.calls == [("dt th7 tang bn", None)]
    assert r["mode"] == "social" and r["glossary"] == []


def test_business_glossary_entries_in_result():
    # khóa dính số / dấu câu khớp như da_eval: th7 → th
    gen = Recorder()
    r = call("dt th7 tang bn", gen, mode="business")["result"]
    assert gen.calls == [("dt th7 tang bn", "dt = doanh thu / điện thoại; th = tháng")]
    assert r["mode"] == "business"
    assert r["glossary"] == [{"key": "dt", "meanings": ["doanh thu", "điện thoại"]}, {"key": "th", "meanings": ["tháng"]}]


def test_business_without_match_uses_empty_slot():
    # không mục nào khớp → prompt y hệt lúc train ("(không có)"), trang báo không có mục nào
    gen = Recorder()
    r = call("hom nay ban dc ko", gen, mode="business")["result"]
    assert gen.calls == [("hom nay ban dc ko", None)] and r["glossary"] == []


def test_unknown_mode_is_model_error():
    gen = Recorder()
    assert call("dt", gen, mode="legal")["error"] == "model_error" and gen.calls == []


def test_business_needs_glossary():
    gen = Recorder()
    assert call("dt", gen, mode="business", glossary=None)["error"] == "model_error" and gen.calls == []


def test_business_allows_longer_output():
    # mở rộng viết tắt làm câu dài ra: Kinh doanh dùng max_ratio 2.0 như lúc chấm DA, Mạng xã hội giữ 1.5
    text = "dt cn tb"
    longer = "doanh thu chi nhánh tb"  # 5 âm tiết so với 3: quá 1.5 lần, chưa quá 2 lần
    from vlnorm.prompts import postprocess

    assert postprocess(text, longer, max_ratio=2.0) == longer and postprocess(text, longer) == text  # tiền đề
    assert call(text, Recorder(longer), mode="business")["result"]["normalized"] == longer
    assert call(text, Recorder(longer), mode="social")["result"]["normalized"] == text


def test_social_prompt_unchanged():
    from vlnorm.prompts import build_conversation, build_messages

    t = "z anh mua dthoai k"
    assert build_messages(t) == build_conversation(t, [], "sentence")


def test_business_max_ratio_matches_da_eval():
    from vlnorm import da_eval, space_app

    assert space_app.BUSINESS_MAX_RATIO == da_eval.MAX_RATIO
