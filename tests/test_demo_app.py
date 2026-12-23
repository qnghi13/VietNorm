import unicodedata
import urllib.error

import pytest

from vlnorm import serving
from vlnorm.demo_app import MAX_CHARS, create_app

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

TEXT = "z anh mua dthoai k"


@pytest.fixture(scope="module")
def gemma_tok():
    # Tokenizer thật của model demo (cần có trong HF cache)
    from vlnorm.hf_utils import load_tokenizer

    try:
        return load_tokenizer("google/gemma-4-E2B-it")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"không có tokenizer Gemma 4 trong cache: {e}")


class FakeClient:
    """Thay llama-server: trả câu định sẵn, ghi lại tham số mỗi lần gọi."""

    def __init__(self, reply="vậy anh mua điện thoại không", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def complete(self, ids, n_predict, cache_prompt=False):
        self.calls.append({"ids": ids, "n_predict": n_predict, "cache_prompt": cache_prompt})
        if self.error:
            raise self.error
        return serving.Completion(self.reply, "eos", len(ids) - 3, 10.0, 5, 50.0, 1.234)


def client_for(tok, fake, static_dir=None):
    return TestClient(create_app(lambda: fake, tok, static_dir))


def test_normalize_marks_changed_tokens(gemma_tok):
    r = client_for(gemma_tok, FakeClient()).post("/api/normalize", json={"text": TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["normalized"] == "vậy anh mua điện thoại không"
    assert body["tokens"] == [
        {"src": "z", "out": "vậy", "changed": True},
        {"src": "anh", "out": "anh", "changed": False},
        {"src": "mua", "out": "mua", "changed": False},
        {"src": "dthoai", "out": "điện thoại", "changed": True},
        {"src": "k", "out": "không", "changed": True},
    ]
    assert body["n_changed"] == 3 and body["seconds"] == 1.23


def test_merged_token_has_empty_out(gemma_tok):
    body = client_for(gemma_tok, FakeClient("xin chào")).post("/api/normalize", json={"text": "x in chào"}).json()
    assert body["tokens"][1] == {"src": "in", "out": "", "changed": True}  # "in" gộp vào ô "x" → "xin"


def test_request_uses_hf_prompt_ids_with_cache(gemma_tok):
    fake = FakeClient()
    client_for(gemma_tok, fake).post("/api/normalize", json={"text": TEXT})
    (call,) = fake.calls
    assert call["ids"] == serving.prompt_ids(gemma_tok, TEXT, "sentence")  # giống hệt lúc chấm dev
    assert call["n_predict"] == serving.n_predict(gemma_tok, TEXT, "sentence")
    assert call["cache_prompt"] is True


def test_input_is_nfc(gemma_tok):
    nfd = unicodedata.normalize("NFD", "điện thoại")
    body = client_for(gemma_tok, FakeClient("điện thoại")).post("/api/normalize", json={"text": nfd}).json()
    assert body["original"] == unicodedata.normalize("NFC", nfd) and body["n_changed"] == 0


def test_length_limits(gemma_tok):
    c = client_for(gemma_tok, FakeClient("a"))
    for bad in ("", "   ", "a" * (MAX_CHARS + 1)):
        assert c.post("/api/normalize", json={"text": bad}).status_code == 422
    assert MAX_CHARS == 300
    assert c.post("/api/normalize", json={"text": "a" * MAX_CHARS}).status_code == 200


def test_empty_model_output_falls_back_to_original(gemma_tok):
    body = client_for(gemma_tok, FakeClient("")).post("/api/normalize", json={"text": TEXT}).json()
    assert body["normalized"] == TEXT and body["n_changed"] == 0


def test_loading_returns_503_and_health_false(gemma_tok):
    c = TestClient(create_app(lambda: None, gemma_tok))
    r = c.post("/api/normalize", json={"text": TEXT})
    assert r.status_code == 503 and r.json()["detail"] == "loading"
    assert c.get("/api/health").json() == {"ready": False, "state": "loading"}


def test_health_true_when_client_ready(gemma_tok):
    assert client_for(gemma_tok, FakeClient()).get("/api/health").json() == {"ready": True, "state": "ready"}


def test_llama_failure_returns_503_without_traceback(gemma_tok):
    r = client_for(gemma_tok, FakeClient(error=urllib.error.URLError("x"))).post("/api/normalize", json={"text": TEXT})
    assert r.status_code == 503 and r.json()["detail"] == "model_error"
    assert "Traceback" not in r.text


def test_glossary_accepted_and_ignored(gemma_tok):
    fake = FakeClient()
    c = client_for(gemma_tok, fake)
    assert c.post("/api/normalize", json={"text": TEXT, "glossary": "dthoai: điện thoại"}).status_code == 200
    c.post("/api/normalize", json={"text": TEXT})
    assert fake.calls[0]["ids"] == fake.calls[1]["ids"]  # v1: chưa dùng từ điển (chỗ cho giai đoạn B/C)


def test_index_served(gemma_tok, tmp_path):
    (tmp_path / "index.html").write_text("<html>demo</html>", encoding="utf-8")
    (tmp_path / "app.js").write_text("// js", encoding="utf-8")
    c = client_for(gemma_tok, FakeClient(), tmp_path)
    assert c.get("/").text == "<html>demo</html>"
    assert c.get("/static/app.js").text == "// js"


def test_display_tokens_split_multi_token_replacements():
    from vlnorm.align import token_outputs
    from vlnorm.demo_app import display_tokens

    # evaluator dồn cả cụm 2→3 vào âm tiết đầu (quy ước chấm điểm, không đổi)…
    assert token_outputs("mua dthoai k", "mua điện thoại không") == ["mua", "điện thoại không", ""]
    # …còn ô hiển thị chia theo độ giống khi bỏ dấu
    assert display_tokens("mua dthoai k", "mua điện thoại không") == ["mua", "điện thoại", "không"]
    assert display_tokens("x in chào", "xin chào") == ["xin", "", "chào"]  # n-1: giữ quy ước, âm tiết đầu nhận cả
    assert display_tokens("ko bik j", "không biết gì") == ["không", "biết", "gì"]
    assert display_tokens("e đag ăn", "em đang ăn cơm") == ["em", "đang", "ăn cơm"]  # chèn: nối vào âm tiết trước
    # viết tắt nở thành nhiều âm tiết cạnh một viết tắt khác: "hôm" thuộc "hnay", không thuộc "đh" (lỗi trên demo)
    assert display_tokens("cua đh hnay la bn", "của đơn hàng hôm nay là bao nhiêu") == [
        "của", "đơn hàng", "hôm nay", "là", "bao nhiêu"]


def test_display_tokens_fast_on_long_dense_input():
    # review: DP O(n·m²) làm treo request ~22 s với 80→120 âm tiết; giới hạn nhóm đích ≤ 4 âm tiết
    import time

    from vlnorm.demo_app import display_tokens

    src, tgt = " ".join(["dt k"] * 40), " ".join(["điện thoại không"] * 40)
    t = time.perf_counter()
    out = display_tokens(src, tgt)
    assert time.perf_counter() - t < 2.0  # bản lỗi mất ~22 s; bản sửa ~0.35 s (0.5 s quá sát khi cả suite chạy)
    assert out[:2] == ["điện thoại", "không"] and " ".join(x for x in out if x) == tgt


def test_health_reports_failed_state(gemma_tok):
    c = TestClient(create_app(lambda: None, gemma_tok, get_state=lambda: "failed"))
    assert c.get("/api/health").json() == {"ready": False, "state": "failed"}
    r = c.post("/api/normalize", json={"text": TEXT})
    assert r.status_code == 503 and r.json()["detail"] == "model_error"  # trang hiện lỗi, không "đang khởi động" mãi


class FakeProc:
    def __init__(self, code=1):
        self.code = code

    def wait(self):
        return self.code


class FakeServer:
    """Thay LlamaServer trong supervise: lần __enter__ lỗi hoặc thành công rồi tiến trình chết ngay."""

    def __init__(self, fail):
        self.fail, self.proc, self.load_s = fail, FakeProc(), 0.0

    def __enter__(self):
        if self.fail:
            raise RuntimeError("không khởi động được")
        return self

    def __exit__(self, *a):
        pass

    def _log_tail(self, n=40):
        return "log"


def test_supervise_restarts_and_reports_failure():
    from vlnorm.demo_app import supervise

    plan = iter([True, True, True, False, True])  # 3 lần lỗi → failed; lần 4 chạy rồi chết; lần 5 lỗi
    seen, sleeps = [], []
    state = {"client": None, "state": "loading"}

    def make():
        srv = FakeServer(next(plan))
        seen.append(dict(state))
        return srv

    supervise(make, state, sleep=sleeps.append, fail_after=3, rounds=5)
    assert [s["state"] for s in seen] == ["loading", "loading", "loading", "failed", "loading"]
    assert state["client"] is None and len(sleeps) == 4 and all(s <= 60 for s in sleeps)


def test_build_result_shape():
    from vlnorm.demo_app import build_result

    r = build_result("x in", "xin", 1.234)
    assert r["tokens"] == [{"src": "x", "out": "xin", "changed": True}, {"src": "in", "out": "", "changed": True}]
    assert r["n_changed"] == 2 and r["seconds"] == 1.23 and build_result("a", "a", None)["seconds"] is None
