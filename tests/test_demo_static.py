import json
import re

from vlnorm import REPO_ROOT

STATIC = REPO_ROOT / "demo" / "static"


def test_i18n_keys_match():
    t = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    assert set(t["vi"]) == set(t["en"])
    assert all(v.strip() for lang in t.values() for v in lang.values())
    used = set(re.findall(r'data-i18n(?:-[a-z]+)?="([^"]+)"', (STATIC / "index.html").read_text(encoding="utf-8")))
    assert used and used <= set(t["vi"])
    js_keys = set(re.findall(r'\bt\("([^"]+)"', (STATIC / "app.js").read_text(encoding="utf-8")))
    assert js_keys <= set(t["vi"])  # mọi chuỗi JS hiển thị cũng có bản dịch


def test_no_innerhtml():
    # câu nhập và output model chỉ được gán bằng textContent: "<img onerror=...>" phải hiện nguyên văn
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "outerHTML" not in js


def test_index_links_assets():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<html lang="vi">' in html
    assert "/static/style.css" in html and "/static/app.js" in html
    assert 'maxlength="300"' in html


def test_reduced_motion_supported():
    assert "prefers-reduced-motion" in (STATIC / "style.css").read_text(encoding="utf-8")


def test_localstorage_guarded():
    # iframe *.hf.space trong trình duyệt chặn bộ nhớ bên thứ ba: đọc localStorage ném SecurityError
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert js.count("localStorage") == js.count("safeStorage") == 0 or "function safeGet" in js
    assert "localStorage.getItem" not in js.split("function safeGet")[0]


def test_stats_labels_say_where_measured():
    t = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    assert "Kaggle" in t["vi"]["stats.speed.l2"] and "Kaggle" in t["en"]["stats.speed.l2"]
    assert "status.failed" in t["vi"] and "status.failed" in t["en"]
