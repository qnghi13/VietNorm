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
    for key in ("status.failed", "stats.exact.l1", "stats.model.l1", "status.quota", "status.gpu", "btn.random",
                "result.stored", "result.gpu"):
        assert key in t["vi"] and key in t["en"], key


def test_stat_keys_from_data_have_translations():
    t = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    data = json.loads((STATIC / "data.json").read_text(encoding="utf-8"))
    keys = {s[k] for stats in data["stats"].values() for s in stats for k in ("l1", "l2")}
    assert keys <= set(t["vi"]) and keys <= set(t["en"])


def test_body_markers_and_transports():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert html.count("<!-- vn:body:start -->") == 1 and html.count("<!-- vn:body:end -->") == 1
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for name in ("function startVietNorm", "function fetchTransport", "function gradioTransport", 'trigger("submit")'):
        assert name in js


def test_stats_rendered_from_data():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "gguf_dev_err" not in js and "median_s" not in js  # số liệu lấy từ data.stats[backend]


def test_gradio_responses_matched_by_id():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert re.search(r"\.id\s*!==\s*", js)  # phản hồi cũ bị bỏ qua


def test_every_error_code_has_a_message():
    # mọi mã lỗi space_app / demo_app trả về đều có câu riêng trên trang (không rơi về "model không phản hồi")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    table = js.split("const ERROR_STATUS")[1].split("};")[0]
    t = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    for code in ("empty", "too_long", "quota", "busy", "gpu_timeout", "failed", "model_error"):
        m = re.search(rf'\b{code}: \["([^"]+)"', table)
        assert m, code
        assert m.group(1) in t["vi"] and m.group(1) in t["en"], code


def test_grid_animates_transform_not_background():
    # background-position vẽ lại lưới mỗi khung hình, các vạch 1px nhảy giữa hai hàng pixel → nhấp nháy
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    kf = re.search(r"@keyframes grid-run \{(.*?)\}\s*\}", css, re.S).group(1)
    assert "transform" in kf and "background-position" not in kf
    assert ".grid-floor::before" in css


def test_input_is_autogrowing_textarea():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<textarea id="text"[^>]*maxlength="300"', html)
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "scrollHeight" in js  # cao lên theo nội dung
    assert "isComposing" in js  # Enter lúc bộ gõ tiếng Việt đang ghép dấu không gửi câu
    assert re.search(r"replace\(/\\s\+/g, \" \"\)", js)  # xuống dòng khi dán thành dấu cách


def test_changed_tiles_flip_on_click():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "aria-pressed" in js and 't("result.flip_hint")' in js
    assert re.search(r'closest\("\.tile\.changed"\)', js)


def test_changed_tile_marked_on_original_side():
    # lật về chữ gốc thì ô đã sửa vẫn phải khác ô không sửa (không thì mất dấu chữ nào đã được chuẩn hóa)
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    rule = re.search(r"\.tile\.changed \.face\.front \{([^}]*)\}", css)
    assert rule and "dashed" in rule.group(1) and "wavy" in rule.group(1)


def test_font_variable_not_shadowed_by_gradio():
    # Gradio đặt --font (Source Sans Pro) bên trong khung của nó: biến của trang phải có tên riêng
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "--vn-font:" in css and not re.search(r"--font\b", css)


def test_grid_horizontal_lines_not_subpixel():
    # lưới nghiêng 72° ép chiều dọc ~3 lần: vạch ngang 1px còn ~0.3px trên màn hình, trượt qua ranh giới pixel thì
    # sáng/tối theo khung (đo được: độ sáng đỉnh dao động 30–50%). Vạch ngang phải dày, mép mềm.
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    block = re.search(r"\.grid-floor::before \{(.*?)\}", css, re.S).group(1)
    horiz = re.search(r"linear-gradient\(to bottom,(.*?)\),\s*linear-gradient\(90deg", block, re.S)
    assert horiz
    assert max(int(x) for x in re.findall(r"(\d+)px", horiz.group(1))) >= 5


BUSINESS_EXAMPLES = REPO_ROOT / "demo" / "business_examples.csv"


def test_business_examples_sheet(sheet=BUSINESS_EXAMPLES):
    # câu mẫu chế độ Kinh doanh: câu tự đặt (không lấy từ câu hỏi cuộc thi), gold theo docs/annotation-guidelines.md
    from vlnorm.da_eval import load_glossary, load_labeled, match_glossary

    glossary = load_glossary(REPO_ROOT / "domains" / "ban_hang.yaml")
    ids, pairs = load_labeled(sheet)
    assert len(pairs) == 12 and len(set(ids)) == 12
    assert all(p.original != p.normalized and len(p.original) <= 300 for p in pairs)
    matches = [match_glossary(p.original, glossary) for p in pairs]
    assert all(matches)  # mỗi câu có ít nhất một viết tắt trong từ điển
    assert sum(any(len(v) >= 2 for v in m.values()) for m in matches) >= 3  # có viết tắt nhập nhằng


# ---------------------------------------------------------------- chế độ Mạng xã hội / Kinh doanh (demo v2)


def test_mode_keys_translated():
    t = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    for key in ("mode.label", "mode.social", "mode.business", "input.placeholder_business", "glossary.used",
                "glossary.none", "stats.biz_err.l1", "stats.biz_err.l2", "stats.ambig.l1", "stats.ambig.l2"):
        assert key in t["vi"] and key in t["en"], key
    assert t["vi"]["mode.business"] == "Kinh doanh" and t["en"]["mode.business"] == "Business"
    assert t["vi"]["mode.social"] == "Mạng xã hội" and t["en"]["mode.social"] == "Social media"


def test_mode_switch_markup():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    modes = re.search(r'<div id="modes"[^>]*>(.*?)</div>', html, re.S)
    assert modes and " hidden" in modes.group(0).split(">")[0]  # chỉ hiện ở backend zerogpu
    assert 'data-mode="social"' in modes.group(1) and 'data-mode="business"' in modes.group(1)
    assert 'id="glossary"' in html


def test_gradio_sends_mode():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert re.search(r"JSON\.stringify\(\{\s*id,\s*text,\s*mode\s*\}\)", js)


def test_mode_buttons_locked_while_busy():
    # đổi chế độ khi một câu đang chạy sẽ vẽ kết quả chế độ cũ dưới chế độ mới: khóa nút chế độ khi bận
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    body = js.split("function setBusy")[1].split("\n  }\n")[0]
    assert "#modes button" in body
