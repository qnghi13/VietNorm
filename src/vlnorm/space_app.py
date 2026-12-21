"""Demo trên HF Space Gradio + ZeroGPU: Gemma-4-E2B 4-bit + LoRA giai đoạn B (cấu hình 4, seed 42), hai chế độ:
Mạng xã hội (ô từ điển trống; ViLexNorm dev ERR 0.796) và Kinh doanh (ô từ điển điền các mục của domains/ban_hang.yaml
có trong câu; DA test ERR 0.876) — đúng hai cách đã chấm adapter này.

Thiết kế: docs/superpowers/specs/2026-12-14-zerogpu-space-design.md, chế độ Kinh doanh:
docs/superpowers/specs/2026-12-21-demo-v2-business-mode-design.md. Trang `demo/static` nằm trong một `gr.HTML`; JS
gửi câu qua SỰ KIỆN Gradio (`trigger("submit")`), không qua `server_functions`: chỉ request xếp hàng sự kiện mới mang
header `X-IP-Token` của người xem, thiếu nó thì ZeroGPU tính mọi lượt vào một quota chung cho cả Space.

Giao thức (giá trị của `gr.HTML`): vào `{"id": n, "text": "…", "mode": "social" | "business"}` (thiếu mode = social,
trang cũ vẫn chạy); ra `{"id": n, "result": {…, "mode", "glossary": [{"key", "meanings"}]}}` hoặc
`{"id": n, "error": "empty" | "too_long" | "quota" | "busy" | "gpu_timeout" | "model_error"}`.

Phần đầu file không import torch / gradio / spaces (test chạy không cần GPU); phần nạp model và Gradio import muộn.
Không ghi log nội dung câu nhập.
"""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Callable

from vlnorm.demo_app import InputError, build_result, clean_input
from vlnorm.glossary import format_glossary, match_glossary
from vlnorm.prompts import postprocess

FORMAT = "sentence"
MODES = ("social", "business")
# Kinh doanh: mở rộng viết tắt làm câu dài ra, nên ngưỡng độ dài của postprocess là 2.0 như lúc chấm DA (da_eval.MAX_RATIO)
BUSINESS_MAX_RATIO = 2.0
log = logging.getLogger("vlnorm.space")

# Cách ZeroGPU báo hết lượt / hết quota (thư viện `spaces`): tên lớp lỗi hoặc câu thông báo
_QUOTA_CLASSES = ("ZeroGPUQuotaExceeded", "ZeroGPUIllegalDuration", "ZeroGPUPendingCreditsExceeded")
_QUOTA_WORDS = ("quota", "runs limit", "gpu limit", "requested gpu duration", "zerogpu credits")
# Chạy quá thời gian GPU đã xin (spaces dừng tác vụ): thử lại y hệt sẽ lại hỏng
_TIMEOUT_CLASSES = ("ZeroGPUTaskAborted",)
# Pool GPU hết chỗ (chờ quá 60 s, hoặc /schedule trả 503): lỗi tạm thời của ZeroGPU, không phải của model
_BUSY_CLASSES = ("ZeroGPUQueueTimeout", "ZeroGPUClientError")
_BUSY_WORDS = ("no gpu was available",)


def gpu_seconds(text: str, glossary: str | None = None) -> int:
    """Số giây xin GPU cho một câu (nhận cùng tham số với generate). ZeroGPU kiểm tra quota theo thời gian XIN (nhân
    hệ số loại GPU: 20 s → 30 s), không theo thời gian chạy thật, nên xin sát theo độ dài câu: đo trên Space, câu 170
    ký tự xin 9 s, sinh mất 5.7 s. Kinh doanh (có ô từ điển) sinh dài hơn câu nhập vì mở rộng viết tắt, nên mỗi ký tự
    xin nhiều hơn: câu 286 ký tự mất 19.5 s (tính cả lúc chờ GPU), nên 0.08 s/ký tự (300 ký tự → 28 s)."""
    base = float(os.environ.get("DUR_BASE", "4"))
    if glossary is None:
        per_char = float(os.environ.get("DUR_PER_CHAR", "0.03"))
    else:
        per_char = float(os.environ.get("DUR_PER_CHAR_BUSINESS", "0.08"))
    return max(1, round(base + per_char * len(text)))


def error_code(exc: BaseException) -> str:
    """Mã lỗi cho trang: "quota" (hết lượt / hết quota ZeroGPU), "gpu_timeout" (chạy quá thời gian GPU đã xin),
    "busy" (không còn GPU trống), còn lại "model_error". Xét tên lớp trước (lớp quota là lớp con của
    ZeroGPUClientError), rồi đến câu thông báo (phòng khi lỗi bị bọc lại)."""
    name = type(exc).__name__
    if name in _QUOTA_CLASSES:
        return "quota"
    if name in _TIMEOUT_CLASSES:
        return "gpu_timeout"
    if name in _BUSY_CLASSES:
        return "busy"
    message = str(exc).lower()
    if any(w in message for w in _QUOTA_WORDS):
        return "quota"
    return "busy" if any(w in message for w in _BUSY_WORDS) else "model_error"


def handle(value: str, generate: Callable[[str, str | None], str],
           glossary: dict[str, list[str]] | None = None) -> str:
    """Xử lý một sự kiện từ trang. generate(câu đã làm sạch, nội dung ô từ điển hoặc None) -> output thô của model
    (chạy trên GPU). `glossary`: từ điển của chế độ Kinh doanh (domains/ban_hang.yaml)."""
    try:
        req = json.loads(value or "")
        req_id, text, mode = req.get("id"), req.get("text", ""), req.get("mode", "social")
        if not isinstance(text, str):
            raise ValueError
    except (ValueError, AttributeError):
        return json.dumps({"id": None, "error": "empty"})
    if mode not in MODES or (mode == "business" and glossary is None):
        log.warning("mode không hợp lệ hoặc thiếu từ điển: %r", mode if mode in MODES else "?")
        return json.dumps({"id": req_id, "error": "model_error"})
    try:
        original = clean_input(text)
    except InputError as e:
        return json.dumps({"id": req_id, "error": str(e)})
    entries = match_glossary(original, glossary) if mode == "business" else {}
    # Mạng xã hội: ngưỡng mặc định của postprocess, như lúc chấm ViLexNorm
    ratio = {"max_ratio": BUSINESS_MAX_RATIO} if mode == "business" else {}
    t0 = time.perf_counter()
    try:
        raw = generate(original, format_glossary(entries))
    except Exception as e:  # noqa: BLE001 — mọi lỗi thành mã lỗi cho trang; chi tiết chỉ ở log (không có câu nhập)
        code = error_code(e)
        log.warning("generate lỗi: %s (%s)", code, type(e).__name__)
        return json.dumps({"id": req_id, "error": code})
    seconds = time.perf_counter() - t0
    log.info("xong sau %.2f s (%d ký tự, %s)", seconds, len(original), mode)
    result = build_result(original, postprocess(original, raw, FORMAT, **ratio), seconds)
    result.update(mode=mode, glossary=[{"key": k, "meanings": v} for k, v in entries.items()])
    return json.dumps({"id": req_id, "result": result}, ensure_ascii=False)


# ---------------------------------------------------------------- trang trong gr.HTML

FONT_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap">'
)
# Bỏ khung mặc định của Gradio để trang neon chiếm trọn iframe
GRADIO_CSS = """
body, gradio-app, .gradio-container, .gradio-container .main, .gradio-container .wrap, .gradio-container .contain {
  background: var(--bg) !important;
}
.gradio-container { max-width: none !important; padding: 0 !important; margin: 0 !important; }
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain, .gradio-container .column {
  padding: 0 !important; gap: 0 !important;
}
.gradio-container .contain { max-width: none !important; width: 100% !important; margin: 0 !important; }
#vn-root, #vn-root > div { padding: 0 !important; border: 0 !important; background: transparent !important;
  width: 100% !important; max-width: none !important; }
/* theme sáng của Gradio tô chữ màu tối: đặt lại màu và font của trang ở gốc (phần tử con có màu riêng vẫn giữ) */
#vn-root, #vn-root > div, #vn-root .prose { color: var(--text) !important; font-family: var(--vn-font) !important; }
#vn-root .hero h1 { color: var(--text) !important; }
/* Trang độc lập lấy phối cảnh từ body (điểm nhìn ở giữa màn hình); trong Gradio lưới không nằm ngay dưới body nên
   tự mang perspective: dời điểm nhìn từ mép dưới lưới (120vh) lên giữa màn hình (50vh) = dịch 70vh quanh perspective */
#vn-root .grid-floor { transform: translateY(-70vh) perspective(1000px) translateY(70vh) rotateX(72deg) !important; }
.gradio-container > footer, footer.svelte-footer, .gradio-container .footer { display: none !important; }
"""
MARK_START, MARK_END = "<!-- vn:body:start -->", "<!-- vn:body:end -->"
SCOPE = "#vn-root"
_UNSCOPED = (":root", "html", "body")  # biến màu và nền trang: để nguyên


def _block_end(css: str, start: int) -> int:
    """Vị trí ngay sau dấu } đóng khối mở ở css[start] == "{"."""
    depth = 0
    for i in range(start, len(css)):
        depth += {"{": 1, "}": -1}.get(css[i], 0)
        if depth == 0:
            return i + 1
    raise ValueError("CSS thiếu dấu }")


def scope_css(css: str, scope: str = SCOPE) -> str:
    """Thêm `scope` vào trước mọi selector của style.css (trừ :root/html/body và nội dung @keyframes).
    Trên Space thật, CSS reset của Gradio (".gradio-container-6-33-0 button", "... h1") nạp SAU css của trang, cùng
    hoặc cao hơn độ ưu tiên: thiếu tiền tố thì tiêu đề còn 14px, nút và chip mất nền/viền. Chỉ cần đủ cho style.css
    của dự án (không có chuỗi chứa dấu ngoặc nhọn)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    out, i = [], 0
    while True:
        brace = css.find("{", i)
        if brace < 0:
            return "".join(out)
        prelude, end = css[i:brace].strip(), _block_end(css, brace)
        if prelude.startswith(("@media", "@supports")):
            out.append(f"{prelude} {{\n{scope_css(css[brace + 1:end - 1], scope)}}}\n")
        elif prelude.startswith("@"):
            out.append(f"{prelude} {css[brace:end]}\n")
        else:
            sels = [x.strip() for x in prelude.split(",")]
            sels = [x if x in _UNSCOPED else f"{scope} {x}" for x in sels]
            out.append(f"{', '.join(sels)} {css[brace:end]}\n")
        i = end


def page_parts(static_dir: Path) -> dict:
    """Các phần để đặt `demo/static` vào Gradio: html (thân trang giữa hai dấu mốc), css, head (font), js (app.js +
    lệnh khởi động với i18n/data nhúng sẵn, transport = sự kiện Gradio)."""
    static_dir = Path(static_dir)
    index = (static_dir / "index.html").read_text(encoding="utf-8")
    html = index[index.index(MARK_START) + len(MARK_START): index.index(MARK_END)].strip()
    boot = {
        "backend": "zerogpu",
        "i18n": json.loads((static_dir / "i18n.json").read_text(encoding="utf-8")),
        "data": json.loads((static_dir / "data.json").read_text(encoding="utf-8")),
    }
    js = (
        "window.VN_EMBEDDED = true;\n"  # app.js không tự khởi động kiểu trang độc lập
        + (static_dir / "app.js").read_text(encoding="utf-8")
        + f"\nconst VN_BOOT = {json.dumps(boot)};\n"  # ensure_ascii: không có ký tự lạ trong mã JS
        + "startVietNorm(Object.assign(VN_BOOT, { transport: gradioTransport(props, trigger, watch), root: element }));\n"
    )
    css = scope_css((static_dir / "style.css").read_text(encoding="utf-8")) + GRADIO_CSS
    return {"html": html, "css": css, "head": FONT_HEAD, "js": js}


def build_demo(generate: Callable[[str, str | None], str], static_dir: Path,
               glossary: dict[str, list[str]] | None = None):
    """App Gradio: một gr.HTML chứa cả trang; sự kiện `submit` của nó chạy `handle` (qua hàng đợi Gradio, nên mang
    header quota ZeroGPU của người xem). css/head cần truyền vào launch: xem `demo.vn_parts`."""
    import gradio as gr

    parts = page_parts(static_dir)
    with gr.Blocks(title="VietNorm — chuẩn hóa tiếng Việt mạng xã hội") as demo:
        page = gr.HTML(value="{}", html_template=parts["html"], js_on_load=parts["js"], apply_default_css=False,
                       container=False, padding=False, elem_id="vn-root")
        page.submit(lambda value: handle(value, generate, glossary), inputs=page, outputs=page, api_name="normalize",
                    show_progress="hidden")
    demo.vn_parts = parts
    return demo


# ---------------------------------------------------------------- model (chỉ chạy trên Space)

BASE = "google/gemma-4-E2B-it"
MODEL_REPO = "qnghi13/vilexnorm-gemma4-e2b-gguf"
# adapter_da/ = LoRA gemma4-e2b_da_r16_s42 (giai đoạn B cấu hình 4); adapter/ (giai đoạn A) giữ cho các bản Space cũ
ADAPTER_SUBDIR = "adapter_da"
# Ghim commit: repo đổi sau này cũng không làm Space chạy một thứ chưa được chấm điểm
BASE_REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
MODEL_REVISION = "3686ade0abd74e1fac5039bd053cd2ee6e825754"  # commit "adapter_da: phase B adapter …"
# sha256 của adapter_model.safetensors trong results/adapter_da.zip (output Kaggle của lần chạy đã chấm)
ADAPTER_SHA256 = "2bcdc79d44f7845e74dcc600dfb53fb9d472cfcb55046b1bf5bd912e6e2178dc"


def check_adapter(adapter_dir: Path, sha256: str = ADAPTER_SHA256) -> None:
    """Báo lỗi nếu trọng số adapter không đúng file đã chấm."""
    h = hashlib.sha256()
    with open(Path(adapter_dir) / "adapter_model.safetensors", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != sha256:
        raise ValueError(f"adapter sha256 {h.hexdigest()} khác bản đã chấm {sha256}")


def setup_logging() -> None:
    """Chỉ bật INFO cho logger của dự án. Không bật INFO ở root: httpx ghi URL đầy đủ của mọi request ở mức INFO,
    mà `spaces` gửi X-IP-Token của người xem trong query của POST /schedule."""
    project = logging.getLogger("vlnorm")
    if not project.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        project.addHandler(handler)
    project.setLevel(logging.INFO)
    project.propagate = False
    logging.getLogger("httpx").setLevel(logging.WARNING)


def load_model():
    """Nạp đúng cấu hình đã chấm (ViLexNorm dev 0.796, DA test 0.876): base 4-bit NF4, double quant, tính fp16 (như
    T4), + LoRA giai đoạn B.
    Lúc khởi động ZeroGPU chưa cấp GPU thật: "cuda" chỉ là giả lập, riêng adapter phải đọc vào CPU (peft mặc định
    đọc thẳng vào GPU → lỗi "No CUDA GPUs are available")."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    # Không dùng infer_llm.load_for_inference: ở đây cố định fp16 (cấu hình đã chấm trên T4; trên GPU của ZeroGPU
    # compute_dtype() sẽ chọn bf16, chưa từng được chấm), device_map="cuda" và adapter đọc vào CPU.
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REVISION, quantization_config=quant,
                                                 dtype=torch.float16, device_map="cuda")
    snapshot = snapshot_download(MODEL_REPO, revision=MODEL_REVISION, allow_patterns=[f"{ADAPTER_SUBDIR}/*"])
    adapter = Path(snapshot) / ADAPTER_SUBDIR
    check_adapter(adapter)
    model = PeftModel.from_pretrained(model, str(adapter), torch_device="cpu")
    model.eval()
    return model, tokenizer


def default_static_dir() -> Path:
    """Trong thư mục Space: <space>/static; trong repo: demo/static."""
    here = Path(__file__).resolve().parent.parent
    return here / "static" if (here / "static").is_dir() else here.parent / "demo" / "static"


def default_glossary_path() -> Path:
    """Trong thư mục Space: <space>/domains/ban_hang.yaml; trong repo: domains/ban_hang.yaml."""
    here = Path(__file__).resolve().parent.parent
    space = here / "domains" / "ban_hang.yaml"
    return space if space.is_file() else here.parent / "domains" / "ban_hang.yaml"


def main() -> None:
    import spaces  # ZeroGPU: phải import trước torch

    setup_logging()
    t0 = time.perf_counter()
    model, tokenizer = load_model()
    log.info("model sẵn sàng sau %.1f s", time.perf_counter() - t0)

    import torch

    from vlnorm.infer_llm import generate_batch
    from vlnorm.glossary import load_glossary
    from vlnorm.prompts import build_messages

    @spaces.GPU(duration=gpu_seconds)  # hàm duration nhận cùng tham số với generate
    def generate(text: str, glossary: str | None) -> str:
        with torch.inference_mode():
            # cùng prompt với lúc chấm: da_eval (Kinh doanh) / build_conversation(text, [], FORMAT) (Mạng xã hội)
            messages = build_messages(text, glossary=glossary, output_format=FORMAT)
            return generate_batch(model, tokenizer, [messages], [text])[0]

    glossary = load_glossary(os.environ.get("GLOSSARY", default_glossary_path()))
    demo = build_demo(generate, Path(os.environ.get("STATIC_DIR", default_static_dir())), glossary)
    demo.launch(css=demo.vn_parts["css"], head=demo.vn_parts["head"], footer_links=[])
