// Trang demo VietNorm: vẽ ô âm tiết (ô bị sửa lật sang mặt sau), song ngữ VI/EN, chạy trên hai backend:
//  - "cpu": app FastAPI + llama.cpp (Docker), gọi /api/normalize bằng fetch — fetchTransport();
//  - "zerogpu": Space Gradio ZeroGPU, trang nằm trong gr.HTML và gửi câu qua SỰ KIỆN Gradio — gradioTransport().
//    (Chỉ sự kiện xếp hàng mới mang header quota của người xem; câu mẫu dùng kết quả lưu sẵn, không tốn lượt GPU.)
// Mọi chữ từ người dùng / model chỉ gán bằng textContent (không chèn HTML) → chuỗi chứa thẻ HTML hiện nguyên văn.
"use strict";

const MAX_CHARS = 300;
const FLIP_STAGGER_MS = 120;
const HEALTH_POLL_MS = 5000;
const HEALTH_MAX_POLLS = 60; // ~5 phút: quá thế thì báo lỗi thay vì "đang khởi động" mãi
const GRADIO_TIMEOUT_MS = 120000; // sự kiện Gradio không bao giờ trả lời (mất kết nối…) → báo lỗi, mở lại nút

// HF nhúng Space trong iframe *.hf.space: trình duyệt chặn bộ nhớ bên thứ ba thì chạm vào localStorage ném lỗi
function safeGet(key) {
  try { return window.localStorage.getItem(key); } catch (_) { return null; }
}
function safeSet(key, value) {
  try { window.localStorage.setItem(key, value); } catch (_) { /* không lưu được: chỉ mất lựa chọn ngôn ngữ */ }
}

const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

// Backend "cpu": POST /api/normalize; 503 "loading" → chờ /api/health rồi tự gửi lại.
// normalize(text, onStatus) → {result} | {error: "empty" | "too_long" | "quota" | "busy" | "gpu_timeout" | "model_error" | "failed"}
function fetchTransport() {
  async function health() {
    try {
      const r = await fetch("/api/health", { cache: "no-store" });
      return r.ok ? await r.json() : null;
    } catch (_) { return null; } // Space đang khởi động lại
  }
  // true khi model sẵn sàng; false khi server báo hỏng ("failed") hoặc chờ quá ~5 phút
  async function waitUntilReady() {
    for (let i = 0; i < HEALTH_MAX_POLLS; i++) {
      const h = await health();
      if (h && h.ready) return true;
      if (h && h.state === "failed") return false;
      await sleep(HEALTH_POLL_MS);
    }
    return false;
  }
  async function normalize(text, onStatus) {
    try {
      for (;;) {
        const resp = await fetch("/api/normalize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        if (resp.ok) return { result: await resp.json() };
        const detail = (await resp.json().catch(() => ({}))).detail;
        if (resp.status === 503 && detail === "loading") {
          onStatus("status.loading");
          if (await waitUntilReady()) continue; // model đã sẵn sàng: tự gửi lại câu
          return { error: "failed" };
        }
        if (resp.status === 422) return { error: detail === "too_long" ? "too_long" : "empty" };
        return { error: "model_error" };
      }
    } catch (_) {
      return { error: "model_error" };
    }
  }
  return { normalize, health, waitUntilReady };
}

// Backend "zerogpu": giá trị của gr.HTML là kênh dữ liệu. Gửi {id, text, mode} rồi trigger("submit"); Python trả
// {id, result} hoặc {id, error}. Chỉ nhận phản hồi có đúng id đang chờ (phản hồi cũ bị bỏ qua).
function gradioTransport(props, trigger, watch) {
  let nextId = 1;
  let pending = null; // {id, resolve}
  watch("value", () => {
    let v;
    try { v = JSON.parse(props.value || "{}"); } catch (_) { return; }
    if (!pending || v.id !== pending.id) return;
    if (!("result" in v) && !("error" in v)) return; // chính giá trị mình vừa gửi đi
    const { resolve } = pending;
    pending = null;
    resolve(v.error ? { error: v.error } : { result: v.result });
  });
  function normalize(text, onStatus, mode = "social") {
    const id = nextId++;
    return new Promise((resolve) => {
      pending = { id, resolve };
      setTimeout(() => {
        if (pending && pending.id === id) { pending = null; resolve({ error: "model_error" }); }
      }, GRADIO_TIMEOUT_MS);
      props.value = JSON.stringify({ id, text, mode });
      trigger("submit");
    });
  }
  return { normalize };
}

// options: {i18n, data, backend: "cpu" | "zerogpu", transport: {normalize, health?, waitUntilReady?}, root?}
// Chế độ "social" (Mạng xã hội) / "business" (Kinh doanh: từ điển bán hàng trong prompt) chỉ có ở backend zerogpu.
function startVietNorm(options) {
  const I18N = options.i18n || { vi: {}, en: {} };
  const DATA = options.data || { stats: {}, examples: [], samples: [] };
  const backend = options.backend;
  const transport = options.transport;
  const root = options.root || document;
  const stored = backend === "zerogpu"; // câu mẫu = kết quả lưu sẵn (không tốn lượt GPU)
  const $ = (id) => document.getElementById(id);

  let lang = safeGet("lang") === "en" ? "en" : "vi";
  let last = null; // kết quả đang hiện, để vẽ lại dòng meta khi đổi ngôn ngữ
  let statusKey = null;
  let statusClass = "";
  let busy = false;
  let mode = "social";
  const business = DATA.business || { examples: [] };
  const hasBusiness = backend === "zerogpu" && Boolean(DATA.stats && DATA.stats.business);
  const examples = () => (mode === "business" ? business.examples : DATA.examples);

  function t(key, vars = {}) {
    const s = (I18N[lang] && I18N[lang][key]) || (I18N.vi && I18N.vi[key]) || key;
    return s.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? String(vars[k]) : ""));
  }

  function applyLang() {
    document.documentElement.lang = lang;
    if (!options.root) document.title = t("doc.title");
    // Chế độ Kinh doanh dùng bản "<khóa>_business" nếu i18n có (tiêu đề, dòng phụ), còn lại dùng chung
    const modeKey = (key) => (mode === "business" && I18N.vi && `${key}_business` in I18N.vi ? `${key}_business` : key);
    root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(modeKey(el.dataset.i18n)); });
    root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
    root.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
    root.querySelectorAll(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
    // Gradio có thể vẽ lại khung HTML (mất hidden/aria-pressed đã đặt): đặt lại trạng thái chế độ mỗi lần
    const modes = $("modes");
    if (modes) modes.hidden = !hasBusiness;
    root.querySelectorAll("#modes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    const input = $("text");
    if (input) input.placeholder = t(mode === "business" ? "input.placeholder_business" : "input.placeholder");
    renderStats();
    renderExamples();
    renderGlossary(last);
    if (last) renderMeta(last);
    if (statusKey) setStatus(statusKey, statusClass);
    if (busy) $("run").textContent = t("btn.running");
  }

  // cls: "" (thông tin), "error" (đỏ)
  function setStatus(key, cls = "") {
    statusKey = key;
    statusClass = cls;
    const el = $("status");
    if (!el) return;
    if (!key) { el.hidden = true; el.textContent = ""; return; }
    el.hidden = false;
    el.textContent = t(key);
    el.classList.toggle("error", cls === "error");
  }

  function renderStats() {
    const box = $("stats");
    const stats = (DATA.stats && DATA.stats[mode === "business" ? "business" : backend]) || [];
    if (!box) return;
    box.replaceChildren();
    for (const s of stats) {
      const card = document.createElement("div");
      card.className = "stat";
      const n = document.createElement("div");
      n.className = "n";
      n.textContent = s.value;
      const l = document.createElement("div");
      l.className = "l";
      const l1 = document.createElement("span");
      l1.textContent = t(s.l1, s.vars);
      const l2 = document.createElement("span");
      l2.textContent = t(s.l2, s.vars);
      l.append(l1, document.createElement("br"), l2);
      card.append(n, l);
      box.appendChild(card);
    }
  }

  function renderExamples() {
    const box = $("examples");
    if (!box) return;
    box.replaceChildren();
    examples().forEach((ex, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.dataset.example = String(i);
      b.textContent = ex.original;
      box.appendChild(b);
    });
    const rnd = $("random");
    // câu ngẫu nhiên là câu dev ViLexNorm: không có ở chế độ Kinh doanh (câu hỏi cuộc thi không được công bố)
    if (rnd) rnd.hidden = !(stored && mode === "social" && DATA.samples && DATA.samples.length);
    const label = root.querySelector(".chips-label");
    if (label) label.hidden = !examples().length && (!rnd || rnd.hidden); // không có câu mẫu nào: ẩn chữ "Thử:"
  }

  function tile(front, back, cls) {
    const el = document.createElement("div");
    el.className = "tile";
    const f = document.createElement("span");
    f.className = "face front";
    f.textContent = front;
    el.appendChild(f);
    if (back !== null) {
      const b = document.createElement("span");
      b.className = "face back" + (cls ? ` ${cls}` : "");
      b.textContent = back;
      el.appendChild(b);
    }
    return el;
  }

  // Ô đã sửa: lật = đang hiện chữ chuẩn hóa; bấm để lật về chữ gốc và ngược lại (aria-pressed = đang xem chữ gốc)
  function setFlipped(el, on) {
    el.classList.toggle("flipped", on);
    el.setAttribute("aria-pressed", String(!on));
  }

  // Ô nhập là textarea: cao lên theo nội dung, không thanh cuộn (câu dài không bị che)
  function fitInput() {
    const el = $("text");
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight + el.offsetHeight - el.clientHeight}px`;
  }

  function setInput(text) {
    $("text").value = text;
    fitInput();
  }

  // Kinh doanh: các mục từ điển đã đưa vào prompt (Python trả về trong result.glossary), để người xem thấy cơ chế
  function renderGlossary(r) {
    const el = $("glossary");
    if (!el) return;
    if (mode !== "business" || !r) { el.hidden = true; el.textContent = ""; return; }
    const entries = r.glossary || [];
    const list = entries.map((e) => `${e.key} → ${e.meanings.join(" / ")}`).join(" · ");
    el.textContent = `${t("glossary.used")} ${entries.length ? list : t("glossary.none")}`;
    el.hidden = false;
  }

  // Đổi chế độ: xóa kết quả đang hiện (thuộc chế độ cũ), giữ câu đang gõ
  function setMode(m) {
    if (busy || m === mode || (m === "business" && !hasBusiness)) return;
    mode = m === "business" ? "business" : "social";
    last = null;
    $("tiles").replaceChildren();
    $("meta").hidden = true;
    setStatus(null);
    applyLang();
  }

  function renderPending(text) {
    const box = $("tiles");
    box.replaceChildren();
    for (const syl of text.trim().split(/\s+/)) {
      const el = tile(syl, null);
      el.classList.add("pending");
      box.appendChild(el);
    }
    $("meta").hidden = true;
    renderGlossary(null);
  }

  function renderResult(r) {
    const box = $("tiles");
    box.replaceChildren();
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let k = 0;
    for (const tok of r.tokens) {
      const merged = tok.out === "";
      const el = tok.changed ? tile(tok.src, merged ? tok.src : tok.out, merged ? "merged" : "") : tile(tok.src, null);
      if (tok.changed) {
        el.title = merged ? t("tile.merged") : t("tile.original", { src: tok.src });
        el.classList.add("changed");
        el.tabIndex = 0;
        el.setAttribute("role", "button");
        el.setAttribute("aria-pressed", "true");
        const delay = reduce ? 0 : 250 + FLIP_STAGGER_MS * k++;
        setTimeout(() => { if (!el.dataset.touched) setFlipped(el, true); }, delay);
      }
      box.appendChild(el);
    }
    renderMeta(r);
    renderGlossary(r);
  }

  function renderMeta(r) {
    const parts = [r.n_changed ? t("result.changed", { n: r.n_changed }) : t("result.none")];
    if (r.n_changed) parts.push(t("result.flip_hint"));
    if (r.cached) {
      // kết quả lưu sẵn: nói rõ, kèm đáp án chuẩn — không bao giờ trông như một lần chạy thật
      parts.push(t("result.stored"));
      parts.push(r.correct ? t("result.correct") : t("result.gold", { gold: r.gold }));
    } else {
      parts.push(t("result.time", { s: r.seconds.toFixed(1) }));
      parts.push(t(backend === "zerogpu" ? "result.gpu" : "result.cpu"));
    }
    $("meta-text").textContent = parts.join(" · ");
    $("meta").hidden = false;
  }

  function setBusy(on) {
    busy = on;
    $("run").disabled = on;
    $("run").textContent = on ? t("btn.running") : t("btn.run");
    root.querySelectorAll("#modes button").forEach((b) => { b.disabled = on; });
  }

  function showStored(r) {
    if (busy) return;
    setInput(r.original);
    last = r;
    setStatus(null);
    renderResult(r);
  }

  const ERROR_STATUS = {
    empty: ["status.empty", "error"],
    too_long: ["status.too_long", "error"],
    quota: ["status.quota", ""], // hết lượt GPU miễn phí: không phải lỗi của trang
    busy: ["status.busy", ""], // ZeroGPU hết GPU trống: tạm thời
    gpu_timeout: ["status.gpu_timeout", "error"], // chạy quá thời gian GPU đã xin: thử câu ngắn hơn
    failed: ["status.failed", "error"],
    model_error: ["status.error", "error"],
  };

  async function run() {
    if (busy) return;
    const text = $("text").value.replace(/\s+/g, " ").trim(); // xuống dòng (khi dán) thành dấu cách
    if (!text) { setStatus("status.empty", "error"); return; }
    if (text.length > MAX_CHARS) { setStatus("status.too_long", "error"); return; }
    setBusy(true);
    setStatus(backend === "zerogpu" ? "status.gpu" : null);
    last = null;
    renderPending(text);
    try {
      const out = await transport.normalize(text, (key) => setStatus(key), mode);
      // Gradio có thể vẽ lại khung HTML khi giá trị đổi: đặt lại câu nhập và chữ theo ngôn ngữ đang chọn
      if ($("text").value !== text) setInput(text);
      applyLang();
      if (out.result) {
        last = out.result;
        setStatus(null);
        renderResult(last);
      } else {
        const [key, cls] = ERROR_STATUS[out.error] || ERROR_STATUS.model_error;
        setStatus(key, cls);
        $("tiles").replaceChildren();
        renderGlossary(null);
      }
    } finally {
      setBusy(false);
    }
  }

  // Bắt sự kiện ở phần tử gốc (không gắn vào từng nút): nút nào bị vẽ lại vẫn bấm được
  root.addEventListener("submit", (e) => {
    if (e.target && e.target.id === "form") { e.preventDefault(); run(); }
  });
  root.addEventListener("click", async (e) => {
    const el = e.target instanceof Element ? e.target : null;
    if (!el) return;
    const flip = el.closest(".tile.changed");
    if (flip) {
      flip.dataset.touched = "1";
      setFlipped(flip, !flip.classList.contains("flipped"));
      return;
    }
    const modeBtn = el.closest("#modes button");
    if (modeBtn) { setMode(modeBtn.dataset.mode); return; }
    const langBtn = el.closest(".lang button");
    const chip = el.closest(".chip[data-example]"); // nút #random cũng có class chip
    if (langBtn) {
      lang = langBtn.dataset.lang === "en" ? "en" : "vi";
      safeSet("lang", lang);
      applyLang();
    } else if (chip) {
      const ex = examples()[Number(chip.dataset.example)];
      if (!ex) return;
      if (stored) showStored(ex);
      else { setInput(ex.original); run(); }
    } else if (el.closest("#random")) {
      const pool = DATA.samples.filter((s) => !last || s.original !== last.original);
      if (pool.length) showStored(pool[Math.floor(Math.random() * pool.length)]);
    } else if (el.closest("#copy")) {
      if (!last) return;
      try {
        await navigator.clipboard.writeText(last.normalized);
        $("copy").textContent = t("btn.copied");
        setTimeout(() => { $("copy").textContent = t("btn.copy"); }, 1500);
      } catch (_) { /* trình duyệt chặn clipboard: bỏ qua */ }
    }
  });

  root.addEventListener("input", (e) => { if (e.target && e.target.id === "text") fitInput(); });
  root.addEventListener("keydown", (e) => {
    const el = e.target instanceof Element ? e.target : null;
    if (!el) return;
    // Enter gửi câu (Shift+Enter cũng không xuống dòng: model nhận một câu). Bỏ qua khi bộ gõ tiếng Việt đang ghép
    // dấu (isComposing / keyCode 229), nếu không Enter để chốt chữ sẽ gửi câu đang gõ dở.
    if (el.id === "text" && e.key === "Enter" && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      const form = $("form");
      if (form && form.requestSubmit) form.requestSubmit();
      else run();
    } else if ((e.key === "Enter" || e.key === " ") && el.matches(".tile.changed")) {
      e.preventDefault();
      el.click();
    }
  });
  window.addEventListener("resize", fitInput);

  applyLang();
  fitInput();

  // Backend "cpu": Space vừa thức dậy → báo sớm, trước khi người dùng bấm
  if (transport.health) {
    transport.health().then((h) => {
      if (!h || h.ready || busy) return;
      if (h.state === "failed") { setStatus("status.failed", "error"); return; }
      setStatus("status.warming");
      transport.waitUntilReady().then((ok) => {
        if (statusKey === "status.warming") setStatus(ok ? null : "status.failed", ok ? "" : "error");
      });
    });
  }
}

// Chạy độc lập (index.html của app FastAPI). Trong Space Gradio, space_app đặt VN_EMBEDDED và tự gọi startVietNorm.
if (typeof window !== "undefined" && !window.VN_EMBEDDED && document.getElementById("form")) {
  Promise.all([
    fetch("/static/i18n.json").then((r) => r.json()),
    fetch("/static/data.json").then((r) => r.json()).catch(() => ({ stats: {}, examples: [], samples: [] })),
  ]).then(([i18n, data]) => startVietNorm({ i18n, data, backend: "cpu", transport: fetchTransport() }));
}
