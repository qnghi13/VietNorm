// Trang demo ViLexNorm: gọi /api/normalize, vẽ ô âm tiết (ô bị sửa lật sang mặt sau), song ngữ VI/EN.
// Mọi chữ từ người dùng / model chỉ gán bằng textContent (không chèn HTML) → chuỗi chứa thẻ HTML hiện nguyên văn.
"use strict";

const MAX_CHARS = 300;
const FLIP_STAGGER_MS = 120;
const HEALTH_POLL_MS = 5000;
const HEALTH_MAX_POLLS = 60; // ~5 phút: quá thế thì báo lỗi thay vì "đang khởi động" mãi

const $ = (id) => document.getElementById(id);
let I18N = { vi: {}, en: {} };
let DATA = { stats: null, examples: [] };
// HF nhúng Space trong iframe *.hf.space: trình duyệt chặn bộ nhớ bên thứ ba thì chạm vào localStorage ném lỗi
function safeGet(key) {
  try { return window.localStorage.getItem(key); } catch (_) { return null; }
}
function safeSet(key, value) {
  try { window.localStorage.setItem(key, value); } catch (_) { /* không lưu được: chỉ mất lựa chọn ngôn ngữ */ }
}

let lang = safeGet("lang") === "en" ? "en" : "vi";
let last = null; // kết quả gần nhất, để vẽ lại dòng meta khi đổi ngôn ngữ
let statusKey = null;
let statusIsError = false;
let busy = false;

function t(key, vars = {}) {
  const s = (I18N[lang] && I18N[lang][key]) || (I18N.vi && I18N.vi[key]) || key;
  return s.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? String(vars[k]) : ""));
}

function applyLang() {
  document.documentElement.lang = lang;
  document.title = t("doc.title");
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
  document.querySelectorAll(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  renderStats();
  if (last) renderMeta(last);
  if (statusKey) setStatus(statusKey, statusIsError);
  if (busy) $("run").textContent = t("btn.running");
}

function setStatus(key, isError = false) {
  statusKey = key;
  statusIsError = isError;
  const el = $("status");
  if (!key) { el.hidden = true; el.textContent = ""; return; }
  el.hidden = false;
  el.textContent = t(key);
  el.classList.toggle("error", isError);
}

function renderStats() {
  const s = DATA.stats;
  if (!s) return;
  $("stat-err").textContent = s.gguf_dev_err.toFixed(2);
  $("stat-err-l2").textContent = t("stats.err.l2", { bartpho: s.bartpho_dev_err.toFixed(2) });
  $("stat-speed").textContent = `${s.median_s.toFixed(1)} s`;
  $("stat-speed-l2").textContent = t("stats.speed.l2", { threads: s.threads });
  $("stat-size").textContent = `${s.gguf_gb.toFixed(1)} GB`;
  $("stat-size-l1").textContent = t("stats.size.l1", { model: s.model });
  $("stat-size-l2").textContent = t("stats.size.l2", { quant: s.quant });
}

function renderExamples() {
  const box = $("examples");
  box.replaceChildren();
  for (const ex of DATA.examples) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = ex.original;
    b.addEventListener("click", () => { $("text").value = ex.original; run(); });
    box.appendChild(b);
  }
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

function renderPending(text) {
  const box = $("tiles");
  box.replaceChildren();
  for (const syl of text.trim().split(/\s+/)) {
    const el = tile(syl, null);
    el.classList.add("pending");
    box.appendChild(el);
  }
  $("meta").hidden = true;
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
      const delay = reduce ? 0 : 250 + FLIP_STAGGER_MS * k++;
      setTimeout(() => el.classList.add("flipped"), delay);
    }
    box.appendChild(el);
  }
  renderMeta(r);
}

function renderMeta(r) {
  const parts = [
    r.n_changed ? t("result.changed", { n: r.n_changed }) : t("result.none"),
    t("result.time", { s: r.seconds.toFixed(1) }),
    t("result.cpu", { threads: DATA.stats ? DATA.stats.threads : 2 }),
  ];
  $("meta-text").textContent = parts.join(" · ");
  $("meta").hidden = false;
}

function setBusy(on) {
  busy = on;
  $("run").disabled = on;
  $("run").textContent = on ? t("btn.running") : t("btn.run");
}

const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

// true khi model sẵn sàng; false khi server báo hỏng ("failed") hoặc chờ quá ~5 phút
async function waitUntilReady() {
  for (let i = 0; i < HEALTH_MAX_POLLS; i++) {
    try {
      const r = await fetch("/api/health", { cache: "no-store" });
      if (r.ok) {
        const h = await r.json();
        if (h.ready) return true;
        if (h.state === "failed") return false;
      }
    } catch (_) { /* Space đang khởi động lại: thử tiếp */ }
    await sleep(HEALTH_POLL_MS);
  }
  return false;
}

async function run() {
  if (busy) return;
  const text = $("text").value.trim();
  if (!text) { setStatus("status.empty", true); return; }
  if (text.length > MAX_CHARS) { setStatus("status.too_long", true); return; }
  setBusy(true);
  setStatus(null);
  last = null;
  renderPending(text);
  try {
    for (;;) {
      const resp = await fetch("/api/normalize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (resp.ok) {
        last = await resp.json();
        setStatus(null);
        renderResult(last);
        return;
      }
      const detail = (await resp.json().catch(() => ({}))).detail;
      if (resp.status === 503 && detail === "loading") {
        setStatus("status.loading");
        if (await waitUntilReady()) continue; // model đã sẵn sàng: tự gửi lại câu
        setStatus("status.failed", true);
        $("tiles").replaceChildren();
        return;
      }
      if (resp.status === 422) setStatus(detail === "too_long" ? "status.too_long" : "status.empty", true);
      else setStatus("status.error", true);
      $("tiles").replaceChildren();
      return;
    }
  } catch (_) {
    setStatus("status.error", true);
    $("tiles").replaceChildren();
  } finally {
    setBusy(false);
  }
}

async function init() {
  const [i18n, data] = await Promise.all([
    fetch("/static/i18n.json").then((r) => r.json()),
    fetch("/static/data.json").then((r) => r.json()).catch(() => ({ stats: null, examples: [] })),
  ]);
  I18N = i18n;
  DATA = data;
  renderExamples();
  applyLang();

  document.querySelectorAll(".lang button").forEach((b) => b.addEventListener("click", () => {
    lang = b.dataset.lang;
    safeSet("lang", lang);
    applyLang();
  }));
  $("form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
  $("copy").addEventListener("click", async () => {
    if (!last) return;
    try {
      await navigator.clipboard.writeText(last.normalized);
      $("copy").textContent = t("btn.copied");
      setTimeout(() => { $("copy").textContent = t("btn.copy"); }, 1500);
    } catch (_) { /* trình duyệt chặn clipboard: bỏ qua */ }
  });

  // Space vừa thức dậy: báo sớm, trước khi người dùng bấm
  fetch("/api/health", { cache: "no-store" }).then((r) => r.json()).then((h) => {
    if (h.ready || busy) return;
    if (h.state === "failed") { setStatus("status.failed", true); return; }
    setStatus("status.warming");
    waitUntilReady().then((ok) => {
      if (statusKey === "status.warming") setStatus(ok ? null : "status.failed", !ok);
    });
  }).catch(() => {});
}

init();
