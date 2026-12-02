/* DIP Studio front-end — plain JavaScript, no framework.
   Sections: helpers · state · API · viewer · tool panel · pages · router · boot */
"use strict";

// ───────────────────────── helpers ─────────────────────────
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;                 // only used for our own static SVG icons
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const $ = (sel, root = document) => root.querySelector(sel);

const ICONS = {
  menu: '<svg viewBox="0 0 24 24"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>',
  upload: '<svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
  download: '<svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
  undo: '<svg viewBox="0 0 24 24"><polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/></svg>',
  redo: '<svg viewBox="0 0 24 24"><polyline points="15 14 20 9 15 4"/><path d="M4 20v-7a4 4 0 0 1 4-4h12"/></svg>',
  reset: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>',
  zin: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>',
  zout: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/></svg>',
  play: '<svg viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
  check: '<svg viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>',
};
const icon = (n) => h("span", { html: ICONS[n], style: "display:inline-grid" });

function toast(msg, kind = "") {
  const t = h("div", { class: "toast " + kind, role: "status" }, msg);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), kind === "err" ? 6000 : 2600);
}
let loadingCount = 0;
function loading(on, text = "Processing…") {
  loadingCount = Math.max(0, loadingCount + (on ? 1 : -1));
  $("#loader-text").textContent = text;
  $("#loader").hidden = loadingCount === 0;
}

// ───────────────────────── state ─────────────────────────
const S = {
  catalog: null,
  img: null,                // server workspace state, or null when nothing is uploaded
  preview: null,            // {src, title} — shown in the "Processed" pane but not applied
  view: "side",             // side | slider | original | processed
  zoom: "fit",              // "fit" or a number
  params: {},               // remembered parameter values per operation id
  opSel: {},                // selected operation per category
  results: {},              // last result per operation id
  pick: null,               // last pixel clicked in a viewer
  uid: Date.now(),          // unique id of the current upload (cache key)
  lastRoute: null,
};
const ZOOMS = [0.25, 0.5, 1, 2, 4, 8];
const MAX_UPLOAD_MB = 15;

// ───────────────────────── API ─────────────────────────
async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, { credentials: "same-origin", ...opts });
  } catch {
    throw new Error("Cannot reach the server. Is it still running?");
  }
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok || (data && data.ok === false)) {
    throw new Error((data && data.error) || `Server error (${res.status})`);
  }
  return data;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

async function uploadFile(file, asReference = false) {
  if (!file) return;
  if (!/^image\//.test(file.type) && !/\.(png|jpe?g|bmp|tiff?|gif|webp)$/i.test(file.name)) {
    return toast("Please choose an image file (PNG, JPG, BMP, TIFF, GIF or WEBP).", "err");
  }
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return toast(`File is larger than ${MAX_UPLOAD_MB} MB.`, "err");
  const fd = new FormData();
  fd.append("file", file);
  loading(true, "Uploading…");
  try {
    const r = await api(asReference ? "/api/reference" : "/api/upload", { method: "POST", body: fd });
    S.img = r.state; S.preview = null;
    if (!asReference) { S.results = {}; S.pick = null; S.uid = Date.now(); }
    (r.state.notes || []).forEach((n) => toast(n));
    toast(asReference ? "Reference image uploaded" : `Loaded ${r.state.filename} (${r.state.width}×${r.state.height})`, "ok");
    render();
  } catch (e) { toast(e.message, "err"); } finally { loading(false); }
}

async function loadSample(name) {
  loading(true, "Loading sample…");
  try {
    const r = await post("/api/sample", { name });
    S.img = r.state; S.preview = null; S.results = {}; S.uid = Date.now();
    toast(`Loaded sample “${name}”`, "ok");
    render();
  } catch (e) { toast(e.message, "err"); } finally { loading(false); }
}

async function historyAction(action, body) {
  try {
    const r = await post("/api/" + action, body);
    S.img = r.state; S.preview = null;
    refreshChrome(); updateViewer(); updateHistory();
  } catch (e) { toast(e.message, "err"); }
}

// ───────────────────────── shared UI pieces ─────────────────────────
function dropzone(label = "Drop an image here, or click to browse") {
  const z = h("div", { class: "dropzone", role: "button", tabindex: "0", "aria-label": "Upload an image" },
    h("strong", {}, label), h("span", { class: "small" }, "PNG · JPG · BMP · TIFF · GIF · WEBP — up to 15 MB"));
  const open = () => $("#file-input").click();
  z.addEventListener("click", open);
  z.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  ["dragenter", "dragover"].forEach((ev) => z.addEventListener(ev, (e) => { e.preventDefault(); z.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => z.addEventListener(ev, () => z.classList.remove("drag")));
  return z;
}
const SAMPLES = [["astronaut", "Color photo"], ["camera", "Grayscale photo"], ["coins", "Objects / segmentation"], ["moon", "Low contrast"], ["fingerprint", "Synthetic fingerprint"]];
function sampleButtons() {
  return h("div", { class: "samples", "aria-label": "Sample images" },
    SAMPLES.map(([n, d]) => h("button", { class: "sample", onclick: () => loadSample(n) },
      h("img", { src: `/static/samples/${n}.png`, alt: "", width: 32, height: 32 }), h("span", {}, d))));
}
function metricsList(obj) {
  const keys = Object.keys(obj || {});
  if (!keys.length) return null;
  return h("div", { class: "metrics" }, keys.map((k) => h("div", { class: "metric" }, h("span", {}, k), h("b", {}, String(obj[k])))));
}
function tableEl(t) {
  return h("div", {}, t.title ? h("h3", {}, t.title) : null,
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, t.columns.map((c) => h("th", {}, c)))),
      h("tbody", {}, t.rows.map((r) => h("tr", {}, r.map((c) => h("td", {}, String(c)))))))));
}
function galleryEl(panels) {
  return h("div", { class: "gallery" }, panels.map((p) => {
    const img = h("img", { src: p.image, alt: p.title, loading: "lazy", onclick: () => lightbox(p.image) });
    img.addEventListener("load", () => img.classList.toggle("pix", img.naturalWidth < 160));
    return h("figure", { class: "shot", style: "margin:0" }, img, h("figcaption", {}, p.title, p.caption ? h("small", {}, p.caption) : null));
  }));
}
function lightbox(src) {
  const img = h("img", { src, alt: "Enlarged result" });
  img.addEventListener("load", () => img.classList.toggle("pix", img.naturalWidth < 160));
  const box = h("div", { class: "lightbox", onclick: () => box.remove(), role: "dialog", "aria-label": "Enlarged image" }, img);
  document.body.append(box);
}

// ───────────────────────── viewer ─────────────────────────
function srcFor(which) {
  // S.uid changes on every upload, S.img.version on every operation -> URLs are unique per image state
  if (which === "original") return `/api/image/original?v=${S.uid}`;
  return `/api/image/current?v=${S.uid}-${S.img.version}`;
}
function applyZoom(img) {
  const w = img.naturalWidth;
  if (S.zoom === "fit") { img.style.width = ""; img.style.maxWidth = "100%"; img.style.maxHeight = "60vh"; }
  else { img.style.maxWidth = "none"; img.style.maxHeight = "none"; img.style.width = Math.round(w * S.zoom) + "px"; }
  img.classList.toggle("pix", w < 160);
}
function setZoom(z) { S.zoom = z; updateViewer(); }
function zoomStep(dir) {
  let i = S.zoom === "fit" ? ZOOMS.indexOf(1) : ZOOMS.indexOf(S.zoom);
  if (i < 0) i = ZOOMS.indexOf(1);
  setZoom(ZOOMS[Math.min(ZOOMS.length - 1, Math.max(0, i + dir))]);
}

async function pickPixel(ev, img, statusEl) {
  const r = img.getBoundingClientRect();
  const x = Math.min(img.naturalWidth - 1, Math.max(0, Math.floor((ev.clientX - r.left) / r.width * img.naturalWidth)));
  const y = Math.min(img.naturalHeight - 1, Math.max(0, Math.floor((ev.clientY - r.top) / r.height * img.naturalHeight)));
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const [R, G, B] = g.getImageData(x, y, 1, 1).data;
  S.pick = { x, y, rgb: [R, G, B] };
  statusEl.textContent = "";
  statusEl.append(h("span", {}, `Pixel (x=${x}, y=${y})`), h("span", {}, `R ${R}  G ${G}  B ${B}`));
}

function viewerCard(title = "Image workspace") {
  const card = h("section", { class: "card", id: "viewer-card", "aria-label": title });
  card.append(h("div", { id: "viewer" }));
  setTimeout(updateViewer, 0);
  return card;
}

function updateViewer() {
  const box = $("#viewer");
  if (!box) return;
  box.textContent = "";
  if (!S.img) {
    box.append(h("div", { class: "empty" }, h("h3", {}, "No image loaded"),
      h("p", {}, "Upload an image to start. It stays loaded while you try different operations."), dropzone(), sampleButtons()));
    return;
  }
  const modeBtn = (id, label) => h("button", { class: S.view === id ? "on" : "", onclick: () => { S.view = id; updateViewer(); } }, label);
  const bar = h("div", { class: "viewer-bar" },
    h("div", { class: "seg", role: "group", "aria-label": "View mode" },
      modeBtn("side", "Side by side"), modeBtn("slider", "Before / After"), modeBtn("original", "Original"), modeBtn("processed", "Processed")),
    h("div", { class: "zoom", role: "group", "aria-label": "Zoom" },
      h("button", { class: "icon-btn", "aria-label": "Zoom out", onclick: () => zoomStep(-1) }, icon("zout")),
      h("span", {}, S.zoom === "fit" ? "Fit" : Math.round(S.zoom * 100) + "%"),
      h("button", { class: "icon-btn", "aria-label": "Zoom in", onclick: () => zoomStep(1) }, icon("zin")),
      h("button", { class: "btn small", onclick: () => setZoom("fit") }, "Fit"),
      h("button", { class: "btn small", onclick: () => setZoom(1) }, "100%")));
  const status = h("div", { class: "status-line", "aria-live": "polite" },
    h("span", {}, `${S.img.width}×${S.img.height} px · ${S.img.channels === 1 ? "1 channel" : "3 channels"}`),
    S.preview ? h("span", { class: "preview-flag" }, `Preview: ${S.preview.title} (not applied)`) : null,
    h("span", {}, "Tap/click the image to read a pixel"));
  const procSrc = S.preview ? S.preview.src : srcFor("current");
  const procLabel = S.preview ? "Preview (not applied)" : (S.img.pos === 0 ? "Processed (= original)" : "Processed");

  const pane = (label, src) => {
    const img = h("img", { src, alt: label });
    img.addEventListener("load", () => applyZoom(img));
    img.addEventListener("click", (e) => pickPixel(e, img, status));
    return h("div", { class: "pane" }, h("div", { class: "pane-head" }, h("span", {}, label)), h("div", { class: "pane-body" }, img));
  };
  let body;
  if (S.view === "side") body = h("div", { class: "panes two" }, pane("Original", srcFor("original")), pane(procLabel, procSrc));
  else if (S.view === "original") body = h("div", { class: "panes" }, pane("Original", srcFor("original")));
  else if (S.view === "processed") body = h("div", { class: "panes" }, pane(procLabel, procSrc));
  else {
    const base = h("img", { src: procSrc, alt: "Processed" });
    const top = h("img", { src: srcFor("original"), alt: "Original" });
    const topWrap = h("div", { class: "top", style: "clip-path: inset(0 50% 0 0)" }, top);
    const handle = h("div", { class: "handle", style: "left:50%" });
    const slider = h("input", { type: "range", min: 0, max: 100, value: 50, "aria-label": "Before and after position" });
    slider.addEventListener("input", () => { topWrap.style.clipPath = `inset(0 ${100 - slider.value}% 0 0)`; handle.style.left = slider.value + "%"; });
    body = h("div", { class: "compare" }, base, topWrap, handle,
      h("span", { class: "tag", style: "left:8px" }, "Original"), h("span", { class: "tag", style: "right:8px" }, S.preview ? "Preview" : "Processed"), slider);
  }
  box.append(bar, body, status);
}

// ───────────────────────── tool panel ─────────────────────────
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

function paramField(op, p, onChange) {
  const vals = (S.params[op.id] ||= {});
  if (vals[p.name] === undefined) vals[p.name] = p.default;
  const id = `p-${op.id}-${p.name}`;
  const help = p.help ? h("div", { class: "help" }, p.help) : null;
  if (p.type === "bool") {
    const cb = h("input", { type: "checkbox", id }); cb.checked = !!vals[p.name];
    cb.addEventListener("change", () => { vals[p.name] = cb.checked; onChange(); });
    return h("div", { class: "field check" }, h("label", { for: id }, cb, p.label), help);
  }
  if (p.type === "select") {
    const sel = h("select", { id }, p.options.map((o) => h("option", { value: o.value }, o.label)));
    sel.value = vals[p.name];
    sel.addEventListener("change", () => { vals[p.name] = sel.value; onChange(); });
    return h("div", { class: "field" }, h("label", { for: id }, p.label), sel, help);
  }
  if (p.type === "text") {
    const t = p.multiline ? h("textarea", { id, rows: 3, placeholder: p.placeholder || "", spellcheck: "false" }) : h("input", { type: "text", id, placeholder: p.placeholder || "" });
    t.value = vals[p.name];
    t.addEventListener("input", () => { vals[p.name] = t.value; onChange(); });
    return h("div", { class: "field" }, h("label", { for: id }, p.label), t, help);
  }
  const num = h("input", { type: "number", id, min: p.min, max: p.max, step: p.step, inputmode: "decimal" }); num.value = vals[p.name];
  const rng = h("input", { type: "range", min: p.min, max: p.max, step: p.step, "aria-label": p.label }); rng.value = vals[p.name];
  const set = (v) => { vals[p.name] = v === "" ? "" : Number(v); onChange(); };
  rng.addEventListener("input", () => { num.value = rng.value; set(rng.value); });
  num.addEventListener("input", () => { rng.value = num.value; set(num.value); });
  return h("div", { class: "field" }, h("label", { for: id }, p.label), h("div", { class: "slider" }, rng, num), help);
}

function infoPanel(op) {
  const i = op.info || {};
  const row = (t, v, f) => v ? [h("dt", {}, t), h("dd", {}, f ? h("code", { class: "formula" }, v) : v)] : null;
  return h("details", { class: "info" }, h("summary", {}, "Algorithm information"),
    h("dl", {}, row("What it does", i.summary), row("Formula", i.formula, true), row("Input parameters", i.inputs), row("Output", i.outputs)));
}

function renderResult(op, data, into) {
  into.textContent = "";
  if (!data) return;
  if (data.message) into.append(h("div", { class: "note" }, data.message));
  const m = metricsList(data.metrics); if (m) into.append(h("h3", { style: "margin:12px 0 6px" }, "Measurements"), m);
  (data.tables || []).forEach((t) => into.append(tableEl(t)));
  if (data.panels && data.panels.length) into.append(h("h3", { style: "margin:12px 0 6px" }, "Results"), galleryEl(data.panels));
  if (!into.children.length && (data.has_image || data.committed)) {
    into.append(h("div", { class: "note good" }, data.committed ? "Applied. The result is now your working image (see the viewer above)." : "Preview is shown in the viewer above (Processed pane). Press “Apply to image” to keep it."));
  }
}

async function runOp(op, commit, resultBox, buttons, quiet = false) {
  if (!S.img) return toast("Upload an image first.", "err");
  buttons.forEach((b) => (b.disabled = true));
  if (!quiet) loading(true, commit ? "Applying…" : "Processing…");
  try {
    const data = await post("/api/process", { op: op.id, params: S.params[op.id] || {}, commit });
    S.results[op.id] = data;
    renderResult(op, data, resultBox);
    if (data.committed) {
      S.img = data.state; S.preview = null;
      toast(`Applied: ${op.title}`, "ok");
      refreshChrome(); updateViewer(); updateHistory();
    } else if (data.result_image) {
      S.preview = { src: data.result_image, title: op.title };
      updateViewer();
      if (!quiet) toast("Preview ready — press Apply to keep it", "ok");
    }
  } catch (e) { toast(e.message, "err"); } finally { if (!quiet) loading(false); buttons.forEach((b) => (b.disabled = !S.img)); }
}

function opCard(op) {
  const resultBox = h("div", { class: "results", "aria-live": "polite" });
  const card = h("div", {});
  const buttons = [];
  const live = op.live ? debounce(() => { if (S.img) runOp(op, false, resultBox, buttons, true); }, 450) : () => {};
  card.append(h("h2", {}, op.title), h("p", { class: "muted", style: "margin:0 0 4px" }, (op.info && op.info.summary) || ""));
  if (op.params.length) card.append(h("div", { class: "params" }, op.params.map((p) => paramField(op, p, live))));
  // "use picked pixel" buttons for coordinate groups
  const groups = [...new Set(op.params.filter((p) => p.pick).map((p) => p.group))];
  if (groups.length) {
    const row = h("div", { class: "row", style: "margin-bottom:8px" });
    groups.forEach((g) => {
      const names = op.params.filter((p) => p.group === g).map((p) => p.label.split(":")[0]);
      row.append(h("button", { class: "btn small", onclick: () => {
        if (!S.pick) return toast("Click a pixel in the image above first.", "err");
        op.params.filter((p) => p.group === g).forEach((p) => {
          const el = document.getElementById(`p-${op.id}-${p.name}`);
          el.value = S.pick[p.pick]; el.dispatchEvent(new Event("input"));
        });
        toast(`Set from picked pixel (${S.pick.x}, ${S.pick.y})`, "ok");
      } }, `Use picked pixel → ${[...new Set(names)].join(" / ")}`));
    });
    card.append(row, h("p", { class: "muted small", style: "margin:0 0 8px" }, S.pick ? `Last picked pixel: x=${S.pick.x}, y=${S.pick.y}` : "Tip: click or tap a pixel in the image to read its coordinates."));
  }
  if (op.needs_reference) {
    const has = S.img && S.img.has_reference;
    card.append(h("div", { class: "note" + (has ? " good" : "") },
      has ? "Reference image is loaded:" : "This operation needs a second (reference) image.", " ",
      has ? h("img", { src: `/api/image/reference?v=${S.uid}-${S.img.version}`, alt: "Reference image", style: "height:48px;vertical-align:middle;border-radius:6px;margin:0 6px" }) : null,
      h("button", { class: "btn small", onclick: () => $("#ref-input").click() }, icon("upload"), has ? "Replace reference" : "Upload reference")));
  }
  const mk = (label, cls, ic, fn) => { const b = h("button", { class: "btn " + cls, onclick: fn }, icon(ic), label); buttons.push(b); return b; };
  const actions = h("div", { class: "actions" });
  if (op.mode === "image") {
    actions.append(mk("Preview", "", "play", () => runOp(op, false, resultBox, buttons)),
                   mk("Apply to image", "primary", "check", () => runOp(op, true, resultBox, buttons)));
  } else {
    actions.append(mk("Run analysis", "primary", "play", () => runOp(op, false, resultBox, buttons)));
  }
  if (!S.img) buttons.forEach((b) => (b.disabled = true));
  card.append(actions, infoPanel(op), h("div", { style: "margin-top:12px" }, resultBox));
  if (S.results[op.id]) renderResult(op, S.results[op.id], resultBox);
  return card;
}

function categoryPage(cat) {
  const page = $("#page");
  if (!cat.active) {
    page.append(h("div", { class: "card" }, h("span", { class: "badge plan" }, "Not available"), h("h2", { style: "margin-top:8px" }, cat.title),
      h("p", { class: "muted" }, "No tools are registered for this section."), h("a", { class: "btn", href: "#/workspace" }, "Back to workspace")));
    return;
  }
  const ops = cat.operations;
  if (!S.opSel[cat.id] || !ops.find((o) => o.id === S.opSel[cat.id])) S.opSel[cat.id] = ops[0].id;
  const toolHost = h("div", { class: "card", id: "tool-card" });
  const draw = () => {
    toolHost.textContent = "";
    const order = [];
    ops.forEach((o) => { const m = o.module || "Tools"; if (!order.includes(m)) order.push(m); });
    const tabs = h("div", { class: "op-groups", role: "tablist" }, order.map((m) => h("div", { class: "op-group" },
      h("div", { class: "op-group-title" }, m),
      h("div", { class: "op-tabs" }, ops.filter((o) => (o.module || "Tools") === m).map((o) => h("button", {
        class: "op-tab" + (o.id === S.opSel[cat.id] ? " on" : ""), role: "tab", "aria-selected": o.id === S.opSel[cat.id],
        onclick: () => { S.opSel[cat.id] = o.id; S.preview = null; updateViewer(); draw(); } }, o.title))))));
    toolHost.append(tabs, opCard(ops.find((o) => o.id === S.opSel[cat.id])));
  };
  draw();
  page.append(h("div", { class: "layout" }, h("div", { class: "sticky" }, viewerCard()), toolHost));
}

// ───────────────────────── pages ─────────────────────────
function historyCard() {
  const card = h("section", { class: "card", id: "history-card" });
  return card;
}
function updateHistory() {
  const card = $("#history-card");
  if (!card) return;
  card.textContent = "";
  card.append(h("h2", {}, "Operation history"));
  if (!S.img) return card.append(h("p", { class: "muted" }, "Nothing yet."));
  card.append(h("ul", { class: "history" }, S.img.history.map((label, i) => h("li", {},
    h("button", { class: i === S.img.pos ? "on" : "", onclick: () => historyAction("jump", { index: i }), "aria-current": i === S.img.pos }, h("span", { class: "n" }, i), label)))));
  card.append(h("p", { class: "muted small", style: "margin:8px 0 0" }, "Click a step to go back to it. The original is always kept."));
}

function pageHome() {
  const page = $("#page");
  const hero = h("div", { class: "hero" }, h("h2", {}, "DIP Studio"),
    h("p", {}, "An interactive Digital Image Processing laboratory. Upload one image, apply operations one after another, compare with the original and download the result."));
  if (S.img) {
    hero.append(h("div", { class: "row" }, h("a", { class: "btn", href: "#/workspace" }, "Open workspace"),
      h("a", { class: "btn", href: "#/info" }, "Image information"), h("span", {}, `Loaded: ${S.img.filename} · ${S.img.width}×${S.img.height}`)));
  } else hero.append(dropzone(), sampleButtons());
  page.append(hero);
  const cards = (S.catalog.categories).map((c) => h("a", { class: "module-card", href: `#/cat/${c.id}` },
    h("span", { class: "badge " + (c.active ? "good" : "plan") }, c.active ? `${c.operations.length} tools ready` : `Planned · Phase ${c.phase}`),
    h("h3", {}, c.title), h("ul", {}, c.modules.map((m) => h("li", {}, m)))));
  cards.unshift(h("a", { class: "module-card", href: "#/info" }, h("span", { class: "badge good" }, "Ready"), h("h3", {}, "Image Information"),
    h("ul", {}, h("li", {}, "Module 1: type, size, entropy, memory dashboard"))));
  page.append(h("h2", { style: "margin:18px 0 10px" }, "Laboratory sections"), h("div", { class: "grid cards" }, cards));
}

function pageWorkspace() {
  const page = $("#page");
  page.append(viewerCard());
  const dl = h("section", { class: "card" }, h("h2", {}, "Image file"));
  if (!S.img) { page.append(dl); dl.append(dropzone(), sampleButtons()); return; }
  const get = (fmt, which = "current") => () => { location.href = `/api/download?format=${fmt}&which=${which}`; };
  dl.append(h("p", { class: "muted small", style: "margin-top:0" }, "Download the processed image (PNG is lossless)."),
    h("div", { class: "actions" },
      h("button", { class: "btn primary", onclick: get("png") }, icon("download"), "PNG"),
      h("button", { class: "btn", onclick: get("jpg") }, "JPG"), h("button", { class: "btn", onclick: get("bmp") }, "BMP"),
      h("button", { class: "btn", onclick: get("tiff") }, "TIFF"), h("button", { class: "btn", onclick: get("png", "original") }, "Original PNG")),
    h("div", { style: "margin-top:12px" }, dropzone("Replace with another image")));
  page.append(historyCard(), dl);
  updateHistory();
}

async function pageInfo() {
  const page = $("#page");
  if (!S.img) {
    page.append(h("div", { class: "card" }, h("div", { class: "empty" }, h("h3", {}, "No image loaded"), h("p", {}, "Upload an image to see its overview."), dropzone(), sampleButtons())));
    return;
  }
  const host = h("div", {}, h("div", { class: "skeleton" })); page.append(host);
  try {
    const { info } = await api("/api/info");
    if (!host.isConnected) return;
    host.textContent = "";
    host.append(h("div", { class: "card" }, h("div", { class: "row" }, h("span", { class: "badge" }, info.type),
      h("b", {}, S.img.filename), h("span", { class: "muted small" }, info.is_original ? "original image" : "current (processed) image"))));
    (info.notes || []).forEach((n) => host.append(h("div", { class: "note" }, n)));
    const secs = Object.entries(info.sections).map(([name, kv]) => h("section", { class: "card kv-section" }, h("h3", {}, name), metricsList(kv)));
    host.append(h("div", { class: "grid cards" }, secs));
    const charts = [h("img", { src: info.histogram, alt: "Grayscale histogram", style: "width:100%;height:auto" })];
    if (info.rgb_histogram) charts.push(h("img", { src: info.rgb_histogram, alt: "RGB histograms", style: "width:100%;height:auto" }));
    host.append(h("section", { class: "card" }, h("h2", {}, "Intensity distribution"), h("div", { class: "grid", style: "grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr))" }, charts)));
    host.append(h("div", { class: "note good" }, "Raw memory is width × height × channels × bytes per sample. It is not the same as the compressed file size on disk."));
  } catch (e) { host.textContent = ""; host.append(h("div", { class: "note" }, e.message)); }
}

function pageHelp() {
  const page = $("#page");
  const steps = ["Upload an image (or pick a sample) on the Home or Workspace page.", "Open a tool section from the menu, choose an algorithm tab and set its parameters.",
    "Press Preview to see the result without changing anything, then Apply to keep it. The next tool works on the new result.",
    "Use Undo / Redo / Reset in the top bar, or click any step in the history list. The original is never modified.",
    "Use Before / After or Side by side to compare, then Download the result."];
  page.append(h("div", { class: "card" }, h("h2", {}, "How to use DIP Studio"), h("ol", {}, steps.map((s) => h("li", {}, s))),
    h("p", { class: "muted small" }, "Shortcuts: Ctrl+Z undo · Ctrl+Y redo. On phones, pinch the image to zoom and tap it to read a pixel value.")));
  page.append(h("div", { class: "card" }, h("h2", {}, "Limits"), h("ul", {}, [
    "Images larger than 2000 px on the long side are down-scaled for speed (you are told when this happens).",
    "Up to 30 operations are kept in history; the original is always kept.",
    "Sessions are deleted from the server after 12 hours of inactivity."].map((s) => h("li", {}, s)))));
  const q = h("input", { type: "text", placeholder: "Search algorithms…", "aria-label": "Search algorithms" });
  const list = h("div", {});
  const ops = S.catalog.categories.flatMap((c) => c.operations.map((o) => ({ ...o, cat: c.title })));
  const draw = () => {
    list.textContent = "";
    const t = q.value.trim().toLowerCase();
    ops.filter((o) => !t || (o.title + o.cat + (o.info.summary || "")).toLowerCase().includes(t)).forEach((o) =>
      list.append(h("details", { class: "info" }, h("summary", {}, o.title, h("span", { class: "badge", style: "margin-left:8px" }, o.cat)),
        h("dl", {}, h("dt", {}, "What it does"), h("dd", {}, o.info.summary || ""), h("dt", {}, "Formula"), h("dd", {}, h("code", { class: "formula" }, o.info.formula || "")),
          h("dt", {}, "Input parameters"), h("dd", {}, o.info.inputs || "—"), h("dt", {}, "Output"), h("dd", {}, o.info.outputs || "—")))));
    if (!list.children.length) list.append(h("p", { class: "muted" }, "No algorithm matches that search."));
  };
  q.addEventListener("input", draw);
  draw();
  page.append(h("div", { class: "card" }, h("h2", {}, `Algorithm reference (${ops.length})`), h("div", { class: "field", style: "margin-bottom:10px" }, q), list));
  page.append(h("div", { class: "card" }, h("h2", {}, "About"), h("p", {}, "DIP Studio — Interactive Digital Image Processing Laboratory. Built from the CSE 4246 DIP Sessional laboratory scripts and extended with the full module list. Algorithms run on the server in Python (OpenCV + NumPy)."),
    h("p", { class: "muted small" }, "Educational note: each tool has an “Algorithm information” panel with the formula, parameters and output description.")));
}

// ───────────────────────── chrome (nav, top bar) ─────────────────────────
function buildNav() {
  const route = currentRoute();
  const link = (href, label, cls = "", tag = "") => h("a", { href, class: cls + (route.key === href ? " active" : ""), onclick: closeMenu },
    h("span", { class: "dot" }), label, tag ? h("span", { class: "tag" }, tag) : null);
  const nav = $("#nav"); nav.textContent = "";
  nav.append(link("#/home", "Home", "ready"), link("#/workspace", "Image Workspace", "ready"), link("#/info", "Image Information", "ready"),
    h("div", { class: "nav-group" }, "Laboratory"));
  S.catalog.categories.forEach((c) => nav.append(link(`#/cat/${c.id}`, c.title, c.active ? "ready" : "", c.active ? String(c.operations.length) : `P${c.phase}`)));
  nav.append(h("div", { class: "nav-group" }, "More"), link("#/help", "Help / About", "ready"));
}
function refreshChrome() {
  const a = $("#top-actions"); a.textContent = "";
  const has = !!S.img;
  const btn = (ic, label, fn, dis, cls = "icon-btn") => h("button", { class: cls, "aria-label": label, title: label, onclick: fn, disabled: dis }, icon(ic), cls === "btn small" ? h("span", { class: "label" }, label) : null);
  a.append(btn("upload", "Upload", () => $("#file-input").click(), false, "btn small"),
    btn("undo", "Undo", () => historyAction("undo"), !has || !S.img.can_undo),
    btn("redo", "Redo", () => historyAction("redo"), !has || !S.img.can_redo),
    btn("reset", "Reset to original", () => historyAction("reset"), !has || S.img.pos === 0),
    btn("download", "Download", () => { location.href = "/api/download?format=png"; }, !has));
  $("#sidebar-foot").textContent = has ? `${S.img.filename} · ${S.img.width}×${S.img.height}` : "No image loaded";
}
function openMenu() { $("#sidebar").classList.add("open"); $("#scrim").classList.add("show"); }
function closeMenu() { $("#sidebar").classList.remove("open"); $("#scrim").classList.remove("show"); }

// ───────────────────────── router ─────────────────────────
function currentRoute() {
  const hash = location.hash || "#/home";
  const m = hash.match(/^#\/cat\/([a-z]+)$/);
  if (m) return { key: hash, page: "cat", id: m[1] };
  const known = { "#/home": "home", "#/workspace": "workspace", "#/info": "info", "#/help": "help" };
  return known[hash] ? { key: hash, page: known[hash] } : { key: "#/home", page: "home" };
}
function render() {
  if (!S.catalog) return;
  const r = currentRoute();
  if (S.lastRoute !== r.key) S.preview = null;      // a preview belongs to the page it was made on
  S.lastRoute = r.key;
  const page = $("#page"); page.textContent = "";
  let title = "Home";
  if (r.page === "home") pageHome();
  else if (r.page === "workspace") { title = "Image Workspace"; pageWorkspace(); }
  else if (r.page === "info") { title = "Image Information"; pageInfo(); }
  else if (r.page === "help") { title = "Help / About"; pageHelp(); }
  else {
    const cat = S.catalog.categories.find((c) => c.id === r.id);
    if (!cat) { location.hash = "#/home"; return; }
    title = cat.title; categoryPage(cat);
  }
  $("#page-title").textContent = title;
  document.title = `${title} — DIP Studio`;
  buildNav(); refreshChrome(); closeMenu();
  if (r.page === "workspace") updateHistory();
  window.scrollTo({ top: 0 });
}

// ───────────────────────── boot ─────────────────────────
async function boot() {
  $("#menu-btn").append(icon("menu"));
  $("#menu-btn").addEventListener("click", openMenu);
  $("#scrim").addEventListener("click", closeMenu);
  $("#file-input").addEventListener("change", (e) => { uploadFile(e.target.files[0]); e.target.value = ""; });
  $("#ref-input").addEventListener("change", (e) => { uploadFile(e.target.files[0], true); e.target.value = ""; });
  window.addEventListener("hashchange", render);

  // drag & drop anywhere on the page
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes("Files")) { depth++; $("#drop-overlay").hidden = false; } });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("#drop-overlay").hidden = true; });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; $("#drop-overlay").hidden = true; const f = e.dataTransfer.files[0]; if (f) uploadFile(f); });
  window.addEventListener("keydown", (e) => {
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName) || !S.img) return;
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === "z" && !e.shiftKey) { e.preventDefault(); if (S.img.can_undo) historyAction("undo"); }
    else if ((e.ctrlKey || e.metaKey) && (k === "y" || (k === "z" && e.shiftKey))) { e.preventDefault(); if (S.img.can_redo) historyAction("redo"); }
  });

  try {
    const [catalog, state] = await Promise.all([api("/api/catalog"), api("/api/state")]);
    S.catalog = catalog;
    S.img = state.has_image ? state : null;
  } catch (e) {
    $("#page").append(h("div", { class: "card" }, h("h2", {}, "Cannot start"), h("p", {}, e.message)));
    return;
  }
  render();
}
boot();
