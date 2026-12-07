/* Gold Desk dashboard: a live page over the JSON API. No libraries, works offline on the laptop. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (v, sign = false) => v == null ? "—" : (sign && v > 0 ? "+" : v < 0 ? "-" : "") + "$" + Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const price = (v) => v == null ? "—" : Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pct = (v) => v == null ? "—" : Math.round(v * 100) + "%";
const cls = (v) => v > 0 ? "pos" : v < 0 ? "neg" : "";
const when = (iso) => {
  if (!iso) return "—";
  const d = typeof iso === "number" ? new Date(iso * 1000) : new Date(iso);
  return d.toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
};
const day = (t) => new Date(t * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "2-digit" });
const TF_NAMES = { M5: "5 min", M15: "15 min", H1: "1 hour", H4: "4 hours", D: "1 day" };

const state = { overview: null, tf: null, chart: null, mode: "candles", journal: [], busy: false };

/* ---------- API ---------- */
async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (init.method !== "GET") init.headers["X-Requested-With"] = "gold-app";
  if (opts.body !== undefined) { init.body = opts.body; init.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, init);
  let body = null;
  try { body = await r.json(); } catch { body = null; }
  const detail = body && body.detail;
  if (!r.ok) throw new Error(Array.isArray(detail) ? detail.map((d) => d.msg || String(d)).join("; ") : (detail || `${r.status} ${r.statusText}`));
  return body;
}
function toast(msg, ms = 3500) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.hidden = true; }, ms);
}
function confirmBox(title, text, yes = "Confirm") {
  return new Promise((resolve) => {
    $("#modalTitle").textContent = title; $("#modalText").textContent = text; $("#modalYes").textContent = yes;
    const m = $("#modal"); m.hidden = false;
    const done = (v) => { m.hidden = true; $("#modalYes").onclick = $("#modalNo").onclick = null; resolve(v); };
    $("#modalYes").onclick = () => done(true); $("#modalNo").onclick = () => done(false);
  });
}
async function withBusy(btn, label, fn) {
  const old = btn.innerHTML; btn.disabled = true; btn.innerHTML = `<span class="spin"></span>${esc(label)}`;
  try { return await fn(); } catch (e) { toast(e.message); } finally { btn.disabled = false; btn.innerHTML = old; }
}

/* ---------- Tabs ---------- */
$$(".tab").forEach((b) => b.addEventListener("click", () => {
  $$(".tab").forEach((x) => x.classList.toggle("on", x === b));
  $$(".pane").forEach((p) => p.classList.toggle("on", p.id === "pane-" + b.dataset.tab));
  try { localStorage.setItem("gold.tab", b.dataset.tab); } catch { /* private mode */ }
  if (b.dataset.tab === "journal") loadJournal();
  if (b.dataset.tab === "tests") loadTestHistory();
  if (b.dataset.tab === "market") drawChart();
  if (b.dataset.tab === "signals") loadSignals();
  if (b.dataset.tab === "context") loadContext();
}));

/* ---------- Overview ---------- */
async function loadOverview() {
  const o = await api("/api/overview");
  state.overview = o;
  if (!state.tf) state.tf = o.settings.granularity;
  renderChips(o); renderCards(o); renderControls(o); renderNews(o); renderEvidence(o); renderSafety(o);
  renderTfButtons(o);
  return o;
}
function renderChips(o) {
  const s = o.settings, c = o.controls;
  const orders = c.orders_possible ? ["good", "Demo orders on"] :
    s.mode === "research" ? ["", "Research mode: advice only"] :
      c.paused ? ["warn", "New orders paused"] : ["warn", "New orders blocked"];
  $("#chips").innerHTML = [
    `<span class="chip ${orders[0]}">${esc(orders[1])}</span>`,
    workerChip(o.worker_seen, o.now),
    `<span class="chip">${esc(TF_NAMES[s.granularity] || s.granularity)} candles</span>`,
    `<span class="chip ${s.phone_alerts ? "good" : "warn"}">Phone alerts ${s.phone_alerts ? "on" : "off"}</span>`,
    `<span class="chip">Prices: ${esc(s.market_data_source)}</span>`,
    state.dq ? `<span class="chip ${state.dq.status === "OK" || state.dq.status === "MARKET_CLOSED" ? (state.dq.single_source ? "warn" : "good") : "bad"}" title="${esc(state.dq.message)}">Data ${esc(human(state.dq.status))}${state.dq.single_source ? " · single source" : ""}</span>` : "",
    `<span class="chip" title="refreshes every 30 seconds">Updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>`,
  ].join("");
}
function workerChip(seen, now) {
  if (!seen) return `<span class="chip warn" title="scripts/run_paper_worker.py has not run here">Worker not running</span>`;
  const min = Math.round((Date.parse(now) - Date.parse(seen)) / 60000);
  return min <= 15 ? `<span class="chip good" title="last pass ${min} min ago">Worker running</span>`
    : `<span class="chip bad" title="last pass ${min} min ago">Worker quiet ${min} min</span>`;
}
function renderCards(o) {
  const lc = o.last_candle, p = o.performance || {}, t = o.today, st = o.streak, d = o.latest_decision, ls = o.latest_state;
  const total = (p.realized_pnl ?? p.total_pnl ?? 0) + (p.unrealized_pnl ?? 0);
  $("#cards").innerHTML = [
    card("Gold, last close", lc ? price(lc.close) : "—", lc ? when(lc.time) : "no candles yet"),
    card("Latest decision", ls ? `<span class="badge ${ST_TONE[ls.state] ?? ""}">${esc(ls.state)}</span>`
      : d ? `<span class="badge ${esc(d.decision)}">${esc(d.decision)}</span>` : "—",
      ls ? `${(ls.reasons || [])[0] || ""} · ${when(ls.checked_at)}` : d ? `score ${Number(d.score).toFixed(2)} · ${when(d.candle_close)}` : "none yet"),
    card("Today (demo)", `<span class="${cls(t.pnl)}">${money(t.pnl, true)}</span>`,
      `${t.trades}/${t.max_trades} trades · loss limit ${money(t.max_daily_loss)}`),
    card("Losses in a row", `${st.losses_in_a_row} / ${st.limit}`,
      st.paused_until ? `paused until ${when(st.paused_until)}` : "pauses at " + st.limit),
  ].join("");
  function card(k, v, s) { return `<div class="card"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="s">${esc(s)}</div></div>`; }
  void total;
}
function renderControls(o) {
  const s = o.settings, c = o.controls;
  $("#controls").innerHTML = `
    <div class="ctl"><div><div class="t">Prices</div><div class="d">Download the newest closed candles now</div></div>
      <button class="btn" id="btnRefresh">Refresh</button></div>
    <div class="ctl"><div><div class="t">New demo orders</div><div class="d">${s.mode === "research"
      ? "Research mode: the app only advises. Paper mode is switched on in .env, not here."
      : c.kill_switch_env ? "Kill switch is on in .env (TRADING_ENABLED=false)."
        : c.paused ? "Paused from here. Monitoring continues." : "Allowed, within every risk rule."}</div></div>
      <button class="btn ${c.paused ? "primary" : ""}" id="btnPause">${c.paused ? "Resume" : "Pause"}</button></div>
    <div class="ctl"><div><div class="t">Close all demo positions</div><div class="d">Emergency button. Demo only; there is no live version.</div></div>
      <button class="btn danger" id="btnFlatten" ${s.mode !== "paper" ? "disabled" : ""}>Close all</button></div>`;
  $("#btnRefresh").onclick = (e) => withBusy(e.currentTarget, "Refreshing", async () => {
    const r = await api("/market/refresh", { method: "POST" }); toast(r.error ? "Price download failed: " + r.error : `Stored ${r.stored} candles`);
    await refreshAll();
  });
  $("#btnPause").onclick = (e) => withBusy(e.currentTarget, "Saving", async () => {
    await api("/api/control/" + (c.paused ? "resume" : "pause"), { method: "POST" });
    toast(c.paused ? "New demo orders resumed (every risk rule still applies)" : "New demo orders paused");
    await loadOverview();
  });
  $("#btnFlatten").onclick = async (e) => {
    if (!(await confirmBox("Close every demo position?", "This closes all open demo positions at the current price. It cannot be undone.", "Close all"))) return;
    withBusy(e.currentTarget, "Closing", async () => {
      const r = await api("/trades/flatten-paper?confirm=true", { method: "POST" });
      toast(`Closed ${r.closed.length} demo position(s)`); await refreshAll();
    });
  };
  loadPositions();
}
async function loadPositions() {
  const rows = await api("/trades/positions?n=20");
  const open = rows.filter((p) => p.status === "OPEN"), closed = rows.filter((p) => p.status !== "OPEN").slice(0, 6);
  if (!rows.length) { $("#positions").innerHTML = `<p class="empty">No demo positions yet.</p>`; return; }
  const tr = (p) => `<tr><td data-k="Side" class="nowrap"><span class="badge ${p.side}">${p.side}</span> ${p.units} oz</td>
    <td data-k="Entry">${price(p.entry_price)}</td><td data-k="Stop / target">${price(p.stop_loss)} / ${price(p.take_profit)}</td>
    <td data-k="Result" class="${cls(p.status === "OPEN" ? p.unrealized_pnl : p.realized_pnl)}">${p.status === "OPEN" ? "open " + money(p.unrealized_pnl, true) : money(p.realized_pnl, true) + " " + esc(p.exit_reason || "")}</td>
    <td data-k="When">${when(p.opened_at)}</td></tr>`;
  $("#positions").innerHTML = `<div class="tscroll"><table class="stack"><thead><tr><th>Side</th><th>Entry</th><th>Stop / target</th><th>Result</th><th>Opened</th></tr></thead>
    <tbody>${open.concat(closed).map(tr).join("")}</tbody></table></div>`;
}
function renderNews(o) {
  const n = o.news;
  const rows = (n.active ? [`<div class="ctl"><div><div class="t">Now: ${esc(n.active)}</div><div class="d">No new orders until it ends.</div></div><span class="badge no">ACTIVE</span></div>`] : [])
    .concat(n.upcoming.map((w) => `<div class="ctl"><div><div class="t">${esc(w.name)}</div><div class="d">${when(w.start)} to ${new Date(w.end).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</div></div></div>`));
  $("#news").innerHTML = rows.length ? `<div class="controls">${rows.join("")}</div>` : `<p class="empty">Nothing in the next 7 days.</p>`;
}

/* ---------- Timeframes and chart ---------- */
function renderTfButtons(o) {
  const html = o.timeframes.map((g) => `<button data-tf="${g}" class="${g === state.tf ? "on" : ""}">${esc(TF_NAMES[g] || g)}</button>`).join("");
  if ($("#tf").dataset.sig !== html) {
    $("#tf").innerHTML = html; $("#tf").dataset.sig = html;
    $$("#tf button").forEach((b) => b.onclick = () => { state.tf = b.dataset.tf; renderTfButtons(o); loadChart(true); $("#analysis").innerHTML = ""; });
  }
  const sel = $("#btTf");
  if (!sel.options.length) {
    sel.innerHTML = o.timeframes.map((g) => `<option value="${g}">${esc(TF_NAMES[g])}</option>`).join("");
    sel.value = o.settings.granularity;
  }
}
$$("#chartMode button").forEach((b) => b.onclick = () => {
  state.mode = b.dataset.mode; $$("#chartMode button").forEach((x) => x.classList.toggle("on", x === b)); drawChart();
});

async function loadChart(reset = false) {
  try {
    const d = await api(`/api/candles?granularity=${state.tf}&limit=600`);
    const prev = state.chart;
    const keep = prev && !reset && prev.tf === d.granularity;
    state.chart = { tf: d.granularity, c: d.candles, marks: d.marks, view: keep ? prev.view : null };
    state.chartErr = null;
    computeOverlays(state.chart);
    drawChart();
  } catch (e) { state.chart = null; state.chartErr = "Prices unavailable: " + e.message; drawChart(); }
}
function computeOverlays(ch) {
  const c = ch.c, n = 20, k = 2 / (200 + 1);
  let ema = null;
  ch.up = []; ch.dn = []; ch.ema = [];
  for (let i = 0; i < c.length; i++) {
    if (i >= n) {
      let hi = -Infinity, lo = Infinity;
      for (let j = i - n; j < i; j++) { hi = Math.max(hi, c[j].h); lo = Math.min(lo, c[j].l); }
      ch.up.push(hi); ch.dn.push(lo);
    } else { ch.up.push(null); ch.dn.push(null); }
    ema = ema == null ? c[i].c : c[i].c * k + ema * (1 - k);
    ch.ema.push(i >= 50 ? ema : null);
  }
}
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function setupCanvas(cv) {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { g, w: r.width, h: r.height };
}
function drawEmpty(msg) {
  const { g, w, h } = setupCanvas($("#chart"));
  g.clearRect(0, 0, w, h); g.fillStyle = css("--muted"); g.font = "14px " + css("--font"); g.textAlign = "center";
  g.fillText(msg, w / 2, h / 2);
}
function drawChart() {
  const ch = state.chart, cv = $("#chart");
  if (!ch || !ch.c.length) return drawEmpty(state.chartErr || "No candles yet. Press Refresh under Controls.");
  const { g, w, h } = setupCanvas(cv);
  const padR = 62, padB = 24, padT = 10, W = w - padR, H = h - padB - padT;
  const n = ch.c.length;
  if (!ch.view) { const span = Math.min(n, w < 600 ? 90 : 160); ch.view = { start: n - span, span }; }
  const v = ch.view; v.span = Math.max(15, Math.min(n, v.span)); v.start = Math.max(0, Math.min(n - v.span, v.start));
  const i0 = Math.floor(v.start), i1 = Math.min(n, Math.ceil(v.start + v.span));
  let lo = Infinity, hi = -Infinity;
  for (let i = i0; i < i1; i++) { lo = Math.min(lo, ch.c[i].l); hi = Math.max(hi, ch.c[i].h); }
  const padP = (hi - lo) * 0.06 || 1; lo -= padP; hi += padP;
  const X = (i) => ((i - v.start) + 0.5) / v.span * W;
  const Y = (p) => padT + (hi - p) / (hi - lo) * H;
  ch.geom = { X, Y, W, H, padT, lo, hi, i0, i1 };
  g.clearRect(0, 0, w, h);
  // grid + price axis
  g.font = "11px " + css("--font"); g.fillStyle = css("--muted"); g.strokeStyle = css("--line"); g.lineWidth = 1;
  const step = niceStep((hi - lo) / 6);
  for (let p = Math.ceil(lo / step) * step; p <= hi; p += step) {
    const y = Math.round(Y(p)) + .5; g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke();
    g.textAlign = "left"; g.fillText(price(p), W + 6, y + 4);
  }
  // time axis
  g.textAlign = "center";
  const every = Math.max(1, Math.round(v.span / (W / 90)));
  for (let i = i0; i < i1; i++) if (i % every === 0) g.fillText(ch.tf === "D" ? day(ch.c[i].t) : when(ch.c[i].t), X(i), h - 6);
  // overlays
  line(g, ch.up, X, Y, i0, i1, css("--accent"), [4, 4]);
  line(g, ch.dn, X, Y, i0, i1, css("--accent"), [4, 4]);
  line(g, ch.ema, X, Y, i0, i1, css("--blue"), []);
  // price
  const bw = Math.max(1, W / v.span * 0.65);
  if (state.mode === "line") {
    g.strokeStyle = css("--text"); g.lineWidth = 1.6; g.beginPath();
    for (let i = i0; i < i1; i++) { const x = X(i), y = Y(ch.c[i].c); i === i0 ? g.moveTo(x, y) : g.lineTo(x, y); }
    g.stroke();
  } else {
    for (let i = i0; i < i1; i++) {
      const k = ch.c[i], up = k.c >= k.o, col = up ? css("--buy") : css("--sell");
      g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 1;
      const x = X(i); g.beginPath(); g.moveTo(Math.round(x) + .5, Y(k.h)); g.lineTo(Math.round(x) + .5, Y(k.l)); g.stroke();
      const y1 = Y(Math.max(k.o, k.c)), y2 = Y(Math.min(k.o, k.c));
      g.fillRect(x - bw / 2, y1, bw, Math.max(1, y2 - y1));
    }
  }
  // last price tag
  const last = ch.c[n - 1].c, ly = Y(last);
  if (ly > padT && ly < padT + H) {
    g.fillStyle = css("--accent"); g.fillRect(W + 2, ly - 9, padR - 4, 18);
    g.fillStyle = css("--accent-ink"); g.textAlign = "left"; g.fillText(price(last), W + 6, ly + 4);
  }
  // markers
  const tIndex = new Map(ch.c.map((k, i) => [k.t, i]));
  const secs = { M15: 900, H1: 3600, H4: 14400, D: 86400 }[ch.tf] || 86400;
  for (const m of ch.marks) {
    const ts = Date.parse(m.time) / 1000;
    let i = tIndex.get(ts - secs); if (i == null) i = tIndex.get(Math.floor(ts / secs) * secs); if (i == null || i < i0 || i >= i1) continue;
    const x = X(i), y = m.price ? Y(m.price) : Y(ch.c[i].c);
    const buy = m.kind === "BUY" || m.side === "BUY";
    const signal = m.kind === "BUY" || m.kind === "SELL";       // a proposal; placed ones also show as ENTRY
    if (signal && m.approved) continue;
    const col = m.kind === "EXIT" ? css("--text") : buy ? css("--buy") : css("--sell"), s = signal ? 4 : 6;
    g.save(); g.fillStyle = col; g.strokeStyle = col; g.lineWidth = 1.2; if (signal) g.globalAlpha = 0.6;
    g.beginPath();
    if (m.kind === "EXIT") { g.arc(x, y, 4, 0, Math.PI * 2); }
    else if (buy) { g.moveTo(x, y + 4); g.lineTo(x - s, y + 4 + 1.7 * s); g.lineTo(x + s, y + 4 + 1.7 * s); g.closePath(); }
    else { g.moveTo(x, y - 4); g.lineTo(x - s, y - 4 - 1.7 * s); g.lineTo(x + s, y - 4 - 1.7 * s); g.closePath(); }
    signal ? g.stroke() : g.fill();                              // hollow = signal not placed, solid = demo entry
    g.restore();
  }
  if (ch.hover != null) crosshair(g, ch, ch.hover);
}
function line(g, arr, X, Y, i0, i1, color, dash) {
  g.save(); g.strokeStyle = color; g.lineWidth = 1.2; g.setLineDash(dash); g.beginPath(); let on = false;
  for (let i = i0; i < i1; i++) { if (arr[i] == null) { on = false; continue; } const x = X(i), y = Y(arr[i]); on ? g.lineTo(x, y) : g.moveTo(x, y); on = true; }
  g.stroke(); g.restore();
}
function niceStep(raw) { const p = Math.pow(10, Math.floor(Math.log10(raw))); const f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; }
function crosshair(g, ch, i) {
  const { X, padT, H } = ch.geom, x = X(i);
  g.save(); g.strokeStyle = css("--muted"); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + H); g.stroke(); g.restore();
}
(function chartInput() {
  const cv = $("#chart"), tip = $("#chartTip");
  let drag = null, pinch = null;
  const idxAt = (clientX) => {
    const ch = state.chart; if (!ch || !ch.geom) return null;
    const r = cv.getBoundingClientRect(), x = clientX - r.left;
    if (x > ch.geom.W) return null;
    const i = Math.floor(ch.view.start + x / ch.geom.W * ch.view.span);
    return i >= 0 && i < ch.c.length ? i : null;
  };
  const showTip = (clientX, clientY) => {
    const ch = state.chart, i = idxAt(clientX);
    if (i == null) { tip.hidden = true; if (ch) { ch.hover = null; drawChart(); } return; }
    ch.hover = i; drawChart();
    const k = ch.c[i], chg = i > 0 ? (k.c - ch.c[i - 1].c) / ch.c[i - 1].c : 0;
    tip.innerHTML = `<b>${ch.tf === "D" ? new Date(k.t * 1000).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric" }) : when(k.t)}</b><br>
      Open ${price(k.o)} · High ${price(k.h)}<br>Low ${price(k.l)} · Close <b>${price(k.c)}</b><br>
      <span class="${cls(chg)}">${chg >= 0 ? "+" : ""}${(chg * 100).toFixed(2)}%</span>${ch.up[i] ? ` · range ${price(ch.dn[i])}–${price(ch.up[i])}` : ""}`;
    const r = cv.getBoundingClientRect(); tip.hidden = false;
    const tx = clientX - r.left + 14, ty = clientY - r.top + 14;
    tip.style.left = Math.min(tx, r.width - tip.offsetWidth - 4) + "px"; tip.style.top = Math.min(ty, r.height - tip.offsetHeight - 4) + "px";
  };
  cv.addEventListener("pointerdown", (e) => { cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, start: state.chart && state.chart.view.start, moved: false }; });
  cv.addEventListener("pointermove", (e) => {
    const ch = state.chart; if (!ch) return;
    if (drag && e.pointerType === "mouse" ? e.buttons : drag) {
      const dx = e.clientX - drag.x; if (Math.abs(dx) > 4) drag.moved = true;
      if (drag.moved && !pinch) { ch.view.start = drag.start - dx / ch.geom.W * ch.view.span; tip.hidden = true; ch.hover = null; drawChart(); return; }
    }
    if (e.pointerType === "mouse") showTip(e.clientX, e.clientY);
  });
  cv.addEventListener("pointerup", (e) => { if (drag && !drag.moved) showTip(e.clientX, e.clientY); drag = null; });
  cv.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") { tip.hidden = true; if (state.chart) { state.chart.hover = null; drawChart(); } } });
  cv.addEventListener("wheel", (e) => { e.preventDefault(); zoom(e.deltaY > 0 ? 1.15 : 1 / 1.15, e.clientX); }, { passive: false });
  cv.addEventListener("touchstart", (e) => { if (e.touches.length === 2) { pinch = { d: dist(e.touches), span: state.chart && state.chart.view.span }; } }, { passive: true });
  cv.addEventListener("touchmove", (e) => {
    if (pinch && e.touches.length === 2 && state.chart) { const f = pinch.d / dist(e.touches); const ch = state.chart;
      const mid = (e.touches[0].clientX + e.touches[1].clientX) / 2; const target = pinch.span * f; zoom(target / ch.view.span, mid); }
  }, { passive: true });
  cv.addEventListener("touchend", () => { pinch = null; });
  function dist(t) { return Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY); }
  function zoom(f, clientX) {
    const ch = state.chart; if (!ch || !ch.geom) return;
    const r = cv.getBoundingClientRect(), frac = Math.min(1, Math.max(0, (clientX - r.left) / ch.geom.W));
    const at = ch.view.start + frac * ch.view.span, span = Math.max(15, Math.min(ch.c.length, ch.view.span * f));
    ch.view.span = span; ch.view.start = at - frac * span; drawChart();
  }
})();
window.addEventListener("resize", () => { drawChart(); if (state.paperEq) drawLine($("#paperEq"), state.paperEq); if (state.btEq) drawLine($("#btEq"), state.btEq); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawChart());

/* ---------- Analysis ---------- */
$("#btnAnalyze").onclick = (e) => withBusy(e.currentTarget, "Asking", async () => {
  const r = await api(`/api/analyze?granularity=${state.tf}`, { method: "POST" }); renderAnalysis(r);
});
$("#btnRun").onclick = (e) => withBusy(e.currentTarget, "Deciding", async () => {
  const r = await api("/signals/run", { method: "POST" });
  toast(r.status === "already decided" ? "This candle was already decided: see the Journal" : `Decided: ${r.decision}`);
  await refreshAll();
});
function renderAnalysis(r) {
  const p = r.proposal, trade = p.decision !== "NO_TRADE";
  const risk = r.risk ? `<p><span class="badge ${r.risk.approved ? "ok" : "no"}">${r.risk.approved ? "RISK CHECK PASSED" : "RISK CHECK REFUSED"}</span></p>
    <ul>${r.risk.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "";
  $("#analysis").innerHTML = `
    <div class="item" style="margin-top:10px">
      <div class="row"><span class="badge ${esc(p.decision)}">${esc(p.decision)}</span>
        <b>${esc(TF_NAMES[p.granularity])}</b><span class="when">candle closed ${when(p.data_time)}</span></div>
      <div class="muted">Agreement score ${Number(p.score).toFixed(2)}</div>
      <div class="bar"><i style="left:0;width:${Math.round(p.score * 100)}%"></i></div>
      ${trade ? `<div class="levels"><div><span>Entry</span><b>${price(p.entry)}</b></div><div><span>Stop</span><b>${price(p.stop_loss)}</b></div><div><span>Target</span><b>${price(p.take_profit)}</b></div></div>` : ""}
      ${risk}
      <div class="agents">${r.opinions.map(agentRow).join("")}</div>
      <p class="hint">Advice only: not journaled and no order placed.</p>
    </div>`;
}
function agentRow(o) {
  const w = Math.round(Math.abs(o.score) * 50), left = o.score >= 0 ? 50 : 50 - w;
  return `<div class="agent"><div><div class="n">${esc(o.agent.replace("_", " "))}</div>
      <span class="badge ${o.stance === "BUY" ? "BUY" : o.stance === "SELL" ? "SELL" : ""}">${esc(o.veto ? "VETO" : o.stance)}</span></div>
    <div><div class="bar"><i style="left:${left}%;width:${w}%;background:${o.score >= 0 ? "var(--buy)" : "var(--sell)"}"></i></div>
      <div class="muted" style="margin:4px 0 0">${o.reasons.map(esc).join("; ") || "—"}</div></div></div>`;
}

/* ---------- Journal ---------- */
$("#onlyTrades").onchange = () => renderJournal();
async function loadJournal() {
  state.journal = await api("/signals?n=200"); renderJournal();
  const eq = await api("/api/equity");
  state.paperEq = eq.points.length ? [{ t: eq.points[0].t - 1, v: eq.start }, ...eq.points] : [];
  drawLine($("#paperEq"), state.paperEq, "No closed demo trades yet.");
  const perf = state.overview && state.overview.performance;
  $("#paperStats").innerHTML = perf ? statsTable(perf) : "";
}
function renderJournal() {
  const only = $("#onlyTrades").checked;
  const rows = state.journal.filter((d) => !only || d.decision !== "NO_TRADE");
  if (!rows.length) { $("#journal").innerHTML = `<p class="empty">No decisions yet.</p>`; return; }
  $("#journal").innerHTML = `<div class="list">${rows.map((d) => `
    <details class="item"><summary><span class="badge ${esc(d.decision)}">${esc(d.decision)}</span>
      <span>${esc(TF_NAMES[d.granularity] || d.granularity)}</span>
      ${d.decision !== "NO_TRADE" ? `<span>${price(d.entry)} → stop ${price(d.stop_loss)} / target ${price(d.take_profit)}</span>
        <span class="badge ${d.risk_approved ? "ok" : "no"}">${d.risk_approved ? "placed" : "not placed"}</span>` : ""}
      <span class="when">${when(d.candle_close)}</span></summary>
      <ul>${(d.rationale || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
      ${(d.risk_reasons || []).length ? `<h3>Risk check</h3><ul>${d.risk_reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
      ${(d.opinions || []).length ? `<div class="agents">${d.opinions.map(agentRow).join("")}</div>` : ""}
    </details>`).join("")}</div>`;
}
function statsTable(p) {
  const keys = [["closed_trades", "Closed trades"], ["trades", "Closed trades"], ["win_rate", "Win rate"], ["realized_pnl", "Booked"], ["total_pnl", "Booked"],
    ["unrealized_pnl", "Open"], ["max_drawdown_usd", "Worst drop"], ["drift", "Versus the backtest"]];
  const seen = new Set();
  const rows = keys.filter(([k, label]) => p[k] != null && !seen.has(label) && seen.add(label)).map(([k, label]) => {
    const v = p[k]; const s = k === "win_rate" ? pct(v) : typeof v === "number" ? (k.includes("trades") ? v : money(v, true)) : esc(v);
    return `<tr><td>${esc(label)}</td><td>${s}</td></tr>`; });
  return rows.length ? `<table>${rows.join("")}</table>` : "";
}

/* ---------- Line chart (equity) ---------- */
function drawLine(cv, pts, emptyMsg = "") {
  if (!cv) return;
  const { g, w, h } = setupCanvas(cv); g.clearRect(0, 0, w, h);
  if (!pts || pts.length < 2) { g.fillStyle = css("--muted"); g.font = "13px " + css("--font"); g.textAlign = "center"; g.fillText(emptyMsg, w / 2, h / 2); return; }
  const pad = 8, padR = 64, t0 = pts[0].t, t1 = pts[pts.length - 1].t;
  let lo = Math.min(...pts.map((p) => p.v)), hi = Math.max(...pts.map((p) => p.v)); const m = (hi - lo) * .08 || 1; lo -= m; hi += m;
  const X = (t) => pad + (t - t0) / ((t1 - t0) || 1) * (w - pad - padR), Y = (v) => pad + (hi - v) / (hi - lo) * (h - 2 * pad - 14);
  const base = pts[0].v, end = pts[pts.length - 1].v;
  g.strokeStyle = css("--line"); g.setLineDash([3, 3]); g.beginPath(); g.moveTo(pad, Y(base)); g.lineTo(w - padR, Y(base)); g.stroke(); g.setLineDash([]);
  g.strokeStyle = end >= base ? css("--buy") : css("--sell"); g.lineWidth = 2; g.beginPath();
  pts.forEach((p, i) => (i ? g.lineTo(X(p.t), Y(p.v)) : g.moveTo(X(p.t), Y(p.v)))); g.stroke();
  g.fillStyle = css("--muted"); g.font = "11px " + css("--font"); g.textAlign = "left";
  g.fillText(money(hi - m), w - padR + 6, Y(hi - m) + 4); g.fillText(money(lo + m), w - padR + 6, Y(lo + m) + 4);
  g.textAlign = "center"; g.fillText(day(t0), pad + 30, h - 2); g.fillText(day(t1), w - padR - 30, h - 2);
}

/* ---------- Tests ---------- */
$("#btnBacktest").onclick = (e) => withBusy(e.currentTarget, "Testing", async () => {
  const r = await api(`/api/backtest?granularity=${$("#btTf").value}&source=${$("#btSrc").value}`, { method: "POST" });
  renderBacktest(r); loadTestHistory(); loadOverview();
});
$("#btnRobust").onclick = (e) => withBusy(e.currentTarget, "Checking 48 variations", async () => {
  const r = await api(`/api/robustness?granularity=${$("#btTf").value}&source=${$("#btSrc").value}`, { method: "POST" });
  renderRobust(r); loadTestHistory(); loadOverview();
});
const SRC = { long: "gold futures, longest history", spot: "spot gold (Stooq)", auto: "recent prices" };
function renderBacktest(r) {
  const m = r.metrics, d = r.double_costs;
  state.btEq = r.equity.map((p) => ({ t: p.t, v: p.v }));
  $("#btOut").innerHTML = `<div class="item" style="margin-top:12px">
    <div class="row wrap"><span class="badge ${esc(r.verdict.split(" ")[0])}">${esc(r.verdict)}</span><span>${esc(r.why)}</span></div>
    <p class="muted">${esc(TF_NAMES[r.granularity])} candles, ${r.candles.toLocaleString()} of them, ${esc(SRC[r.source] || r.source)} · ${esc(m.start || "").slice(0, 10)} to ${esc(m.end || "").slice(0, 10)}</p>
    <canvas id="btEq" class="mini" aria-label="Test account value"></canvas>
    <div class="tscroll"><table class="stack"><thead><tr><th></th><th>Normal costs</th><th>Double costs</th></tr></thead><tbody>
      ${[["Trades", "trades", (x) => x], ["Win rate", "win_rate", pct], ["Result", "total_pnl", (x) => money(x, true)], ["Worst drop", "max_drawdown_usd", money],
        ["Profit factor", "profit_factor", (x) => x == null ? "—" : Number(x).toFixed(2)], ["First half", "first_half_pnl", (x) => money(x, true)], ["Second half", "second_half_pnl", (x) => money(x, true)],
        ["Losses in a row (worst)", "losing_streak", (x) => x]].map(([l, k, f]) => `<tr><td data-k="">${l}</td><td data-k="Normal costs">${f(m[k])}</td><td data-k="Double costs">${f(d[k])}</td></tr>`).join("")}
    </tbody></table></div>
    <details style="margin-top:10px"><summary class="muted">Last ${r.trades.length} trades</summary><div class="tscroll"><table class="stack"><thead><tr><th>Entry</th><th>Side</th><th>Oz</th><th>Exit</th><th>Result</th></tr></thead><tbody>
      ${r.trades.slice().reverse().map((t) => `<tr><td data-k="Entry">${esc(String(t.entry_time).slice(0, 16))} @ ${price(t.entry)}</td><td data-k="Side"><span class="badge ${t.side}">${t.side}</span></td><td data-k="Oz">${t.units}</td><td data-k="Exit">${esc(t.exit_reason)} @ ${price(t.exit)}</td><td data-k="Result" class="${cls(t.pnl)}">${money(t.pnl, true)}</td></tr>`).join("")}
    </tbody></table></div></details>
    <p class="hint">${esc(r.note)}</p></div>`;
  drawLine($("#btEq"), state.btEq);
}
function renderRobust(r) {
  const grid = r.grid || [];
  const chans = [...new Set(grid.map((x) => x.channel))], stops = [...new Set(grid.map((x) => x.stop_atr))], rrs = [...new Set(grid.map((x) => x.reward_risk))];
  const maxAbs = Math.max(1, ...grid.map((x) => Math.abs(x.total_pnl)));
  const cell = (x) => { const a = Math.min(1, Math.abs(x.total_pnl) / maxAbs) * .55 + .08; const c = x.total_pnl > 0 ? "var(--buy)" : "var(--sell)";
    return `<td style="background:color-mix(in srgb, ${c} ${Math.round(a * 100)}%, transparent);${x.is_default ? "outline:2px solid var(--text);outline-offset:-2px" : ""}" title="${x.trades} trades">${money(x.total_pnl, true).replace(".00", "")}</td>`; };
  $("#btOut").innerHTML = `<div class="item" style="margin-top:12px">
    <div class="row wrap"><span class="badge ${esc(r.verdict)}">${esc(r.verdict)}</span><span>${esc(r.why)}</span></div>
    <div class="cards" style="margin:10px 0">
      <div class="card"><div class="k">Nearby settings that profit</div><div class="v">${pct(r.share_profitable)}</div></div>
      <div class="card"><div class="k">Luck test: samples that lose</div><div class="v">${r.luck_loss_share == null ? "—" : pct(r.luck_loss_share)}</div><div class="s">lower is better; under 10% is good</div></div>
      <div class="card"><div class="k">Profitable years</div><div class="v">${r.years_profitable} / ${r.years.length}</div></div>
      <div class="card"><div class="k">Default settings</div><div class="v ${cls(r.total_pnl)}">${money(r.total_pnl, true)}</div><div class="s">${r.trades} trades</div></div>
    </div>
    <h3>Result by setting (outlined = the one the app uses)</h3>
    ${rrs.map((rr) => `<p class="muted" style="margin:8px 0 4px">Target ${rr}× the stop distance</p><div class="tscroll"><table class="heat"><thead><tr><th>Range \\ stop</th>${stops.map((s) => `<th>${s} ATR</th>`).join("")}</tr></thead><tbody>
      ${chans.map((ch) => `<tr><th>${ch} candles</th>${stops.map((s) => cell(grid.find((x) => x.channel === ch && x.stop_atr === s && x.reward_risk === rr))).join("")}</tr>`).join("")}</tbody></table></div>`).join("")}
    <h3>Year by year</h3>
    <div class="tscroll"><table><tbody><tr>${r.years.map((y) => `<td style="text-align:center"><div class="muted">${y.year}</div><b class="${cls(y.pnl)}">${money(y.pnl, true).replace(".00", "")}</b><div class="muted">${y.trades} tr</div></td>`).join("")}</tr></tbody></table></div>
    <p class="hint">${esc(r.note)}</p></div>`;
}
async function loadTestHistory() {
  const runs = await api("/reports/backtests");
  $("#btHistory").innerHTML = runs.length ? `<div class="tscroll"><table class="stack"><thead><tr><th>When</th><th>What</th><th>Verdict</th><th>Trades</th><th>Result</th></tr></thead><tbody>
    ${runs.map((r) => `<tr><td data-k="When">${when(r.created_at)}</td><td data-k="What">${esc([r.strategy === "robustness" ? "Robustness" : r.strategy === "compare" ? "Comparison" : "Test", TF_NAMES[r.granularity] || r.granularity, SRC[r.metrics.source] || r.metrics.source].filter(Boolean).join(" · "))}</td>
      <td data-k="Verdict"><span class="badge ${esc(String(r.metrics.verdict || "").split(" ")[0])}">${esc(r.metrics.verdict || "—")}</span></td><td data-k="Trades">${r.metrics.trades ?? "—"}</td>
      <td data-k="Result" class="${cls(r.metrics.total_pnl)}">${money(r.metrics.total_pnl, true)}</td></tr>`).join("")}</tbody></table></div>` : `<p class="empty">No tests yet. Run one above.</p>`;
}

/* ---------- Smart Money view and strategy comparison ---------- */
const CODES = {
  WARMUP: "Not enough candles yet", DATA_GAP: "Missing candles recently", BIAS_UNCERTAIN: "Higher-timeframe trend unclear",
  BIAS_RANGING: "Higher timeframe is ranging", ABNORMAL_VOLATILITY: "Volatility unusually high", OUTSIDE_SESSION: "Outside London / New York hours",
  NEWS_BLACKOUT: "News window", NO_LIQUIDITY_SWEEP: "No liquidity sweep yet", NO_STRUCTURE_BREAK: "No structure break after the sweep",
  CHOCH_INVALIDATED: "The change of character failed", NO_ZONE_RETEST: "Price is not retesting an order block or gap",
  NO_CONFIRMATION_CANDLE: "No confirming candle", ENTRY_OUTSIDE_ZONE: "Price ran too far from the zone", NOT_IN_DISCOUNT: "Not in the discount half",
  NOT_IN_PREMIUM: "Not in the premium half", STOP_ON_WRONG_SIDE: "Stop would be on the wrong side", NO_LIQUIDITY_TARGET: "No liquidity target",
  REWARD_RISK_TOO_LOW: "Reward too small for the risk", SETUP_COMPLETE: "All conditions met",
};
const code = (c) => CODES[c] || c.replace(/_/g, " ").toLowerCase();
$("#btnSmc").onclick = (e) => withBusy(e.currentTarget, "Reading", async () => {
  const r = await api(`/api/smc?granularity=${$("#smcTf").value}`, { method: "POST" }); renderSmc(r);
});
function renderSmc(r) {
  const p = r.proposal, trade = p.decision !== "NO_TRADE", s = p.structure_state || {};
  const zone = p.order_block || p.fair_value_gap;
  $("#smcOut").innerHTML = `<div class="item" style="margin-top:10px">
    <div class="row wrap"><span class="badge ${esc(p.decision)}">${esc(p.decision)}</span>
      ${trade ? `<b>${esc(p.setup_type)}</b><span class="badge">${esc(p.confidence)} confluence</span>` : `<span>${esc(code(p.reason_codes[p.reason_codes.length - 1] || ""))}</span>`}
      <span class="when">candle closed ${when(p.data_time)}</span></div>
    <p class="muted">Higher-timeframe trend: <b>${esc(s.htf_bias || "—")}</b>${s.price_zone ? ` · price in the <b>${esc(s.price_zone)}</b> half of the range` : ""}</p>
    ${trade ? `<div class="levels"><div><span>Entry</span><b>${price(p.entry)}</b></div><div><span>Stop</span><b>${price(p.stop_loss)}</b></div><div><span>Target</span><b>${price(p.take_profit)}</b></div><div><span>Reward / risk</span><b>${p.planned_rr}</b></div></div>
      <ul>${p.liquidity_event ? `<li>${esc(p.liquidity_event.type)} at ${price(p.liquidity_event.level)} (${when(p.liquidity_event.bar_time)})</li>` : ""}
        ${zone ? `<li>${p.order_block ? "Order block" : "Fair value gap"} ${price(zone.bottom)} to ${price(zone.top)}</li>` : ""}
        ${p.invalidation.map((x) => `<li>Invalid if ${esc(x)}</li>`).join("")}</ul>` : ""}
    <p class="hint">${esc(r.note)} Confidence counts optional confluences; it is not a chance of profit.</p></div>`;
}
$("#btnCompare").onclick = (e) => withBusy(e.currentTarget, "Comparing (about a minute)", async () => {
  const r = await api(`/api/compare?granularity=${$("#cmpTf").value}&source=${$("#cmpSrc").value}`, { method: "POST" });
  renderCompare(r); loadTestHistory();
});
const NAMES = { smc_strict_v1: "Smart Money (strict)", smc_balanced_v1: "Smart Money (balanced)", ema_atr_benchmark_v1: "EMA benchmark",
  ema_trend: "EMA trend", vol_breakout: "Breakout (live)", mean_reversion: "Mean reversion" };
function renderCompare(r) {
  if (!r || !r.strategies) return;
  const f2 = (x) => x == null ? "—" : Number(x).toFixed(2);
  const bh = r.benchmark_buy_and_hold.out_of_sample || {};
  const rows = r.strategies.map((s) => { const o = s.out_of_sample, w = s.walk_forward, a = s.acceptance;
    const failed = a.checks.filter((c) => !c.ok).map((c) => c.rule);
    return `<tr><td data-k="Strategy"><b>${esc(NAMES[s.id] || s.id)}</b> <span class="muted">v${esc(s.version)}</span></td>
      <td data-k="Trades">${o.trades ?? 0}</td><td data-k="Per trade">${f2(o.expectancy_r)}R</td><td data-k="Profit factor">${f2(o.profit_factor)}</td>
      <td data-k="Win rate">${pct(o.win_rate)}</td><td data-k="Result" class="${cls(o.total_pnl)}">${money(o.total_pnl ?? 0, true)}</td>
      <td data-k="Worst drop">${pct(o.max_drawdown_pct)}</td><td data-k="Walk-forward" class="${cls(w.pnl)}">${money(w.pnl, true)} <span class="muted">(${w.trades})</span></td>
      <td data-k="Verdict"><span class="badge ${a.accepted ? "ok" : "no"}">${a.accepted ? "ACCEPTED" : "NOT ACCEPTED"}</span>
        ${failed.length ? `<div class="muted">${failed.map(esc).join("; ")}</div>` : ""}</td></tr>`; }).join("");
  $("#cmpOut").innerHTML = `<div class="item" style="margin-top:12px">
    <p class="muted">${esc(TF_NAMES[r.granularity] || r.granularity)} candles (${r.candles.toLocaleString()}), trend from ${esc(TF_NAMES[r.htf] || r.htf)}.
      Unseen period ${esc(r.periods.out_of_sample[0].slice(0, 10))} to ${esc(r.periods.out_of_sample[1].slice(0, 10))}.
      Same for all: $${r.same_for_all.spread_usd} spread, $${r.same_for_all.slippage_usd} slippage, $${r.same_for_all.risk_per_trade_usd} risk per trade.</p>
    <div class="tscroll"><table class="stack"><thead><tr><th>Strategy</th><th>Trades</th><th>Per trade</th><th>Profit factor</th><th>Win rate</th><th>Result</th><th>Worst drop</th><th>Walk-forward</th><th>Verdict</th></tr></thead><tbody>
      ${rows}<tr><td data-k="Strategy"><b>Buy and hold 1 oz</b></td><td data-k="Trades">1</td><td>—</td><td>—</td><td>—</td><td data-k="Result" class="${cls(bh.one_ounce_pnl)}">${money(bh.one_ounce_pnl, true)}</td><td>—</td><td>—</td><td>benchmark</td></tr>
    </tbody></table></div>
    <p class="hint">Numbers are for the unseen period only. ${esc(r.note)}</p></div>`;
}
api("/api/compare/latest").then(renderCompare).catch(() => {});

/* ---------- Strategy league ---------- */
const STATUS = { ready: ["ok", "READY"], proving: ["", "PROVING"], benched: ["no", "BENCHED"] };
async function loadLeague() {
  const r = await api("/api/league");
  if (!r.rows || !r.rows.length) { $("#league").innerHTML = `<p class="empty">${esc(r.note || "No league results yet.")}</p>`; return; }
  $("#league").innerHTML = `<div class="tscroll"><table class="stack"><thead><tr><th>Strategy</th><th>Status</th><th>Closed trades</th><th>Win rate</th><th>Result</th><th>Per trade</th><th>Now</th></tr></thead><tbody>
    ${r.rows.map((x) => { const [c, label] = STATUS[x.status] || ["", x.status]; const o = x.open_trade;
      return `<tr><td data-k="Strategy"><b>${esc(x.name)}</b> <span class="muted">${esc(TF_NAMES[x.timeframe] || x.timeframe)}</span></td>
      <td data-k="Status"><span class="badge ${c}">${label}</span></td>
      <td data-k="Closed trades">${x.closed_trades} / ${x.needed}</td><td data-k="Win rate">${pct(x.win_rate)}</td>
      <td data-k="Result" class="${cls(x.pnl)}">${money(x.pnl || 0, true)}</td><td data-k="Per trade">${x.expectancy_r == null ? "—" : Number(x.expectancy_r).toFixed(2) + "R"}</td>
      <td data-k="Now">${o ? `<span class="badge ${esc(o.side)}">${esc(o.side)}</span> from ${price(o.entry)} <span class="${cls(o.unrealized)}">${money(o.unrealized, true)}</span>` : "waiting"}</td></tr>`; }).join("")}
  </tbody></table></div><p class="hint">Counting since ${esc(r.start)} · updated ${when(r.updated)}. ${esc(r.note)}</p>`;
}

/* ---------- Signals: data quality, worker, rejection attribution, referee, decision states ---------- */
const DQ_TONE = { OK: "ok", MARKET_CLOSED: "", DEGRADED: "MIXED", STALE: "no", UNAVAILABLE: "no" };
const WK_TONE = { RUNNING: "ok", RECOVERING: "MIXED", PAUSED_MANUAL: "MIXED", PAUSED_STALE_DATA: "no", PAUSED_BROKER_ERROR: "no", STOPPED: "no" };
const ST_TONE = { PAPER_TRADE_APPROVED: "ok", CANDIDATE_TRADE: "BUY", NO_TRADE_SETUP: "", NO_TRADE_RISK: "MIXED", NO_TRADE_NEWS: "MIXED",
  NO_TRADE_SESSION: "", DATA_UNAVAILABLE: "no", DATA_STALE: "no", SYSTEM_PAUSED: "MIXED", PAPER_TRADE_REJECTED: "no" };
const human = (c) => String(c || "").replace(/_/g, " ").toLowerCase();
state.attrTf = "H1";
async function loadSignals() {
  const [dq, wk, st, at, rf] = await Promise.all([api("/api/data-quality"), api("/api/worker"), api("/api/decision-states?n=25"),
    api("/api/attribution"), api("/api/referee")].map((p) => p.catch((e) => ({ error: e.message }))));
  renderDq(dq); renderWorker(wk, st); state.attr = at; state.ref = rf; renderAttr(); renderRef(); renderStates(st);
  api("/api/experiment").then((x) => { state.exp = x; renderExp(); }).catch(() => {});
}
state.expMode = "standalone";
const EVID_TONE = { exploratory: "no", preliminary: "MIXED", meaningful: "ok", "stronger evidence": "ok" };
// only a PROVISIONAL LEADER may look positive; every other label is neutral or a warning
const LABEL_TONE = { "PROVISIONAL LEADER": "ok", PRELIMINARY: "MIXED", EXPLORATORY: "no", INCONCLUSIVE: "no", FRAGILE: "no", REJECTED: "no" };
function renderExp() {
  const x = state.exp || {};
  if (!x.standalone) { $("#exp").innerHTML = `<p class="empty">${esc(x.note || x.error || "No experiment yet.")}</p>`; return; }
  $$("#expMode button").forEach((b) => b.classList.toggle("on", b.dataset.m === state.expMode));
  const f2 = (v) => v == null ? "—" : Number(v).toFixed(2), dq = x.data_quality || {}, rows = x[state.expMode].ranking;
  const reg = x.registry || {}, sealed = reg.holdout === "sealed";
  $("#exp").innerHTML = `<p class="muted">${esc(x.source)} · ${esc((x.periods.start || "").slice(0, 10))} to ${esc((x.periods.end || "").slice(0, 10))} · ${sealed ? "judged on validation (holdout sealed)" : "holdout from " + esc((x.periods.out_of_sample_from || "").slice(0, 10))} · run ${when(x.created)}</p>
    ${reg.run_id ? `<p class="hint">Run ${esc(reg.run_id)} · code ${esc(reg.code_commit)} · data ${esc(reg.dataset_hash)} · design ${esc(reg.design_hash)} · ${esc(reg.variants_tried)} variants tried</p>` : ""}
    <p class="hint">Data: ${esc(dq.calendar_months ?? "?")} months, coverage ${pct(dq.coverage)}, ${esc(dq.missing_m5_candles)} missing five-minute candles, ${esc(dq.stale_events)} stale stretches. Missing data is never counted as "no trade".</p>
    <div class="tscroll"><table class="stack"><thead><tr><th>#</th><th>Strategy</th><th>Timeframes</th><th>Trades</th><th>Per trade</th><th>Stressed</th><th>Profit factor</th><th>Worst drop</th><th>Months up</th><th>Label</th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td data-k="#">${r.rank}</td><td data-k="Strategy"><b>${esc(NAMES[r.strategy] || r.strategy)}</b></td><td data-k="Timeframes">${esc(r.combination)}</td>
      <td data-k="Trades">${r.oos_trades}</td><td data-k="Per trade">${f2(r.oos_expectancy_r)}R${r.expectancy_range_r ? `<div class="muted">${f2(r.expectancy_range_r[0])} to ${f2(r.expectancy_range_r[1])}</div>` : ""}</td>
      <td data-k="Stressed">${f2(r.stressed_expectancy_r)}R</td><td data-k="Profit factor">${f2(r.oos_profit_factor)}</td>
      <td data-k="Worst drop">${pct(r.oos_max_drawdown_pct)}</td><td data-k="Months up">${pct(r.profitable_months_pct)}</td>
      <td data-k="Label"><span class="badge ${LABEL_TONE[r.label] ?? ""}">${esc(r.label || r.sample_size)}</span><div class="muted">${esc(r.sample_size)}</div>${r.lookahead && r.lookahead !== "passed" ? `<div class="muted">look-ahead ${esc(r.lookahead)}</div>` : ""}${(r.label_reasons || []).length ? `<div class="muted">${esc(r.label_reasons[0])}</div>` : ""}</td></tr>`).join("")}
    </tbody></table></div>
    <ul class="hint">${x.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
    ${state.expMode === "standalone" && (x.waterfall || []).length ? `<h3>Why candles did not trade (first rule that stopped each one)</h3>
    <div class="tscroll"><table class="stack"><thead><tr><th>Strategy</th><th>TF</th><th>Candles</th><th>Data problems</th><th>News</th><th>Session</th><th>No setup</th><th>Risk</th><th>Traded</th></tr></thead><tbody>
    ${x.waterfall.filter((w) => !w.error).map((w) => { const c = w.categories || {}; return `<tr><td data-k="Strategy">${esc(NAMES[w.strategy] || w.strategy)}</td><td data-k="TF">${esc(w.timeframe)}</td><td data-k="Candles">${w.candles}</td>
      <td data-k="Data problems">${(c.DATA_UNAVAILABLE || 0) + (c.DATA_STALE || 0) + (c.DATA_DISAGREEMENT || 0)}</td><td data-k="News">${c.NO_TRADE_NEWS || 0}</td><td data-k="Session">${c.NO_TRADE_SESSION || 0}</td>
      <td data-k="No setup">${c.NO_TRADE_SETUP || 0}</td><td data-k="Risk">${c.NO_TRADE_RISK || 0}</td><td data-k="Traded">${w.approved}</td></tr>`; }).join("")}
    </tbody></table></div>` : ""}`;
}
$$("#expMode button").forEach((b) => b.onclick = () => { state.expMode = b.dataset.m; renderExp(); });
$("#btnExperiment").addEventListener("click", (e) => withBusy(e.currentTarget, "Running…", async () => {
  state.exp = await api("/api/experiment", { method: "POST" }); renderExp(); toast("Experiment done");
}));
function renderDq(q) {
  if (q.error) { $("#dq").innerHTML = `<p class="empty">${esc(q.error)}</p>`; return; }
  const rows = [["Source", q.source + (q.secondary ? " + " + q.secondary : " (only one)")], ["Last successful update", q.last_success_at ? when(q.last_success_at) : "—"],
    ["Newest candle closed", q.newest_candle_close ? when(q.newest_candle_close) : "—"], ["Age (open-market hours)", q.age_open_hours ?? "—"],
    ["Missing candles (recent)", q.missing_candles], ["Duplicate candles", q.duplicate_candles], ["Bid/ask from the source", q.bid_ask_available ? "yes" : "no (spread assumed)"],
    ["Provider errors in a row", (q.provider_errors.primary || {}).consecutive ?? 0]];
  $("#dq").innerHTML = `<div class="row"><span class="badge ${DQ_TONE[q.status] ?? ""}">${esc(q.status)}</span><b>${esc(q.message)}</b></div>
    ${q.problems.length ? `<ul>${q.problems.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
    <table>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</table>
    ${q.gaps.length ? `<p class="hint">Gaps: ${q.gaps.map((g) => `${esc(g.missing_candles)} missing before ${esc(when(g.before))}`).join(" · ")}</p>` : ""}`;
}
function renderWorker(w, st) {
  const s = (w && w.state) || {}, last = st && st.states && st.states[0];
  $("#wk").innerHTML = `<div class="row"><span class="badge ${WK_TONE[s.status] ?? ""}">${esc(s.status || "NEVER STARTED")}</span>
      <span class="muted">heartbeat ${w.heartbeat ? when(w.heartbeat) : "none"}</span></div>
    <table><tr><td>Last pass</td><td>${s.last_pass_at ? when(s.last_pass_at) : "—"}</td></tr>
      <tr><td>Last candle processed</td><td>${s.last_processed_candle ? when(s.last_processed_candle) : "—"}</td></tr>
      <tr><td>Failing steps</td><td>${esc(Object.keys((s.detail || {}).failing_steps || {}).join(", ") || "none")}</td></tr></table>
    ${last ? `<h3>Last decision state</h3><div class="row"><span class="badge ${ST_TONE[last.state] ?? ""}">${esc(last.state)}</span><span class="muted">${when(last.checked_at)}</span></div>
      <ul>${(last.reasons || []).slice(0, 3).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}`;
}
function renderAttr() {
  const all = state.attr || {}, tfs = Object.keys(all).filter((k) => all[k] && all[k].strategies);
  if (!tfs.length) { $("#attrTf").innerHTML = ""; $("#attr").innerHTML = `<p class="empty">${esc(all.note || all.error || "No report yet: press Run measurement.")}</p>`; return; }
  if (!tfs.includes(state.attrTf)) state.attrTf = tfs[0];
  $("#attrTf").innerHTML = tfs.map((t) => `<button data-tf="${esc(t)}" class="${t === state.attrTf ? "on" : ""}">${esc(TF_NAMES[t] || t)}</button>`).join("");
  $$("#attrTf button").forEach((b) => b.onclick = () => { state.attrTf = b.dataset.tf; renderAttr(); });
  $("#attrCsv").href = `/api/attribution.csv?granularity=${encodeURIComponent(state.attrTf)}`;
  const r = all[state.attrTf];
  $("#attr").innerHTML = `<p class="muted">${r.candles.toLocaleString()} candles · ${esc(r.source || "")} · built ${when(r.created)}</p>` + r.strategies.map((x) => {
    if (x.error) return `<div class="item"><b>${esc(NAMES[x.id] || x.id)}</b> <span class="badge no">could not be measured</span> <span class="muted">${esc(x.error)}</span></div>`;
    const top = Object.entries(x.first_reason_candidates || {}).filter(([, v]) => v.count).sort((a, b) => b[1].count - a[1].count).slice(0, 6);
    const data = Object.entries(x.first_reason_all_candles || {}).filter(([k, v]) => v.count && ["missing_data", "stale_data", "insufficient_history"].includes(k));
    return `<details class="item"><summary><b>${esc(NAMES[x.id] || x.id)}</b> <span class="muted">v${esc(x.version)}</span>
        <span>${x.candidate_setups.toLocaleString()} candidates → <b>${x.approved}</b> traded</span>
        <span class="muted">${x.trades_per_year}/yr · ${x.avg_days_between_trades ?? "—"} days apart</span></summary>
      <div class="bars">${top.map(([k, v]) => `<div class="bar-row"><span>${esc(human(k))}</span><div class="progress"><i style="width:${Math.max(1, v.pct)}%"></i></div><span>${v.count.toLocaleString()} · ${v.pct}%</span></div>`).join("") || `<p class="muted">No rejected candidates.</p>`}</div>
      <p class="hint">Data problems (all candles): ${data.length ? data.map(([k, v]) => `${esc(human(k))} ${v.count.toLocaleString()}`).join(" · ") : "none"} ·
        signals right after a data gap: ${x.signals_near_a_data_gap}. ${esc(x.mapping)}</p></details>`; }).join("");
}
function renderRef() {
  const all = state.ref || {}, r = all[state.attrTf] || Object.values(all).find((v) => v && v.strategies);
  if (!r || !r.strategies) { $("#ref").innerHTML = `<p class="empty">${esc(all.note || "No referee report yet.")}</p>`; return; }
  const f2 = (v) => v == null ? "—" : Number(v).toFixed(2);
  $("#ref").innerHTML = `<div class="row"><span class="badge ${r.outcome === "NO WINNER" ? "no" : "ok"}">${esc(r.outcome)}</span><span>${esc(r.outcome_text)}</span></div>
    <div class="tscroll"><table class="stack"><thead><tr><th>Version</th><th>Verdict</th><th>Trades</th><th>Per trade</th><th>Costs ×2</th><th>Worst drop</th><th>Months up</th><th>Why</th></tr></thead><tbody>
    ${r.strategies.map((s) => { const m = s.metrics; return `<tr><td data-k="Version"><b>${esc(NAMES[s.id] || s.id)}</b></td>
      <td data-k="Verdict"><span class="badge ${s.verdict === "PASS" ? "ok" : "no"}">${esc(s.verdict)}</span></td><td data-k="Trades">${m.trades}</td>
      <td data-k="Per trade">${f2(m.expectancy_r)}R</td><td data-k="Costs ×2">${f2(m.double_costs_expectancy_r)}R</td><td data-k="Worst drop">${pct(m.max_drawdown_pct)}</td>
      <td data-k="Months up">${esc(m.profitable_months)}</td><td data-k="Why">${esc(s.reasons.join("; ") || "passed every rule")}${s.warnings.length ? `<div class="muted">${esc(s.warnings.join("; "))}</div>` : ""}</td></tr>`; }).join("")}
    </tbody></table></div>
    ${r.explanation && r.explanation.ok ? `<h3>Claude's explanation</h3><p>${esc(r.explanation.text)}</p><p class="hint">${esc(r.explanation.note)}</p>`
      : `<p class="hint">No written explanation${r.explanation && r.explanation.reason ? ` (${esc(r.explanation.reason)})` : ""}: the verdicts above stand on their own.</p>`}
    <p class="hint">Unseen period ${esc(((r.periods || {}).out_of_sample || ["", ""])[0].slice(0, 10))} to ${esc(((r.periods || {}).out_of_sample || ["", ""])[1].slice(0, 10))}. ${esc(r.note)}</p>`;
}
function renderStates(st) {
  const rows = (st && st.states) || [];
  $("#states").innerHTML = rows.length ? `<div class="tscroll"><table class="stack"><thead><tr><th>When</th><th>State</th><th>Data</th><th>Why</th></tr></thead><tbody>
    ${rows.map((x) => `<tr><td data-k="When">${when(x.checked_at)}</td><td data-k="State"><span class="badge ${ST_TONE[x.state] ?? ""}">${esc(x.state)}</span></td>
      <td data-k="Data">${esc(x.data_status)}</td><td data-k="Why">${esc((x.reasons || []).slice(0, 2).join("; "))}</td></tr>`).join("")}</tbody></table></div>`
    : `<p class="empty">No decision states yet: the worker writes one on each pass.</p>`;
}
$("#btnMeasure").addEventListener("click", (e) => withBusy(e.currentTarget, "Measuring…", async () => {
  const r = await api(`/api/measure?granularity=${encodeURIComponent(state.attrTf)}&source=long`, { method: "POST" });
  const keep = (o) => (o && !o.note && !o.error ? o : {});
  state.attr = Object.assign({}, keep(state.attr), { [r.attribution.granularity]: r.attribution });
  state.ref = Object.assign({}, keep(state.ref), { [r.referee.granularity]: r.referee });
  renderAttr(); renderRef(); toast("Measurement done: " + r.referee.outcome);
}));

/* ---------- Context: price sources, news and events, public sentiment, trade ideas ---------- */
const AG_TONE = { GREEN: "ok", YELLOW: "MIXED", RED: "no" };
async function loadContext() {
  const [src, ev, nw, se, idl] = await Promise.all([api("/api/sources?n=20"), api("/api/news?kind=event&n=30"), api("/api/news?kind=news&n=30"),
    api("/api/sentiment"), api("/api/ideas")].map((p) => p.catch((e) => ({ error: e.message }))));
  renderSrc(src); renderEvents(ev); renderNews(nw); renderSent(se); renderIdeas(idl);
}
function renderSrc(x) {
  if (x.error) { $("#src").innerHTML = `<p class="empty">${esc(x.error)}</p>`; return; }
  const rows = Object.entries(x.sources || {});
  $("#src").innerHTML = `<div class="row"><span class="badge ${AG_TONE[x.level] ?? ""}">${esc(x.level || "NOT CHECKED")}</span>
      <b>${esc(x.new_paper_entries_allowed_by_agreement ? "New paper entries allowed by the price check" : "No new paper entries from the price check")}</b>
      <span class="muted">${x.checked_at ? when(x.checked_at) : ""}</span></div>
    ${(x.reasons || []).length ? `<ul>${x.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
    <div class="tscroll"><table class="stack"><thead><tr><th>Source</th><th>Role</th><th>Status</th><th>Mid</th><th>Age</th><th>Difference</th></tr></thead><tbody>
    ${rows.map(([k, v]) => `<tr><td data-k="Source"><b>${esc(k)}</b></td><td data-k="Role">${esc(v.role)}</td><td data-k="Status">${esc(v.status)}</td>
      <td data-k="Mid">${v.mid != null ? money(v.mid) : "—"}</td><td data-k="Age">${v.age_seconds != null ? esc(Math.round(v.age_seconds)) + " s" : "—"}</td>
      <td data-k="Difference">${v.divergence_bp != null ? esc(v.divergence_bp) + " bp" : "—"}${v.basis_bp != null ? `<div class="muted">basis ${esc(v.basis_bp)} bp removed</div>` : ""}</td></tr>`).join("")}
    </tbody></table></div>
    <p class="hint">Execution source: ${esc(x.execution_source)} · references: ${esc((x.references_configured || []).join(", ") || "none configured")} ·
      green up to ${esc(x.thresholds.green_bp)} bp, red above ${esc(x.thresholds.red_bp)} bp. ${esc(x.rule)}</p>`;
}
function renderEvents(x) {
  const items = (x && x.items) || [];
  $("#events").innerHTML = items.length ? `<div class="tscroll"><table class="stack"><thead><tr><th>When</th><th>Event</th><th>Impact</th><th>Status</th><th>Actual</th><th>Forecast</th><th>Previous</th></tr></thead><tbody>
    ${items.map((e) => `<tr><td data-k="When">${e.published_at ? when(e.published_at) : "—"}</td><td data-k="Event"><b>${esc(e.title)}</b><div class="muted">${esc(e.publisher)} · ${esc(e.reliability)} · ${esc(e.classification)}</div>
      ${e.ai_summary ? `<div class="hint">AI summary: ${esc(e.ai_summary)}</div>` : ""}</td><td data-k="Impact">${esc(e.impact)}</td><td data-k="Status">${esc(e.event_status)}${(e.revisions || []).length ? ` (${e.revisions.length} change${e.revisions.length > 1 ? "s" : ""})` : ""}</td>
      <td data-k="Actual">${esc(e.actual || "—")}</td><td data-k="Forecast">${esc(e.forecast || "—")}</td><td data-k="Previous">${esc(e.previous || "—")}</td></tr>`).join("")}</tbody></table></div>`
    : `<p class="empty">${esc((x && x.error) || "No events stored yet: press Refresh news.")}</p>`;
}
function renderNews(x) {
  const items = (x && x.items) || [];
  $("#news").innerHTML = items.length ? items.map((n) => `<div class="item"><div class="row"><span class="badge ${n.verified ? "ok" : "MIXED"}">${esc(n.classification)}</span>
      <a href="${esc(n.url)}" target="_blank" rel="noopener noreferrer">${esc(n.title)}</a></div>
      <div class="muted">${esc(n.publisher)} (${esc(n.reliability)}) · ${esc(n.topic)} · impact ${esc(n.impact)} · published ${n.published_at ? when(n.published_at) : "—"} · received ${when(n.received_at)}${n.duplicates ? ` · seen ${n.duplicates + 1}×` : ""}</div>
      ${n.ai_summary ? `<div class="hint">AI summary: ${esc(n.ai_summary)}</div>` : ""}</div>`).join("") + `<p class="hint">${esc(x.note)}</p>`
    : `<p class="empty">${esc((x && x.error) || "No news stored yet: press Refresh news.")}</p>`;
}
function renderSent(x) {
  if (x.error) { $("#sent").innerHTML = `<p class="empty">${esc(x.error)}</p>`; return; }
  const src = Object.entries(x.sources || {});
  $("#sent").innerHTML = `<div class="row"><span class="badge ${x.small_sample ? "MIXED" : ""}">${esc(x.label)}</span>
      <span>score ${x.score ?? "—"} · sample ${esc(x.sample_size)} posts in ${esc(x.window_hours)} h${x.small_sample ? " (small sample)" : ""}</span><span class="muted">as of ${when(x.as_of)}</span></div>
    <p class="hint">Bullish ${esc(x.by_label.bullish)} · bearish ${esc(x.by_label.bearish)} · neutral ${esc(x.by_label.neutral)} · excluded: ${esc(x.excluded.duplicate)} duplicate, ${esc(x.excluded.spam)} spam ·
      sources: ${src.length ? src.map(([k, v]) => `${esc(k)} ${esc(v.status)}`).join(", ") : esc((x.configured || []).join(", ") || "none configured (SENTIMENT_SOURCES)")}</p>
    ${(x.recent || []).slice(0, 8).map((p) => `<div class="item"><span class="badge">${esc(p.label)}</span> <span class="muted">${esc(p.source)} · ${esc(p.author)} · ${p.created_at ? when(p.created_at) : ""} · ${esc(p.engagement)} engagement${p.status !== "ok" ? " · " + esc(p.status) : ""}</span><div>${esc(p.excerpt)}</div></div>`).join("")}
    <p class="hint">${esc(x.note)}</p>`;
}
function renderIdeas(x) {
  if (x.error) { $("#ideas").innerHTML = `<p class="empty">${esc(x.error)}</p>`; return; }
  const perf = x.performance || {}, rows = x.ideas || [];
  const tbl = (list, title) => list && list.length ? `<h3>${esc(title)}</h3><div class="tscroll"><table class="stack"><thead><tr><th>Name</th><th>Ideas</th><th>Scored</th><th>Win rate</th><th>Average R</th><th>Total R</th></tr></thead><tbody>
    ${list.map((a) => `<tr><td data-k="Name">${esc(a.name)}</td><td data-k="Ideas">${a.ideas}</td><td data-k="Scored">${a.scored}</td><td data-k="Win rate">${pct(a.win_rate)}</td><td data-k="Average R">${a.avg_r ?? "—"}</td><td data-k="Total R">${a.total_r}</td></tr>`).join("")}</tbody></table></div>` : "";
  $("#ideas").innerHTML = (rows.length ? `<div class="tscroll"><table class="stack"><thead><tr><th>When</th><th>Author</th><th>Idea</th><th>Thesis</th><th>Outcome</th></tr></thead><tbody>
    ${rows.map((i) => `<tr><td data-k="When">${when(i.created_at)}</td><td data-k="Author">${esc(i.author)} <span class="muted">${esc(i.author_kind)}</span></td>
      <td data-k="Idea"><b>${esc(i.direction)}</b> ${esc(i.timeframe)} · entry ${esc(i.entry_low)}–${esc(i.entry_high)} · stop ${esc(i.stop)} · target ${esc(i.target)} · expires ${when(i.expires_at)}</td>
      <td data-k="Thesis">${esc(i.thesis)}</td><td data-k="Outcome">${esc(i.outcome)}${i.outcome_r != null ? ` (${esc(i.outcome_r)}R)` : ""}</td></tr>`).join("")}</tbody></table></div>`
    : `<p class="empty">No ideas yet.</p>`) + tbl(perf.by_author, "By author") + tbl(perf.by_strategy, "By strategy") + `<p class="hint">${esc(perf.note || "")}</p>`;
}
$("#btnSrc").addEventListener("click", (e) => withBusy(e.currentTarget, "Checking…", async () => { await api("/api/sources/check", { method: "POST" }); loadContext(); }));
$("#btnNews").addEventListener("click", (e) => withBusy(e.currentTarget, "Refreshing…", async () => { const r = await api("/api/news/refresh", { method: "POST" }); toast(`News: ${r.added} new, ${r.duplicates} repeats, ${r.revised} revised`); loadContext(); }));
$("#btnSent").addEventListener("click", (e) => withBusy(e.currentTarget, "Refreshing…", async () => { await api("/api/sentiment/refresh", { method: "POST" }); loadContext(); }));
$("#ideaForm").addEventListener("submit", (e) => { e.preventDefault(); const f = new FormData(e.currentTarget), body = Object.fromEntries(f.entries());
  ["entry_low", "entry_high", "stop", "target"].forEach((k) => body[k] = Number(body[k])); body.expires_at = new Date(body.expires_at).toISOString(); body.author_kind = "user";
  api("/api/ideas", { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" } })
    .then(() => { toast("Idea recorded"); e.target.reset(); loadContext(); }).catch((err) => toast(err.message)); });

/* ---------- Evidence, safety ---------- */
function renderEvidence(o) {
  const e = o.evidence;
  $("#evidence").innerHTML = `<div class="row"><span class="big">${e.done} / ${e.total}</span><span class="muted">lines met${e.proven ? " · proven enough to keep going" : ""}</span></div>
    <div class="progress"><i style="width:${Math.round(e.done / e.total * 100)}%"></i></div>
    ${e.checks.map((c) => `<div class="check-row"><span class="dot ${c.ok ? "ok" : ""}">${c.ok ? "✓" : ""}</span>
      <div><b>${esc(c.name)}</b><div class="muted" style="margin:0">needs ${esc(c.need)}</div>${c.progress != null ? `<div class="progress"><i style="width:${Math.round(c.progress * 100)}%"></i></div>` : ""}</div>
      <span>${esc(c.have)}</span></div>`).join("")}
    <p class="hint">${esc(e.note)} Run the tests from the Tests tab to fill the first two lines.</p>`;
}
function renderSafety(o) {
  $("#safety").innerHTML = o.safety.length ? `<div class="tscroll"><table class="stack"><thead><tr><th>When</th><th>Event</th><th>Message</th></tr></thead><tbody>
    ${o.safety.map((s) => `<tr><td data-k="When">${when(s.time)}</td><td data-k="Event">${esc(s.kind)}</td><td data-k="Message">${esc(s.message)}</td></tr>`).join("")}</tbody></table></div>` : `<p class="empty">Nothing logged.</p>`;
  const L = o.limits, rows = [["Risk per trade", money(L.risk_per_trade_usd)], ["Daily loss limit", money(L.max_daily_loss_usd)], ["Trades per day", L.max_trades_per_day],
    ["Open positions", L.max_open_positions], ["Widest spread", money(L.max_spread_usd)], ["Oldest price", L.max_quote_age_seconds + " s"],
    ["Reward / risk at least", L.min_reward_risk], ["Stop distance", `${L.min_stop_atr}–${L.max_stop_atr} ATR`], ["Agreement score at least", L.min_score],
    ["Pause after", `${L.max_losing_streak} losses in a row, for ${L.streak_cooldown_bars} candles`]];
  $("#limits").innerHTML = `<table>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</table>`;
  const a = o.alerts;
  $("#alerts").innerHTML = a.enabled ? `<p>On. Recent: ${a.recent.length ? a.recent.map(esc).join(" · ") : "none since the app started"}.</p>`
    : `<p class="muted">Off: set NTFY_TOPIC in .env (the same topic as the other bots) and restart.</p>`;
}

/* ---------- Start ---------- */
async function refreshAll() {
  try { state.dq = await api("/api/data-quality").catch(() => null); await loadOverview(); await loadChart(); loadLeague().catch(() => {});
    if ($("#pane-signals").classList.contains("on")) loadSignals().catch(() => {}); } catch (e) { toast(e.message); }
}
(async function start() {
  try { const t = localStorage.getItem("gold.tab"); if (t) { const b = $(`.tab[data-tab="${t}"]`); if (b) b.click(); } } catch { /* ignore */ }
  await refreshAll();
  loadTestHistory().catch(() => {});
  setInterval(() => { if (!document.hidden) refreshAll(); }, 30000);
})();
