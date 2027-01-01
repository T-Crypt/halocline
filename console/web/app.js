// Halocline console: one page for every model in the fleet. Live state arrives over /api/stream once a second;
// history, stored stats and logs are fetched while their view is open.
"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => HC.esc(s);
  const T = (key, text, skip) => TERMS.term(key, text, skip);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  const GE = window.HTween ? window.HTween.engine : null;
  const PAR = { ch: new Map(), dirty: true, xMax: null, yMax: null, names: [] };   // Pareto points keyed by model
  const S = { state: null, live: [], view: "deck", stats: {}, statsAt: 0, history: null, historyAt: 0, range: "6h",
              hModel: "", logs: { model: null, engine: [], output: [], after: 0, outAfter: 0 }, lsrc: "all", llvl: "all",
              connected: false, es: null, about: null, aboutAt: 0, aboutBusy: false, draftModel: null, report: null,
              reportBusy: false, reportTimer: null, reportAgain: false, reportFile: "report.md", setup: {}, lostAt: 0, retry: null,
              fullAt: 0,
              par: {}, picking: null };      // par: the parallel value chosen on a card and not loaded yet

  // The page redraws once a second. A redraw keeps what the reader is doing: an unchanged block is left alone, and in
  // a changed one the focused control, the open <details> and a table's sideways scroll come back.
  const drawn = new WeakMap();
  const nameOf = (x) => x && (x.dataset.term || (x.dataset.par && "par" + x.dataset.par) || (x.dataset.act && x.dataset.act + x.dataset.m) || x.dataset.report || x.dataset.copy || x.dataset.goto || x.dataset.logs || x.id);
  function put(el, html) {
    if (drawn.get(el) === html) return false;
    if (S.picking && Date.now() < S.picking.until && el.contains(S.picking.el)) return false;     // an open list would close
    drawn.set(el, html);
    const f = el.contains(document.activeElement) ? document.activeElement : null, key = nameOf(f);
    const nth = key ? [...el.querySelectorAll("button, a, select, [tabindex]")].filter((x) => nameOf(x) === key).indexOf(f) : -1;
    const open = new Set([...el.querySelectorAll("details[open]")].map((d) => d.dataset.k + (d.closest("[data-card]")?.dataset.card || "")));
    const left = [...el.querySelectorAll(".tscroll")].map((x) => x.scrollLeft);
    el.innerHTML = html;
    for (const d of el.querySelectorAll("details")) if (open.has(d.dataset.k + (d.closest("[data-card]")?.dataset.card || ""))) d.open = true;
    [...el.querySelectorAll(".tscroll")].forEach((x, i) => { if (left[i]) x.scrollLeft = left[i]; });
    if (nth >= 0) [...el.querySelectorAll("button, a, select, [tabindex]")].filter((x) => nameOf(x) === key)[nth]?.focus({ preventScroll: true });
    return true;
  }

  // ------------------------------------------------------------------------------------------------ formatting
  const n0 = (v) => v == null ? "-" : Math.round(v).toLocaleString();
  const n1 = (v) => v == null ? "-" : (Math.round(v * 10) / 10).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const pct = (v) => v == null || isNaN(v) ? "-" : Math.round(v * 100) + "%";
  const pct1 = (v) => v == null || isNaN(v) ? "-" : (v * 100).toFixed(1) + "%";
  const gib = (b) => b == null ? "-" : (b / 2 ** 30).toFixed(1);
  const mibToGib = (m) => m == null ? "-" : (m / 1024).toFixed(1);
  const tok = (v) => v == null ? "-" : v >= 1e6 ? (v / 1e6).toFixed(2) + "M" : v >= 1e4 ? (v / 1e3).toFixed(1) + "k" : Math.round(v).toLocaleString();
  const tokc = (v) => v == null ? "-" : v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e4 ? Math.round(v / 1e3) + "k" : v >= 1e3 ? (v / 1e3).toFixed(1) + "k" : String(Math.round(v));
  const secs = (v) => v == null ? "-" : v < 1 ? Math.round(v * 1000) + " ms" : v < 120 ? v.toFixed(1) + " s" : Math.round(v / 60) + " min";
  function ago(t) {
    if (!t) return "never";
    const d = Date.now() / 1000 - t;
    if (d < 60) return "just now";
    if (d < 3600) return Math.round(d / 60) + " min ago";
    if (d < 86400) return Math.round(d / 3600) + " h ago";
    return Math.round(d / 86400) + " d ago";
  }
  const hhmmss = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const STATE_TEXT = { ready: "Ready", loading: "Loading", starting: "Starting", stopping: "Unloading", failed: "Failed",
                       external: "Running outside the console", unloaded: "Not loaded" };

  // a model's color: its place in the fleet, never its rank (the palette holds six; past that, neutral)
  function color(name) {
    const i = (S.state?.models || []).findIndex((m) => m.name === name);
    return i >= 0 && i < 6 ? css(`--s${i + 1}`) : css("--idle");
  }
  const modelOf = (name) => (S.state?.models || []).find((m) => m.name === name);
  const label = (name) => modelOf(name)?.label || name || "-";

  // ------------------------------------------------------------------------------------------------ connection
  function connect() {
    if (S.es) S.es.close();
    const es = new EventSource("api/stream");
    S.es = es;
    es.onmessage = (ev) => {
      if (S.es !== es) return;
      const d = JSON.parse(ev.data);
      if (!S.connected) { S.live = []; S.state = null; }
      S.connected = true; S.lostAt = 0;
      // the stream leaves out what has not changed since the last message: keep the held value
      const prev = S.state || {};
      const st = { ...prev, ...d };
      if ("metrics" in d && d.metrics && prev.metrics && d.metrics_model === undefined) st.metrics = { ...prev.metrics, ...d.metrics };
      else if ("metrics" in d && d.metrics && prev.metrics && d.metrics_model === prev.metrics_model) st.metrics = { ...prev.metrics, ...d.metrics };
      S.live.push(...(d.live || []));
      const cut = st.now - 300;
      S.live = S.live.filter((r) => r.t >= cut);
      S.state = st;
      // a telemetry delta frame is decoded off the paint path; the deck paints once when it lands. A delta this
      // page cannot decode against its base asks for a new stream, which the console answers with a full frame.
      if ("telem" in d && window.HCDeck) HCDeck.applyFrame(d.telem).then((ok) => { if (ok === false) reframeStream(); render(); }, render);
      else render();
    };
    es.onerror = async () => {
      S.connected = false;
      if (!S.lostAt) S.lostAt = Date.now() / 1000;
      setOnAir("offline", "Disconnected", "retrying");
      renderNotice();
      const r = await fetch("api/state?points=1").catch(() => null);
      if (S.es !== es) return;
      if (r && r.status === 401) { es.close(); askKey(); return; }
      // a browser gives up on a stream that a proxy answered with an error page: open a new one
      if (es.readyState === 2) { clearTimeout(S.retry); S.retry = setTimeout(() => { if (S.es === es) connect(); }, 3000); }
    };
  }
  // A telemetry delta whose base this page does not hold (a missed frame or a decode error): open the stream again.
  // The console builds a full frame for a new viewer, so the water column recovers without a page reload.
  function reframeStream() {
    if (!S.es || Date.now() < S.fullAt) return;
    S.fullAt = Date.now() + 4000;
    S.es.close();
    S.es = null;
    connect();
  }
  function askKey() {
    const tried = document.cookie.includes("hc_key=");
    $("auth").hidden = false;
    $("auth-why").textContent = (tried ? "The console refused that key. " : "")
      + "On the machine that runs the console it is in ~/.config/halo/api.key, unless the console was started with another key.";
    setOnAir("offline", "Locked", "needs its key");
    put($("notice"), ""); $("notice").hidden = true;
    $("key").focus();
  }
  // one line above every view when its figures are not live, with what to do
  function renderNotice() {
    const st = S.state, a = st?.active ? modelOf(st.active) : null, el = $("notice");
    let html = "";
    if (!S.connected && S.lostAt) {
      html = st ? `<b>Connection lost.</b> The figures below are from ${esc(hhmmss(st.now))}. This page retries by itself. If it stays, check that the console still runs on that machine.`
        : "<b>The console does not answer.</b> This page retries by itself. Check that the console runs, and that this device reaches its address.";
    } else if (st?.metrics_refused) {
      html = `<b>${esc(label(st.active))} refuses the console's API key.</b> It runs, but its figures and logs stay empty. Name the engine's key in the model's <code>args</code> or <code>env</code>. <button class="link" type="button" data-goto="support">First checks</button>`;
    } else if (a && ["ready", "external"].includes(a.state) && st.metrics_at && st.now - st.metrics_at > 15) {
      html = `<b>${esc(a.label)} has not answered for ${Math.round(st.now - st.metrics_at)} s.</b> The figures below are its last ones. A long prompt read can hold it up. If it stays, look at its log. <button class="link" type="button" data-logs="${esc(a.name)}">Open its log</button>`;
    }
    el.hidden = !html;
    put(el, html);
    document.body.classList.toggle("stale", !S.connected && !!S.lostAt);
  }
  // a hidden tab holds no stream; coming back reconnects and refills the last five minutes
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { if (S.es) { S.es.close(); S.es = null; S.connected = false; } }
    else if (!S.es && $("auth").hidden) connect();
  });
  $("auth").addEventListener("submit", (e) => {
    e.preventDefault();
    document.cookie = `hc_key=${encodeURIComponent($("key").value)}; path=/; SameSite=Strict; Max-Age=${30 * 86400}${location.protocol === "https:" ? "; Secure" : ""}`;
    $("auth").hidden = true;
    connect();
    loadAbout(true);
  });

  async function control(name, verb, parallel) {
    const r = await fetch(`api/models/${encodeURIComponent(name)}/${verb}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parallel ? { parallel } : {}) }).catch(() => null);
    if (!r) { toast(`The console did not answer. ${label(name)} was not ${verb}ed.`); return; }
    const j = await r.json().catch(() => ({}));
    if (r.ok) delete S.par[name];
    toast(r.ok ? `${verb === "load" ? "Loading" : "Unloading"} ${label(name)}${parallel > 1 ? ` with parallel ${parallel}` : ""}` : (j.error?.message || `${verb} failed`));
  }
  let toastTimer;
  function toast(text) { const t = $("toast"); t.textContent = text; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 5000); }

  // ------------------------------------------------------------------------------------------------ views
  $("views").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-view]");
    if (!b) return;
    S.view = b.dataset.view;
    for (const x of $("views").children) { x.setAttribute("aria-selected", String(x === b)); x.tabIndex = x === b ? 0 : -1; }
    for (const v of document.querySelectorAll(".view")) v.hidden = v.dataset.view !== S.view;
    history.replaceState(null, "", "#" + S.view);
    HC.hideTip(); TERMS.hide();
    b.scrollIntoView({ block: "nearest", inline: "center" });
    if (S.view === "history") loadHistory(true);
    if (S.view === "logs") pollLogs();
    if (S.view === "support") { loadAbout(false); renderSupport(); }
    render();
  });

  $("views").addEventListener("keydown", (e) => {
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
    const tabs = [...$("views").children], i = tabs.indexOf(document.activeElement);
    if (i < 0) return;
    const next = e.key === "Home" ? tabs[0] : e.key === "End" ? tabs[tabs.length - 1] : tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    next.focus(); next.click(); e.preventDefault();
  });

  function render() {
    const st = S.state;
    if (!st) return;
    renderTop(st);
    renderNotice();
    if (Date.now() - S.statsAt > 30000) loadStats();
    if (S.view === "deck") { if (window.HCDeck) HCDeck.render(st, S.stats); }
    else if (S.view === "fleet") renderFleet(st);
    else if (S.view === "gates") renderGates(st);
    else if (S.view === "history") { if (Date.now() - S.historyAt > 30000) loadHistory(false); }
    else if (S.view === "support") renderSupport(st);
  }
  // number keys 1-5 jump between the Command Deck, Fleet, Gates & KLD, History and Logs
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    const t = e.target, tag = (t && t.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || (t && t.isContentEditable)) return;
    const map = { "1": "deck", "2": "fleet", "3": "gates", "4": "history", "5": "logs" };
    const view = map[e.key];
    if (!view) return;
    const b = document.querySelector(`.views button[data-view="${view}"]`);
    if (b) { e.preventDefault(); b.click(); }
  });
  function renderGates(st) {
    const models = st.models || [];
    const rows = models.map((m) => {
      const c = m.card || {}, sp = m.specs || {};
      const body = c.body || {}, all = c.all_but_drafter || {};
      return `<tr><td><i class="swatch" style="--c:${color(m.name)}"></i>${esc(m.label || m.name)}<div class="hint">${esc(m.name)}</div></td>
        <td>${esc(sp.quant || "?")}</td><td class="n">${body.bpw != null ? Number(body.bpw).toFixed(4) : "-"}</td>
        <td class="n">${all.bytes != null ? gib(all.bytes) : "-"}</td>
        <td class="n">${c.kld != null ? Number(c.kld).toFixed(5) + (c.kld_se != null ? " ± " + Number(c.kld_se).toFixed(5) : "") : "-"}</td>
        <td class="n">${c.same_top1 != null ? Number(c.same_top1).toFixed(2) + "%" : "-"}</td>
        <td class="n">${c.reference_kld != null ? Number(c.reference_kld).toFixed(5) : "-"}</td>
        <td class="n">${c.target_bpw != null ? Number(c.target_bpw).toFixed(2) : "-"}</td>
        <td>${sp.gated == null ? '<span class="na">not stated</span>' : sp.gated ? '<span class="ok">passed</span>' : '<span class="na">not passed</span>'}</td>
        <td>${sp.tools == null ? "?" : sp.tools ? "yes" : "no"}</td></tr>`;
    }).join("");
    put($("gates-table"), rows ? `<div class="tscroll" tabindex="0" role="region" aria-label="Cards and gates"><table class="gate-table"><thead><tr><th>Model</th><th>Quant</th><th class="n">Body bpw</th><th class="n">All bytes</th><th class="n">Engine KLD</th><th class="n">Top-1</th><th class="n">Reference KLD</th><th class="n">Target bpw</th><th>Gate</th><th>Tools</th></tr></thead><tbody>${rows}</tbody></table></div>` : '<div class="empty">No models in the fleet</div>');
    const pts = models.filter((m) => m.card && m.card.body && m.card.body.bpw != null && m.card.kld != null).map((m) => ({
      x: m.card.body.bpw, y: m.card.kld, color: color(m.name),
      html: `<div class="tt">${esc(m.label || m.name)}</div><div class="tr"><span>body bpw</span><b>${Number(m.card.body.bpw).toFixed(4)}</b></div><div class="tr"><span>KLD</span><b>${Number(m.card.kld).toFixed(5)}</b></div>` }));
    HC.scatter($("gates-scatter"), { points: pts, xName: "body bpw", yName: "KLD to BF16", xFmt: (v) => Number(v).toFixed(2), yFmt: (v) => Number(v).toFixed(4) });
    $("gates-note").textContent = pts.length ? `${pts.length} carded model${pts.length === 1 ? "" : "s"}, <pack>.card.json read at console start` : "no <pack>.card.json found beside the fleet's packs: every figure is a dash until cards exist";

    // three-tier memory column: live fills where the telemetry page or card says, dashes otherwise
    if (window.HCDeck) HCDeck.renderMemoryColumn(st);

    // quality (KLD, lower is better) against measured decode from the stored request history; points stay keyed
    // by model and tween between values, with the axes fixed to the targets so nothing re-lays out mid-flight
    const pnames = [], missing = [];
    let maxX = 1, maxY = 0.001;
    for (const m of models) {
      const kld = m.card ? m.card.kld : null;
      const dec = S.stats[m.name] ? S.stats[m.name].decode_mean : null;
      if (kld != null && dec != null && dec > 0) {
        let c = PAR.ch.get(m.name);
        if (!c) { c = { x: GE.channel(null), y: GE.channel(null), color: "", label: "" }; PAR.ch.set(m.name, c); }
        c.color = color(m.name); c.label = m.label || m.name;
        GE.retarget(c.x, dec, HTween.DUR);
        GE.retarget(c.y, kld, HTween.DUR);
        pnames.push(m.name);
        if (dec > maxX) maxX = dec;
        if (kld > maxY) maxY = kld;
      } else missing.push(`${m.label || m.name} (${kld == null ? "no card KLD" : "no measured decode"})`);
    }
    for (const name of [...PAR.ch.keys()]) if (!pnames.includes(name)) PAR.ch.delete(name);
    PAR.names = pnames;
    PAR.xMax = HC.niceMax(maxX * 1.05);
    PAR.yMax = HC.niceMax(maxY * 1.05);
    PAR.dirty = true;
    put($("gates-pareto-note"), pnames.length
      ? `${pnames.length} model${pnames.length === 1 ? "" : "s"} with a card KLD and measured decode from stored requests.` + (missing.length ? ` Missing: ${esc(missing.join("; "))}.` : "")
      : `No model has both a card KLD and measured decode yet.${missing.length ? ` Missing: ${esc(missing.join("; "))}.` : ""}`);

    // Berth lease pills and the console's own load and unload controls (no separate Berth switch exists here)
    const leaseRows = models.map((m) => {
      const pill = st.leases ? st.leases[m.name] : null;
      const busy = ["loading", "starting", "stopping"].includes(m.state);
      const canLoad = !busy && m.state !== "ready" && m.state !== "external";
      const acts = m.state === "external" ? '<span class="hint">started outside the console</span>'
        : m.state === "ready" ? `<button class="btn danger mini" data-act="unload" data-m="${esc(m.name)}">Unload</button>`
          : `<button class="btn mini" data-act="load" data-m="${esc(m.name)}" ${canLoad ? "" : "disabled"}>${st.active && st.active !== m.name && !busy ? "Swap to" : "Load"}</button>`;
      const pillHtml = pill
        ? `<span class="pill lease" data-state="${esc(pill.state || "")}">${esc(pill.state ? pill.state.charAt(0).toUpperCase() + pill.state.slice(1) : "-")}${pill.priority ? ", " + esc(pill.priority) : ""}</span>`
        : (m.lease ? '<span class="pill lease">Lease -</span>' : '<span class="na">no lease</span>');
      return `<tr><td><i class="swatch" style="--c:${color(m.name)}"></i>${esc(m.label || m.name)}<div class="hint">${esc(m.lease || m.name)}</div></td>
        <td><span class="pill"><i class="dot" data-s="${esc(m.state || "offline")}"></i>${esc(STATE_TEXT[m.state] || m.state || "-")}</span></td>
        <td>${pillHtml}</td><td class="n">${acts}</td></tr>`;
    }).join("");
    put($("gates-berth"), models.length
      ? `<div class="tscroll" tabindex="0" role="region" aria-label="Berth leases"><table class="mini-table"><thead><tr><th>Model</th><th>Card state</th><th>Berth lease</th><th class="n">Action</th></tr></thead><tbody>${leaseRows}</tbody></table></div>`
      : '<div class="empty">No models in the fleet</div>');
    const anyPill = models.some((m) => st.leases && st.leases[m.name]);
    const src = anyPill ? Object.values(st.leases).map((p) => p.source).find(Boolean) : null;
    $("gates-berth-note").textContent = anyPill
      ? `One engine holds the card at a time under its single-HOT lease. Lease state read by the collector${src ? ` (${src === "cli" ? "berth status --format json" : "Berth gateway board"})` : ""}; the console switches by draining and loading through POST /api/models/NAME/load.`
      : "No Berth lease state was reported. The console switches by draining and loading through POST /api/models/NAME/load; it has no separate Berth switch endpoint.";
    if (GE) GE.paintNow();
  }

  function anyParetoActive() {
    for (const c of PAR.ch.values()) if (c.x.active() || c.y.active()) return true;
    return false;
  }
  function paintPareto() {
    const el = $("gates-pareto");
    if (!el) return;
    const pts = [];
    for (const name of PAR.names) {
      const c = PAR.ch.get(name);
      if (!c || c.x.value == null || c.y.value == null) continue;
      pts.push({ x: c.x.value, y: c.y.value, color: c.color, label: c.label,
        html: `<div class="tt">${esc(c.label)}</div><div class="tr"><span>measured decode</span><b>${n1(c.x.value)} t/s</b></div><div class="tr"><span>KLD to BF16</span><b>${Number(c.y.value).toFixed(5)}</b></div>` });
    }
    HC.scatter(el, { points: pts, xName: "measured decode, t/s", yName: "KLD to BF16, lower is better",
      xFmt: (v) => Math.round(v), yFmt: (v) => Number(v).toFixed(4), xMax: PAR.xMax, yMax: PAR.yMax });
    PAR.dirty = false;
  }
  function paintGates() {
    const view = $("view-gates");
    if (!view || view.hidden || document.hidden) return;
    if (PAR.dirty || anyParetoActive()) paintPareto();
  }
  if (GE && window.HTween) GE.addPaint(paintGates);

  // ------------------------------------------------------------------------------------------------ top bar
  function setOnAir(s, model, sub) {
    $("onair-dot").dataset.s = s;
    $("onair-model").textContent = model;
    $("onair-state").textContent = sub;
    // a screen reader hears a change of model or state, not every speed
    const say = `${model}: ${s === "busy" ? "working" : s === "loading" ? "loading" : sub}`;
    if ($("sr").textContent !== say) $("sr").textContent = say;
  }
  function renderTop(st) {
    $("clock").textContent = hhmmss(st.now);
    const a = st.active ? modelOf(st.active) : null;
    const live = st.metrics?.live || {};
    const bar = $("swapbar");
    if (st.swap) {
      setOnAir("loading", `${st.swap.from && st.swap.from !== st.swap.to ? label(st.swap.from) + "  to  " : ""}${label(st.swap.to)}`, st.swap.from === st.swap.to ? "unloading to reload" : st.swap.phase === "draining" ? "draining the card" : "starting");
      bar.hidden = false; bar.classList.add("indet"); bar.firstChild.style.transform = "";
    } else if (a) {
      const rd = (st.slots || []).find((x) => x.state === "prefill");
      const busy = a.state === "ready" && ((live.state && live.state !== "idle") || rd);
      let sub = STATE_TEXT[a.state] || a.state;
      const lastRow = S.live[S.live.length - 1] || {};
      if (busy) sub = rd ? `reading the prompt, ${pct(rd.prompt_tokens ? rd.prefill_done / rd.prompt_tokens : null)}${lastRow.prefill_tok_s ? `, ${n0(lastRow.prefill_tok_s)} t/s` : ""}`
        : live.tok_s ? `generating, ${n1(live.tok_s)} t/s` : "generating";
      if (a.state === "loading" && a.percent != null) sub = `Loading ${Math.round(a.percent)}%`;
      setOnAir(busy ? "busy" : a.state, a.label, sub);
      bar.hidden = a.state !== "loading"; bar.classList.remove("indet");
      if (a.state === "loading") bar.firstChild.style.transform = `scaleX(${Math.max(0.02, Math.min(1, (a.percent || 2) / 100))})`;
    } else {
      setOnAir("unloaded", "Card free", "no model loaded");
      bar.hidden = true;
    }
    document.title = a ? `${a.label}, Halocline` : "Halocline";
  }

  // ------------------------------------------------------------------------------------------------ overview
  function renderOverview(st) {
    const m = st.metrics, live = m?.live || {}, best = m?.best || {};
    const xs = S.live.map((r) => r.t);
    const dec = live.state && live.state !== "idle" && live.phase !== "prefill" ? live.tok_s : null;
    const lastDec = lastReq(m)?.decode_tok_s;
    $("o-dec").innerHTML = dec != null ? `${n1(dec)}<span class="u">tok/s</span>` : lastDec != null ? `${n1(lastDec)}<span class="u">last</span>` : "-";
    $("o-dec").classList.toggle("dim", dec == null);
    $("o-dec-mean").textContent = n1(live.tok_s_mean ?? lastReq(m)?.decode_tok_s);
    const sb = S.stats[st.active] || {};
    $("o-dec-best").textContent = n1(Math.max(best.decode?.tok_s || 0, sb.decode_best || 0) || null);
    $("o-dec-sub").textContent = st.active ? label(st.active) : "tokens / s";
    HC.line($("o-dec-chart"), { xs, series: [{ name: "Decode", color: css("--accent"), values: S.live.map((r) => r.state ? r.tok_s || 0 : null) }], compact: true, unit: "t/s" });
    const lr = lastReq(m);
    const lastPre = lr?.timings?.prompt_per_second;
    const reading = (st.slots || []).find((x) => x.state === "prefill");
    const nowPre = reading ? (S.live[S.live.length - 1] || {}).prefill_tok_s : null;
    $("o-pre").innerHTML = nowPre ? `${n0(nowPre)}<span class="u">tok/s</span>` : lastPre != null ? `${n0(lastPre)}<span class="u">last</span>` : "-";
    $("o-pre").classList.toggle("dim", !nowPre);
    if (reading) $("o-pre-last").textContent = `${tok(reading.prefill_done)} of ${tok(reading.prompt_tokens)} read`;
    if (!reading) $("o-pre-last").textContent = lr ? `${tok(lr.timings?.prompt_n ?? lr.prompt_tokens)} read in ${secs((lr.prompt_ms || 0) / 1000)}` : "-";
    $("o-pre-best").textContent = n0(Math.max(best.prefill?.tok_s || 0, sb.prefill_best || 0) || null);
    HC.line($("o-pre-chart"), { xs, series: [{ name: "Prefill", color: css("--accent-2"), values: S.live.map((r) => r.state ? r.prefill_tok_s || 0 : null), bars: true }], compact: true, unit: "t/s" });

    // the request: context fill, draft acceptance, prefix-cache hit
    const slot = (st.slots || []).find((s) => s.is_processing) || (st.slots || [])[0];
    $("o-phase").textContent = (st.slots || []).some((x) => x.state === "prefill") ? "reading the prompt"
      : live.state && live.state !== "idle" ? (live.phase || live.state) : "idle";
    const ctx = slot && slot.n_ctx ? slot.ctx_used / slot.n_ctx : null;
    HC.gauge($("g-ctx"), { value: ctx, label: "Context", text: ctx == null ? "-" : pct(ctx), sub: slot ? `${tokc(slot.ctx_used)} of ${tokc(slot.n_ctx)}` : "", color: css("--accent"), term: "context" });
    const off = slot?.drafts_offered ?? lr?.drafts_offered, acc = slot?.drafts_accepted ?? lr?.drafts_accepted;
    const da = off ? acc / off : null;
    HC.gauge($("g-draft"), { value: da, label: "Drafts kept", text: da == null ? "-" : pct(da), sub: off ? `${tokc(acc)} of ${tokc(off)}` : "none yet", color: css("--s3"), term: "drafts" });
    const hit = lr && lr.prompt_tokens ? (lr.reused || 0) / lr.prompt_tokens : null;
    HC.gauge($("g-hit"), { value: hit, label: "Prefix reuse", text: hit == null ? "-" : pct(hit), sub: lr ? `${tokc(lr.reused)} cached` : "", color: css("--s6"), term: "reuse" });
    $("o-ttft").textContent = secs(slot?.ttft_s ?? lr?.ttft_s);
    $("o-queue").textContent = live.queued != null ? `${live.queued} waiting` : "-";
    $("o-gen").textContent = live.generated != null ? tok(live.generated) : lr ? tok(lr.output_tokens) : "-";

    renderCardMeters(st);
    renderStrip(st, $("o-fleet"), false);
    renderSlots(st);
    renderReqs($("o-reqs"), reqsOf(m).slice(-8).reverse(), false);
  }
  // the engine lists its requests newest first; the page works oldest first
  const reqsOf = (m) => (m?.requests || []).slice().sort((a, b) => a.time - b.time);
  const lastReq = (m) => { const r = reqsOf(m); return r.length ? r[r.length - 1] : null; };

  function renderCardMeters(st) {
    const r = S.live[S.live.length - 1] || {};
    const g = st.static?.gpus?.[0];
    $("o-gpu-name").textContent = g ? g.name.replace("NVIDIA GeForce ", "") : "no card read";
    const eng = st.metrics?.engine || {};
    const total = r.vram_total, used = r.vram_used;
    const exp = eng.expert_cache_mib ? eng.expert_cache_mib * 2 ** 20 : 0;
    const meters = [
      { l: "VRAM", t: "vram", v: `${gib(used)} / ${gib(total)} GiB`, parts: total ? (exp && st.active ? [[exp / total, css("--s4")], [Math.max(0, used - exp) / total, css("--accent")]] : [[used / total, css("--accent")]]) : [] },
      { l: "GPU", t: "gpu_util", v: r.gpu_util != null ? `${r.gpu_util}%` : "-", parts: [[(r.gpu_util || 0) / 100, css("--accent")]] },
      { l: "Power", t: "power", v: r.gpu_power != null ? `${Math.round(r.gpu_power)}${r.power_limit ? ` / ${Math.round(r.power_limit)}` : ""} W` : "-", parts: r.power_limit ? [[(r.gpu_power || 0) / r.power_limit, css("--accent-2")]] : [] },
      { l: "Temperature", t: "temp", v: r.gpu_temp != null ? `${r.gpu_temp} °C` : "-", parts: [[(r.gpu_temp || 0) / 100, r.gpu_temp > 80 ? css("--warn") : css("--s3")]] },
      { l: "Host RAM", t: "ram", v: `${gib(r.ram_used)} / ${gib(r.ram_total)} GiB`, parts: [[r.ram_total ? r.ram_used / r.ram_total : 0, css("--s6")]] },
    ];
    put($("o-meters"), meters.map((x) => `<div class="meter"><div class="ml"><span>${T(x.t, x.l)}</span><b>${esc(x.v)}</b></div><div class="mb">${x.parts.map(([f, c]) => `<i style="width:${Math.max(0, Math.min(100, f * 100)).toFixed(1)}%;background:${c}"></i>`).join("")}</div></div>`).join("")
      + (exp && st.active ? `<div class="legend"><span><i class="swatch" style="--c:${css("--s4")}"></i>expert cache</span><span><i class="swatch" style="--c:${css("--accent")}"></i>weights, KV, workspace</span></div>` : ""));
  }

  // ------------------------------------------------------------------------------------------------ fleet cards
  function renderStrip(st, el, full) {
    const html = st.models.map((m) => card(m, st, full)).join("");
    put(el, html);
    for (const m of st.models) {
      const sp = el.querySelector(`[data-spark="${CSS.escape(m.name)}"]`);
      const rec = S.stats[m.name]?.recent || [];
      if (sp && rec.length > 1) HC.spark(sp, rec, color(m.name));
    }
  }
  // the same badges, in the same order, on every card: read from the fleet entry (m.specs), so an unloaded model shows
  // them too; the live engine's context and KV win while it runs
  function specBadges(m, last) {
    const sp = m.specs || {};
    const ctx = last?.max_context || m.max_context || sp.context;
    const kv = last?.kv || sp.kv;
    const spec = last?.spec ?? sp.spec;              // left out of the args, the engine picks it
    const vis = last?.vision ?? m.images ?? sp.vision;
    return [
      { k: "quant", t: "quant", v: sp.quant || "?", cls: "q" },
      { k: "params", t: "params", v: sp.params ? `${sp.params}${sp.arch ? " " + sp.arch : ""}` : "?" },
      { k: "context", t: "context", v: ctx ? tok(ctx) : "default" },
      { k: "KV", t: "kv", v: kv || "?" },
      { k: "draft KV", t: "mtp_kv", v: last?.mtp_kv || sp.mtp_kv || "-" },
      { k: "vision", t: "vision", v: vis ? sp.vision_mode || "yes" : "no", cls: vis ? "yes" : "no" },
      { k: "drafting", t: "spec", v: spec == null ? "auto" : spec > 1 ? `up to ${spec}` : "off" },
      { k: "draft vocab", t: "draft_vocab", v: sp.draft_vocab ? (sp.draft_vocab === true ? "on" : `${Math.round(sp.draft_vocab / 1024)}K`) : "full" },
      { k: "tools", t: "tools", v: sp.tools == null ? "?" : sp.tools ? "yes" : "no", cls: sp.tools ? "yes" : "no" },
      { k: "gate", t: "gate", v: sp.gated == null ? "not stated" : sp.gated ? "passed" : "not passed", cls: sp.gated == null ? "no" : sp.gated ? "yes" : "warn" },
      { k: "release", t: "release", v: m.release || "-" },
      { k: "branch", t: "branch", v: m.branch || "-" },
    ];
  }
  // the running model's own slots say how many requests it serves at once: a load the console did not start counts too
  function slotUse(m, st) {
    const rows = st.active === m.name && ["ready", "external"].includes(m.state) ? st.slots || [] : [];
    return rows.length ? { n: rows.length, busy: rows.filter((x) => x.is_processing).length } : null;
  }
  // Parallel is chosen for one load, on the Fleet card only: a load from anywhere else starts the model's own arguments
  function parallelRow(m, use, want, busy) {
    const p = m.parallel || { default: 1, options: [], why: null };
    const live = use ? `<b class="${use.busy ? "ok" : ""}">${use.busy} of ${use.n} in use</b>` : "";
    const pick = p.options.length && m.state !== "external";
    return `<div class="mpar"><span class="mpl">${T("slots", "Parallel")}</span>${pick
      ? `<select data-par="${esc(m.name)}" aria-label="Requests at once for ${esc(m.label)}" ${busy ? "disabled" : ""}>${[...new Set([...p.options, ...(use ? [use.n] : [])])].sort((x, y) => x - y).map((n) => `<option value="${n}"${n === want ? " selected" : ""}>${n}</option>`).join("")}</select>`
      : `<b>${use ? use.n : p.default}</b>`}${live}${!pick && !use && p.why ? `<span class="hint">${esc(p.why)}</span>` : ""}</div>`;
  }
  function card(m, st, full) {
    const s = S.stats[m.name] || {};
    const on = st.active === m.name;
    const last = on ? st.metrics?.engine : null;
    const badges = specBadges(m, last);
    const busy = ["loading", "starting", "stopping"].includes(m.state);
    const canLoad = !busy && m.state !== "ready" && m.state !== "external";
    const use = slotUse(m, st), opts = m.parallel?.options || [];
    const now = use ? use.n : m.parallel?.default || 1, want = opts.includes(S.par[m.name]) ? S.par[m.name] : now;
    const n = full && opts.length ? ` data-n="${want}"` : "";
    const again = full && m.state === "ready" && use && want !== now ? `<button class="btn primary" data-act="load" data-m="${esc(m.name)}"${n}>Reload with ${want}</button>` : "";
    const btn = m.state === "ready" ? `${again}<button class="btn danger" data-act="unload" data-m="${esc(m.name)}">Unload</button>`
      : `<button class="btn primary" data-act="load" data-m="${esc(m.name)}"${n} ${canLoad ? "" : "disabled"}>${st.active && st.active !== m.name && !busy ? "Swap to" : "Load"}</button>`;
    const prog = m.state === "loading" ? `<div class="mprog"><i style="width:${m.percent || 3}%"></i></div>` : "";
    return `<div class="mcard ${on ? "on" : ""}" data-card="${esc(m.name)}" style="--c:${color(m.name)}" aria-busy="${busy}">
      <div class="mh"><span class="mn">${esc(m.label)}</span><span class="pill"><i class="dot" data-s="${esc(m.state)}"></i>${esc(m.state === "loading" && m.percent != null ? `Loading ${Math.round(m.percent)}%` : m.state === "external" ? "External" : STATE_TEXT[m.state] || m.state)}</span></div>
      <div class="mid">${esc(m.name)}<span class="mport"> :${m.port}${full && m.lease ? ", lease " + esc(m.lease) : ""}</span></div>
      ${window.HCDeck ? HCDeck.metaHtml(m, st) : ""}
      <div class="badges">${badges.map((b) => `<span class="badge${b.cls ? " " + b.cls : ""}"><em>${T(b.t, b.k, true)}</em>${esc(b.v)}</span>`).join("")}</div>
      ${(s.recent || []).length > 1 ? `<div class="spark" data-spark="${esc(m.name)}"></div>` : `<div class="spark-empty">${m.state === "external" ? "history starts now" : m.state === "ready" ? "waiting for its first request" : "no requests yet, load it to start its history"}</div>`}
      <div class="mstats"><span>decode t/s<b>${n1(s.decode_mean)}</b></span><span>best t/s<b>${n1(s.decode_best)}</b></span><span>requests<b>${n0(s.requests)}</b></span>
        ${full ? `<span>prefill t/s<b>${n0(s.prefill_mean)}</b></span><span>mean load<b>${s.load_mean_s != null ? secs(s.load_mean_s) : "-"}</b></span><span>last used<b>${esc(ago(s.last))}</b></span>
        <span>tokens out<b>${tok(s.output_tokens)}</b></span><span>drafts kept<b>${s.drafts_offered ? pct(s.drafts_accepted / s.drafts_offered) : "-"}</b></span><span>first token<b>${secs(s.ttft_mean)}</b></span>` : ""}</div>
      ${prog}${m.error ? `<div class="merr"><span>${esc(m.error)}</span><span class="mlinks"><button class="link" type="button" data-logs="${esc(m.name)}">See its log</button><button class="link" type="button" data-report="${esc(m.name)}">Report this</button></span></div>` : ""}
      ${full ? `<details class="mcmdd" data-k="setup" data-setup="${esc(m.name)}"><summary>Setup and client settings</summary><div class="setup">${S.setup[m.name] ? setupHtml(S.setup[m.name]) : '<div class="empty">Reading its setup</div>'}</div></details><details class="mcmdd" data-k="cmd"><summary>Engine command</summary><div class="mcmd">${esc(m.args)}</div></details>${m.notes ? `<div class="hint">${esc(m.notes)}</div>` : ""}` : ""}
      <div class="mact">${full ? parallelRow(m, use, want, busy) : use && use.n > 1 ? `<div class="mpar"><span class="mpl">Parallel</span><b>${use.n}</b><b class="${use.busy ? "ok" : ""}">${use.busy} of ${use.n} in use</b></div>` : ""}${m.state === "external" ? '<span class="hint">started outside the console, watched, not controlled</span>' : ""}<span class="grow"></span>${m.state === "external" ? "" : btn}</div>
    </div>`;
  }
  document.addEventListener("click", (e) => {
    const g = e.target.closest("button[data-goto]");
    if (g) {
      goto(g.dataset.goto);
      const to = g.dataset.at && $(g.dataset.at);
      if (to) { const d = to.querySelector("details"); if (d) d.open = true; to.scrollIntoView({ block: "start" }); (to.querySelector("summary") || to).focus({ preventScroll: true }); }
      return;
    }
    const lg = e.target.closest("button[data-logs]");
    if (lg) { S.logs = newLogs(lg.dataset.logs); goto("logs"); return; }
    const cp = e.target.closest("button[data-copy]");
    if (cp) { copyText(cp.dataset.copy).then((ok) => toast(ok ? "Copied" : "Copy failed. Select the text and copy it.")); return; }
    const rep = e.target.closest("button[data-report]");
    if (rep) { openReport(rep.dataset.report); return; }
    const b = e.target.closest("button[data-act]");
    if (!b || b.disabled) return;
    const name = b.dataset.m, verb = b.dataset.act;
    const st = S.state, n = Number(b.dataset.n) || null;
    const at = n > 1 ? ` with parallel ${n}` : "";
    if (verb === "load" && modelOf(name)?.state === "ready") {
      if (!confirm(`Reload ${label(name)} with parallel ${n}? The engine stops and starts again. Running requests finish first, and the conversations it holds are read again.`)) return;
    }
    if (verb === "load" && st.active && st.active !== name && modelOf(st.active)?.state === "ready") {
      if (!confirm(`Swap ${label(st.active)} out for ${label(name)}${at}? Running requests finish first.`)) return;
    }
    if (verb === "unload" && !confirm(`Unload ${label(name)}? Running requests finish first.`)) return;
    control(name, verb, verb === "load" ? n : null);
  });
  // a list that is open, or about to be: put() leaves its block alone until a value is chosen or the list is left
  const picking = (e) => { const el = e.target.closest?.("select[data-par]"); if (el) S.picking = { el, until: Date.now() + 15000 }; };
  document.addEventListener("pointerdown", picking);
  document.addEventListener("keydown", (e) => { if ([" ", "Enter", "ArrowUp", "ArrowDown"].includes(e.key)) picking(e); });
  document.addEventListener("focusout", (e) => { if (e.target === S.picking?.el) S.picking = null; });
  document.addEventListener("change", (e) => {
    const name = e.target.dataset?.par;
    if (!name) return;
    S.par[name] = Number(e.target.value);
    S.picking = null;
    render();
  });

  const goto = (view) => { const b = document.querySelector(`.views button[data-view="${view}"]`); if (b) b.click(); };

  // ------------------------------------------------------------------------------------------------ one model's setup
  // what the engine said it offers, the flags it starts with and the settings a client needs: /api/models/NAME
  async function loadSetup(name) {
    const r = await fetch(`api/models/${encodeURIComponent(name)}`).catch(() => null);
    S.setup[name] = r && r.ok ? { ...(await r.json()), read: Date.now() } : { name, failed: true, read: Date.now() };
    if (S.state && (S.view === "fleet" || S.view === "engine")) render();
  }
  document.addEventListener("toggle", (e) => {
    const n = e.target.dataset?.setup;
    if (n && e.target.open && !(S.setup[n] && Date.now() - S.setup[n].read < 15000)) loadSetup(n);
  }, true);
  const base = () => location.href.split("#")[0].split("?")[0].replace(/\/$/, "");
  const copyBtn = (text, what) => `<button class="btn mini" type="button" data-copy="${esc(text)}" aria-label="Copy ${esc(what)}">Copy</button>`;
  const CAPS = { answer_now: "Answer now: end the thinking of a running request (POST /v1/answer_now)", logprobs: "Token log probabilities", documents: "Documents in messages", video: "Video input" };
  const list = (v) => Array.isArray(v) && v.length ? v.map(esc).join(", ") : null;
  function setupHtml(d) {
    if (d.failed) return '<div class="empty">The console did not answer. Close and open this to try again.</div>';
    const f = d.facts, key = d.asks_for_key ? "YOUR_CONSOLE_KEY" : "none", b = base();
    const row = (k, v) => `<dt>${k}</dt><dd>${v == null || v === "" ? '<span class="na">not reported</span>' : v}</dd>`;
    const snip = (what, text) => `<div class="snip"><div class="sh"><span>${what}</span>${copyBtn(text, what)}</div><pre tabindex="0" aria-label="${esc(what)}">${esc(text)}</pre></div>`;
    const connect = `<section><h4>Connect a client</h4><dl class="kv left">
      ${row("Model id", `<code>${esc(d.name)}</code>${copyBtn(d.name, "the model id")}`)}
      ${row("Aliases", (d.aliases || []).length ? d.aliases.map((a) => `<code>${esc(a)}</code>`).join(" ") : "none")}
      ${row(T("api_key", "API key"), d.asks_for_key ? (d.local_without_key ? "the console's own key. Programs on its machine pass without it" : "the console's own key") : "none asked here; a client that insists on one can send any text")}</dl>
      ${snip("OpenAI clients", `OPENAI_BASE_URL=${b}/v1\nOPENAI_API_KEY=${key}\n# model: ${d.name}`)}
      ${snip("Anthropic clients", `ANTHROPIC_BASE_URL=${b}\nANTHROPIC_AUTH_TOKEN=${key}\nANTHROPIC_MODEL=${d.name}`)}
      ${snip("curl", `curl ${b}/v1/chat/completions \\\n${d.asks_for_key ? `  -H "Authorization: Bearer ${key}" \\\n` : ""}  -H "Content-Type: application/json" \\\n  -d '{"model": "${d.name}", "messages": [{"role": "user", "content": "Hello"}]}'`)}
      <p class="hint">A request to a model that is not loaded loads it first, and swaps out the one on the card.</p></section>`;
    const so = f?.structured, tpl = f?.template;
    const offers = `<section><h4>What it offers</h4>${f ? `<dl class="kv left">
      ${row("APIs", Array.isArray(f.apis) ? f.apis.map((a) => `<code>${esc(a)}</code>`).join(" ") : null)}
      ${row("Takes", list(f.inputs))}
      ${row(T("tools", "Tool calls"), tpl ? (tpl.supports_tools ?? tpl.supports_tool_calls ? "yes" : "no") : null)}
      ${row("JSON output", so ? `${list(so.formats) || "none"}${so.constrained_decoding ? ", held to the schema while decoding" : ""}` : null)}
      ${row(T("slots", "At once"), f.slots != null ? `${esc(f.slots)} request${f.slots === 1 ? "" : "s"}` : null)}
      ${row(T("context", "Context"), f.context ? `${tok(f.context)} tokens` : null)}
      ${row("Also", Array.isArray(f.capabilities) ? f.capabilities.map((c) => esc(CAPS[c] || c)).join("<br>") || "nothing more" : null)}</dl>
      <h4>${T("sampling", "Sampling defaults")}</h4>${f.sampling ? (Object.keys(f.sampling).length ? `<dl class="kv left">${Object.entries(f.sampling).map(([k, v]) => row(`<code>${esc(k)}</code>`, esc(v))).join("")}</dl>` : '<p class="hint">The model file names none, so the engine\'s own apply. See the sampling page of the docs.</p>') : '<p class="hint">not reported</p>'}
      <p class="hint">Read from the engine at ${esc(new Date(f.at * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }))}.</p>`
      : '<p class="hint">The engine tells this itself, and it has not run since the console started. Load the model to see its APIs, features and sampling defaults.</p>'}</section>`;
    const flags = `<section><h4>Flags in use</h4>${(d.settings || []).length ? `<dl class="flags">${d.settings.map((x) => `<div><dt><code>${esc(x.flag)}${x.value ? " " + esc(x.value) : ""}</code></dt><dd>${x.what ? esc(x.what) : '<span class="na">The settings page does not list this flag.</span>'}${x.default ? ` <span class="na">Default: ${esc(x.default)}.</span>` : ""}</dd></div>`).join("")}</dl>` : '<p class="hint">none: every setting is at its default</p>'}
      <p class="hint"><a href="${esc(d.settings_doc)}" target="_blank" rel="noreferrer">All settings</a></p></section>`;
    return connect + offers + flags;
  }

  function renderFleet(st) {
    if (st.mode === "berth") $("f-hint").textContent = "Each runs its own release, started and stopped by Berth under its lease. One on the card at a time.";
    renderStrip(st, $("f-cards"), true);
    const names = st.models.map((m) => m.name);
    HC.bars($("f-compare"), { name: "mean decode", unit: "t/s", labels: names.map(label), values: names.map((n) => S.stats[n]?.decode_mean || 0),
      colors: names.map(color), sub: names.map((n) => S.stats[n]?.requests ? `${n0(S.stats[n].requests)} req` : "no requests") });
    put($("f-table"), statsTable(names.map((n) => ({ model: n, ...(S.stats[n] || {}) })), true));
  }
  // one list of columns for both per-model tables, so a header always sits over its own figures
  function statsTable(rows, all) {
    const sp = (r) => modelOf(r.model)?.specs || {}, num = (h, f) => ({ h, f, n: true });
    const cols = [
      { h: "Model", f: (r) => `<i class="swatch" style="--c:${color(r.model)}"></i>${esc(label(r.model))}` },
      { h: T("quant", "Quant"), f: (r) => esc(sp(r).quant || "?") }, { h: T("params", "Params"), f: (r) => esc(sp(r).params || "?") },
      { h: T("kv", "KV"), f: (r) => esc(sp(r).kv || "?") }, num(T("context", "Context"), (r) => sp(r).context ? tok(sp(r).context) : "default"),
      { h: T("vision", "Vision"), f: (r) => sp(r).vision ? "yes" : "no" },
      num("Requests", (r) => n0(r.requests)), num(T("decode_mean", "Decode t/s"), (r) => n1(r.decode_mean)), num(T("decode_best", "Best"), (r) => n1(r.decode_best)),
      num(T("prefill", "Prefill t/s"), (r) => n0(r.prefill_mean)), num(T("prefill_best", "Best"), (r) => n0(r.prefill_best)), num(T("ttft", "First token"), (r) => secs(r.ttft_mean)),
      num(T("drafts", "Drafts kept"), (r) => r.drafts_offered ? pct(r.drafts_accepted / r.drafts_offered) : "-"),
      num(T("reuse", "Prefix reuse"), (r) => r.prompt_tokens ? pct((r.reused || 0) / r.prompt_tokens) : "-"),
      num("Tokens in", (r) => tok(r.prompt_tokens)), num("Tokens out", (r) => tok(r.output_tokens)),
      num("Loads", (r) => n0(r.load_count)), num("Load time", (r) => r.load_mean_s != null ? secs(r.load_mean_s) : "-"),
      ...(all ? [{ h: "Last used", f: (r) => esc(ago(r.last)) }] : [])];
    const cls = (c) => c.n ? ' class="n"' : "";
    return `<div class="tscroll" tabindex="0" role="region" aria-label="Figures per model"><table><thead><tr>${cols.map((c) => `<th${cls(c)}>${c.h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td${cls(c)}>${c.f(r)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  async function loadStats() {
    S.statsAt = Date.now();
    const r = await fetch("api/history?range=30d").catch(() => null);
    if (!r || !r.ok) return;
    const j = await r.json();
    S.stats = j.stats_all || {};
    if (S.state && ["deck", "fleet", "gates"].includes(S.view)) render();
  }

  // ------------------------------------------------------------------------------------------------ slots + requests
  function renderSlots(st) {
    const slots = st.slots || [];
    $("o-slot-note").textContent = slots.length ? `${slots.length} slot${slots.length > 1 ? "s" : ""}` : "";
    if (!slots.length) { put($("o-slots"), `<div class="empty">${st.active ? "The engine has reported no slots yet. They come with its first answer to the console." : `No model on the card.<br>${CHOOSE}`}</div>`); return; }
    put($("o-slots"), `<div class="tscroll" tabindex="0" role="region" aria-label="Slots"><table><thead><tr><th>Slot</th><th>State</th><th class="n">${T("context", "Context")}</th><th style="width:20%">Fill</th><th class="n">Prompt</th><th class="n">Out</th><th class="n">${T("decode", "t/s")}</th><th class="n">${T("drafts", "Drafts")}</th></tr></thead><tbody>${
      slots.map((s) => { const f = s.n_ctx ? s.ctx_used / s.n_ctx : 0;
        return `<tr><td class="n">${s.id}</td><td><span class="pill"><i class="dot" data-s="${s.is_processing ? "busy" : "ready"}"></i>${esc(s.state)}</span></td>
        <td class="n">${tok(s.ctx_used)} / ${tok(s.n_ctx)}</td><td><div class="meter"><div class="mb"><i style="width:${(f * 100).toFixed(1)}%;background:${css("--accent")}"></i></div></div></td>
        <td class="n">${s.is_processing ? `${tok(s.prefill_done)} / ${tok(s.prompt_tokens)}` : tok(s.prompt_tokens)}</td><td class="n">${tok(s.generated)}${s.max_tokens ? " / " + tok(s.max_tokens) : ""}</td>
        <td class="n">${s.is_processing ? n1(s.tok_s) : "-"}</td><td class="n">${s.drafts_offered ? pct(s.drafts_accepted / s.drafts_offered) : "-"}</td></tr>`; }).join("")}</tbody></table></div>`);
  }
  const CHOOSE = '<button class="btn primary" type="button" data-goto="fleet">Choose a model</button>';

  function renderReqs(el, reqs, full) {
    if (!reqs.length) { put(el, `<div class="empty">${S.state?.active ? "No requests since this engine started. Fleet has the address and settings for a client." : "No model on the card, so no requests"}</div>`); return; }
    const sparse = full && reqs.some((r) => r.hit_rate != null);
    const worst = Math.max(...reqs.map((r) => wfTotal(r)), 0.001);
    put(el, `<div class="tscroll" tabindex="0" role="region" aria-label="Requests"><table><thead><tr><th>Time</th>${full ? "<th>API</th>" : ""}<th>${T("finish", "End")}</th><th class="n">Prompt</th><th class="n">${T("reuse", "Reused")}</th><th class="n">Out</th><th class="n">${T("ttft", full ? "First token" : "TTFT")}</th><th class="n">${T("prefill", full ? "Prefill t/s" : "Prefill")}</th><th class="n">${T("decode", full ? "Decode t/s" : "Decode")}</th><th class="n">${T("drafts", "Drafts")}</th>${sparse ? `<th class="n">${T("hit", "Expert hit")}</th><th class="n">${T("pcie_share", "PCIe")}</th><th class="n">${T("ssd_share", "SSD")}</th>` : ""}<th>${T("split", "Time split")}</th></tr></thead><tbody>${
      reqs.map((r) => { const t = r.timings || {}; const dec = r.output_tokens && r.decode_tok_s ? r.output_tokens / r.decode_tok_s : 0;
        const parts = [["q", r.queue_s || 0, "queue"], ["l", r.load_s || 0, "load"], ["p", (r.prompt_ms || 0) / 1000, "prefill"], ["d", dec, "decode"]];
        const w = (v) => (v / worst * 100).toFixed(2);
        return `<tr><td class="n">${hhmmss(r.time)}</td>${full ? `<td>${esc((r.path || "").replace("/v1/", ""))}</td>` : ""}<td class="fin-${esc(r.finish)}">${esc(r.finish || "-")}</td>
        <td class="n">${tok(r.prompt_tokens)}</td><td class="n">${r.prompt_tokens ? pct((r.reused || 0) / r.prompt_tokens) : "-"}</td><td class="n">${tok(r.output_tokens)}</td><td class="n">${secs(r.ttft_s)}</td>
        <td class="n">${n0(t.prompt_per_second)}</td><td class="n">${n1(r.decode_tok_s)}</td><td class="n">${r.drafts_offered ? pct(r.drafts_accepted / r.drafts_offered) : "-"}</td>${sparse ? `<td class="n">${pct1(r.hit_rate)}</td><td class="n">${pct1(r.pcie_share)}</td><td class="n">${pct1(r.ssd_share)}</td>` : ""}
        <td><div class="wf" role="img" aria-label="${parts.map(([, v, n]) => `${n} ${secs(v)}`).join(", ")}" title="${parts.map(([, v, n]) => `${n} ${secs(v)}`).join(", ")}">${parts.map(([c, v]) => v ? `<i class="${c}" style="width:${w(v)}%"></i>` : "").join("")}</div></td></tr>`; }).join("")}</tbody></table></div>`);
  }
  const wfTotal = (r) => (r.queue_s || 0) + (r.load_s || 0) + (r.prompt_ms || 0) / 1000 + (r.output_tokens && r.decode_tok_s ? r.output_tokens / r.decode_tok_s : 0);

  // ------------------------------------------------------------------------------------------------ engine
  const gibs = (v) => `${mibToGib(v)} GiB`, bytes = (v) => `${gib(v)} GiB`, cells = (v) => `${tok(v)} cells`, toks = (v) => `${tok(v)} tokens`;
  const upto = (v) => v > 1 ? `up to ${v} tokens` : "off";
  // [the engine's field, label, format, glossary key]
  const GROUPS = [
    ["Model", [["model", "Name"], ["quant", "Weights", null, "quant"], ["path", "Pack", (v) => String(v).split("/").pop()], ["engine", "Engine version"], ["vision", "Images", yn, "vision"], ["video", "Video", yn], ["lossy", "Changes output", (v) => String(v).split(",").join(", "), "lossy"]]],
    ["Context and KV", [["max_context", "Context per slot", toks, "context"], ["kv", "KV format", null, "kv"], ["kv_resident", "KV on the card", cells, "kv_resident"], ["elastic_kv_ceiling", "Elastic ceiling", cells, "elastic"]]],
    ["Drafting", [["drafter", "Drafter"], ["spec", "Draft depth", upto, "spec"], ["mtp_max", "Drafter's own limit", (v) => v ? `${v} tokens` : "same as the depth", "mtp_max"], ["lookup", "Suffix lookup", (v) => v ? `from ${v} tokens` : "off", "lookup"], ["mtp_kv", "Draft KV", null, "mtp_kv"], ["mtp_window", "Draft window", (v) => v ? cells(v) : "every cell"]]],
    ["Experts", [["expert_total", "Experts", tok, "experts"], ["expert_slots", "In VRAM", tok, "expert_cache"], ["expert_cache_mib", "Expert cache", gibs, "expert_cache"], ["arena_mib", "Expert RAM", gibs, "arena"], ["spill", "On the SSD", (v) => `${tok(v.experts)}, ${gib(v.bytes)} GiB`, "spill"], ["pcie_frac", "PCIe split", (v) => v < 0 ? "auto" : pct(v), "pcie_frac"], ["pool_workers", "CPU workers", null, "workers"]]],
    ["Weights", [["gpu_weight_bytes", "In VRAM", bytes], ["host_weight_bytes", "In RAM", (v) => v ? bytes(v) : "none"], ["host_embedding_bytes", "Embedding in RAM", bytes], ["host_vision_bytes", "Image encoder in RAM", bytes]]],
  ];
  function yn(v) { return v ? "yes" : "no"; }
  function renderEngine(st) {
    const m = st.metrics, e = m?.engine;
    $("e-title").textContent = st.active ? label(st.active) : "Engine";
    if (!e) {
      $("e-sub").textContent = "";
      put($("e-shape"), `<div class="empty">${st.active ? "Waiting for the engine's first figures. They come once its weights are loaded." : `No engine on the card.<br>${CHOOSE}`}</div>`);
      for (const id of ["e-mem", "e-totals", "e-reqs", "e-offer"]) put($(id), `<div class="empty">${st.metrics_refused ? "The engine refuses the console's API key" : "Shown once a model is loaded"}</div>`);
      $("e-offer-note").textContent = "Fleet has the setup of every model, loaded or not";
      HC.line($("e-req-dec"), { xs: [], series: [], empty: "No engine" }); HC.line($("e-req-draft"), { xs: [], series: [], empty: "No engine" });
      return;
    }
    const mm = modelOf(st.active);
    $("e-sub").textContent = `${e.model}, release ${mm?.release || "?"}${mm?.branch ? ", " + mm.branch : ""}, :${mm?.port}`;
    const su = S.setup[st.active];
    if (!su || (Date.now() - su.read > (su.facts ? 60000 : 4000) && !S.setupBusy)) { S.setupBusy = true; loadSetup(st.active).finally(() => { S.setupBusy = false; }); }
    put($("e-offer"), su ? setupHtml(su) : '<div class="empty">Reading its setup</div>');
    $("e-offer-note").textContent = "";
    const shown = GROUPS.map(([g, keys]) => {
      const rows = keys.filter(([k]) => e[k] != null && e[k] !== "" && !(e[k] === 0 && ["kv_resident", "host_vision_bytes"].includes(k))).map(([k, l, f, t]) => `<dt>${T(t, l)}</dt><dd>${esc(f ? f(e[k]) : e[k])}</dd>`).join("");
      return rows ? `<div class="kvg"><h4>${g}</h4><dl class="kv">${rows}</dl></div>` : "";
    }).join("");
    const cv = m.conversation || {};
    const conv = [["Budget", e.conversation_cache_mib != null ? (e.conversation_cache_mib ? `${gibs(e.conversation_cache_mib)}, ${e.conversation_cache_slots ?? "-"} chats` : "off") : null],
      ["Parked now", cv.parked != null ? `${cv.parked} chat${cv.parked === 1 ? "" : "s"}, ${bytes(cv.bytes)}` : null], ["Dropped for room", cv.evictions],
      ["Last return", cv.restored != null ? `${toks(cv.restored)}${cv.restored_ms != null ? ` in ${secs(cv.restored_ms / 1000)}` : ""}` : null]].filter(([, v]) => v != null);
    put($("e-shape"), shown + (conv.length ? `<div class="kvg"><h4>${T("conv_cache", "Conversation cache")}</h4><dl class="kv">${conv.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl></div>` : ""));
    // memory: VRAM split, expert residency, host arena
    const r = S.live[S.live.length - 1] || {};
    const total = r.vram_total || 1, exp = (e.expert_cache_mib || 0) * 2 ** 20, free = e.vram_check?.free_mib ?? e.vram_free_mib;
    const rest = Math.max(0, (r.vram_used || 0) - exp);
    const resid = e.expert_total ? e.expert_slots / e.expert_total : null;
    put($("e-mem"), `<div class="meters">
      <div class="meter"><div class="ml"><span>${T("vram", "VRAM")}</span><b>${gib(r.vram_used)} / ${gib(r.vram_total)} GiB</b></div><div class="mb">
        ${exp ? `<i style="width:${(exp / total * 100).toFixed(1)}%;background:${css("--s4")}"></i>` : ""}<i style="width:${(rest / total * 100).toFixed(1)}%;background:${css("--accent")}"></i></div></div>
      ${resid != null ? `<div class="meter"><div class="ml"><span>${T("experts", "Experts in VRAM")}</span><b>${pct(resid)}, ${tok(e.expert_slots)} of ${tok(e.expert_total)}</b></div><div class="mb"><i style="width:${(resid * 100).toFixed(1)}%;background:${css("--s4")}"></i></div></div>` : ""}
      <div class="meter"><div class="ml"><span>${T("ram", "Host RAM")}</span><b>${gib(r.ram_used)} / ${gib(r.ram_total)} GiB</b></div><div class="mb">${e.arena_mib ? `<i style="width:${(e.arena_mib * 2 ** 20 / (r.ram_total || 1) * 100).toFixed(1)}%;background:${css("--s6")}"></i>` : ""}<i style="width:${Math.max(0, ((r.ram_used || 0) - (e.arena_mib || 0) * 2 ** 20) / (r.ram_total || 1) * 100).toFixed(1)}%;background:${css("--idle")}"></i></div></div>
    </div><div class="legend">${exp ? `<span><i class="swatch" style="--c:${css("--s4")}"></i>expert cache</span>` : ""}<span><i class="swatch" style="--c:${css("--accent")}"></i>weights, KV, workspace</span>${e.arena_mib ? `<span><i class="swatch" style="--c:${css("--s6")}"></i>expert RAM</span>` : ""}<span><i class="swatch" style="--c:${css("--idle")}"></i>everything else</span></div>
    ${free != null ? `<dl class="kv"><dt>${T("vram_free", "VRAM left free at start")}</dt><dd class="${e.vram_check?.low ? "bad" : ""}">${n0(free)} MiB${e.vram_check ? `, floor ${n0(e.vram_check.floor_mib)}` : ""}</dd></dl>` : ""}`);
    $("e-hit-box").hidden = !(m.requests || []).some((q) => q.hit_rate != null);
    if (!$("e-hit-box").hidden) { const rq = reqsOf(m); HC.line($("e-hit"), { xs: rq.map((_, i) => i), xTick: (i) => rq[Math.round(i)]?.id || "", xLabel: (i) => rq[Math.round(i)] ? `${rq[Math.round(i)].id}, ${hhmmss(rq[Math.round(i)].time)}` : "", yMax: 100, fmt: (v) => Math.round(v) + "%", series: [{ name: "Hits", color: css("--s4"), values: rq.map((q) => q.hit_rate != null ? q.hit_rate * 100 : null) }] }); }
    const t = m.totals || {}, best = m.best || {};
    const reuse = t.prompt ? t.reused / t.prompt : null;
    $("e-since").textContent = t.since ? `since ${new Date(t.since * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false })}` : "";
    put($("e-totals"), `<dl class="kv"><dt>Requests</dt><dd>${n0(t.requests)}</dd><dt>Prompt tokens</dt><dd>${tok(t.prompt)}</dd><dt>${T("reuse", "Reused from cache")}</dt><dd>${tok(t.reused)}, ${pct(reuse)}</dd>
      <dt>Tokens written</dt><dd>${tok(t.written)}</dd><dt>Time reading prompts</dt><dd>${secs((t.prompt_ms || 0) / 1000)}</dd><dt>Time writing replies</dt><dd>${secs((t.decode_ms || 0) / 1000)}</dd>
      <dt>${T("decode_best", "Best decode")}</dt><dd>${n1(best.decode?.tok_s)} t/s, ${tok(best.decode?.output_tokens)} out</dd><dt>${T("prefill_best", "Best prefill")}</dt><dd>${n0(best.prefill?.tok_s)} t/s, ${tok(best.prefill?.read_tokens)} read</dd>
      <dt>Requests kept</dt><dd>${n0(m.requests_kept)}</dd></dl>`);
    const reqs = reqsOf(m);
    const idx = reqs.map((_, i) => i);
    const tipFor = (i) => { const q = reqs[i]; return q ? `<div class="tr"><span>prompt</span><b>${tok(q.prompt_tokens)}</b></div><div class="tr"><span>out</span><b>${tok(q.output_tokens)}</b></div>` : ""; };
    HC.line($("e-req-dec"), { xs: idx, xTick: (i) => reqs[Math.round(i)]?.id || "", xLabel: (i) => reqs[Math.round(i)] ? `${reqs[Math.round(i)].id}, ${hhmmss(reqs[Math.round(i)].time)}` : "", unit: "t/s", series: [{ name: "Decode", color: css("--accent"), values: reqs.map((q) => q.decode_tok_s) }], tipExtra: tipFor, empty: "No requests yet" });
    HC.line($("e-req-draft"), { xs: idx, xTick: (i) => reqs[Math.round(i)]?.id || "", xLabel: (i) => reqs[Math.round(i)] ? `${reqs[Math.round(i)].id}, ${hhmmss(reqs[Math.round(i)].time)}` : "", yMax: 100, fmt: (v) => Math.round(v) + "%", series: [{ name: "Kept", color: css("--s3"), values: reqs.map((q) => q.drafts_offered ? q.drafts_accepted / q.drafts_offered * 100 : null) }], tipExtra: tipFor, empty: "No drafts yet" });
    renderReqs($("e-reqs"), reqs.slice().reverse(), true);
  }

  // ------------------------------------------------------------------------------------------------ history
  $("h-range").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-r]");
    if (!b) return;
    S.range = b.dataset.r;
    for (const x of $("h-range").children) x.setAttribute("aria-pressed", String(x === b));
    loadHistory(true);
  });
  $("h-model").addEventListener("change", (e) => { S.hModel = e.target.value; loadHistory(true); });

  async function loadHistory(force) {
    if (!S.state) return;                     // names and colors come with the first state; render() asks again then
    if (!force && Date.now() - S.historyAt < 30000) return;
    S.historyAt = Date.now();
    const ask = S.historyAsk = (S.historyAsk || 0) + 1;
    if (!S.history) $("h-note").textContent = "Reading the stored samples";
    const q = `range=${S.range}${S.hModel ? "&model=" + encodeURIComponent(S.hModel) : ""}`;
    const [h, rq] = await Promise.all([fetch("api/history?" + q).then((r) => r.ok ? r.json() : null).catch(() => null),
                                        fetch(`api/requests?range=${S.range}&limit=2000${S.hModel ? "&model=" + encodeURIComponent(S.hModel) : ""}`).then((r) => r.ok ? r.json() : []).catch(() => [])]);
    if (ask !== S.historyAsk) return;         // a later range or model was chosen meanwhile
    if (!h) { $("h-note").textContent = `The console did not answer.${S.history ? " These are older figures." : ""} This page asks again by itself.`; return; }
    $("h-note").textContent = h.series.rows.length ? "" : "No samples in this range. The console stores one every 10 s while it runs.";
    S.history = h;
    renderHistory(h, rq);
  }
  function renderHistory(h, reqs) {
    const sel = $("h-model");
    const names = (S.state?.models || []).map((m) => m.name);
    if (sel.options.length !== names.length + 1) sel.innerHTML = `<option value="">Every model</option>` + names.map((n) => `<option value="${esc(n)}">${esc(label(n))}</option>`).join("");
    sel.value = S.hModel;
    const rows = h.series.rows, xs = rows.map((r) => r.t);
    const dom = { xMin: h.series.since, xMax: Date.now() / 1000 };
    // one series per model, so a swap reads as a color change, never two scales on one axis
    const perModel = (key, scale = 1) => {
      const ms = [...new Set(rows.map((r) => r.model).filter(Boolean))];
      const out = ms.map((n) => ({ name: label(n), color: color(n), values: rows.map((r) => r.model === n && r[key] != null ? r[key] * scale : null) }));
      return out.length ? out : [{ name: "-", color: css("--idle"), values: rows.map(() => null) }];
    };
    const host = (key, name, c, scale = 1) => [{ name, color: c, values: rows.map((r) => r[key] != null ? r[key] * scale : null) }];
    const NONE = "No samples in this range";
    HC.line($("h-dec"), { ...dom, xs, series: perModel("tok_s"), unit: "t/s", empty: "No decoding in this range" });
    HC.line($("h-pre"), { ...dom, xs, series: perModel("prefill_tok_s"), unit: "t/s", empty: "No prefill in this range" });
    HC.line($("h-util"), { ...dom, xs, series: host("gpu_util", "GPU", css("--accent")), yMax: 100, unit: "%", empty: NONE });
    HC.line($("h-power"), { ...dom, xs, series: host("gpu_power", "Power", css("--accent-2")), unit: "W", empty: NONE });
    HC.line($("h-vram"), { ...dom, xs, series: host("vram_used", "VRAM", css("--s4"), 1 / 2 ** 30), yMax: rows.length ? Math.ceil(Math.max(...rows.map((r) => r.vram_total || 0)) / 2 ** 30) : null, unit: "GiB", empty: NONE });
    HC.line($("h-ram"), { ...dom, xs, series: host("ram_used", "RAM", css("--s6"), 1 / 2 ** 30), yMax: rows.length ? Math.ceil(Math.max(...rows.map((r) => r.ram_total || 0)) / 2 ** 30) : null, unit: "GiB", empty: NONE });
    // timeline: contiguous buckets of the same model
    const segs = [];
    for (const r of rows) {
      if (!r.model) continue;
      const last = segs[segs.length - 1];
      if (last && last.name === r.model && r.t - last.t1 <= h.series.width * 1.5) last.t1 = r.t + h.series.width;
      else segs.push({ name: r.model, t0: r.t, t1: r.t + h.series.width, color: color(r.model), label: label(r.model) });
    }
    const now = Date.now() / 1000;
    HC.band($("h-band"), { t0: h.series.since, t1: now, segments: segs, marks: (h.events || []).filter((e) => e.kind === "start").map((e) => ({ t: e.t })) });
    HC.scatter($("h-scatter"), { xLog: true, xName: "prompt tokens", yName: "decode t/s", xFmt: tok, yFmt: (v) => Math.round(v),
      points: reqs.filter((r) => r.decode_tok_s).map((r) => ({ x: Math.max(1, r.prompt_tokens || 1), y: r.decode_tok_s, color: color(r.model),
        html: `<div class="tt">${esc(label(r.model))}, ${esc(new Date(r.t * 1000).toLocaleString())}</div><div class="tr"><span>prompt</span><b>${tok(r.prompt_tokens)}</b></div><div class="tr"><span>decode</span><b>${n1(r.decode_tok_s)} t/s</b></div><div class="tr"><span>out</span><b>${tok(r.output_tokens)}</b></div>` })) });
    const evText = { start: "started", ready: "ready", stop: "unloading", stopped: "unloaded", failed: "failed to start", exited: "exited", "swap-out": "swapped out", external: "seen running outside the console", "external-gone": "outside run ended" };
    $("h-events").innerHTML = (h.events || []).length ? h.events.map((e) => `<div class="ev"><span class="et">${esc(new Date(e.t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }))}</span>
      <span><i class="swatch" style="--c:${color(e.model)}"></i>${esc(label(e.model))} ${esc(evText[e.kind] || e.kind)}${e.detail?.load_s ? ` in ${secs(e.detail.load_s)}` : ""}${e.kind === "start" && e.detail?.parallel > 1 ? ` with parallel ${esc(e.detail.parallel)}` : ""}${e.detail?.to ? ` for ${esc(label(e.detail.to))}` : ""}${e.detail?.exit != null && e.kind !== "stopped" ? ` (exit ${esc(e.detail.exit)})` : ""}${e.kind === "failed" && e.detail?.error ? `<span class="hint"> ${esc(e.detail.error)}</span>` : ""}</span></div>`).join("") : '<div class="empty">No events in this range</div>';
    const st = h.stats || {}, all = Object.values(st);
    $("h-stats-note").textContent = `${all.reduce((a, s) => a + (s.requests || 0), 0).toLocaleString()} requests in range`;
    put($("h-stats"), all.length ? statsTable(all, false) : '<div class="empty">No requests or loads stored for this range</div>');
  }

  // ------------------------------------------------------------------------------------------------ hardware
  function renderHardware(st) {
    const r = S.live[S.live.length - 1] || {}, hw = st.hw?.gpus?.[0] || {}, disk = st.hw || {};
    const g = st.static?.gpus?.[0];
    $("hw-gpu-name").textContent = g ? g.name : "No card read";
    $("hw-gpu-sub").textContent = [st.static?.driver && `driver ${st.static.driver}`, st.static?.cuda && `CUDA ${st.static.cuda}`].filter(Boolean).join(", ") || "NVML gave no GPU. Support has the checks.";
    const plim = hw.power_limit;
    HC.gauge(hwG(0), { value: (r.gpu_util || 0) / 100, label: "Utilisation", term: "gpu_util", text: r.gpu_util != null ? `${r.gpu_util}%` : "-", color: css("--accent") });
    HC.gauge(hwG(1), { value: r.vram_total ? r.vram_used / r.vram_total : null, label: "VRAM", term: "vram", text: `${gib(r.vram_used)}`, sub: `of ${gib(r.vram_total)} GiB`, color: css("--s4") });
    HC.gauge(hwG(2), { value: plim ? (r.gpu_power || 0) / plim : null, label: "Power", term: "power", text: r.gpu_power != null ? `${Math.round(r.gpu_power)} W` : "-", sub: plim ? `limit ${Math.round(plim)} W` : "limit unknown", color: css("--accent-2") });
    HC.gauge(hwG(3), { value: (r.gpu_temp || 0) / 100, label: "Temperature", term: "temp", text: r.gpu_temp != null ? `${r.gpu_temp} °C` : "-", color: r.gpu_temp > 80 ? css("--warn") : css("--s3") });
    put($("hw-gpu-kv"), `<dl class="kv"><dt>${T("clocks", "Core clock")}</dt><dd>${n0(r.clock_sm)} MHz</dd><dt>Memory clock</dt><dd>${n0(hw.clock_mem_mhz)} MHz</dd>
      <dt>${T("pcie_link", "PCIe link")}</dt><dd>${hw.pcie_gen ? `gen ${hw.pcie_gen}${hw.pcie_gen_max && hw.pcie_gen_max !== hw.pcie_gen ? ` (max ${hw.pcie_gen_max})` : ""} x${hw.pcie_width}` : "-"}</dd>
      <dt>${T("disk", "Disk")}</dt><dd>${disk.disk_read_mb != null ? `read ${n1(disk.disk_read_mb)}, write ${n1(disk.disk_write_mb)} MB/s` : "-"}</dd>
      <dt>CPU</dt><dd>${esc(st.static?.cpu_name || "-")}${st.static?.cores ? `, ${st.static.cores} cores / ${st.static.threads} threads` : ""}</dd></dl>`);
    const hold = st.holders || [];
    put($("hw-holders"), hold.length ? `<table class="holders"><colgroup><col class="c-pid"><col><col class="c-mib"><col class="c-who"></colgroup><thead><tr><th>PID</th><th>Process</th><th class="n">VRAM</th><th>Whose</th></tr></thead><tbody>${hold.map((a) => `<tr><td class="n">${a.pid}</td><td>${esc(a.cmd || a.name)}</td><td class="n">${n0(a.mib)} MiB</td><td>${a.ours ? '<span class="ok">this fleet</span>' : '<span class="sq">another program</span>'}</td></tr>`).join("")}</tbody></table>
      ${hold.some((a) => !a.ours) ? '<div class="hint">Another program holds VRAM. The engine sizes its expert cache from what is free when it starts: close that program, then load the model again.</div>' : ""}` : '<div class="empty">nvidia-smi lists no program with VRAM</div>');
    const xs = S.live.map((x) => x.t);
    const one = (k, name, c, scale = 1) => [{ name, color: c, values: S.live.map((x) => x[k] != null ? x[k] * scale : null) }];
    HC.line($("hw-util"), { xs, series: one("gpu_util", "GPU", css("--accent")), yMax: 100, unit: "%" });
    HC.line($("hw-power"), { xs, series: one("gpu_power", "Power", css("--accent-2")), yMax: plim ? HC.niceMax(plim) : null, unit: "W" });
    HC.line($("hw-temp"), { xs, series: one("gpu_temp", "Temperature", css("--s3")), yMax: 100, unit: "°C" });
    HC.line($("hw-pcie"), { xs, series: one("pcie_rx", "Host  to  card", css("--s4")), unit: "MB/s" });
    HC.line($("hw-cpu"), { xs, series: one("cpu", "CPU", css("--s5")), yMax: 100, unit: "%" });
    HC.line($("hw-ram"), { xs, series: one("ram_used", "RAM", css("--s6"), 1 / 2 ** 30), yMax: r.ram_total ? Math.ceil(r.ram_total / 2 ** 30) : null, unit: "GiB" });
  }
  function hwG(i) {
    const host = $("hw-gauges");
    while (host.children.length < 4) { const d = document.createElement("div"); d.className = "gauge"; host.appendChild(d); }
    return host.children[i];
  }

  // ------------------------------------------------------------------------------------------------ support
  const DRAFT_KEY = "halocline:issue-draft";
  async function loadAbout(force) {
    if (S.aboutBusy) return;
    if (!force && S.aboutAt && Date.now() - S.aboutAt < 30000) return;
    S.aboutBusy = true;
    S.aboutAt = Date.now();
    const r = await fetch("api/about").catch(() => null);
    S.aboutBusy = false;
    if (!r || !r.ok) {
      S.aboutAt = 0;
      if (!S.about) {
        const why = r && r.status === 401 ? "Enter the console's API key above to read this" : "The console did not answer. This page retries by itself";
        for (const id of ["a-machine", "a-fleet"]) put($(id), `<div class="empty">${why}</div>`);
        put($("a-checks"), `<li class="empty">${why}</li>`);
      }
      return;
    }
    S.about = await r.json();
    renderAbout();
    fillModels();
  }

  function renderAbout() {
    const a = S.about;
    if (!a) return;
    const c = a.console, e = a.engine, m = a.machine, src = c.source || {};
    const liveVersion = S.state?.metrics?.engine?.version;
    $("a-console").textContent = `console ${c.version}`;
    $("a-engine").textContent = liveVersion || e.version ? `engine ${liveVersion || e.version}` : "engine version not known yet";
    $("a-source").textContent = src.branch ? `${src.branch}${src.commit ? " @" + src.commit : ""}` : src.commit ? `commit ${src.commit}` : "not a git checkout";
    $("a-host").textContent = `${c.host}, ${c.mode} mode`;
    $("foot-version").textContent = "v" + c.version;
    $("foot-host").textContent = c.host;
    const links = a.links || {};
    const list = [
      [links.docs, "Console guide", "The fleet file, the modes and the API"],
      [links.running, "Running guide", "Loading, the log, memory limits, images"],
      [links.settings, "Settings", "Every flag, its default and its cost"],
      [links.models, "Model guides", "Packs, flags and measured numbers"],
      [links.known, "Known problems", "Open bug reports on GitHub"],
      [links.changelog, "Release notes", "What each version changed"],
      [links.discord, "Discord", "Ask a question"],
      [links.feature, "Request a feature", "A form on GitHub"],
      [links.security, "Report a vulnerability", "A private advisory, never a public issue"],
      [links.site, "Research site", "Every measurement and its run"],
    ].filter(([href]) => href);
    put($("a-links"), list.map(([href, t, n]) => `<a class="about-link" href="${esc(href)}" target="_blank" rel="noreferrer"><b>${esc(t)}</b><span>${esc(n)}</span></a>`).join(""));
    $("i-security").href = links.security || "";
    $("a-base").textContent = base();
    // what is wrong first, then what to know, then what is fine
    const rank = (c) => c.ok === false ? 0 : c.ok == null ? 1 : 2, word = ["Look at this", "Good to know", "Fine"];
    const checks = (a.checks || []).slice().sort((x, y) => rank(x) - rank(y));
    put($("a-checks"), checks.map((c) => `<li class="ck${rank(c)}"><span class="cw">${word[rank(c)]}</span><div><b>${esc(c.title)}</b>${c.detail ? `<p>${esc(c.detail)}${c.link ? ` <a href="${esc(c.link)}" target="_blank" rel="noreferrer">Read more</a>` : ""}</p>` : ""}</div></li>`).join(""));
    put($("a-endpoints"), `<table><thead><tr><th>Address</th><th>What it does</th></tr></thead><tbody>${(a.endpoints || []).map(([m, path, what]) => `<tr><td><code>${esc(m)} ${esc(path)}</code></td><td class="wrap">${esc(what)}</td></tr>`).join("")}</tbody></table>`);
    put($("a-terms"), Object.values(TERMS.all).map(([t, u, x]) => `<div><dt>${esc(t)}${u ? `<span>${esc(u)}</span>` : ""}</dt><dd>${esc(x)}</dd></div>`).join(""));
    const machine = [
      ["System", m.os || "-"], ["Kernel", m.kernel || "-"],
      ["CPU", [m.cpu, m.cores ? `${m.cores} cores / ${m.threads} threads` : null].filter(Boolean).join(", ") || "-"],
      ["GPU", m.gpu || "not read"], ["Driver", m.driver || "not read"], ["CUDA", m.cuda || "not read"],
      ["Python", c.python], ["Console address", c.listens], ["API key", c.asks_for_key ? (c.local_without_key ? "asked from the network" : "asked for") : "not asked for"],
      ["History and logs", c.data_dir],
    ];
    put($("a-machine"), `<dl class="kv about-kv">${machine.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`);
    const rows = (e.models || []).map((x) => {
      const live = modelOf(x.name);
      if (!live) return x;
      const version = (S.state?.active === x.name ? liveVersion : null) || x.version;
      return { ...x, label: live.label, state: live.state, version };
    });
    put($("a-fleet"), rows.length ? `<div class="tscroll"><table><thead><tr><th>Model</th><th>State</th><th>${T("quant", "Quant")}</th><th class="n">${T("context", "Context")}</th><th>${T("kv", "KV")}</th><th>Engine</th><th>${T("release", "Release")}</th></tr></thead><tbody>${
        rows.map((x) => `<tr><td><i class="swatch" style="--c:${color(x.name)}"></i>${esc(x.label || x.name)}<div class="hint">${esc(x.name)}, :${x.port}</div></td>
        <td><span class="pill"><i class="dot" data-s="${esc(x.state)}"></i>${esc(STATE_TEXT[x.state] || x.state)}</span></td>
        <td>${esc(x.quant || "?")}</td><td class="n">${x.context ? tok(x.context) : "default"}</td><td>${esc(x.kv || "?")}</td>
        <td class="num">${esc(x.version || "-")}</td><td title="${esc(x.release || "")}">${esc(x.release || "-")}${x.branch ? `<div class="hint">${esc(x.branch)}</div>` : ""}</td></tr>`).join("")}</tbody></table></div>` : '<div class="empty">No models in this fleet</div>');
  }
  $("a-recheck").addEventListener("click", async () => {
    $("a-checks-note").textContent = "Reading this machine";
    await loadAbout(true);
    $("a-checks-note").textContent = `read at ${hhmmss(Date.now() / 1000)}`;
  });

  function fillModels() {
    const models = (S.about?.engine?.models || S.state?.models || []);
    const sel = $("i-model");
    const sig = models.map((m) => `${m.name}|${m.label}`).join(",");
    if (sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.innerHTML = models.map((m) => `<option value="${esc(m.name)}">${esc(m.label || m.name)}</option>`).join("");
    }
    if (!sel.value || !models.some((m) => m.name === sel.value)) {
      const want = S.draftModel && models.some((m) => m.name === S.draftModel) ? S.draftModel
        : (S.state?.active || models[0]?.name || "");
      if (want) sel.value = want;
    }
  }

  function renderSupport() {
    loadAbout(false);
    renderAbout();
    fillModels();
  }

  function openReport(name) {
    document.querySelector('.views button[data-view="support"]').click();
    fillModels();
    if (name && [...$("i-model").options].some((o) => o.value === name)) $("i-model").value = name;
    if (!$("i-what").value.trim()) {
      const m = modelOf(name);
      if (m && m.error) $("i-what").value = `The model failed: ${m.error.replace(/\.$/, "")}.`;
    }
    saveDraft();
    $("issue-panel").scrollIntoView({ block: "start",
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    setTimeout(() => $("i-what").focus({ preventScroll: true }), 200);
    if (S.report && $("i-what").value.trim()) buildReport();
  }

  $("l-report").addEventListener("click", () => openReport(S.logs.model || S.state?.active));

  function saveDraft() {
    const d = { title: $("i-title").value, what: $("i-what").value, expected: $("i-expected").value,
                steps: $("i-steps").value, model: $("i-model").value, logs: $("i-logs").checked,
                errors: $("i-errors").checked, events: $("i-events").checked };
    try { localStorage.setItem(DRAFT_KEY, JSON.stringify(d)); } catch { /* a full or blocked store is not fatal */ }
  }

  function restoreDraft() {
    let d = {};
    try { d = JSON.parse(localStorage.getItem(DRAFT_KEY) || "{}"); } catch { d = {}; }
    for (const [id, key] of [["i-title", "title"], ["i-what", "what"], ["i-expected", "expected"], ["i-steps", "steps"]]) {
      if (typeof d[key] === "string") $(id).value = d[key];
    }
    for (const [id, key] of [["i-logs", "logs"], ["i-errors", "errors"], ["i-events", "events"]]) {
      if (typeof d[key] === "boolean") $(id).checked = d[key];
    }
    S.draftModel = d.model || null;
  }

  const reportBody = () => ({ title: $("i-title").value.trim(), model: $("i-model").value,
                              what: $("i-what").value.trim(), expected: $("i-expected").value.trim(),
                              steps: $("i-steps").value.trim(), logs: $("i-logs").checked,
                              errors: $("i-errors").checked, events: $("i-events").checked });

  async function buildReport() {
    if (S.reportBusy) { S.reportAgain = true; return; }
    if (!$("i-what").value.trim()) {
      $("i-status").textContent = "Say what happened first. One sentence is enough.";
      $("i-what").focus();
      return;
    }
    clearTimeout(S.reportTimer); S.reportTimer = null;
    S.reportBusy = true;
    $("i-build").disabled = true;
    $("i-status").textContent = "Building the report";
    try {
      const r = await fetch("api/report", { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify(reportBody()) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.error?.message || `the report failed (${r.status})`);
      S.report = j;
      $("i-out").hidden = false;
      if (!j.files.some((f) => f.name === S.reportFile)) S.reportFile = "report.md";
      const masked = Object.entries(j.masked || {}).map(([k, n]) => `${k} ${n}`).join(", ");
      $("i-note").textContent = masked ? `Masked: ${masked}. Read each file before you send it.` : "Nothing had to be masked. Read each file before you send it.";
      $("i-gh").href = j.url;
      $("i-link-note").textContent = `The bundle holds the ${j.files.length} files above, as shown.${j.url_shortened ? " A link cannot carry a long log, so the form opens with a shortened one: add the bundle to the issue." : ""} The console lists core dumps and does not read them.`;
      showFile();
      $("i-status").textContent = "Ready. Read the preview, then open the bug form.";
    } catch (err) {
      $("i-status").textContent = err.message;
      toast(err.message);
    } finally {
      S.reportBusy = false;
      $("i-build").disabled = false;
      if (S.reportAgain) { S.reportAgain = false; buildReport(); }
    }
  }

  const size = (n) => n < 1024 ? `${n} B` : n < 2 ** 20 ? `${Math.round(n / 1024)} KB` : `${(n / 2 ** 20).toFixed(1)} MB`;
  function showFile() {
    const files = S.report?.files || [];
    put($("i-files"), files.map((f) => `<button type="button" id="file-${esc(f.name)}" data-file="${esc(f.name)}" aria-pressed="${f.name === S.reportFile}">${esc(f.name)} <span>${size(new Blob([f.text]).size)}</span></button>`).join(""));
    $("i-preview").textContent = files.find((f) => f.name === S.reportFile)?.text || "";
  }
  $("i-files").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-file]");
    if (b) { S.reportFile = b.dataset.file; showFile(); $("i-preview").scrollTop = 0; }
  });

  document.addEventListener("input", (e) => {
    if (!e.target.closest || !e.target.closest("#issue-form")) return;
    saveDraft();
    if (!S.report) return;
    $("i-status").textContent = "Changed. Updating the preview";
    clearTimeout(S.reportTimer);
    S.reportTimer = setTimeout(buildReport, 900);
  }, true);

  $("issue-form").addEventListener("submit", (e) => { e.preventDefault(); buildReport(); });

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; } catch { /* fall through */ }
    const ta = document.createElement("textarea");
    ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch { ok = false; }
    ta.remove();
    return ok;
  }

  function download(name, blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  const fileStamp = () => {
    const d = new Date(), p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
  };

  $("i-copy").addEventListener("click", async () => {
    if (!S.report) return;
    const ok = await copyText(S.report.markdown);
    $("i-status").textContent = ok ? "Report copied." : "Copy failed; select the preview and copy it.";
  });
  $("i-md").addEventListener("click", () => {
    if (!S.report) return;
    download(`halocline-report-${fileStamp()}.md`, new Blob([S.report.markdown], { type: "text/markdown" }));
  });
  $("i-zip").addEventListener("click", async () => {
    if (!S.report) return;
    const b = $("i-zip"); b.disabled = true;
    $("i-status").textContent = "Packing the bundle";
    try {
      const r = await fetch("api/report.zip", { method: "POST", headers: { "Content-Type": "application/json" },
                                                body: JSON.stringify({ id: S.report.id }) });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `the bundle failed (${r.status})`);
      download(`halocline-report-${fileStamp()}.zip`, await r.blob());
      $("i-status").textContent = "Bundle saved. Drop it into \"What happened\" on the bug form.";
    } catch (err) {
      $("i-status").textContent = err.message;
      toast(err.message);
    } finally {
      b.disabled = false;
    }
  });

  // ------------------------------------------------------------------------------------------------ logs
  for (const [id, key, attr] of [["l-src", "lsrc", "s"], ["l-lvl", "llvl", "l"]]) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      S[key] = b.dataset[attr];
      for (const x of $(id).children) x.setAttribute("aria-pressed", String(x === b));
      drawLogs();
    });
  }
  $("l-q").addEventListener("input", drawLogs);
  const newLogs = (model) => ({ model, engine: [], output: [], after: 0, outAfter: 0, read: false });
  $("l-model").addEventListener("change", (e) => { S.logs = newLogs(e.target.value); drawLogs(); pollLogs(); });
  let logTimer = null;                        // one poll at a time, however often the view or the model changes

  async function pollLogs() {
    clearTimeout(logTimer);
    if (S.view !== "logs") return;
    const L = S.logs, sel = $("l-model"), models = S.state?.models || [];
    if (sel.options.length !== models.length) sel.innerHTML = models.map((m) => `<option value="${esc(m.name)}">${esc(label(m.name))}</option>`).join("");
    if (!L.model) L.model = S.state?.active || models[0]?.name || null;
    sel.value = L.model || "";
    if (L.model && !L.busy) {
      L.busy = true;
      const r = await fetch(`api/logs?model=${encodeURIComponent(L.model)}&after=${L.after}&out_after=${L.outAfter}`).then((x) => x.ok ? x.json() : null).catch(() => null);
      L.busy = false;
      if (L !== S.logs) return;               // another model was chosen meanwhile; its own poll runs
      const first = !L.read, was = L.lost;
      L.lost = !r;
      if (r) {
        L.read = true;
        if (r.engine_last < L.after) { L.engine = []; L.after = 0; }       // the engine started again: its ids did too
        else {
          L.engine = [...L.engine, ...r.engine].slice(-4000); L.output = [...L.output, ...r.output].slice(-4000);
          if (r.engine.length) L.after = r.engine[r.engine.length - 1].id;
          if (r.output.length) L.outAfter = r.output[r.output.length - 1].id;
        }
      }
      if (first || was !== L.lost || (r && (r.engine.length || r.output.length))) drawLogs();
    }
    clearTimeout(logTimer);
    logTimer = setTimeout(pollLogs, L.model ? 1500 : 300);
  }
  // why the panel is empty, and what fills it
  function noLines() {
    const L = S.logs, m = modelOf(L.model);
    if (L.lost) return "The console did not answer. It asks again in a moment";
    if (!L.read) return "Reading the log";
    if (L.engine.length + L.output.length) return "No line matches these filters";
    if (m && ["ready", "external", "loading"].includes(m.state)) return S.state.metrics_refused ? "The engine refuses the console's API key, so its log is closed here" : "No line yet";
    return "This console holds no lines of this model. They come while it runs. A report also takes the engine's own log from disk";
  }
  function drawLogs() {
    const q = $("l-q").value.trim().toLowerCase();
    const lv = { info: 0, warn: 1, warning: 1, error: 2, err: 2 };
    const min = S.llvl === "error" ? 2 : S.llvl === "warn" ? 1 : 0;
    let rows = [];
    if (S.lsrc !== "out") rows.push(...S.logs.engine.map((r) => ({ ...r, s: r.src || "eng" })));
    if (S.lsrc !== "engine") rows.push(...S.logs.output.map((r) => ({ ...r, s: "out" })));
    rows.sort((a, b) => a.t - b.t);
    rows = rows.filter((r) => (lv[r.lvl] ?? 0) >= min && (!q || r.msg.toLowerCase().includes(q))).slice(-2500);
    const el = $("l-lines");
    const mark = (s) => { const e = esc(s); if (!q) return e; const i = e.toLowerCase().indexOf(esc(q)); return i < 0 ? e : e.slice(0, i) + "<mark>" + e.slice(i, i + esc(q).length) + "</mark>" + e.slice(i + esc(q).length); };
    el.innerHTML = rows.length ? rows.map((r) => `<div class="ll ${lv[r.lvl] === 2 ? "error" : lv[r.lvl] === 1 ? "warn" : ""}"><span class="lt">${hhmmss(r.t)}</span><span class="ls">${esc(r.s)}</span><span class="lm">${mark(r.msg)}</span></div>`).join("") : `<div class="empty">${esc(noLines())}</div>`;
    if ($("l-follow").checked) el.scrollTop = el.scrollHeight;
  }

  // ------------------------------------------------------------------------------------------------ balanced tiling
  // A grid takes the fewest rows its width allows, then the fewest columns that still fill them evenly:
  // 6 cards are 6, 3+3 or 2+2+2, never 5+1; 4 tiles are 4 or 2+2. One observer; it reruns only on resize.
  const GRIDS = [["hero", 280], ["o-fleet", 220], ["f-cards", 330], ["hgrid-h", 420], ["hgrid-hw", 420]];
  const tileRO = new ResizeObserver((entries) => { for (const e of entries) balance(e.target); });
  function balance(el) {
    const min = +el.dataset.min, n = el.children.length;
    if (!n) return;
    const gap = parseFloat(getComputedStyle(el).columnGap) || 16;
    const fit = Math.max(1, Math.floor((el.clientWidth + gap) / (min + gap)));
    const cols = Math.ceil(n / Math.ceil(n / Math.min(fit, n)));
    if (el.dataset.cols !== String(cols)) { el.dataset.cols = cols; el.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`; }
  }
  for (const [id, min] of GRIDS) {
    const el = $(id) || document.querySelector("." + id);
    if (!el) continue;
    el.dataset.min = min;
    tileRO.observe(el);
    new MutationObserver(() => balance(el)).observe(el, { childList: true });
  }

  // ------------------------------------------------------------------------------------------------ start
  const fromHash = () => {
    const v = (location.hash || "").slice(1);
    if (v && v !== S.view) document.querySelector(`.views button[data-view="${CSS.escape(v)}"]`)?.click();
  };
  addEventListener("hashchange", fromHash);
  fromHash();
  restoreDraft();
  connect();
  loadAbout(false);
  if ("serviceWorker" in navigator && isSecureContext) navigator.serviceWorker.register("sw.js").catch(() => {});
})();
