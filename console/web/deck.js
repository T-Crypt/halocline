// Halocline Console: the Glass-Box Engine Observatory.
// Command Deck: arena ribbon, Halocline water column, verify funnel, roofline, layer spine, KV tiers and fleet dock.
// Kernel & Slot X-Ray: static architecture schematics with the live progress heartbeat, exported fields only.
// Fleet & Gates: isometric three-tier memory column.
// Motion: live SSE snapshots retarget shared tween channels (console/web/tween.js). One rAF loop, 30 fps cap, cubic
// ease-out, retarget from the displayed value; it stops when everything settles. Under prefers-reduced-motion every
// value applies at once and the loop never starts. Local-host safe: Canvas 2D only, CPU Uint8Array pixels, no WebGL,
// redrawn only while a tween is active and the tab is visible. Every live figure comes from the telemetry page,
// /api/stream, /metrics, NVML, <pack>.card.json or Berth; anything not exported is a dash or labelled static.
"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const n0 = (v) => v == null || !isFinite(v) ? "-" : Math.round(Number(v)).toLocaleString();
  const n1 = (v) => v == null || !isFinite(v) ? "-" : (Math.round(Number(v) * 10) / 10).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const n5 = (v) => v == null || !isFinite(v) ? "-" : Number(v).toFixed(5);
  const pct = (v) => v == null || !isFinite(v) ? "-" : Math.round(Number(v) * 100) + "%";
  const gib = (b) => b == null || !isFinite(b) ? "-" : (Number(b) / 2 ** 30).toFixed(2) + " GiB";
  const mib = (b) => b == null || !isFinite(b) ? "-" : (Number(b) / 2 ** 20).toFixed(0) + " MiB";
  const secs = (v) => v == null || !isFinite(v) ? "-" : v < 1 ? Math.round(v * 1000) + " ms" : v < 120 ? v.toFixed(1) + " s" : Math.round(v / 60) + " min";
  const tok = (v) => v == null || !isFinite(v) ? "-" : v >= 1e6 ? (v / 1e6).toFixed(2) + "M" : v >= 1e4 ? (v / 1e3).toFixed(1) + "k" : Math.round(v).toLocaleString();
  const dash = (v, fmt) => (v == null || v === "" || (typeof v === "number" && !isFinite(v))) ? "-" : (fmt ? fmt(v) : esc(v));

  const E = HTween.engine;
  const TN = new HTween.TextBinder(E);
  const DUR = HTween.DUR;
  const TS = (key, kind) => `<span data-tn="${esc(key)}" data-tf="${esc(kind || "n1")}"></span>`;

  const D = {
    lens: "strat",
    mode: "deck",
    telem: null,            // target telemetry snapshot {header, cells, prior, vramPerLayer, nLayers, nExperts}
    prevPayload: null,
    chain: Promise.resolve(),
    lastSeq: -1,
    lastState: null,
    lastStats: null,
    order: null,            // sorted row -> expert map for the current target cells (strat lens)
    orderCells: null,
    orderLens: null,
    colors: null,
    swap: null,
    wcSeq: null,            // header seq of the displayed water column target
    wcLens: null,
    wcFrom: null,           // Uint8Array n*3: RGB at the start of the current tween
    wcOut: null,            // Uint8Array n*3: RGB displayed by the last paint
    wcLen: 0,
    sparks: [],             // active xq swap pulses {layer, dx, dy, baseDx, dy0, rise, drift, age, life, alpha}
    sparkSeq: 0,
    sparkLast: 0,
    target: {},             // latest target descriptors per panel for paint
    dirty: { ribbon: true, column: true, funnel: true, roofline: true, spine: true, kv: true, xray: true, iso: true },
    slotCh: new Map(),
  };
  const TIER = ["SSD spill", "Pinned DDR5", "VRAM prior", "VRAM adapted or loaned"];
  const TIER_M5 = ["Model file (not resident)", "Pinned DDR5", "VRAM prior", "VRAM adapted"];
  const isM5 = (h) => !!(h && (Number(h.flags) & 1));
  const TIER_VAR = ["--water-ssd", "--water-ram", "--water-vram", "--water-foam"];
  const RIBBON_NAMES = ["Outside VMM arena", "Other programs", "Head slabs", "Tail experts", "Prompt loan", "Dynamic KV", "Free", "Guard"];
  const RIBBON_FALLBACK = ["Outside arena", "Other programs", "Expert cache", "", "", "", "Free", ""];
  const RIBBON_HATCH = [false, false, false, true, true, true, false, false];

  // Channels shared across paints.
  const A = {
    ribbon: E.channel(null),       // number[8] cumulative band edges
    quota: E.channel(null),        // number[nL] vram_per_layer
    priorCounts: E.channel(null),  // number[nL] prior experts per layer
    costs: E.channel(null),        // number[17] draft_cost_us
    hist: E.channel(null),         // number[5] acceptance histogram bins
    cursor: E.channel(null),       // float layer cursor (spine and X-Ray playhead)
    pcie: E.channel(null),         // number GB/s measured PCIe
  };

  // The water column cross-fade: p runs 0..1 with the same cubic ease-out as the channels.
  const wcAnim = E.track({
    t0: -1, dur: DUR, p: 1,
    active() { return this.t0 >= 0; },
    step(now) {
      if (this.t0 < 0) return false;
      const t = (now - this.t0) / this.dur;
      if (t >= 1) { this.p = 1; this.t0 = -1; return false; }
      this.p = HTween.easeOutCubic(Math.max(0, t));
      return true;
    },
    start(now) { this.t0 = now; this.p = 0; },
    snap() { this.t0 = -1; this.p = 1; },
    settle() { if (this.t0 >= 0) { this.p = 1; this.t0 = -1; } },
  });

  // xq swap pulses: they live only while recent swaps are in flight or fading out.
  const sparkAnim = E.track({
    active() { return D.sparks.length > 0 && !E.reduced; },
    step(now) {
      if (!D.sparkLast) D.sparkLast = now;
      const dt = Math.max(0, Math.min(100, now - D.sparkLast));
      D.sparkLast = now;
      if (!D.sparks.length) return false;
      let w = 0;
      for (let i = 0; i < D.sparks.length; i++) {
        const s = D.sparks[i];
        s.age += dt;
        const u = s.age / s.life;
        if (u >= 1) continue;
        s.alpha = 1 - u;
        s.dy = s.dy0 + s.rise * HTween.easeOutCubic(u);
        s.dx = s.baseDx + s.drift * HTween.easeOutCubic(u);
        D.sparks[w++] = s;
      }
      D.sparks.length = w;
      return D.sparks.length > 0;
    },
    settle() { D.sparks.length = 0; D.sparkLast = 0; },
  });

  function paintColors() {
    if (!D.colors) {
      D.colors = {
        static: css("--s3"), head: css("--s4"), tail: css("--s2"), loan: css("--water-loan"),
        guard: css("--s5"), squat: css("--color-bad"), free: css("--color-raised"),
        grid: css("--color-grid"), rule: css("--color-rule-2"), fg: css("--color-ink"), fg2: css("--color-ink-2"),
        fg3: css("--color-muted"), good: css("--color-good"), warn: css("--color-warn"),
        accent: css("--color-accent"), bad: css("--color-bad"), raised: css("--color-raised"),
        panel2: css("--color-panel-2"), well: css("--color-well"),
        vram: css("--water-vram"), foam: css("--water-foam"), ram: css("--water-ram"), ssd: css("--water-ssd"),
      };
    }
    return D.colors;
  }

  // ------------------------------------------------------------------------------------------------ frame decode
  function clearTelem() {
    D.telem = null;
    D.prevPayload = null;
    D.lastSeq = -1;
    D.order = null;
    D.orderCells = null;
    D.swap = null;
    D.wcSeq = null;
  }
  function applyFrame(frame) {
    if (!frame) {
      clearTelem();
      return Promise.resolve(true);
    }
    let needFull = false;
    D.chain = D.chain.then(async () => {
      if (!frame || frame.page !== "ok") { clearTelem(); return; }
      if (frame.seq != null && frame.seq === D.lastSeq) return;
      if (frame.full === false && !D.prevPayload) { needFull = true; return; }   // a delta needs its base; ask for a full one
      if (frame.full === false && frame.base != null && frame.base !== D.lastSeq) { needFull = true; return; }
      const payload = await HC.decodeFrame(frame, D.prevPayload);
      const n = Math.min(frame.n | 0, 28672);
      const nl = Math.min(frame.n_layers | 0, 64);
      const ne = frame.n_experts | 0;
      if (!n || !nl || !ne) { clearTelem(); return; }
      const priorLen = Math.ceil(Math.min(n, 24576) / 8);
      const cells = payload.slice(0, n);
      const prior = payload.slice(n, n + priorLen);
      const vpStart = n + priorLen;
      const vramPerLayer = new Uint16Array(nl);
      for (let l = 0; l < nl; l++) {
        const o = vpStart + l * 2;
        vramPerLayer[l] = o + 1 < payload.length ? (payload[o] | (payload[o + 1] << 8)) : 0;
      }
      D.prevPayload = payload;
      D.telem = { header: frame, cells, prior, vramPerLayer, nLayers: nl, nExperts: ne };
      D.lastSeq = frame.seq;
    }).catch(() => { clearTelem(); needFull = true; });
    return D.chain.then(() => !needFull);
  }

  // ------------------------------------------------------------------------------------------------ data helpers
  const eng = (s) => (s && s.metrics && s.metrics.engine) || {};
  const lastLive = (s) => (s && s.live && s.live.length ? s.live[s.live.length - 1] : {}) || {};
  const reqs = (s) => ((s && s.metrics && s.metrics.requests) || []).slice().sort((a, b) => (a.time || 0) - (b.time || 0));
  const slots = (s) => (s && s.slots) || [];
  const cardOf = (m) => (m && m.card) || null;
  const leasePill = (s, m) => (s && s.leases && s.leases[m.name]) || null;
  const activeModel = (s) => ((s && s.models) || []).find((m) => m.name === s.active) || null;
  const sumTiers = (t) => {
    const out = { resident: 0, prior: 0, adapted: 0, pinned: 0, spill: 0 };
    if (!t) return out;
    const n = t.nLayers * t.nExperts;
    for (let i = 0; i < n; i++) {
      const c = t.cells[i] || 0, tier = c >> 6;
      if (tier >= 2) { out.resident++; if (tier === 2) out.prior++; else out.adapted++; }
      else if (tier === 1) out.pinned++;
      else out.spill++;
    }
    return out;
  };
  function leaseStateText(st) {
    const x = String(st || "").toLowerCase();
    if (!x) return "-";
    return x.charAt(0).toUpperCase() + x.slice(1);
  }

  // Which engines write the glass-box page: qwen4exp and mistral5 (flags bit 0, docs/console.md).
  function telemWritten(s) {
    const key = archInfo(s).key;
    return key === "qwen4exp" || key === "mistral5" || key === "unknown";
  }
  // Why the water column has no page right now: title, note, meta line, hover line and the one-line cursor row.
  function columnEmpty(s) {
    const a = activeModel(s), arch = archInfo(s);
    const label = a ? (a.label || a.name) : "";
    if (!a) return {
      title: "No model on the card",
      note: "Load a model from the Fleet view to see its water column.",
      meta: "No model on the card.",
      read: "Nothing to inspect until a model is loaded",
      cursor: "No model on the card",
    };
    if (!telemWritten(s)) return {
      title: "This engine writes no telemetry page",
      note: `${label} runs the ${arch.family} engine. Only the qwen4exp and mistral5 engines write the glass-box page, so the water column and its live figures stay dashes.`,
      meta: `No telemetry page from the ${arch.family} engine; the water column stays dashes.`,
      read: "This engine exports no page to inspect",
      cursor: "Not exported by this engine",
    };
    if (a.state === "failed") return {
      title: `${label} failed to start`,
      note: "Its engine is not running, so it writes no telemetry page. Open its log from the Fleet card for the error.",
      meta: `${label} failed to start; no telemetry page.`,
      read: "Nothing to inspect while the engine is not running",
      cursor: "Engine failed; no cursor",
    };
    if (["starting", "loading", "stopping"].includes(a.state)) return {
      title: `Waiting for ${label} to load`,
      note: "The engine writes its telemetry page when the model is ready and a page watches.",
      meta: `${label} is ${a.state}; the engine page appears when it is ready.`,
      read: "Nothing to inspect until the model is loaded",
      cursor: "Waiting for the model to load",
    };
    const port = a.port != null ? a.port : "PORT";
    return {
      title: "Waiting for the engine telemetry page",
      note: `Keep this page open while a model serves. The engine writes one page per port only while someone watches. If ${label} is ready and this stays, the engine at port ${port} is not writing /dev/shm/halo-telem-${port}.`,
      meta: "No telemetry page yet. The engine writes one page per port only while a page watches.",
      read: "Nothing to inspect until the engine page appears",
      cursor: "Waiting for the engine telemetry page",
    };
  }

  // ------------------------------------------------------------------------------------------------ architecture
  function archInfo(s) {
    const m = activeModel(s), h = D.telem ? D.telem.header : null, sp = (m && m.specs) || {};
    const text = [m && m.label, m && m.name, sp.params, sp.arch, m && m.args].join(" ").toLowerCase();
    let key = "unknown";
    if (/nemochonk|mistral|nano-95|95b/.test(text)) key = "mistral5";
    else if (/qwen3\.8-27b|qwen35|27b-dense/.test(text) || (sp.arch === "dense" && !/qwen4|a3b|qwen4exp/.test(text))) key = "qwen35";
    else if (/qwen4|flash-next|qfn|a3b|35b|qwen4exp/.test(text) || (h && h.qsa_interval > 0)) key = "qwen4exp";
    if (key === "qwen4exp") {
      const nL = (h && h.n_layers) || (/35b|a3b/.test(text) ? 40 : 48);
      const interval = (h && h.qsa_interval) || 4;
      const kinds = Array.from({ length: nL }, (_, l) => (interval > 0 && l % interval === interval - 1) ? "QSA" : "GDN");
      const qsa = kinds.filter((k) => k === "QSA").length;
      return { key, family: "Qwen4 sparse (qwen4exp)", nL, kinds, qsa, ple: 1,
        shortNote: `GDN and QSA every ${interval}, PLE at layer 1`,
        note: `Gated DeltaNet layers with Qwen Sparse Attention every ${interval} layers (${qsa} QSA layers); PLE add at layer 1 (0-based); MoE routed experts per token from the export` };
    }
    if (key === "qwen35") {
      const nL = (h && h.n_layers) || 64;
      const kinds = Array.from({ length: nL }, (_, l) => (l % 4 === 3) ? "ATTN" : "GDN");
      const attn = kinds.filter((k) => k === "ATTN").length;
      return { key, family: "Qwen3.8 dense (qwen35)", nL, kinds, attn,
        shortNote: "3 GDN to 1 gated attention, dense FFN",
        note: `${nL}-layer dense hybrid: three Gated DeltaNet layers to one gated attention layer (${nL - attn} GDN, ${attn} attention); dense SwiGLU FFN, no experts` };
    }
    if (key === "mistral5") {
      return { key, family: "Mistral 5 sparse (mistral5)", nL: 72, groups: [
        { name: "GDP mixer", n: 32, color: "--water-vram", note: "3 Householder steps" },
        { name: "sparse MQA", n: 8, color: "--water-foam", note: "DSA indexer, top 2,048" },
        { name: "latent shortcut MoE", n: 28, color: "--water-ram", note: "512 experts, top 10 plus 1 shared" },
        { name: "dense MLP", n: 4, color: "--water-ssd", note: "ReLU squared" },
      ], shortNote: "GDP, sparse-MQA, latent MoE, dense MLP; 3-stream residual",
        note: "Static counts from docs/models/mistral5.md: 72 sublayers, 32 Gated DeltaProduct mixers (3 Householder), 8 sparse-MQA with a 4-head DSA indexer, 28 shortcut latent MoE layers (clamped ReLU squared), 4 dense MLPs, 3-stream wide residual, NoPE; per-layer order is in the pack" };
    }
    return { key: "unknown", family: "No model on the card", nL: 0, kinds: [], note: "Load a model to select its architecture schematic" };
  }

  // ------------------------------------------------------------------------------------------------ A: VMM arena ribbon
  // Band order fixed: outside, squat, head, tail, loan, residual, free, guard. Returns cumulative fractions.
  function ribbonTarget(s) {
    const h = D.telem && D.telem.header, lr = lastLive(s), e = eng(s);
    const holders = (s && s.holders) || [];
    const squat = holders.filter((x) => !x.ours).reduce((a, x) => a + (Number(x.mib) || 0), 0) * 2 ** 20;
    let total = 0, raw = null, fallback = false, nums = null;
    if (h && h.vram_total > 0) {
      total = h.vram_total;
      const used = Math.max(0, Math.min(total, h.vram_used || 0));
      const mapped = Math.max(0, Math.min(used, h.arena_mapped || 0));
      const head = Math.max(0, Math.min(mapped, h.arena_head || 0));
      const elastic = Math.max(0, Math.min(mapped - head, h.arena_elastic != null ? h.arena_elastic : (mapped - head)));
      const tailAll = Math.max(0, Math.min(elastic, h.arena_tail || 0));
      const loan = Math.max(0, Math.min(tailAll, h.loaned || 0));
      const tail = Math.max(0, tailAll - loan);
      const residual = Math.max(0, elastic - tailAll);
      const guard = Math.max(0, Math.min(total, h.guard_reserve || 0));
      const outside = Math.max(0, used - mapped - squat);
      const free = Math.max(0, total - used - guard);
      raw = [outside, squat, head, tail, loan, residual, free, guard];
      nums = {
        mapped, head, elastic, tail: tailAll, loan, residual, guard, outside, free, squat,
        used, total, pinned: h.ram_pinned, spill: h.ssd_spill_bytes, spillExperts: h.ssd_spill_experts,
        kvCells: h.kv_cells, kvCeil: h.kv_ceiling > 0 ? h.kv_ceiling : null, slotsLive: h.slots_live, slotsFull: h.slots_full,
      };
      fallback = false;
    } else if (lr.vram_total > 0) {
      total = lr.vram_total;
      const used = lr.vram_used || 0;
      const exp = (e.expert_cache_mib || 0) * 2 ** 20;
      const rest = Math.max(0, used - exp - squat);
      raw = [rest, squat, exp, 0, 0, 0, Math.max(0, total - used), 0];
      nums = { used, total, squat, exp };
      fallback = true;
    }
    return { total, raw, nums, fallback };
  }

  function renderRibbon(s) {
    const legend = $("deck-ribbon-legend"), note = $("deck-ribbon-note");
    const rt = ribbonTarget(s);
    D.target.ribbon = rt;
    let cuts = null;
    if (rt.raw && rt.total > 0) {
      cuts = [];
      let x = 0;
      for (const b of rt.raw) { x += Math.max(0, b) / rt.total; cuts.push(Math.max(0, Math.min(1, x))); }
      if (cuts.length) cuts[cuts.length - 1] = 1;
    }
    E.retarget(A.ribbon, cuts, DUR);
    const c = paintColors();
    const names = rt.fallback ? RIBBON_FALLBACK : RIBBON_NAMES;
    const cols = [c.static, c.squat, c.head, c.tail, c.loan, c.head, c.free, c.guard];
    if (legend) {
      const items = names.map((nm, i) => nm ? `<span><i style="--c:${cols[i]}"></i>${esc(nm)}</span>` : "").join("");
      const unknown = rt.fallback
        ? ["Static trunk", "Head slabs", "Elastic zone", "Verify scratch"]
        : ["Static trunk", "Verify scratch"];
      const html = items + unknown.map((x) => `<span class="na">${esc(x)}: not exported</span>`).join("");
      if (legend.dataset.html !== html) { legend.dataset.html = html; legend.innerHTML = html; }
    }
    if (note) {
      let html;
      if (rt.nums && !rt.fallback) {
        const m5 = isM5(h);
        TN.set("rb.mapped", rt.nums.mapped);
        TN.set("rb.pinned", rt.nums.pinned);
        TN.set("rb.spill", rt.nums.spill);
        TN.set("rb.kvCells", rt.nums.kvCells);
        TN.set("rb.kvCeil", rt.nums.kvCeil);
        html = m5
          ? `Byte-exact from the telemetry page: ${TS("rb.mapped", "gib")} mapped of ${TS("rb.used", "gib")} used, ${TS("rb.slotsLive", "int")} of ${TS("rb.slotsFull", "int")} slots, ${n0(h.slots_inflight)} in flight, pinned RAM ${TS("rb.pinned", "gib")}. Static trunk, verify scratch, prompt loan, KV cells and SSD spill are not available from mistral5.`
          : `Byte-exact from the telemetry page: ${TS("rb.mapped", "gib")} mapped of ${TS("rb.used", "gib")} used, ${TS("rb.slotsLive", "int")} of ${TS("rb.slotsFull", "int")} slots, pinned RAM ${TS("rb.pinned", "gib")}, SSD spill ${TS("rb.spill", "gib")}. Static trunk, verify scratch, KV and spill bytes are not exported; KV cells ${TS("rb.kvCells", "int")} of ${TS("rb.kvCeil", "int")} ceiling.`;
        TN.set("rb.used", rt.nums.total);
        TN.set("rb.slotsLive", rt.nums.slotsLive);
        TN.set("rb.slotsFull", rt.nums.slotsFull);
      } else if (rt.raw) {
        html = telemWritten(s)
          ? "Engine page absent. NVML VRAM and the expert cache only; head slabs, elastic zone, prompt loan, guard and KV cells show dashes."
          : "This engine writes no telemetry page. NVML VRAM and the expert cache only; head slabs, elastic zone, prompt loan, guard and KV cells show dashes.";
      } else {
        html = "No card reading and no engine page yet.";
      }
      if (note.dataset.html !== html) { note.dataset.html = html; note.innerHTML = html; }
    }
    D.dirty.ribbon = true;
  }

  function paintRibbon() {
    const canvas = $("deck-ribbon-canvas");
    if (!canvas) return;
    const c = paintColors(), cuts = A.ribbon.value, rt = D.target.ribbon;
    const cw = Math.max(320, Math.min(1600, Math.round(canvas.parentElement?.clientWidth || 1280)));
    if (!cuts || !rt || !(rt.total > 0)) {
      HC.ribbon(canvas, { width: cw, height: 72, barH: 40, segments: [], markers: [], background: c.well });
      return;
    }
    const names = rt.fallback ? RIBBON_FALLBACK : RIBBON_NAMES;
    const cols = [c.static, c.squat, c.head, c.tail, c.loan, c.head, c.free, c.guard];
    const segs = [];
    let prev = 0;
    for (let i = 0; i < 8 && i < cuts.length; i++) {
      const a = prev, b = cuts[i];
      prev = b;
      if (b - a <= 0.00002) continue;
      const bytes = (b - a) * rt.total;
      const sub = i === 1 || i === 7 ? mib(bytes) : gib(bytes);
      segs.push({ a, b, color: cols[i], hatch: RIBBON_HATCH[i], label: names[i], sub });
    }
    const markers = [];
    const gi = 2 ** 30 / rt.total;
    for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: c.rule, y0: 0.7, y1: 1 });
    HC.ribbon(canvas, { width: cw, height: 72, barH: 40, segments: segs, markers, background: c.well });
  }

  // ------------------------------------------------------------------------------------------------ B: the Halocline column
  function renderColumn(s) {
    const stage = $("wc-stage"), empty = $("wc-empty"), read = $("wc-read"), meta = $("wc-meta"), stats = $("wc-stats"), cursor = $("wc-cursor");
    if (!stage) return;
    const t = D.telem, h = t && t.header;
    if (!t || !h) {
      D.wcSeq = null;
      D.target.column = null;
      E.retarget(A.quota, null);
      E.retarget(A.priorCounts, null);
      wcAnim.snap();
      D.sparks.length = 0;
      stage.classList.add("is-empty");
      const why = columnEmpty(s);
      const emptyTitle = $("wc-empty-title"), emptyNote = $("wc-empty-note");
      if (emptyTitle) emptyTitle.textContent = why.title;
      if (emptyNote) emptyNote.textContent = why.note;
      if (empty) empty.hidden = false;
      if (stats) { stats.innerHTML = ""; stats.dataset.html = ""; }
      if (meta) meta.textContent = why.meta;
      if (read) { read.textContent = why.read; read.dataset.tier = ""; }
      if (cursor) cursor.classList.remove("on");
      D.dirty.column = true;
      return;
    }
    stage.classList.remove("is-empty");
    if (empty) empty.hidden = true;
    const n = t.nLayers * t.nExperts;
    const now = E.now();
    const seqChanged = D.wcSeq !== h.seq;
    const lensChanged = D.wcLens !== D.lens;
    if (seqChanged || lensChanged) {
      if (D.wcLen !== n || !D.wcFrom || !D.wcOut) {
        D.wcFrom = new Uint8Array(n * 3);
        D.wcOut = new Uint8Array(n * 3);
        D.wcLen = n;
        wcAnim.snap();
      } else if (D.wcSeq === null) {
        wcAnim.snap();
      } else if (E.reduced) {
        wcAnim.snap();
      } else {
        const tmp = D.wcFrom; D.wcFrom = D.wcOut; D.wcOut = tmp;   // start from the displayed frame
        wcAnim.start(now);
        E.kick();
      }
      D.wcSeq = h.seq;
      D.wcLens = D.lens;
      if (lensChanged || D.orderCells !== t.cells || D.orderLens !== D.lens) {
        D.order = D.lens === "strat" ? HC.waterOrder(t.cells, t.nLayers, t.nExperts) : null;
        D.orderCells = t.cells;
        D.orderLens = D.lens;
      }
    }
    const quota = Array.from(t.vramPerLayer, (v) => Number(v) || 0);
    const priorCounts = new Array(t.nLayers).fill(0);
    if (t.prior && t.prior.length) {
      for (let l = 0; l < t.nLayers; l++) {
        let cc = 0;
        for (let e = 0; e < t.nExperts; e++) { const i = l * t.nExperts + e; if ((t.prior[i >> 3] >> (i & 7)) & 1) cc++; }
        priorCounts[l] = cc;
      }
    }
    E.retarget(A.quota, quota, DUR);
    E.retarget(A.priorCounts, priorCounts, DUR);
    // xq swap pulses, spawned from the real in-flight counter on each new frame
    if (seqChanged && h.xq_now > 0) {
      if (E.reduced) {
        D.sparks.length = 0;
        const m = Math.min(14, h.xq_now | 0);
        for (let i = 0; i < m; i++) {
          const seed = (h.seq || 0) * 31 + i * 17 + (D.sparkSeq++);
          D.sparks.push({ layer: (seed * 7) % t.nLayers + ((i % 3) - 1) * 0.4, dx: ((seed % 7) - 3) * 0.8, dy: ((seed % 5) - 2) * 1.2, alpha: 0.85 });
        }
      } else {
        const m = Math.min(8, h.xq_now | 0);
        if (D.sparks.length > 56) D.sparks.splice(0, D.sparks.length - 56);
        for (let i = 0; i < m; i++) {
          const seed = (h.seq || 0) * 31 + i * 17 + (D.sparkSeq++);
          const baseDx = ((seed % 7) - 3) * 0.8;
          const dy0 = ((seed % 5) - 2) * 1.2;
          D.sparks.push({
            layer: (seed * 7) % t.nLayers + ((i % 3) - 1) * 0.4, baseDx, dx: baseDx, dy0, dy: dy0,
            rise: -9 - (seed % 6), drift: (seed % 2 ? 3.5 : -3.5), age: 0,
            life: 760 + (seed % 3) * 140, alpha: 0,
          });
        }
        if (D.sparks.length && !E.reduced) E.kick();
      }
    }
    // stats targets
    const k = sumTiers(t), total = n || 1;
    TN.set("wc.resPct", k.resident / total);
    TN.set("wc.resCount", k.resident);
    TN.set("wc.totalCells", n);
    TN.set("wc.prior", k.prior);
    TN.set("wc.adapted", k.adapted);
    TN.set("wc.pinned", k.pinned);
    TN.set("wc.spill", k.spill);
    TN.set("wc.ssdBytes", h.ssd_spill_bytes);
    TN.set("wc.loan", h.loaned);
    TN.set("wc.kvCells", h.kv_cells);
    TN.set("wc.kvCeil", h.kv_ceiling);
    TN.set("wc.xqNow", h.xq_now);
    TN.set("wc.xqSwapped", h.xq_swapped);
    TN.set("wc.nRouted", h.n_routed);
    TN.set("wc.inflight", h.slots_inflight || 0);
    if (stats) {
      const m5 = isM5(h);
      const policy = ["measured", "dense fixed", "sparse fixed"][h.draft_policy] || "-";
      const rows = [
        ["Resident in VRAM", TS("wc.resPct", "pct"), `${TS("wc.resCount", "int")} of ${TS("wc.totalCells", "int")}`],
        ["Prior and adapted", `${TS("wc.prior", "int")} / ${TS("wc.adapted", "int")}`, "prior / adapted experts"],
        ["Pinned DDR5 zone", TS("wc.pinned", "int"), "experts in host RAM"],
      ];
      if (m5) {
        rows.push(["In flight slots", TS("wc.inflight", "int"), "expert copies pending"]);
        rows.push(["MTP layer", h.mtp_layer !== 0xffff && h.mtp_layer != null ? `Layer ${h.mtp_layer}` : "not available", "last expert layer"]);
      } else {
        rows.push(["SSD spill floor", TS("wc.spill", "int"), `${TS("wc.ssdBytes", "gib")} exported`]);
      }
      rows.push(["Prompt loan", m5 ? "not available" : TS("wc.loan", "gib"), m5 ? "no loan tier in mistral5" : "arena bytes on loan"]);
      rows.push(["KV cells", m5 ? "not available" : TS("wc.kvCells", "int"), m5 ? "not exported by mistral5" : (h.kv_ceiling ? `of ${TS("wc.kvCeil", "int")} ceiling` : "no ceiling exported")]);
      rows.push(["Draft window", m5 ? "not available" : (h.spec_S ? `S ${h.spec_S}` : "-"), m5 ? "not exported by mistral5" : (h.spec_S ? `MTP ${h.spec_S_mtp || "-"}, ${policy}` : "not exported")]);
      if (!m5) rows.push(["xq swap rate", `${TS("wc.swapRate", "n1")} /s`, `in flight ${TS("wc.xqNow", "int")}, total ${TS("wc.xqSwapped", "int")}`]);
      const html = rows.map(([label, val, sub]) => `<div class="wc-stat"><span>${esc(label)}</span><b>${val}</b><span>${sub}</span></div>`).join("");
      if (stats.dataset.html !== html) { stats.dataset.html = html; stats.innerHTML = html; }
    }
    const sr = swapInfo(h);
    TN.set("wc.swapRate", sr.rate);
    D.target.column = { t, h };
    D.dirty.column = true;
  }

  function swapInfo(h) {
    const sw = h ? h.xq_swapped : null;
    if (h == null || sw == null) return { rate: null, total: null };
    const now = Date.now() / 1000;
    if (!D.swap || sw < D.swap.swapped) D.swap = { t: now, swapped: sw, rate: null };
    else if (now - D.swap.t >= 0.2) D.swap = { t: now, swapped: sw, rate: Math.max(0, (sw - D.swap.swapped) / (now - D.swap.t)) };
    return { rate: D.swap.rate, total: sw };
  }

  function paintColumn() {
    const stage = $("wc-stage"), wrap = $("wc-img"), overlay = $("wc-overlay"), meta = $("wc-meta");
    const h = D.target.column && D.target.column.h, t = D.target.column && D.target.column.t;
    if (!stage || !wrap || !overlay || !t) return;
    const lensName = D.lens === "strat" ? "water column" : D.lens === "canon" ? "canonical id" : "prior drift";
    if (meta) {
      const m5 = isM5(h);
      const txt = m5
        ? `${t.nLayers} layers, ${t.nExperts} experts, ${TN.text("wc.nRouted", "int")} routed per token, lens ${lensName}. In flight slots ${TN.text("wc.inflight", "int")}, MTP ${h.mtp_layer !== 0xffff && h.mtp_layer != null ? "layer " + h.mtp_layer : "not available"}, pinned RAM ${h.ram_pinned || 0}.`
        : `${t.nLayers} layers, ${t.nExperts} experts, ${TN.text("wc.nRouted", "int")} routed per token, lens ${lensName}. Swap rate ${TN.text("wc.swapRate", "n1")} /s, in flight ${TN.text("wc.xqNow", "int")}, swapped ${TN.text("wc.xqSwapped", "int")}, noplace ${n0(h.xq_noplace)}${h.xq_saturated ? ", saturated" : ""}.`;
      if (meta.textContent !== txt) meta.textContent = txt;
    }
    const sparks = E.reduced && D.sparks.length ? D.sparks : (D.sparks.length ? D.sparks : null);
    HC.waterColumn(wrap, overlay, {
      cells: t.cells, prior: t.prior, nLayers: t.nLayers, nExperts: t.nExperts,
      lens: D.lens, vramPerLayer: t.vramPerLayer, quota: A.quota.value || t.vramPerLayer,
      priorCounts: A.priorCounts.value || undefined,
      blendP: E.reduced ? 1 : wcAnim.p,
      fromRGB: D.wcFrom, outRGB: D.wcOut, order: D.order,
      sparks: sparks && D.sparks.length ? D.sparks : null,
      counts: { res: TN.value("wc.resCount") || 0, pin: TN.value("wc.pinned") || 0 },
      loaned: isM5(h) ? 0 : (h.loaned || 0),
      inflight: new Set((h.inflight_cell || []).map(Number)),
    });
  }

  function hoverColumn(ev) {
    const t = D.telem, stage = $("wc-stage"), read = $("wc-read"), cursor = $("wc-cursor");
    if (!t || !stage || !read) return;
    const r = stage.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const px0 = 44, px1 = r.width - 12, py0 = 8, py1 = r.height - 20;
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    if (x < px0 || x > px1 || y < py0 || y > py1) { leaveColumn(); return; }
    const l = Math.max(0, Math.min(t.nLayers - 1, Math.floor((x - px0) / (px1 - px0) * t.nLayers)));
    const row = Math.max(0, Math.min(t.nExperts - 1, Math.floor((y - py0) / (py1 - py0) * t.nExperts)));
    const e = (D.lens === "strat" && D.order) ? D.order[l * t.nExperts + row] : row;
    const i = l * t.nExperts + e;
    const cell = t.cells[i] || 0, tier = cell >> 6, heat = cell & 63;
    const priorBit = t.prior && ((t.prior[i >> 3] >> (i & 7)) & 1) === 1;
    const m5 = isM5(t.header);
    const tierName = m5 ? TIER_M5[tier] : TIER[tier];
    const inflight = (t.header.inflight_cell || []).map(Number).includes(i);
    const mtpTag = m5 && t.header.mtp_layer === l ? "<span>MTP layer</span>" : "";
    const flightTag = inflight ? "<span>In flight</span>" : "";
    read.innerHTML = `<span>Layer ${l}</span><span>Expert ${e}</span>${mtpTag}${flightTag}<span class="tier"><i class="sw" style="--c:var(${TIER_VAR[tier]})"></i>${tierName}</span><span>Heat ${heat} of 63</span><span>Prior ${priorBit ? "yes" : "no"}</span>`;
    if (cursor) { cursor.classList.add("on"); cursor.style.transform = `translateX(${Math.round(x)}px)`; }
  }
  function leaveColumn() {
    const read = $("wc-read"), cursor = $("wc-cursor");
    if (read) read.textContent = "Hover a cell to inspect it";
    if (cursor) cursor.classList.remove("on");
  }

  // ------------------------------------------------------------------------------------------------ C: spine + progress
  function renderSpine(s) {
    const info = $("spine-info"), noteEl = $("spine-note");
    const c = paintColors(), h = D.telem && D.telem.header, arch = archInfo(s), e = eng(s);
    if (noteEl) noteEl.textContent = arch.note;
    D.target.spine = { arch, h };
    const cur = (h && h.stage_detail != null && h.stage_detail >= 0 && h.stage_detail < arch.nL) ? Number(h.stage_detail) : null;
    E.retarget(A.cursor, cur, DUR);
    if (info) {
      let rows;
      if (h) {
        TN.set("sp.layers", h.n_layers);
        TN.set("sp.experts", h.n_experts);
        TN.set("sp.routed", h.n_routed);
        TN.set("sp.detail", h.stage_detail >= 0 ? h.stage_detail : null);
        TN.set("sp.chunk", h.stage_chunk >= 0 ? h.stage_chunk : null);
        TN.set("sp.beats", h.stage_beats);
        TN.set("sp.ticks", h.stage_ticks);
        TN.set("sp.age", h.stage_age_ms >= 0 ? h.stage_age_ms / 1000 : null);
        rows = [
          ["Architecture", esc(arch.family)],
          ["Layers, experts", `${TS("sp.layers", "int")}, ${TS("sp.experts", "int")} experts`],
          ["Routed per token", TS("sp.routed", "int")],
          ["Stage", h.stage ? esc(h.stage) : "-"],
          ["Detail layer", h.stage_detail >= 0 ? TS("sp.detail", "int") : "-"],
          ["Prompt chunk", h.stage_chunk >= 0 ? ["token ", TS("sp.chunk", "int")] : "-"],
          ["Beats, ticks", `${TS("sp.beats", "int")}, ${TS("sp.ticks", "int")}`],
          ["Stage age", h.stage_age_ms >= 0 ? TS("sp.age", "secs") : "-"],
        ];
      } else {
        rows = [
          ["Architecture", esc(arch.family)],
          ["Live cursor", esc(columnEmpty(s).cursor)],
          ["On card", s.active ? `${(activeModel(s) || {}).state || "-"}${e.expert_slots != null ? ", " + n0(e.expert_slots) + " expert slots" : ""}` : "No model on the card"],
          ["QSA bypass, k_mid_ada, PLE depth", "Not exported"],
        ];
      }
      const html = `<dl class="deck-kv">${rows.map(([k, v]) => {
        const val = Array.isArray(v) ? v.join("") : v;
        const isDash = val === "-";
        return `<dt>${esc(k)}</dt><dd class="${isDash ? "dash" : ""}">${isDash ? "-" : val}</dd>`;
      }).join("")}</dl>`;
      if (info.dataset.html !== html) { info.dataset.html = html; info.innerHTML = html; }
    }
    D.dirty.spine = true;
  }

  function paintSpine() {
    const canvas = $("spine-canvas");
    const sp = D.target.spine;
    if (!canvas || !sp) return;
    const c = paintColors(), arch = sp.arch, h = sp.h;
    const ctx = canvas.getContext("2d");
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(280, Math.round(canvas.parentElement?.clientWidth || 560));
    const ht = 112;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(ht * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(ht * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, ht);
    const pad = 12;
    if (arch.kinds && arch.kinds.length) {
      const nL = arch.kinds.length;
      const top = 20, bh = 44, bw = (w - pad * 2) / nL;
      const cval = A.cursor.value == null ? null : Math.max(0, Math.min(nL - 1, A.cursor.value));
      for (let l = 0; l < nL; l++) {
        const qsa = arch.kinds[l] !== "GDN";
        const x = Math.round(pad + l * bw) + 1, bwid = Math.max(2, Math.round(bw - 2));
        ctx.fillStyle = cval != null && Math.round(cval) === l ? c.warn : qsa ? c.accent : c.raised;
        ctx.beginPath(); ctx.roundRect(x, top, bwid, bh, 2); ctx.fill();
      }
      if (arch.ple != null && arch.ple < nL) {
        const px = Math.round(pad + arch.ple * bw) + 1;
        ctx.fillStyle = c.loan; ctx.fillRect(px, top - 5, Math.max(3, Math.round(bw) - 2), 3);
      }
      if (cval != null) {
        const cx = Math.round(pad + ((cval + 0.5) / nL) * (w - pad * 2)) + 0.5;
        ctx.strokeStyle = c.warn; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(cx, top - 3); ctx.lineTo(cx, top + bh + 3); ctx.stroke();
      }
      ctx.fillStyle = c.fg2; ctx.font = '11px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "middle";
      ctx.textAlign = "left"; ctx.fillText("0", pad, top + bh + 14);
      ctx.textAlign = "right"; ctx.fillText(String(nL - 1), w - pad, top + bh + 14);
      ctx.textAlign = "left"; ctx.fillStyle = c.fg3;
      ctx.fillText(arch.shortNote || arch.family, pad, 9);
      if (cval != null) { ctx.textAlign = "right"; ctx.fillStyle = c.warn; ctx.fillText(`Layer ${Math.round(cval)}`, w - pad, 9); ctx.textAlign = "left"; }
    } else if (arch.groups) {
      const total = arch.groups.reduce((a, g) => a + g.n, 0) || 1;
      let x = pad;
      const tw = w - pad * 2, top = 22, bh = 40;
      for (const g of arch.groups) {
        const gw = Math.max(2, tw * g.n / total);
        ctx.fillStyle = css(g.color);
        ctx.beginPath(); ctx.roundRect(Math.round(x) + 1, top, Math.max(2, Math.round(gw) - 2), bh, 2); ctx.fill();
        const label = `${g.name} ${g.n}`;
        ctx.font = '11px "Geist Mono", ui-monospace, monospace';
        if (gw > ctx.measureText(label).width + 12) {
          ctx.fillStyle = c.well; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(label, x + gw / 2, top + bh / 2);
        }
        x += gw;
      }
      ctx.fillStyle = c.fg3; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.font = '11px "Geist Mono", ui-monospace, monospace';
      ctx.fillText("Static sublayer mix, 72 sublayers", pad, 9);
      ctx.fillText(arch.groups.map((g) => `${g.name} ${g.n}`).join(", "), pad, top + bh + 16);
    } else {
      ctx.fillStyle = c.fg3; ctx.font = '12px "Geist", sans-serif'; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("The layer schematic appears with a model on the card", w / 2, ht / 2);
      ctx.textAlign = "left";
    }
    void h;
  }

  // ------------------------------------------------------------------------------------------------ D: verify funnel
  function renderFunnel(s) {
    const canvas = $("funnel-canvas"), info = $("funnel-info");
    if (!canvas || !info) return;
    const h = D.telem && D.telem.header, e = eng(s);
    const m5 = isM5(h);
    const list = reqs(s);
    const S = (h && h.spec_S) || e.spec || 0;
    const Smtp = (h && h.spec_S_mtp) || e.mtp_max || S;
    const policy = m5 ? "not available" : (h ? ["measured", "dense fixed", "sparse fixed"][h.draft_policy] || "-" : "-");
    const drafter = e.drafter || (e.spec ? "MTP" : "-");
    const costs = (h && h.draft_cost_us) || [];
    const costsTarget = !m5 && costs.length ? costs.map((v) => Number(v) || 0) : null;
    E.retarget(A.costs, costsTarget, DUR);
    const rows = list.filter((q) => q.drafts_offered > 0).slice(-12);
    let bins = null;
    if (rows.length) {
      bins = [0, 0, 0, 0, 0];
      for (const q of rows) { const f = Math.max(0, Math.min(1, q.drafts_accepted / q.drafts_offered)); bins[Math.min(4, Math.floor(f * 5))]++; }
    }
    E.retarget(A.hist, bins, DUR);
    const costNow = !m5 && costs.length > Math.min(S || 8, 16) ? (costs[Math.min(S || 8, 16)] || 0) / 1000 : null;
    const lr = lastLive(s);
    const rAcc = list.slice().reverse().find((q) => q.drafts_offered > 0) || null;
    const draftLen = slots(s).some((x) => x.draft_len != null) ? Math.max(...slots(s).map((x) => x.draft_len || 0)) : null;
    TN.set("fn.costAtS", costNow != null && costNow > 0 ? costNow : null);   // ms
    TN.set("fn.pcie", lr.pcie_rx != null ? lr.pcie_rx : null);
    TN.set("fn.draftLen", draftLen);
    if (rAcc) {
      TN.set("fn.accAcc", rAcc.drafts_accepted);
      TN.set("fn.accOff", rAcc.drafts_offered);
      TN.set("fn.accPct", rAcc.drafts_accepted / rAcc.drafts_offered);
    } else {
      TN.set("fn.accAcc", null); TN.set("fn.accOff", null); TN.set("fn.accPct", null);
    }
    const rowsInfo = [
      ["Drafts last request", rAcc ? `${TS("fn.accAcc", "int")} of ${TS("fn.accOff", "int")} kept, ${TS("fn.accPct", "pct")}` : "-"],
      ["Draft length, slots", draftLen != null ? TS("fn.draftLen", "n1") : "-"],
      ["Drafter, policy", `${esc(drafter || "-")}, ${esc(policy)}`],
      ["Suffix draft", m5 ? "not available" : (h ? `${n0(h.suffix_draft)} tokens, hits -` : "-")],
      ["Window cost at S", costNow != null && costNow > 0 ? TS("fn.costAtS", "ms") : "-"],
      ["PCIe host to card", lr.pcie_rx != null ? TS("fn.pcie", "mbps") : "-"],
      ["Not exported", "Per-position survival, per-window acceptance histogram, bytes per window"],
    ];
    const html = `<dl class="deck-kv">${rowsInfo.map(([k, v]) => {
      const isDash = v === "-";
      return `<dt>${esc(k)}</dt><dd class="${isDash || k === "Not exported" ? "dash" : ""}">${isDash ? "-" : v}</dd>`;
    }).join("")}</dl>`;
    if (info.dataset.html !== html) { info.dataset.html = html; info.innerHTML = html; }
    D.target.funnel = { S, Smtp, rows: rows.length };
    D.dirty.funnel = true;
  }

  function paintFunnel() {
    const canvas = $("funnel-canvas");
    const fn = D.target.funnel;
    if (!canvas || !fn) return;
    const c = paintColors();
    const S = fn.S, Smtp = fn.Smtp;
    const ctx = canvas.getContext("2d");
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(280, Math.round(canvas.parentElement?.clientWidth || 380));
    const ht = 168;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(ht * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(ht * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, ht);
    const pad = 12, half = (w - pad * 3) / 2;
    const lx = pad, rx = pad * 2 + half;
    ctx.font = '11px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "top";
    ctx.fillStyle = c.fg2; ctx.fillText(`Verify S ${S || "-"}, MTP window ${Smtp || "-"}`, lx, 4);
    const n = Math.max(1, Math.min(S || 8, 8));
    const bw = (half - 4) / n;
    for (let i = 0; i < n; i++) {
      const x = lx + i * bw + 2, y = 24, bh = 50;
      ctx.strokeStyle = c.rule; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(x + 0.5, y + 0.5, Math.max(2, bw - 5), bh, 2); ctx.stroke();
      ctx.fillStyle = c.fg3; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("-", x + (bw - 5) / 2, y + bh / 2);
      ctx.textBaseline = "top"; ctx.fillText(`p${i + 1}`, x + (bw - 5) / 2, y + bh + 5);
    }
    ctx.textAlign = "left"; ctx.fillStyle = c.fg3; ctx.textBaseline = "top";
    ctx.fillText("Per-position survival not exported", lx, 96);
    // window cost bars (tweened array)
    ctx.fillStyle = c.fg2; ctx.fillText("Window cost, measured policy", rx, 4);
    const costs = A.costs.value || [];
    let maxUs = 0;
    for (let t = 1; t <= Math.min(16, costs.length - 1); t++) if (costs[t] > maxUs) maxUs = costs[t];
    const nw = Math.max(1, Math.min(16, S || 8));
    const cw = half / nw;
    for (let t = 1; t <= nw; t++) {
      const us = costs[t] || 0;
      const x = rx + (t - 1) * cw + 2, bh = maxUs > 0 ? Math.max(2, Math.round((us / maxUs) * 46)) : 0;
      if (us > 0) {
        ctx.fillStyle = c.accent;
        ctx.beginPath(); ctx.roundRect(x, 80 - bh, Math.max(2, cw - 6), bh, [2, 2, 0, 0]); ctx.fill();
      } else {
        ctx.fillStyle = c.rule; ctx.fillRect(x, 79, Math.max(2, cw - 6), 1);
      }
      ctx.fillStyle = c.fg3; ctx.textAlign = "left"; ctx.fillText(`t${t}`, x, 86);
    }
    // acceptance histogram (tweened bin counts)
    const bins = A.hist.value;
    ctx.fillStyle = c.fg2; ctx.textBaseline = "top"; ctx.textAlign = "left";
    ctx.fillText(fn.rows ? `Acceptance rate, last ${fn.rows} requests` : "Acceptance rate", pad, 116);
    if (bins) {
      const base = 160, hmax = 26, bw2 = (w - pad * 2) / 5;
      let mx = 1;
      for (const b of bins) if (b > mx) mx = b;
      for (let i = 0; i < 5; i++) {
        const x = pad + i * bw2 + 2, bh = bins[i] > 0.02 ? Math.max(2, Math.round((bins[i] / mx) * hmax)) : 0;
        if (bh) { ctx.fillStyle = c.accent; ctx.beginPath(); ctx.roundRect(x, base - bh, Math.min(24, bw2 - 10), bh, [2, 2, 0, 0]); ctx.fill(); }
        ctx.fillStyle = c.fg3; ctx.font = '10px "Geist Mono", ui-monospace, monospace';
        ctx.fillText(`${i * 20}-${(i + 1) * 20}%`, x, base + 2);
      }
    } else {
      ctx.fillStyle = c.fg3; ctx.textBaseline = "top";
      ctx.fillText("No draft acceptance rows yet", pad, 132);
    }
  }

  // ------------------------------------------------------------------------------------------------ D2: roofline
  function renderRoofline(s) {
    const el = $("roofline");
    if (!el) return;
    const lr = lastLive(s), h = D.telem && D.telem.header, g = (s.static && s.static.gpus && s.static.gpus[0]) || null;
    const pciePeak = 31.5;
    const pcieMeas = lr.pcie_rx != null ? lr.pcie_rx / 1000 : null;
    E.retarget(A.pcie, pcieMeas, DUR);
    TN.set("rf.pcie", pcieMeas);
    TN.set("rf.decode", lr.tok_s);
    TN.set("rf.clock", lr.clock_sm);
    TN.set("rf.power", lr.gpu_power);
    TN.set("rf.temp", lr.gpu_temp);
    TN.set("rf.pinned", h ? h.ram_pinned : null);
    const html = `
      <div class="roof-row">
        <div class="roof-h"><span>GDDR6X</span><b class="num">1,008 GB/s</b></div>
        <div class="roof-bar na" role="img" aria-label="not exported"><i style="transform:scaleX(0)"></i></div>
        <div class="hint">achieved bandwidth not exported</div>
      </div>
      <div class="roof-row">
        <div class="roof-h"><span>PCIe 4.0 x16</span><b class="num">31.5 GB/s per direction</b></div>
        <div class="roof-bar" role="img" aria-label="measured PCIe rate"><i id="roof-pcie-fill" style="transform:scaleX(0)"></i></div>
        <div class="hint">${pcieMeas != null ? `${TS("rf.pcie", "gbs")} measured, host to card (NVML)` : "no NVML PCIe reading"}</div>
      </div>
      <div class="roof-row">
        <div class="roof-h"><span>DDR5 host</span><b class="num">25.0 GB/s reference</b></div>
        <div class="roof-bar na" role="img" aria-label="not exported"><i style="transform:scaleX(0)"></i></div>
        <div class="hint">achieved bandwidth not exported; pinned RAM ${TS("rf.pinned", "gib")}</div>
      </div>
      <dl class="deck-kv roof-kv">
        <dt>Operational intensity</dt><dd class="dash">- FLOPs per token not exported</dd>
        <dt>Decode rate</dt><dd>${lr.tok_s != null ? `${TS("rf.decode", "n1")} tok/s` : "-"}</dd>
        <dt>Card clock, power, temp</dt><dd>${lr.clock_sm != null ? TS("rf.clock", "mhz") : "-"}, ${lr.gpu_power != null ? TS("rf.power", "w") : "-"}, ${lr.gpu_temp != null ? TS("rf.temp", "c") : "-"}</dd>
        <dt>Card</dt><dd>${g ? esc(String(g.name).replace("NVIDIA GeForce ", "")) : "-"}</dd>
      </dl>`;
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
    D.target.roofline = { pciePeak };
    D.dirty.roofline = true;
  }

  function paintRoofline() {
    const el = $("roof-pcie-fill");
    if (!el) return;
    const v = A.pcie.value, peak = (D.target.roofline && D.target.roofline.pciePeak) || 31.5;
    const f = v == null ? 0 : Math.max(0, Math.min(1, v / peak));
    const tf = `scaleX(${f.toFixed(4)})`;
    if (el.style.transform !== tf) el.style.transform = tf;
  }

  // ------------------------------------------------------------------------------------------------ E: KV and conversation tree
  function slotChannel(id) {
    let ch = D.slotCh.get(id);
    if (!ch) { ch = E.channel(null); D.slotCh.set(id, ch); }
    return ch;
  }

  function renderKV(s) {
    const el = $("kv-tree");
    if (!el) return;
    const e = eng(s), m = (s && s.metrics) || {}, cv = m.conversation || {}, t = m.totals || {};
    const h = D.telem && D.telem.header;
    const sl = slots(s);
    const liveIds = new Set();
    const slotHtml = sl.map((x) => {
      const id = x.id;
      liveIds.add(id);
      const ratio = x.n_ctx ? Math.max(0, Math.min(1, (x.ctx_used || 0) / x.n_ctx)) : null;
      E.retarget(slotChannel(id), ratio, DUR);
      TN.set(`kv.slotUsed.${id}`, x.ctx_used);
      TN.set(`kv.slotN.${id}`, x.n_ctx);
      return `<div class="kv-slot"><div class="row"><span>Slot ${esc(id)}${id === 0 ? (x.is_processing ? " active" : " idle") : ""}</span><span>${esc(x.state || "-")}, ${TS(`kv.slotUsed.${id}`, "tok")} of ${TS(`kv.slotN.${id}`, "tok")}</span></div><div class="kv-bar" aria-hidden="true"><i data-slot-bar="${esc(id)}" style="transform:scaleX(0)"></i></div></div>`;
    }).join("");
    for (const id of [...D.slotCh.keys()]) if (!liveIds.has(id)) { E.retarget(D.slotCh.get(id), null, DUR); D.slotCh.delete(id); }
    const reuse = t.prompt ? t.reused / t.prompt : null;
    TN.set("kv.kvRes", e.kv_resident);
    TN.set("kv.kvCeil", e.elastic_kv_ceiling != null ? e.elastic_kv_ceiling : (h ? h.kv_ceiling : null));
    TN.set("kv.reusePct", reuse);
    TN.set("kv.reused", t.reused);
    TN.set("kv.prompt", t.prompt);
    TN.set("kv.parked", cv.parked);
    TN.set("kv.parkedBytes", cv.bytes);
    TN.set("kv.evictions", cv.evictions);
    TN.set("kv.restored", cv.restored);
    TN.set("kv.restoredMs", cv.restored_ms != null ? cv.restored_ms / 1000 : null);
    TN.set("kv.cacheMib", e.conversation_cache_mib);
    TN.set("kv.cacheSlots", e.conversation_cache_slots);
    TN.set("kv.pinnedRam", h ? h.ram_pinned : null);
    TN.set("kv.ssdBytes", h ? h.ssd_spill_bytes : null);
    TN.set("kv.ssdExperts", h ? h.ssd_spill_experts : null);
    const row = (label, valHtml) => `<div class="row"><span>${esc(label)}</span><span>${valHtml}</span></div>`;
    const m5 = isM5(h);
    const gpuRows = [
      slotHtml,
      row("KV cells", m5 ? "not available" : `${TS("kv.kvRes", "int")} resident, ${esc(dash(e.kv))}`),
      row("KV ceiling", m5 ? "not available" : (e.elastic_kv_ceiling != null || (h && h.kv_ceiling) ? `${TS("kv.kvCeil", "int")} cells` : "-")),
      row("Prompt reuse", reuse != null ? `${TS("kv.reusePct", "pct")}, ${TS("kv.reused", "tok")} of ${TS("kv.prompt", "tok")}` : "-"),
    ].join("");
    const parked = [
      row("Parked chats", cv.parked != null ? `${TS("kv.parked", "int")}, ${TS("kv.parkedBytes", "gib")}` : "-"),
      row("Evictions", cv.evictions != null ? TS("kv.evictions", "int") : "-"),
      row("Last restore", cv.restored != null ? `${TS("kv.restored", "tok")} tokens${cv.restored_ms != null ? ", " + TS("kv.restoredMs", "secs") : ""}` : "-"),
      row("Cache budget", e.conversation_cache_mib != null ? `${TS("kv.cacheMib", "n0")} MiB, ${e.conversation_cache_slots ?? "-"} slots` : "-"),
      row("Pinned RAM", h ? TS("kv.pinnedRam", "gib") : "-"),
    ].join("");
    const nvme = [
      row("Checkpoints", "Not exported"),
      row("SSD expert spill", h && !m5 ? `${TS("kv.ssdBytes", "gib")}, ${TS("kv.ssdExperts", "int")} experts` : "not available"),
      row("NVMe capacity, mmap", "Not exported"),
    ].join("");
    const html = `
      <div class="kv-tier"><h4>GPU slots</h4>${gpuRows}${sl.length ? "" : '<div class="hint">No slots reported</div>'}</div>
      <div class="kv-tier"><h4>Pinned RAM parked</h4>${parked}</div>
      <div class="kv-tier"><h4>NVMe checkpoints</h4>${nvme}<div class="hint">Checkpoint state and NVMe cache hits are not exported</div></div>`;
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
    D.dirty.kv = true;
  }

  function paintKV() {
    const el = $("kv-tree");
    if (!el) return;
    for (const [id, ch] of D.slotCh) {
      const bar = el.querySelector(`[data-slot-bar="${CSS.escape(String(id))}"]`);
      if (!bar) continue;
      const v = ch.value == null ? 0 : Math.max(0, Math.min(1, ch.value));
      const tf = `scaleX(${v.toFixed(4)})`;
      if (bar.style.transform !== tf) bar.style.transform = tf;
    }
  }

  // ------------------------------------------------------------------------------------------------ F: fleet dock
  function stratBar(m, s) {
    const c = paintColors(), card = cardOf(m), ll = lastLive(s), e = eng(s);
    const on = s.active === m.name;
    const total = ll.vram_total || 0;
    let staticB = null, expertsB = null, kvB = null;
    if (card && card.all_but_drafter && card.all_but_drafter.bytes != null) {
      const pleB = (card.ple && card.ple.bytes) || 0;
      const expB = (card.components && card.components.experts && card.components.experts.bytes) || 0;
      staticB = Math.max(0, card.all_but_drafter.bytes - pleB - expB);
      expertsB = (on && e.expert_cache_mib != null) ? e.expert_cache_mib * 2 ** 20 : expB;
      kvB = total > 0 ? Math.max(0, total - staticB - expertsB) : null;
    } else if (on && total > 0) {
      const used = ll.vram_used || 0;
      expertsB = (e.expert_cache_mib || 0) * 2 ** 20;
      staticB = Math.max(0, used - expertsB);
      kvB = Math.max(0, total - staticB - expertsB);
    }
    if (total <= 0 || staticB == null) {
      return `<div class="strat" title="No card and no live VRAM total" aria-hidden="true"><i style="width:100%;background:var(--color-rule)"></i></div>`;
    }
    const seg = (b, col) => b > 0 ? `<i style="width:${Math.min(100, b / total * 100).toFixed(2)}%;background:${col}"></i>` : "";
    const title = `Static ${gib(staticB)}, VRAM experts ${gib(expertsB)}, KV budget and free ${gib(kvB)} of ${gib(total)}.`;
    return `<div class="strat" title="${esc(title)}" role="img" aria-label="${esc(title)}">${seg(staticB, c.static)}${seg(expertsB, c.tail)}${seg(kvB, c.head)}</div>`;
  }

  function blade(m, s, idx, stats) {
    const sp = m.specs || {}, card = cardOf(m), pill = leasePill(s, m);
    const col = `var(--s${(idx % 6) + 1})`;
    const bpw = card && card.body ? card.body.bpw : null;
    const kld = card ? card.kld : null;
    const lease = m.lease || null;
    const on = s.active === m.name;
    const lr = lastLive(s);
    const liveTok = on && lr.tok_s != null ? lr.tok_s : null;
    const mean = stats && stats[m.name] ? stats[m.name].decode_mean : null;
    const speed = liveTok != null ? liveTok : (mean && mean > 0 ? mean : null);
    TN.set(`bl.${m.name}.speed`, speed);
    const speedHtml = speed != null
      ? `${TS(`bl.${m.name}.speed`, "toks")} tok/s ${liveTok != null ? "live" : "mean"}` : "-";
    let pillHtml = "";
    if (pill) {
      const extra = [pill.priority, pill.turn_s ? "turn " + secs(pill.turn_s) : null].filter(Boolean).join(", ");
      pillHtml = `<span class="pill lease" data-state="${esc(pill.state || "")}" title="${esc([pill.engine, pill.source, extra].filter(Boolean).join(", "))}">${esc(leaseStateText(pill.state))}${extra ? ", " + esc(extra) : ""}</span>`;
    } else if (lease) {
      pillHtml = `<span class="pill lease" title="Berth status unavailable">Lease -</span>`;
    }
    const sub = [sp.quant || "?", sp.params || "?", sp.context ? tok(sp.context) : "ctx ?", sp.kv || "?"].filter(Boolean).join(", ");
    return `<div class="blade ${on ? "on" : ""}" style="--c:${col}" data-blade="${esc(m.name)}">
      <div class="bh"><span class="dot" data-s="${esc(m.state)}"></span><span class="bn">${esc(m.label || m.name)}</span><span class="bst">${esc(m.state === "ready" ? (on ? "active" : "ready") : m.state || "-")}</span></div>
      <div class="bsub">${esc(sub)}</div>
      <div class="bnum"><span>bpw <b>${bpw != null ? n1(bpw) : "-"}</b></span><span>KLD <b>${kld != null ? n5(kld) : "-"}</b></span><span>${speedHtml}</span></div>
      ${pillHtml ? `<div class="state-line">${pillHtml}</div>` : ""}
      ${stratBar(m, s)}
    </div>`;
  }

  function renderBlades(s, stats) {
    const el = $("deck-fleet");
    if (!el) return;
    const html = (s.models || []).map((m, i) => blade(m, s, i, stats)).join("");
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  function metaHtml(m, s) {
    const card = cardOf(m), pill = leasePill(s, m);
    const bpw = card && card.body ? card.body.bpw : null, kld = card ? card.kld : null;
    let pillHtml = "";
    if (pill) {
      const extra = [pill.priority, pill.turn_s ? "turn " + secs(pill.turn_s) : null].filter(Boolean).join(", ");
      pillHtml = `<span class="pill lease" data-state="${esc(pill.state || "")}">${esc(leaseStateText(pill.state))}${extra ? ", " + esc(extra) : ""}</span>`;
    } else if (m.lease) pillHtml = `<span class="pill lease">Lease -</span>`;
    return `<div class="bnum"><span>bpw <b>${bpw != null ? n1(bpw) : "-"}</b></span><span>KLD <b>${kld != null ? n5(kld) : "-"}</b></span>${pillHtml}</div>${stratBar(m, s)}`;
  }

  // ------------------------------------------------------------------------------------------------ Kernel & Slot X-Ray
  function renderXray(s, stats) {
    const c = paintColors(), h = D.telem && D.telem.header, arch = archInfo(s), t = D.telem, e = eng(s);
    const note = $("xray-arch-note");
    if (note) note.textContent = `${arch.family}. Static architecture schematic; the live cursor comes from the progress heartbeat.`;
    const lanes = arch.key === "mistral5" ? arch.groups.map((g) => ({ name: g.name, color: g.color, n: g.n, note: g.note }))
      : arch.kinds && arch.kinds.length ? [
        { name: "GDN mixer", color: "raised", kind: "GDN" },
        { name: arch.key === "qwen4exp" ? "QSA attention" : "gated attention", color: "accent", kind: arch.key === "qwen4exp" ? "QSA" : "ATTN" },
        { name: arch.key === "qwen4exp" ? "MoE routed experts" : "dense SwiGLU FFN", color: "ram", kind: "all" },
        { name: "Verify and MTP", color: "loan", kind: "tail" },
      ] : [{ name: arch.family, color: "raised", kind: "none" }];
    D.target.xray = { arch, h, lanes };
    const timing = $("xray-timing");
    if (timing) {
      let rows;
      if (h) {
        TN.set("xr.stageDetail", h.stage_detail >= 0 ? h.stage_detail : null);
        TN.set("xr.nLayers", h.n_layers);
        TN.set("xr.stageChunk", h.stage_chunk >= 0 ? h.stage_chunk : null);
        TN.set("xr.beats", h.stage_beats);
        TN.set("xr.ticks", h.stage_ticks);
        TN.set("xr.age", h.stage_age_ms >= 0 ? h.stage_age_ms / 1000 : null);
        rows = [
          ["Live stage", esc(h.stage || "-")],
          ["Detail layer", h.stage_detail >= 0 ? `${TS("xr.stageDetail", "int")} of ${TS("xr.nLayers", "int")}` : "-"],
          ["Prompt chunk", h.stage_chunk >= 0 ? ["token ", TS("xr.stageChunk", "int")] : "-"],
          ["Beats, ticks", `${TS("xr.beats", "int")}, ${TS("xr.ticks", "int")}`],
          ["Stage age", h.stage_age_ms >= 0 ? TS("xr.age", "secs") : "-"],
          ["Sublane timings, overlap", "Not exported"],
        ];
      } else {
        rows = [
          ["Architecture", esc(arch.family)],
          ["Live cursor", esc(columnEmpty(s).cursor)],
          ["Static structure", arch.key === "mistral5" ? "72 sublayers (counts from docs/models/mistral5.md)" : arch.nL ? `${arch.nL} layers (static schematic)` : "-"],
          ["Sublane timings, overlap", "Not exported"],
        ];
      }
      const html = `<dl class="deck-kv">${rows.map(([k, v]) => {
        const isArr = Array.isArray(v);
        const val = isArr ? v.join("") : v;
        const isDash = val === "-";
        return `<dt>${esc(k)}</dt><dd class="${isDash || k === "Sublane timings, overlap" ? "dash" : ""}">${isDash ? "-" : val}</dd>`;
      }).join("")}</dl>
        <p class="hint">${esc(arch.note)}</p>`;
      if (timing.dataset.html !== html) { timing.dataset.html = html; timing.innerHTML = html; }
    }
    const head = $("xray-head");
    if (head) {
      const html = `<div class="funnel-stages" aria-hidden="true">
          <span class="stage">Vocab</span><span class="stage-arrow">to</span><span class="stage on">2-bit shortlist</span><span class="stage-arrow">to</span><span class="stage">Full verify</span>
        </div>
        <dl class="deck-kv">
          <dt>Status</dt><dd class="dash">Planned for a later release, not exported in 0.6.2</dd>
          <dt>Shortlist size, bytes</dt><dd class="dash">-</dd>
          <dt>Shortlist hit rate</dt><dd class="dash">-</dd>
          <dt>Verify rows per window</dt><dd class="dash">-</dd>
        </dl>
        <p class="hint">The 2-bit LM head shortlist is a lever on the roadmap for a later release. The engine exports no head counter in 0.6.2, so every value stays a dash.</p>`;
      if (head.dataset.html !== html) { head.dataset.html = html; head.innerHTML = html; }
    }
    const sparse = $("xray-sparse");
    if (sparse) {
      const k = sumTiers(t);
      const sp = (activeModel(s) && activeModel(s).specs) || {};
      const staticNote = arch.key === "mistral5"
        ? "latent width 768, expert hidden 4,096, 512 experts, top 10 plus 1 shared, 3-stream wide residual, NoPE"
        : arch.key === "qwen4exp"
          ? `expert hidden ${/35b|a3b/.test(JSON.stringify(sp)) ? 512 : 640}, routed plus 1 shared expert`
          : arch.key === "qwen35" ? "dense SwiGLU FFN, no experts, no router" : "-";
      const m5 = isM5(h);
      const rows = [
        ["Layers, experts per layer", h ? `${n0(h.n_layers)}, ${n0(h.n_experts)}` : "-"],
        ["Routed experts per token", h ? `${n0(h.n_routed)} of ${n0(h.n_experts)}` : "-"],
        ["QSA layers, interval", m5 ? "not available" : (h ? `${n0(h.qsa_layers)}, every ${n0(h.qsa_interval)}` : "-")],
        ["Expert tiers", t ? `${n0(k.resident)} VRAM (${n0(k.prior)} prior, ${n0(k.adapted)} adapted), ${n0(k.pinned)} pinned, ${n0(k.spill)} spill` : "-"],
        ["SSD spill experts, bytes", m5 ? "not available" : (h ? `${n0(h.ssd_spill_experts)}, ${gib(h.ssd_spill_bytes)}` : "-")],
        ["Expert slots live, full", h ? (m5 ? `${n0(h.slots_live)} of ${n0(h.slots_full)}, ${n0(h.slots_inflight)} in flight` : `${n0(h.slots_live)} of ${n0(h.slots_full)}`) : (e.expert_slots != null ? `${n0(e.expert_slots)} slots` : "-")],
        ["MTP layer", m5 ? (h && h.mtp_layer !== 0xffff && h.mtp_layer != null ? `Layer ${n0(h.mtp_layer)}` : "not available") : "-"],
        ["Static architecture", staticNote],
        ["Activation sparsity, residual state", "Not exported (pending)"],
      ];
      const html = `<dl class="deck-kv">${rows.map(([k2, v]) => `<dt>${esc(k2)}</dt><dd class="${v === "-" || String(v).includes("Not exported") ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
      if (sparse.dataset.html !== html) { sparse.dataset.html = html; sparse.innerHTML = html; }
    }
    const sched = $("xray-sched");
    if (sched) {
      const lr = lastLive(s), sl = slots(s);
      const m5 = isM5(h);
      const live = [
        ["Slots live, full", h ? (m5 ? `${n0(h.slots_live)} of ${n0(h.slots_full)}, ${n0(h.slots_inflight)} in flight` : `${n0(h.slots_live)} of ${n0(h.slots_full)}`) : "-"],
        ["Queued requests", lr.queued != null ? n0(lr.queued) : (e.queued != null ? n0(e.queued) : "-")],
        ["Prefill rows in flight", "Not exported"],
        ["Scheduler cursor", "Not exported"],
      ];
      const slotRows = sl.length
        ? `<table class="mini-table"><thead><tr><th>Slot</th><th>State</th><th class="n">Context</th></tr></thead><tbody>${sl.map((x) => `<tr><td class="n">${esc(x.id)}</td><td>${esc(x.state || "-")}</td><td class="n">${tok(x.ctx_used)} of ${tok(x.n_ctx)}</td></tr>`).join("")}</tbody></table>`
        : '<p class="hint">No slot rows from the engine; slot state appears when a model serves.</p>';
      const html = `<dl class="deck-kv sched-static">
          <dt>kPrefillRowCap</dt><dd>6,144 rows</dd>
          <dt>kDecodeSlicePermille</dt><dd>125 (12.5% of prefill read time)</dd>
          <dt>Source</dt><dd>src/program/serve/prompt_batch.hpp, r6144t125</dd>
        </dl>
        <p class="hint">Static constants from the committed source, not live readings.</p>
        <dl class="deck-kv">${live.map(([k2, v]) => `<dt>${esc(k2)}</dt><dd class="${v === "-" || String(v).includes("Not") ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>
        ${slotRows}`;
      if (sched.dataset.html !== html) { sched.dataset.html = html; sched.innerHTML = html; }
    }
    const reg = $("xray-registry");
    if (reg) {
      const rows = [
        ["qwen4exp", "Compiled in v0.6.0", "Qwen3.8-Flash-Next, Qwen4-35B-A3B"],
        ["qwen35", "Compiled in v0.6.0", "Qwen3.8-27B dense"],
        ["mistral5", "Compiled in v0.6.0", "Mistral 5 Nano (NemoChonk-95B-A7B)"],
        ["Muse-Glimmer-1.5", "Planned, later on the 27B dense line", "dense"],
        ["DeepSeek, NVIDIA families", "Deferred, not planned for main soon", "-"],
      ];
      const html = `<div class="tscroll" tabindex="0" role="region" aria-label="Compiled adapters"><table class="mini-table"><thead><tr><th>Adapter</th><th>Status</th><th>Models</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td>${esc(r[2])}</td></tr>`).join("")}</tbody></table></div>
        <p class="hint">Static registry from docs/models/index.md and docs/roadmap.md; no live probe runs here.</p>`;
      if (reg.dataset.html !== html) { reg.dataset.html = html; reg.innerHTML = html; }
    }
    const sass = $("xray-sass");
    if (sass) {
      const html = `<dl class="deck-kv">
          <dt>Record</dt><dd>gates/sass-m5-compare.txt and sass-m5-compare-funcs.txt</dd>
          <dt>Baseline to head</dt><dd>origin/main qwen4exp and qwen35 to mistral5, qwen4exp and qwen35</dd>
          <dt>Objects</dt><dd>107 identical, 0 differ, 0 gone, 41 new</dd>
          <dt>Functions</dt><dd>2,783 identical, 0 differ, 0 gone, 2,212 new</dd>
          <dt>Kind</dt><dd class="dash">Committed gate record, not live</dd>
        </dl>`;
      if (sass.dataset.html !== html) { sass.dataset.html = html; sass.innerHTML = html; }
    }
    D.dirty.xray = true;
    void c; void stats;
  }

  function paintXray() {
    const canvas = $("xray-swim-canvas");
    const xr = D.target.xray;
    if (!canvas || !xr) return;
    const c = paintColors(), h = xr.h, arch = xr.arch, lanes = xr.lanes;
    const ctx = canvas.getContext("2d");
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(320, Math.round(canvas.parentElement?.clientWidth || 900));
    const topPad = 12, labW = 172, padR = 12;
    const ht = 168, rowH = Math.floor((ht - topPad * 2) / lanes.length);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(ht * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(ht * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, ht);
    ctx.font = '11px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "middle";
    const tw = w - labW - padR;
    const nL = arch.kinds ? arch.kinds.length : 0;
    const cval = nL > 0 && A.cursor.value != null ? Math.max(0, Math.min(nL - 1, A.cursor.value)) : null;
    lanes.forEach((lane, i) => {
      const y = topPad + i * rowH;
      ctx.fillStyle = c.fg2; ctx.textAlign = "right";
      ctx.fillText(lane.name, labW - 10, y + rowH / 2);
      ctx.fillStyle = c.well; ctx.fillRect(labW, y + 3, tw, rowH - 6);
      const laneColor = lane.color && lane.color.indexOf("--") === 0 ? css(lane.color) : c[lane.color] || c.raised;
      if (lane.kind && lane.kind !== "none" && nL > 0) {
        const bw = tw / nL;
        ctx.fillStyle = laneColor;
        for (let l = 0; l < nL; l++) {
          const hit = lane.kind === "all" || arch.kinds[l] === lane.kind || (lane.kind === "tail" && l === nL - 1);
          if (!hit) continue;
          if (lane.kind === "tail" && l !== nL - 1) continue;
          ctx.beginPath(); ctx.roundRect(labW + l * bw + 1, y + 5, Math.max(1.5, bw - 2), rowH - 10, 1.5); ctx.fill();
        }
      } else if (lane.n) {
        const f = lane.n / (arch.nL || 1);
        ctx.fillStyle = laneColor;
        ctx.beginPath(); ctx.roundRect(labW + 2, y + 5, Math.max(2, tw * f - 4), rowH - 10, 2); ctx.fill();
      }
      if (cval != null) {
        const x = Math.round(labW + ((cval + 0.5) / nL) * tw) + 0.5;
        ctx.strokeStyle = c.warn; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, topPad - 2); ctx.lineTo(x, ht - topPad + 2); ctx.stroke();
      }
    });
    ctx.textAlign = "left";
    void h;
  }

  // ------------------------------------------------------------------------------------------------ Fleet & Gates: isometric column
  const ISO = { cutsV: E.channel(null), cutsR: E.channel(null), fracN: E.channel(null), dirty: true, target: null };

  function renderMemoryColumn(s) {
    const canvas = $("iso-canvas"), read = $("iso-read");
    if (!canvas || !read) return;
    const c = paintColors(), h = D.telem && D.telem.header, lr = lastLive(s), m = activeModel(s), e = eng(s), card = cardOf(m);
    const gpu = (s.static && s.static.gpus && s.static.gpus[0]) || null;
    const vramTotal = (h && h.vram_total) || lr.vram_total || (gpu && gpu.mem_total) || 0;
    const rt = ribbonTarget(s);
    let cutsV = null;
    if (rt.raw && rt.total > 0) {
      cutsV = [];
      let x = 0;
      for (const b of rt.raw) { x += Math.max(0, b) / rt.total; cutsV.push(Math.max(0, Math.min(1, x))); }
      if (cutsV.length) cutsV[cutsV.length - 1] = 1;
    }
    E.retarget(ISO.cutsV, cutsV, DUR);
    // Tier 2: pinned DDR5 and host RAM
    const ramTotal = lr.ram_total || 0;
    let cutsR = null;
    if (ramTotal > 0) {
      let rawR = null;
      if (h && h.ram_pinned != null) {
        const pinned = Math.max(0, Math.min(ramTotal, h.ram_pinned));
        const used = Math.max(0, Math.min(ramTotal, lr.ram_used || pinned));
        rawR = [pinned, Math.max(0, used - pinned), Math.max(0, ramTotal - used)];
      } else if (lr.ram_used != null) {
        const used = Math.max(0, Math.min(ramTotal, lr.ram_used));
        rawR = [0, used, Math.max(0, ramTotal - used)];
      }
      if (rawR) {
        cutsR = [];
        let x = 0;
        for (const b of rawR) { x += b / ramTotal; cutsR.push(Math.max(0, Math.min(1, x))); }
        cutsR[cutsR.length - 1] = 1;
      }
    }
    E.retarget(ISO.cutsR, cutsR, DUR);
    // Tier 3: SSD spill share of host bytes; disk capacity is not exported
    let fracN = null;
    if (h && h.ssd_spill_bytes != null) {
      const spill = h.ssd_spill_bytes, pinned = h.ram_pinned || 0;
      if (spill > 0 && spill + pinned > 0) fracN = Math.max(0.01, spill / (spill + pinned));
    }
    E.retarget(ISO.fracN, fracN, DUR);
    const nums = {
      vramUsed: h && h.vram_total ? h.vram_used : (vramTotal ? lr.vram_used : null),
      vramTotal: h && h.vram_total ? h.vram_total : (vramTotal || null),
      vramMapped: h ? h.arena_mapped : null,
      head: h ? h.arena_head : null,
      elastic: h ? h.arena_elastic : null,
      tail: h ? h.arena_tail : null,
      loan: h ? h.loaned : null,
      guard: h ? h.guard_reserve : null,
      cardBody: card && card.all_but_drafter ? card.all_but_drafter.bytes : null,
      slotsLive: h ? h.slots_live : null,
      slotsFull: h ? h.slots_full : null,
      pinnedRam: h ? h.ram_pinned : null,
      ramUsed: lr.ram_used,
      ramTotal: lr.ram_total,
      pcie: lr.pcie_rx,
      pinnedExperts: h ? sumTiers(D.telem).pinned : null,
      spillExpertsCells: h ? sumTiers(D.telem).spill : null,
      spillBytes: h ? h.ssd_spill_bytes : null,
      spillExperts: h ? h.ssd_spill_experts : null,
    };
    for (const [k2, v] of Object.entries(nums)) TN.set(`iso.${k2}`, v);
    const hasTelem = !!h;
    const m5 = isM5(h);
    const tierRows = (items) => items.map(([label, valHtml, src]) => `<div class="iso-row"><span>${esc(label)}</span><b class="num">${valHtml}</b><span class="iso-src">${esc(src)}</span></div>`).join("");
    const num = (key, kind) => `<span data-tn="iso.${key}" data-tf="${kind}"></span>`;
    const spillShare = h && h.ssd_spill_bytes + (h.ram_pinned || 0) > 0 ? h.ssd_spill_bytes / (h.ssd_spill_bytes + (h.ram_pinned || 0)) : null;
    TN.set("iso.spillShare", spillShare);
    TN.set("iso.slotsInflight", h ? h.slots_inflight : null);
    const t1 = [
      ["VRAM used of total", (h && h.vram_total) || vramTotal ? `${num("vramUsed", "gib")} of ${num("vramTotal", "gib")}` : "-", h ? "telemetry" : (vramTotal ? "NVML" : "-")],
      ["Arena mapped", hasTelem ? num("vramMapped", "gib") : "-", hasTelem ? "telemetry" : "-"],
      ["Head slabs", hasTelem ? num("head", "gib") : "-", hasTelem ? "telemetry" : "-"],
      ["Elastic zone", hasTelem ? num("elastic", "gib") : "-", hasTelem ? "telemetry" : "-"],
      ["Tail experts, prompt loan", hasTelem ? (m5 ? `${num("tail", "gib")}, loan not available` : `${num("tail", "gib")}, ${num("loan", "gib")}`) : "-", hasTelem ? "telemetry" : "-"],
      ["Guard reserve", hasTelem ? num("guard", "mib") : "-", hasTelem ? "telemetry" : "-"],
      ["Static trunk, verify scratch", "-", hasTelem ? "not exported" : "-"],
      ["Card static body", card && card.all_but_drafter ? num("cardBody", "gib") : "-", card ? "card" : "-"],
      ["Expert slots", hasTelem ? (m5 ? `${num("slotsLive", "int")} of ${num("slotsFull", "int")}, ${num("slotsInflight", "int")} in flight` : `${num("slotsLive", "int")} of ${num("slotsFull", "int")}`) : (e.expert_slots != null ? n0(e.expert_slots) : "-"), hasTelem ? "telemetry" : (e.expert_slots != null ? "engine" : "-")],
    ];
    const t2 = [
      ["Pinned expert RAM", hasTelem ? num("pinnedRam", "gib") : "-", hasTelem ? "telemetry" : "-"],
      ["Host RAM used of total", lr.ram_used != null ? `${num("ramUsed", "gib")} of ${num("ramTotal", "gib")}` : "-", lr.ram_used != null ? "NVML" : "-"],
      ["PCIe 4.0 x16, host to card", lr.pcie_rx != null ? `${TS("iso.pcie", "mbps")}` : "-", lr.pcie_rx != null ? "NVML" : "-"],
      ["Pinned experts, spill", hasTelem ? (m5 ? `${num("pinnedExperts", "int")} pinned, spill not available` : `${num("pinnedExperts", "int")} pinned, ${num("spillExpertsCells", "int")} spill`) : "-", hasTelem ? "telemetry" : "-"],
      ["CPU expert pool", "-", hasTelem ? "not exported" : "-"],
    ];
    const t3 = [
      ["SSD expert spill", hasTelem && !m5 ? `${num("spillBytes", "gib")}, ${num("spillExperts", "int")} experts` : "-", hasTelem ? (m5 ? "not available" : "telemetry") : "-"],
      ["Spill share of host bytes", !m5 && spillShare != null ? num("spillShare", "pct") : "-", hasTelem ? (m5 ? "not available" : "telemetry") : "-"],
      ["NVMe capacity, mmap state", "-", hasTelem ? "not exported" : "-"],
      ["PLE store", "-", "not exported"],
    ];
    const html = `
      <div class="iso-tier"><h4>Tier 1, RTX 4090, 24.0 GiB VRAM</h4>${tierRows(t1)}</div>
      <div class="iso-tier"><h4>Tier 2, pinned DDR5, 64 GiB</h4>${tierRows(t2)}</div>
      <div class="iso-tier"><h4>Tier 3, NVMe .halo mmap, PLE store</h4>${tierRows(t3)}</div>`;
    if (read.dataset.html !== html) { read.dataset.html = html; read.innerHTML = html; }
    TN.set("iso.noteVram", h && h.vram_total ? h.vram_used : (vramTotal ? lr.vram_used : null));
    TN.set("iso.noteVramMapped", h && h.vram_total ? h.arena_mapped : null);
    TN.set("iso.noteRamPinned", h ? h.ram_pinned : null);
    TN.set("iso.noteRamUsed", lr.ram_used);
    TN.set("iso.noteRamTotal", lr.ram_total);
    TN.set("iso.noteSpill", h ? h.ssd_spill_bytes : null);
    TN.set("iso.noteSpillExperts", h ? h.ssd_spill_experts : null);
    ISO.target = { hasTelem, ramTotal, vramTotal };
    ISO.dirty = true;
    void c; void cutsR;
  }

  function paintIso() {
    const view = $("view-gates");
    const canvas = $("iso-canvas");
    if (!view || view.hidden || document.hidden || !canvas) return;
    TN.paint($("iso-read"));
    const active = ISO.dirty || ISO.cutsV.active() || ISO.cutsR.active() || ISO.fracN.active();
    if (!active) return;
    const c = paintColors();
    const cutsV = ISO.cutsV.value, cutsR = ISO.cutsR.value, fracN = ISO.fracN.value;
    const vramBands = [];
    if (cutsV) {
      const cols = [c.static, c.squat, c.head, c.tail, c.loan, c.head, c.free, c.guard];
      let prev = 0;
      for (let i = 0; i < cutsV.length && i < 8; i++) {
        const a = prev, b = cutsV[i]; prev = b;
        if (b - a > 0.00002) vramBands.push({ f0: a, f1: b, color: cols[i], hatch: RIBBON_HATCH[i] });
      }
    }
    const ramBands = [];
    if (cutsR) {
      const cols = [c.ram, c.static, c.free];
      let prev = 0;
      for (let i = 0; i < cutsR.length && i < 3; i++) {
        const a = prev, b = cutsR[i]; prev = b;
        if (b - a > 0.00002) ramBands.push({ f0: a, f1: b, color: cols[i], hatch: false });
      }
    }
    const nvmeBands = [];
    if (fracN != null && fracN > 0) nvmeBands.push({ f0: 0, f1: Math.max(0.01, Math.min(1, fracN)), color: c.ssd, hatch: true });
    const tgt = ISO.target || {};
    const noteV = (k, kind, fallback) => { const s = TN.text(k, kind); return s === "-" ? fallback : s; };
    const notes = {
      vram: tgt.hasTelem ? `${noteV("iso.noteVram", "gib", "-")} used, ${noteV("iso.noteVramMapped", "gib", "-")} mapped` : (tgt.vramTotal ? `${noteV("iso.noteVram", "gib", "-")} used of ${gib(tgt.vramTotal)} (NVML)` : "not exported"),
      ram: tgt.hasTelem ? `${noteV("iso.noteRamPinned", "gib", "-")} pinned, ${noteV("iso.noteRamUsed", "gib", "-")} used of ${noteV("iso.noteRamTotal", "gib", "-")}` : (tgt.ramTotal ? `${noteV("iso.noteRamUsed", "gib", "-")} used of ${noteV("iso.noteRamTotal", "gib", "-")} (NVML); pinned not exported` : "not exported"),
      nvme: tgt.hasTelem ? `${noteV("iso.noteSpill", "gib", "-")} spill, ${noteV("iso.noteSpillExperts", "int", "-")} experts; capacity not exported` : "not exported",
    };
    HC.isoColumn(canvas, {
      tiers: {
        vram: { bands: vramBands, ghost: !cutsV, rings: true },
        ram: { bands: ramBands, ghost: !cutsR },
        nvme: { bands: nvmeBands, ghost: !fracN },
      },
      notes,
    });
    ISO.dirty = false;
  }

  // ------------------------------------------------------------------------------------------------ paint + entry
  function paintDeck(now) {
    const view = $("view-deck");
    if (!view || view.hidden || document.hidden) return;
    TN.paint(view);
    if (D.mode === "xray") {
      if (D.dirty.xray || A.cursor.active()) paintXray();
      D.dirty.xray = false;
      return;
    }
    if (D.dirty.ribbon || A.ribbon.active()) paintRibbon();
    if (D.dirty.column || wcAnim.active() || sparkAnim.active() || A.quota.active() || A.priorCounts.active()) paintColumn();
    if (D.dirty.funnel || A.costs.active() || A.hist.active()) paintFunnel();
    if (D.dirty.roofline || A.pcie.active()) paintRoofline();
    if (D.dirty.spine || A.cursor.active()) paintSpine();
    if (D.dirty.kv || anySlotActive()) paintKV();
    D.dirty.ribbon = D.dirty.column = D.dirty.funnel = D.dirty.roofline = D.dirty.spine = D.dirty.kv = false;
    void now;
  }
  function anySlotActive() {
    for (const ch of D.slotCh.values()) if (ch.active()) return true;
    return false;
  }
  E.addPaint(paintDeck);
  E.addPaint(paintIso);

  function render(s, stats) {
    if (!s || document.hidden) return;
    D.lastState = s;
    D.lastStats = stats || D.lastStats || null;
    renderRibbon(s);
    renderColumn(s);
    renderFunnel(s);
    renderRoofline(s);
    renderSpine(s);
    renderKV(s);
    renderBlades(s, D.lastStats);
    if (D.mode === "xray") renderXray(s, D.lastStats);
    E.paintNow();
  }

  function setMode(mode) {
    D.mode = mode === "xray" ? "xray" : "deck";
    const deck = $("deck-pane-deck"), xray = $("deck-pane-xray"), row = $("deck-mode"), note = $("deck-mode-note");
    if (deck) deck.hidden = D.mode !== "deck";
    if (xray) xray.hidden = D.mode !== "xray";
    if (row) for (const b of row.querySelectorAll("button[data-mode]")) b.setAttribute("aria-pressed", String(b.dataset.mode === D.mode));
    if (note) note.textContent = D.mode === "xray"
      ? "Static architecture schematics and the live progress heartbeat; exported fields only."
      : "Live engine page, cards and fleet; dashes where the engine exports nothing.";
    if (D.mode === "xray" && D.lastState) renderXray(D.lastState, D.lastStats);
    D.dirty.spine = D.dirty.xray = true;
    E.paintNow();
  }

  function bind() {
    const row = $("lens-row");
    if (row) row.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-lens]");
      if (!b) return;
      D.lens = b.dataset.lens;
      if (D.lastState) {
        renderColumn(D.lastState);
        E.paintNow();
      }
    });
    const modeRow = $("deck-mode");
    if (modeRow) modeRow.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-mode]");
      if (!b) return;
      setMode(b.dataset.mode);
    });
    const stage = $("wc-stage");
    if (stage) {
      stage.addEventListener("pointermove", hoverColumn);
      stage.addEventListener("pointerleave", leaveColumn);
      stage.addEventListener("pointercancel", leaveColumn);
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.HCDeck = { applyFrame, clearTelem, render, metaHtml, bladeState: leaseStateText, renderMemoryColumn, arch: archInfo, setMode };
})();
