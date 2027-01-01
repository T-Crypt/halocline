// Halocline Console: the Glass-Box Engine Observatory.
// Command Deck: arena ribbon, Halocline water column, verify funnel, roofline, layer spine, KV tiers and fleet dock.
// Kernel & Slot X-Ray: static architecture schematics with the live progress heartbeat, exported fields only.
// Kernel & Slot X-Ray and Fleet & Gates (isometric memory column) read the same 32 KiB /dev/shm page, cards and Berth
// state as the rest of the deck. Local-host safe: Canvas 2D only, CPU Uint8Array pixels, redraw on SSE ticks, never
// while hidden. Every live figure comes from /api/stream, /metrics, NVML, <pack>.card.json or Berth; anything the
// engine does not export renders as a dash or is labelled static.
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
  const gb = (b) => b == null || !isFinite(b) ? "-" : (Number(b) / 1e9).toFixed(1) + " GB";
  const mib = (b) => b == null || !isFinite(b) ? "-" : (Number(b) / 2 ** 20).toFixed(0) + " MiB";
  const secs = (v) => v == null || !isFinite(v) ? "-" : v < 1 ? Math.round(v * 1000) + " ms" : v < 120 ? v.toFixed(1) + " s" : Math.round(v / 60) + " min";
  const tok = (v) => v == null || !isFinite(v) ? "-" : v >= 1e6 ? (v / 1e6).toFixed(2) + "M" : v >= 1e4 ? (v / 1e3).toFixed(1) + "k" : Math.round(v).toLocaleString();
  const dash = (v, fmt) => (v == null || v === "" || (typeof v === "number" && !isFinite(v))) ? "-" : (fmt ? fmt(v) : esc(v));

  const D = {
    lens: "strat",
    mode: "deck",
    telem: null,            // {header, cells, prior, vramPerLayer, nLayers, nExperts}
    prevPayload: null,      // Uint8Array basis for the next XOR frame
    chain: Promise.resolve(),
    lastSeq: -1,
    lastState: null,
    lastStats: null,
    order: null,
    colors: null,
    swap: null,             // {t, swapped, rate}
  };
  const TIER = ["SSD spill", "Pinned DDR5", "VRAM prior", "VRAM adapted or loaned"];
  const TIER_VAR = ["--water-ssd", "--water-ram", "--water-vram", "--water-foam"];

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
    D.swap = null;
  }
  function applyFrame(frame) {
    if (!frame) {
      clearTelem();
      return Promise.resolve();
    }
    D.chain = D.chain.then(async () => {
      if (!frame || frame.page !== "ok") { clearTelem(); return; }
      if (frame.seq != null && frame.seq === D.lastSeq) return;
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
    }).catch(() => { clearTelem(); });
    return D.chain;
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

  // ------------------------------------------------------------------------------------------------ architecture
  // Read from the active model (fleet meta, pack name) and the telemetry header when present; static structure is
  // labelled static wherever it is drawn. Unknown families show no invented layers.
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
  function ribbonData(s) {
    const c = paintColors(), h = D.telem && D.telem.header, lr = lastLive(s), e = eng(s);
    const holders = (s && s.holders) || [];
    const squat = holders.filter((x) => !x.ours).reduce((a, x) => a + (Number(x.mib) || 0), 0) * 2 ** 20;
    if (h && h.vram_total > 0) {
      const total = h.vram_total;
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
      const segs = [];
      let x = 0;
      const add = (bytes, color, label, sub, opt) => {
        if (!(bytes > 0) || total <= 0) return;
        const f = bytes / total;
        segs.push({ a: x, b: x + f, color, label, sub, ...(opt || {}) });
        x += f;
      };
      add(outside, c.static, "Outside VMM arena", `${gib(outside)} static trunk, KV, workspace (not split)`);
      add(squat, c.squat, "Other programs", mib(squat));
      add(head, c.head, "Head slabs", `${gib(head)}, 1 GiB VMM slabs`);
      add(tail, c.tail, "Tail experts", `${gib(tail)} of elastic zone`, { hatch: true });
      add(loan, c.loan, "Prompt loan", `${gib(loan)} vision or prefill`, { hatch: true });
      add(residual, c.head, "Dynamic KV", `${gib(residual)} elastic residual (not split)`, { hatch: true });
      add(free, c.free, "Free", gib(free));
      add(guard, c.guard, "Guard", mib(guard));
      const markers = [];
      const gi = 2 ** 30 / total;
      for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: c.rule, y0: 0.7, y1: 1 });
      return {
        total, segs, markers,
        note: `Byte-exact from the telemetry page: ${gib(h.arena_mapped)} mapped of ${gib(h.arena_full || h.arena_reserved || 0)} arena, ${n0(h.slots_live)} of ${n0(h.slots_full)} slots, pinned RAM ${gib(h.ram_pinned)}, SSD spill ${gib(h.ssd_spill_bytes)}. Static trunk, verify scratch, KV and spill bytes are not exported; KV cells ${n0(h.kv_cells)}${h.kv_ceiling ? " of " + n0(h.kv_ceiling) + " ceiling" : ""}.`,
        legend: [
          [c.static, "Outside VMM arena"], [c.squat, "Other programs"], [c.head, "Head slabs"], [c.tail, "Tail experts"],
          [c.loan, "Prompt loan"], [c.guard, "Guard"], [c.free, "Free"],
        ],
        unknown: ["Static trunk", "Verify scratch"],
      };
    }
    const total = lr.vram_total || 0, used = lr.vram_used || 0;
    const exp = (e.expert_cache_mib || 0) * 2 ** 20;
    if (total > 0) {
      const rest = Math.max(0, used - exp - squat);
      const segs = []; let x = 0;
      const add = (bytes, color, label, sub) => {
        if (!(bytes > 0)) return;
        const f = Math.min(1 - x, bytes / total);
        if (f <= 0) return;
        segs.push({ a: x, b: x + f, color, label, sub }); x += f;
      };
      add(rest, c.static, "Outside arena", `${gib(rest)} weights and workspace`);
      add(squat, c.squat, "Other programs", mib(squat));
      add(exp, c.head, "Expert cache", gib(exp));
      add(Math.max(0, total - used), c.free, "Free", gib(Math.max(0, total - used)));
      const markers = [];
      const gi = 2 ** 30 / total;
      for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: c.rule, y0: 0.7, y1: 1 });
      return {
        total, segs, markers,
        note: "Engine page absent. NVML VRAM and the expert cache only; head slabs, elastic zone, prompt loan, guard and KV cells show dashes.",
        legend: [[c.static, "Outside arena"], [c.squat, "Other programs"], [c.head, "Expert cache"], [c.free, "Free"]],
        unknown: ["Static trunk", "Head slabs", "Elastic zone", "Verify scratch"],
      };
    }
    return { total: 0, segs: [], markers: [], note: "No card reading and no engine page yet.", legend: [], unknown: ["All bands"] };
  }

  function renderRibbon(s) {
    const canvas = $("deck-ribbon-canvas"), legend = $("deck-ribbon-legend"), note = $("deck-ribbon-note");
    if (!canvas) return;
    const c = paintColors(), r = ribbonData(s);
    const cw = Math.max(320, Math.min(1600, Math.round(canvas.parentElement?.clientWidth || 1280)));
    HC.ribbon(canvas, { width: cw, height: 72, barH: 40, segments: r.segs, markers: r.markers, background: c.well });
    if (legend) {
      const html = r.legend.map(([col, label]) => `<span><i style="--c:${col}"></i>${esc(label)}</span>`).join("") +
        r.unknown.map((label) => `<span class="na">${esc(label)}: not exported</span>`).join("");
      if (legend.dataset.html !== html) { legend.dataset.html = html; legend.innerHTML = html; }
    }
    if (note) note.textContent = r.note;
  }

  // ------------------------------------------------------------------------------------------------ B: the Halocline column
  function recordStats(s, h, t) {
    const el = $("wc-stats");
    if (!el) return;
    const k = sumTiers(t), n = t.nLayers * t.nExperts || 1;
    const policy = ["measured", "dense fixed", "sparse fixed"][h.draft_policy] || "-";
    const sr = swapInfo(h);
    const stats = [
      ["Resident in VRAM", `${pct(k.resident / n)}`, `${n0(k.resident)} of ${n0(n)}`],
      ["Prior and adapted", `${n0(k.prior)} / ${n0(k.adapted)}`, "prior / adapted experts"],
      ["Pinned DDR5 zone", `${n0(k.pinned)}`, "experts in host RAM"],
      ["SSD spill floor", `${n0(k.spill)}`, `${gib(h.ssd_spill_bytes)} exported`],
      ["Prompt loan", h.loaned != null ? gib(h.loaned) : "-", "arena bytes on loan"],
      ["KV cells", `${n0(h.kv_cells)}`, h.kv_ceiling ? `of ${n0(h.kv_ceiling)} ceiling` : "no ceiling exported"],
      ["Draft window", h.spec_S ? `S ${h.spec_S}` : "-", h.spec_S ? `MTP ${h.spec_S_mtp || "-"}, ${policy}` : "not exported"],
      ["xq swap rate", sr.rate != null ? `${n1(sr.rate)} /s` : "-", `in flight ${n0(h.xq_now)}, total ${n0(h.xq_swapped)}`],
    ];
    const html = stats.map(([label, val, sub]) =>
      `<div class="wc-stat"><span>${esc(label)}</span><b>${esc(val)}</b><span>${esc(sub)}</span></div>`).join("");
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  function swapInfo(h) {
    const sw = h ? h.xq_swapped : null;
    if (h == null || sw == null) return { rate: null, total: null };
    const now = Date.now() / 1000;
    if (!D.swap || sw < D.swap.swapped) D.swap = { t: now, swapped: sw, rate: null };
    else if (now - D.swap.t >= 0.2) {
      D.swap = { t: now, swapped: sw, rate: Math.max(0, (sw - D.swap.swapped) / (now - D.swap.t)) };
    }
    return { rate: D.swap.rate, total: sw };
  }

  function renderColumn(s) {
    const stage = $("wc-stage"), wrap = $("wc-img"), overlay = $("wc-overlay"), empty = $("wc-empty");
    const read = $("wc-read"), meta = $("wc-meta"), stats = $("wc-stats"), cursor = $("wc-cursor");
    if (!wrap || !overlay || !stage) return;
    const t = D.telem;
    if (!t) {
      stage.classList.add("is-empty");
      if (empty) empty.hidden = false;
      if (stats) stats.innerHTML = "";
      if (meta) meta.textContent = "No telemetry page for this model yet. The engine writes one page per port only while a page watches.";
      if (read) { read.textContent = "Nothing to inspect until the engine page appears"; read.dataset.tier = ""; }
      if (cursor) cursor.classList.remove("on");
      D.order = null;
      return;
    }
    stage.classList.remove("is-empty");
    if (empty) empty.hidden = true;
    const h = t.header;
    const res = HC.waterColumn(wrap, overlay, {
      cells: t.cells, prior: t.prior, nLayers: t.nLayers, nExperts: t.nExperts,
      lens: D.lens, vramPerLayer: t.vramPerLayer, swaps: h.xq_now || 0, loaned: h.loaned || 0,
    });
    D.order = res.order;
    recordStats(s, h, t);
    const sr = swapInfo(h);
    const lensName = D.lens === "strat" ? "water column" : D.lens === "canon" ? "canonical id" : "prior drift";
    if (meta) meta.textContent = `${t.nLayers} layers, ${t.nExperts} experts, ${n0(h.n_routed)} routed per token, lens ${lensName}. Swap rate ${sr.rate != null ? n1(sr.rate) + " /s" : "-"}, in flight ${n0(h.xq_now)}, swapped ${n0(h.xq_swapped)}, noplace ${n0(h.xq_noplace)}${h.xq_saturated ? ", saturated" : ""}.`;
    for (const b of document.querySelectorAll("#lens-row button[data-lens]")) b.setAttribute("aria-pressed", String(b.dataset.lens === D.lens));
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
    read.innerHTML = `<span>Layer ${l}</span><span>Expert ${e}</span><span class="tier"><i class="sw" style="--c:var(${TIER_VAR[tier]})"></i>${TIER[tier]}</span><span>Heat ${heat} of 63</span><span>Prior ${priorBit ? "yes" : "no"}</span>`;
    if (cursor) { cursor.classList.add("on"); cursor.style.transform = `translateX(${Math.round(x)}px)`; }
  }
  function leaveColumn() {
    const read = $("wc-read"), cursor = $("wc-cursor");
    if (read) read.textContent = "Hover a cell to inspect it";
    if (cursor) cursor.classList.remove("on");
  }

  // ------------------------------------------------------------------------------------------------ C: spine + progress
  function renderSpine(s) {
    const canvas = $("spine-canvas"), info = $("spine-info"), noteEl = $("spine-note");
    if (!canvas || !info) return;
    const c = paintColors(), h = D.telem && D.telem.header, arch = archInfo(s);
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
    if (noteEl) noteEl.textContent = arch.note;
    if (arch.kinds && arch.kinds.length) {
      const nL = arch.kinds.length;
      const top = 20, bh = 44, bw = (w - pad * 2) / nL;
      const detail = h ? h.stage_detail : null;
      const cursor = (detail != null && detail >= 0 && detail < nL) ? detail : -1;
      for (let l = 0; l < nL; l++) {
        const qsa = arch.kinds[l] !== "GDN";
        const x = Math.round(pad + l * bw) + 1, bwid = Math.max(2, Math.round(bw - 2));
        ctx.fillStyle = l === cursor ? c.warn : qsa ? c.accent : c.raised;
        ctx.beginPath(); ctx.roundRect(x, top, bwid, bh, 2); ctx.fill();
      }
      if (arch.ple != null && arch.ple < nL) {
        const px = Math.round(pad + arch.ple * bw) + 1;
        ctx.fillStyle = c.loan; ctx.fillRect(px, top - 5, Math.max(3, Math.round(bw) - 2), 3);
      }
      ctx.fillStyle = c.fg2; ctx.font = '11px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "middle";
      ctx.textAlign = "left"; ctx.fillText("0", pad, top + bh + 14);
      ctx.textAlign = "right"; ctx.fillText(String(nL - 1), w - pad, top + bh + 14);
      ctx.textAlign = "left"; ctx.fillStyle = c.fg3;
      ctx.fillText(arch.shortNote || arch.family, pad, 9);
      if (cursor >= 0) { ctx.textAlign = "right"; ctx.fillStyle = c.warn; ctx.fillText(`Layer ${cursor}`, w - pad, 9); ctx.textAlign = "left"; }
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
    const e = eng(s);
    const rows = h ? [
      ["Architecture", arch.family],
      ["Layers, experts", `${n0(h.n_layers)}, ${n0(h.n_experts)} experts`],
      ["Routed per token", n0(h.n_routed)],
      ["Stage", h.stage || "-"],
      ["Detail layer", h.stage_detail >= 0 ? n0(h.stage_detail) : "-"],
      ["Prompt chunk", h.stage_chunk >= 0 ? "token " + n0(h.stage_chunk) : "-"],
      ["Beats, ticks", `${n0(h.stage_beats)}, ${n0(h.stage_ticks)}`],
      ["Stage age", h.stage_age_ms >= 0 ? secs(h.stage_age_ms / 1000) : "-"],
    ] : [
      ["Architecture", arch.family],
      ["Live cursor", "Waiting for the engine telemetry page"],
      ["On card", s.active ? `${(activeModel(s) || {}).state || "-"}${e.expert_slots != null ? ", " + n0(e.expert_slots) + " expert slots" : ""}` : "No model on the card"],
      ["QSA bypass, k_mid_ada, PLE depth", "Not exported"],
    ];
    const html = `<dl class="deck-kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd class="${v === "-" ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
    if (info.dataset.html !== html) { info.dataset.html = html; info.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ D: verify funnel
  function renderFunnel(s) {
    const canvas = $("funnel-canvas"), info = $("funnel-info");
    if (!canvas || !info) return;
    const c = paintColors(), h = D.telem && D.telem.header, e = eng(s);
    const list = reqs(s), r = list.slice(-1)[0] || null;
    const S = (h && h.spec_S) || e.spec || 0;
    const Smtp = (h && h.spec_S_mtp) || e.mtp_max || S;
    const policy = h ? ["measured", "dense fixed", "sparse fixed"][h.draft_policy] || "-" : "-";
    const drafter = e.drafter || (e.spec ? "MTP" : "-");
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
    // verify survival by position: not exported, drawn as dashes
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
    // window cost bars from draft_cost_us
    ctx.fillStyle = c.fg2; ctx.fillText("Window cost, measured policy", rx, 4);
    const costs = (h && h.draft_cost_us) || [];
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
    // draft acceptance histogram from the last requests (real request rows only)
    const rows = list.filter((q) => q.drafts_offered > 0).slice(-12);
    ctx.fillStyle = c.fg2; ctx.textBaseline = "top"; ctx.textAlign = "left";
    ctx.fillText(rows.length ? `Acceptance rate, last ${rows.length} requests` : "Acceptance rate", pad, 116);
    if (rows.length) {
      const bins = [0, 0, 0, 0, 0];
      for (const q of rows) { const f = Math.max(0, Math.min(1, q.drafts_accepted / q.drafts_offered)); bins[Math.min(4, Math.floor(f * 5))]++; }
      const base = 160, top = 130, hmax = 26, bw2 = (w - pad * 2) / 5;
      let mx = Math.max(...bins, 1);
      for (let i = 0; i < 5; i++) {
        const x = pad + i * bw2 + 2, bh = bins[i] ? Math.max(2, Math.round((bins[i] / mx) * hmax)) : 0;
        if (bh) { ctx.fillStyle = c.accent; ctx.beginPath(); ctx.roundRect(x, base - bh, Math.min(24, bw2 - 10), bh, [2, 2, 0, 0]); ctx.fill(); }
        ctx.fillStyle = c.fg3; ctx.font = '10px "Geist Mono", ui-monospace, monospace';
        ctx.fillText(`${i * 20}-${(i + 1) * 20}%`, x, base + 2);
      }
    } else {
      ctx.fillStyle = c.fg3; ctx.textBaseline = "top";
      ctx.fillText("No draft acceptance rows yet", pad, 132);
    }
    const lr = lastLive(s);
    const costNow = costs[Math.min(S || 8, 16)] || 0;
    const draftLen = slots(s).some((x) => x.draft_len != null) ? Math.max(...slots(s).map((x) => x.draft_len || 0)) : null;
    const rAcc = list.slice().reverse().find((q) => q.drafts_offered > 0) || null;
    const rowsInfo = [
      ["Drafts last request", rAcc ? `${n0(rAcc.drafts_accepted)} of ${n0(rAcc.drafts_offered)} kept, ${pct(rAcc.drafts_accepted / rAcc.drafts_offered)}` : "-"],
      ["Draft length, slots", draftLen != null ? n1(draftLen) : "-"],
      ["Drafter, policy", `${drafter || "-"}, ${policy}`],
      ["Suffix draft", h ? `${n0(h.suffix_draft)} tokens, hits -` : "-"],
      ["Window cost at S", costNow > 0 ? `${n1(costNow / 1000)} ms` : "-"],
      ["PCIe host to card", lr.pcie_rx != null ? `${n1(lr.pcie_rx)} MB/s` : "-"],
      ["Not exported", "Per-position survival, per-window acceptance histogram, bytes per window"],
    ];
    const html = `<dl class="deck-kv">${rowsInfo.map(([k, v]) => `<dt>${esc(k)}</dt><dd class="${v === "-" || k === "Not exported" ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
    if (info.dataset.html !== html) { info.dataset.html = html; info.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ D2: roofline
  function renderRoofline(s) {
    const el = $("roofline");
    if (!el) return;
    const lr = lastLive(s), h = D.telem && D.telem.header, g = (s.static && s.static.gpus && s.static.gpus[0]) || null;
    const pciePeak = 31.5;                          // GB/s per direction, PCIe 4.0 x16 (spec)
    const pcieMeas = lr.pcie_rx != null ? lr.pcie_rx / 1000 : null;   // NVML MB/s -> GB/s
    const bar = (val, peak) => {
      if (val == null) return `<div class="roof-bar na" role="img" aria-label="not exported"><i style="width:0"></i></div>`;
      const f = Math.max(0, Math.min(1, val / peak));
      return `<div class="roof-bar" role="img" aria-label="${esc(pct(f))} of peak"><i style="width:${(f * 100).toFixed(1)}%"></i></div>`;
    };
    const rows = [
      { name: "GDDR6X", peak: "1,008 GB/s", val: null, peakNum: 1008,
        note: "achieved bandwidth not exported" },
      { name: "PCIe 4.0 x16", peak: "31.5 GB/s per direction", val: pcieMeas, peakNum: pciePeak,
        note: pcieMeas != null ? `${n1(pcieMeas)} GB/s measured, host to card (NVML)` : "no NVML PCIe reading" },
      { name: "DDR5 host", peak: "25.0 GB/s reference", val: null, peakNum: 25,
        note: "achieved bandwidth not exported; pinned RAM " + (h ? gib(h.ram_pinned) : "-") },
    ];
    const html = rows.map((r) => `<div class="roof-row">
        <div class="roof-h"><span>${esc(r.name)}</span><b class="num">${esc(r.peak)}</b></div>
        ${bar(r.val, r.peakNum)}
        <div class="hint">${esc(r.note)}</div>
      </div>`).join("") + `<dl class="deck-kv roof-kv">
        <dt>Operational intensity</dt><dd class="dash">- FLOPs per token not exported</dd>
        <dt>Decode rate</dt><dd>${lr.tok_s != null ? n1(lr.tok_s) + " tok/s" : "-"}</dd>
        <dt>Card clock, power, temp</dt><dd>${lr.clock_sm != null ? n0(lr.clock_sm) + " MHz" : "-"}, ${lr.gpu_power != null ? Math.round(lr.gpu_power) + " W" : "-"}, ${lr.gpu_temp != null ? Math.round(lr.gpu_temp) + " °C" : "-"}</dd>
        <dt>Card</dt><dd>${g ? esc(String(g.name).replace("NVIDIA GeForce ", "")) : "-"}</dd>
      </dl>`;
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ E: KV and conversation tree
  function renderKV(s) {
    const el = $("kv-tree");
    if (!el) return;
    const e = eng(s), m = (s && s.metrics) || {}, cv = m.conversation || {}, t = m.totals || {};
    const h = D.telem && D.telem.header;
    const sl = slots(s);
    const parked = [
      ["Parked chats", cv.parked != null ? `${n0(cv.parked)}, ${gib(cv.bytes)}` : "-"],
      ["Evictions", cv.evictions != null ? n0(cv.evictions) : "-"],
      ["Last restore", cv.restored != null ? `${tok(cv.restored)} tokens${cv.restored_ms != null ? ", " + secs(cv.restored_ms / 1000) : ""}` : "-"],
      ["Cache budget", e.conversation_cache_mib != null ? `${e.conversation_cache_mib} MiB, ${e.conversation_cache_slots ?? "-"} slots` : "-"],
      ["Pinned RAM", h ? gib(h.ram_pinned) : "-"],
    ];
    const reuse = t.prompt ? t.reused / t.prompt : null;
    const gpuRows = [
      ...sl.map((x) => `<div class="row"><span>Slot ${esc(x.id)}${x.id === 0 ? (x.is_processing ? " active" : " idle") : ""}</span><span>${esc(x.state || "-")}, ${tok(x.ctx_used)} of ${tok(x.n_ctx)}</span></div>`),
      ["KV cells", `${n0(e.kv_resident)} resident, ${dash(e.kv)}`],
      ["KV ceiling", e.elastic_kv_ceiling != null ? `${n0(e.elastic_kv_ceiling)} cells` : (h && h.kv_ceiling ? `${n0(h.kv_ceiling)} cells` : "-")],
      ["Prompt reuse", reuse != null ? `${pct(reuse)}, ${tok(t.reused)} of ${tok(t.prompt)}` : "-"],
    ];
    const nvme = [
      ["Checkpoints", "Not exported"],
      ["SSD expert spill", h ? `${gib(h.ssd_spill_bytes)}, ${n0(h.ssd_spill_experts)} experts` : "-"],
      ["NVMe capacity, mmap", "Not exported"],
    ];
    const rowsHtml = (rows) => rows.map((r) => Array.isArray(r)
      ? `<div class="row"><span>${esc(r[0])}</span><span>${esc(r[1])}</span></div>`
      : r).join("");
    const html = `
      <div class="kv-tier"><h4>GPU slots</h4>${rowsHtml(gpuRows)}${sl.length ? "" : '<div class="hint">No slots reported</div>'}</div>
      <div class="kv-tier"><h4>Pinned RAM parked</h4>${rowsHtml(parked)}</div>
      <div class="kv-tier"><h4>NVMe checkpoints</h4>${rowsHtml(nvme)}<div class="hint">Checkpoint state and NVMe cache hits are not exported</div></div>`;
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ F: fleet dock
  function stratBar(m, s) {
    const c = paintColors(), card = cardOf(m), ll = lastLive(s), e = eng(s);
    const on = s.active === m.name;
    const total = ll.vram_total || 0;
    let staticB = null, expertsB = null, kvB = null, note = "";
    if (card && card.all_but_drafter && card.all_but_drafter.bytes != null) {
      const pleB = (card.ple && card.ple.bytes) || 0;
      const expB = (card.components && card.components.experts && card.components.experts.bytes) || 0;
      staticB = Math.max(0, card.all_but_drafter.bytes - pleB - expB);
      expertsB = (on && e.expert_cache_mib != null) ? e.expert_cache_mib * 2 ** 20 : expB;
      kvB = total > 0 ? Math.max(0, total - staticB - expertsB) : null;
      note = on && e.expert_cache_mib != null ? "static from card, VRAM experts live, rest is KV budget and free" : "from card bytes, rest is KV budget and free";
    } else if (on && total > 0) {
      const used = ll.vram_used || 0;
      expertsB = (e.expert_cache_mib || 0) * 2 ** 20;
      staticB = Math.max(0, used - expertsB);
      kvB = Math.max(0, total - staticB - expertsB);
      note = "live VRAM split, no card";
    }
    if (total <= 0 || staticB == null) {
      return `<div class="strat" title="No card and no live VRAM total" aria-hidden="true"><i style="width:100%;background:var(--color-rule)"></i></div>`;
    }
    const seg = (b, col) => b > 0 ? `<i style="width:${Math.min(100, b / total * 100).toFixed(2)}%;background:${col}"></i>` : "";
    const title = `Static ${gib(staticB)}, VRAM experts ${gib(expertsB)}, KV budget and free ${gib(kvB)} of ${gib(total)}. ${note}.`;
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
    const speedTxt = liveTok != null ? `${n1(liveTok)} tok/s live` : mean ? `${n1(mean)} tok/s mean` : "-";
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
      <div class="bnum"><span>bpw <b>${bpw != null ? n1(bpw) : "-"}</b></span><span>KLD <b>${kld != null ? n5(kld) : "-"}</b></span><span>${esc(speedTxt)}</span></div>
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

  // used by app.js fleet cards too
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
    if (!$("deck-pane-xray") || $("deck-pane-xray").hidden) return;
    const c = paintColors(), h = D.telem && D.telem.header, arch = archInfo(s), t = D.telem, e = eng(s);
    const note = $("xray-arch-note");
    if (note) note.textContent = `${arch.family}. Static architecture schematic; the live cursor comes from the progress heartbeat.`;
    // swimlane schematic
    const canvas = $("xray-swim-canvas");
    if (canvas) {
      const ctx = canvas.getContext("2d");
      const dpr = Math.min(devicePixelRatio || 1, 2);
      const w = Math.max(320, Math.round(canvas.parentElement?.clientWidth || 900));
      const lanes = arch.key === "mistral5" ? arch.groups.map((g) => ({ name: g.name, color: css(g.color), n: g.n, note: g.note }))
        : arch.kinds && arch.kinds.length ? [
          { name: "GDN mixer", color: c.raised, kind: "GDN" },
          { name: arch.key === "qwen4exp" ? "QSA attention" : "gated attention", color: c.accent, kind: arch.key === "qwen4exp" ? "QSA" : "ATTN" },
          { name: arch.key === "qwen4exp" ? "MoE routed experts" : "dense SwiGLU FFN", color: c.ram, kind: "all" },
          { name: "Verify and MTP", color: c.loan, kind: "tail" },
        ] : [{ name: arch.family, color: c.raised, kind: "none" }];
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
      const detail = h ? h.stage_detail : null;
      const cur = (nL > 0 && detail != null && detail >= 0 && detail < nL) ? detail : -1;
      lanes.forEach((lane, i) => {
        const y = topPad + i * rowH;
        ctx.fillStyle = c.fg2; ctx.textAlign = "right";
        ctx.fillText(lane.name, labW - 10, y + rowH / 2);
        ctx.fillStyle = c.well; ctx.fillRect(labW, y + 3, tw, rowH - 6);
        if (lane.kind && lane.kind !== "none" && nL > 0) {
          const bw = tw / nL;
          ctx.fillStyle = lane.color;
          for (let l = 0; l < nL; l++) {
            const hit = lane.kind === "all" || arch.kinds[l] === lane.kind || (lane.kind === "tail" && l === nL - 1);
            if (!hit) continue;
            if (lane.kind === "tail" && l !== nL - 1) continue;
            ctx.beginPath(); ctx.roundRect(labW + l * bw + 1, y + 5, Math.max(1.5, bw - 2), rowH - 10, 1.5); ctx.fill();
          }
        } else if (lane.n) {
          const f = lane.n / (arch.nL || 1);
          ctx.fillStyle = lane.color;
          ctx.beginPath(); ctx.roundRect(labW + 2, y + 5, Math.max(2, tw * f - 4), rowH - 10, 2); ctx.fill();
        }
        if (cur >= 0 && nL > 0) {
          const x = Math.round(labW + ((cur + 0.5) / nL) * tw) + 0.5;
          ctx.strokeStyle = c.warn; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(x, topPad - 2); ctx.lineTo(x, ht - topPad + 2); ctx.stroke();
        }
      });
      ctx.textAlign = "left";
    }
    const timing = $("xray-timing");
    if (timing) {
      const rows = h ? [
        ["Live stage", h.stage || "-"],
        ["Detail layer", h.stage_detail >= 0 ? `${n0(h.stage_detail)} of ${n0(h.n_layers)}` : "-"],
        ["Prompt chunk", h.stage_chunk >= 0 ? "token " + n0(h.stage_chunk) : "-"],
        ["Beats, ticks", `${n0(h.stage_beats)}, ${n0(h.stage_ticks)}`],
        ["Stage age", h.stage_age_ms >= 0 ? secs(h.stage_age_ms / 1000) : "-"],
        ["Sublane timings, overlap", "Not exported"],
      ] : [
        ["Architecture", arch.family],
        ["Live cursor", "Waiting for the engine telemetry page"],
        ["Static structure", arch.key === "mistral5" ? "72 sublayers (counts from docs/models/mistral5.md)" : arch.nL ? `${arch.nL} layers (static schematic)` : "-"],
        ["Sublane timings, overlap", "Not exported"],
      ];
      const html = `<dl class="deck-kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd class="${v === "-" || k === "Sublane timings, overlap" ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>
        <p class="hint">${esc(arch.note)}</p>`;
      if (timing.dataset.html !== html) { timing.dataset.html = html; timing.innerHTML = html; }
    }
    const head = $("xray-head");
    if (head) {
      const html = `<div class="funnel-stages" aria-hidden="true">
          <span class="stage">Vocab</span><span class="stage-arrow">to</span><span class="stage on">2-bit shortlist</span><span class="stage-arrow">to</span><span class="stage">Full verify</span>
        </div>
        <dl class="deck-kv">
          <dt>Status</dt><dd class="dash">Planned for 0.6.1, not exported in 0.6.0</dd>
          <dt>Shortlist size, bytes</dt><dd class="dash">-</dd>
          <dt>Shortlist hit rate</dt><dd class="dash">-</dd>
          <dt>Verify rows per window</dt><dd class="dash">-</dd>
        </dl>
        <p class="hint">The 2-bit LM head shortlist is a 0.6.1 lever on the roadmap. The engine exports no head counter in 0.6.0, so every value stays a dash.</p>`;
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
      const rows = [
        ["Layers, experts per layer", h ? `${n0(h.n_layers)}, ${n0(h.n_experts)}` : "-"],
        ["Routed experts per token", h ? `${n0(h.n_routed)} of ${n0(h.n_experts)}` : "-"],
        ["QSA layers, interval", h ? `${n0(h.qsa_layers)}, every ${n0(h.qsa_interval)}` : "-"],
        ["Expert tiers", t ? `${n0(k.resident)} VRAM (${n0(k.prior)} prior, ${n0(k.adapted)} adapted), ${n0(k.pinned)} pinned, ${n0(k.spill)} spill` : "-"],
        ["SSD spill experts, bytes", h ? `${n0(h.ssd_spill_experts)}, ${gib(h.ssd_spill_bytes)}` : "-"],
        ["Expert slots live, full", h ? `${n0(h.slots_live)} of ${n0(h.slots_full)}` : (e.expert_slots != null ? `${n0(e.expert_slots)} slots` : "-")],
        ["Static architecture", staticNote],
        ["Activation sparsity, residual state", "Not exported (pending)"],
      ];
      const html = `<dl class="deck-kv">${rows.map(([k2, v]) => `<dt>${esc(k2)}</dt><dd class="${v === "-" || String(v).includes("Not exported") ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
      if (sparse.dataset.html !== html) { sparse.dataset.html = html; sparse.innerHTML = html; }
    }
    const sched = $("xray-sched");
    if (sched) {
      const lr = lastLive(s), sl = slots(s);
      const live = [
        ["Slots live, full", h ? `${n0(h.slots_live)} of ${n0(h.slots_full)}` : "-"],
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
    void stats;
  }

  // ------------------------------------------------------------------------------------------------ Fleet & Gates: isometric column
  function renderMemoryColumn(s) {
    const canvas = $("iso-canvas"), read = $("iso-read");
    if (!canvas || !read) return;
    const c = paintColors(), h = D.telem && D.telem.header, lr = lastLive(s), m = activeModel(s), e = eng(s), card = cardOf(m);
    const gpu = (s.static && s.static.gpus && s.static.gpus[0]) || null;
    const vramTotal = (h && h.vram_total) || lr.vram_total || (gpu && gpu.mem_total) || 0;
    const r = ribbonData(s);
    let vramBands = [], vramGhost = true;
    if (r.segs.length && r.total > 0) {
      vramGhost = false;
      vramBands = r.segs.filter((x) => x.b > x.a).map((x) => ({ f0: Math.max(0, Math.min(1, x.a)), f1: Math.max(0, Math.min(1, x.b)), color: x.color, hatch: !!x.hatch }));
    }
    // Tier 2: pinned DDR5 and host RAM
    const ramTotal = lr.ram_total || 0;
    let ramBands = [], ramGhost = true;
    if (ramTotal > 0) {
      if (h && h.ram_pinned != null) {
        ramGhost = false;
        const pinned = Math.max(0, Math.min(ramTotal, h.ram_pinned));
        const used = Math.max(0, Math.min(ramTotal, lr.ram_used || pinned));
        const other = Math.max(0, used - pinned);
        const free = Math.max(0, ramTotal - used);
        let x = 0;
        for (const [b, col, hat] of [[pinned, c.ram, false], [other, c.static, false], [free, c.free, false]]) {
          if (b > 0) { ramBands.push({ f0: x / ramTotal, f1: (x + b) / ramTotal, color: col, hatch: hat }); x += b; }
        }
      } else if (lr.ram_used != null) {
        ramGhost = false;
        const used = Math.max(0, Math.min(ramTotal, lr.ram_used));
        ramBands.push({ f0: 0, f1: used / ramTotal, color: c.static, hatch: false });
        if (ramTotal - used > 0) ramBands.push({ f0: used / ramTotal, f1: 1, color: c.free, hatch: false });
      }
    }
    // Tier 3: SSD spill share of host bytes; disk capacity is not exported
    let nvmeBands = [], nvmeGhost = true;
    if (h && h.ssd_spill_bytes != null) {
      const spill = h.ssd_spill_bytes, pinned = h.ram_pinned || 0;
      if (spill > 0 && spill + pinned > 0) {
        nvmeGhost = false;
        nvmeBands.push({ f0: 0, f1: Math.max(0.01, spill / (spill + pinned)), color: c.ssd, hatch: true });
      }
    }
    const notes = {
      vram: h && h.vram_total ? `${gib(h.vram_used)} used, ${gib(h.arena_mapped)} mapped` : (vramTotal ? `${gib(lr.vram_used || 0)} used of ${gib(vramTotal)} (NVML)` : "not exported"),
      ram: h && h.ram_pinned != null ? `${gib(h.ram_pinned)} pinned, ${gib(lr.ram_used || 0)} used of ${gib(ramTotal)}` : (ramTotal ? `${gib(lr.ram_used || 0)} used of ${gib(ramTotal)} (NVML); pinned not exported` : "not exported"),
      nvme: h && h.ssd_spill_bytes != null ? `${gib(h.ssd_spill_bytes)} spill, ${n0(h.ssd_spill_experts)} experts; capacity not exported` : "not exported",
    };
    HC.isoColumn(canvas, { tiers: { vram: { bands: vramBands, ghost: vramGhost, rings: true }, ram: { bands: ramBands, ghost: ramGhost }, nvme: { bands: nvmeBands, ghost: nvmeGhost } }, notes });
    const cardsB = card && card.all_but_drafter ? gib(card.all_but_drafter.bytes) : "-";
    const k = sumTiers(D.telem);
    const rows = (items) => items.map(([k2, v, src]) => `<div class="iso-row"><span>${esc(k2)}</span><b class="num">${esc(v)}</b><span class="iso-src">${esc(src)}</span></div>`).join("");
    const html = `
      <div class="iso-tier"><h4>Tier 1, RTX 4090, 24.0 GiB VRAM</h4>${rows([
        ["VRAM used of total", h && h.vram_total ? `${gib(h.vram_used)} of ${gib(h.vram_total)}` : (vramTotal ? `${gib(lr.vram_used || 0)} of ${gib(vramTotal)}` : "-"), h ? "telemetry" : (vramTotal ? "NVML" : "-")],
        ["Arena mapped", h ? gib(h.arena_mapped) : "-", h ? "telemetry" : "-"],
        ["Head slabs", h ? gib(h.arena_head) : "-", h ? "telemetry" : "-"],
        ["Elastic zone", h ? gib(h.arena_elastic) : "-", h ? "telemetry" : "-"],
        ["Tail experts, prompt loan", h ? `${gib(h.arena_tail)}, ${gib(h.loaned)}` : "-", h ? "telemetry" : "-"],
        ["Guard reserve", h ? mib(h.guard_reserve) : "-", h ? "telemetry" : "-"],
        ["Static trunk, verify scratch", "-", h ? "not exported" : "-"],
        ["Card static body", cardsB, card ? "card" : "-"],
        ["Expert slots", h ? `${n0(h.slots_live)} of ${n0(h.slots_full)}` : (e.expert_slots != null ? n0(e.expert_slots) : "-"), h ? "telemetry" : (e.expert_slots != null ? "engine" : "-")],
      ])}</div>
      <div class="iso-tier"><h4>Tier 2, pinned DDR5, 64 GiB</h4>${rows([
        ["Pinned expert RAM", h ? gib(h.ram_pinned) : "-", h ? "telemetry" : "-"],
        ["Host RAM used of total", lr.ram_used != null ? `${gib(lr.ram_used)} of ${gib(lr.ram_total)}` : "-", lr.ram_used != null ? "NVML" : "-"],
        ["PCIe 4.0 x16, host to card", lr.pcie_rx != null ? `${n1(lr.pcie_rx)} MB/s` : "-", lr.pcie_rx != null ? "NVML" : "-"],
        ["Pinned experts, spill", h ? `${n0(k.pinned)} pinned, ${n0(k.spill)} spill` : "-", h ? "telemetry" : "-"],
        ["CPU expert pool", "-", h ? "not exported" : "-"],
      ])}</div>
      <div class="iso-tier"><h4>Tier 3, NVMe .halo mmap, PLE store</h4>${rows([
        ["SSD expert spill", h ? `${gib(h.ssd_spill_bytes)}, ${n0(h.ssd_spill_experts)} experts` : "-", h ? "telemetry" : "-"],
        ["Spill share of host bytes", h && h.ssd_spill_bytes + (h.ram_pinned || 0) > 0 ? pct(h.ssd_spill_bytes / (h.ssd_spill_bytes + (h.ram_pinned || 0))) : "-", h ? "telemetry" : "-"],
        ["NVMe capacity, mmap state", "-", h ? "not exported" : "-"],
        ["PLE store", "-", "not exported"],
      ])}</div>`;
    if (read.dataset.html !== html) { read.dataset.html = html; read.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ entry
  function render(s, stats) {
    if (!s || document.hidden) return;
    D.lastState = s;
    D.lastStats = stats || D.lastStats || null;
    const xray = D.mode === "xray";
    if (xray) {
      renderXray(s, D.lastStats);
      return;
    }
    renderRibbon(s);
    renderColumn(s);
    renderFunnel(s);
    renderRoofline(s);
    renderSpine(s);
    renderKV(s);
    renderBlades(s, D.lastStats);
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
    if (D.lastState && !document.hidden) render(D.lastState, D.lastStats);
  }

  function bind() {
    const row = $("lens-row");
    if (row) row.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-lens]");
      if (!b) return;
      D.lens = b.dataset.lens;
      if (D.lastState) render(D.lastState, D.lastStats);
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
    document.addEventListener("visibilitychange", () => { if (!document.hidden && D.lastState) render(D.lastState, D.lastStats); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.HCDeck = { applyFrame, clearTelem, render, metaHtml, bladeState: leaseStateText, renderMemoryColumn, arch: archInfo, setMode };
})();
