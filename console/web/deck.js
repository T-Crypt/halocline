// Halocline Console: the Glass-Box Engine Observatory (Command Deck).
// Local-host safe: Canvas 2D only, CPU Uint8Array/Uint32Array pixels, redrawn on SSE ticks, never while hidden.
// Every figure is real data from /api/stream, /metrics, NVML telemetry, fleet meta and <pack>.card.json; anything
// the engine does not export yet renders as a dash, never as a guess.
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

  const D = {
    lens: "strat",
    telem: null,            // {header, cells, prior, vramPerLayer, nLayers, nExperts}
    prevPayload: null,      // Uint8Array basis for the next XOR frame
    chain: Promise.resolve(),
    lastSeq: -1,
    lastState: null,
    order: null,
    colors: null,
  };
  const TIER = ["SSD spill", "Pinned DDR5", "VRAM prior", "VRAM adapted or loaned"];
  const TIER_VAR = ["--water-ssd", "--water-ram", "--water-vram", "--water-foam"];

  function paintColors() {
    if (!D.colors) {
      D.colors = {
        static: css("--s3"), head: css("--s4"), tail: css("--s2"), loan: css("--water-loan"),
        guard: css("--s5"), squat: css("--color-bad"), free: css("--color-rule"),
        grid: css("--color-grid"), rule: css("--color-rule-2"), fg: css("--color-ink"), fg2: css("--color-ink-2"),
        fg3: css("--color-muted"), good: css("--color-good"), warn: css("--color-warn"),
        accent: css("--color-accent"), bad: css("--color-bad"), raised: css("--color-raised"),
        panel2: css("--color-panel-2"), well: css("--color-well"),
      };
    }
    return D.colors;
  }

  // ------------------------------------------------------------------------------------------------ frame decode
  function clearTelem() {
    D.telem = null;
    D.prevPayload = null;
    D.lastSeq = -1;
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
  const live = (s) => (s && s.metrics && s.metrics.live) || {};
  const lastLive = (s) => (s && s.live && s.live.length ? s.live[s.live.length - 1] : {}) || {};
  const reqs = (s) => ((s && s.metrics && s.metrics.requests) || []).slice().sort((a, b) => (a.time || 0) - (b.time || 0));
  const slots = (s) => (s && s.slots) || [];
  const cardOf = (m) => (m && m.card) || null;
  const leasePill = (s, m) => (s && s.leases && s.leases[m.name]) || null;

  function leaseStateText(st) {
    const x = String(st || "").toLowerCase();
    if (!x) return "-";
    return x.charAt(0).toUpperCase() + x.slice(1);
  }

  // ------------------------------------------------------------------------------------------------ A: VMM arena ribbon
  function renderRibbon(s) {
    const c = paintColors();
    const canvas = $("deck-ribbon-canvas"), legend = $("deck-ribbon-legend"), note = $("deck-ribbon-note");
    if (!canvas) return;
    const ll = lastLive(s), e = eng(s), h = D.telem && D.telem.header;
    const holders = (s && s.holders) || [];
    const squatMb = holders.filter((x) => !x.ours).reduce((a, x) => a + (Number(x.mib) || 0), 0);
    const squat = squatMb * 2 ** 20;
    let total = 0, segments = [], legendItems = [], noteText = "";
    if (h && h.vram_total > 0) {
      total = h.vram_total;
      const used = Math.max(0, Math.min(total, h.vram_used || 0));
      const mapped = Math.max(0, Math.min(used, h.arena_mapped || 0));
      const head = Math.max(0, Math.min(mapped, h.arena_head || 0));
      const granule = Math.max(0, mapped - head);
      const loan = Math.max(0, Math.min(granule, h.loaned || 0));
      const guard = Math.max(0, Math.min(total, h.guard_reserve || 0));
      const other = Math.max(0, used - mapped - squat);
      let x = 0;
      const push = (bytes, color, label) => {
        if (!(bytes > 0) || total <= 0) return;
        const w = bytes / total;
        segments.push({ a: x, b: x + w, color });
        x += w;
        legendItems.push([color, label]);
      };
      push(other, c.static, `weights, KV and workspace ${gib(other)}`);
      push(squat, c.squat, `other programs ${mib(squat)}`);
      push(head, c.head, `fixed head slabs ${gib(head)}`);
      if (granule > loan) push(granule - loan, c.tail, `granule zone ${gib(granule - loan)}`);
      push(loan, c.loan, `prompt loan ${gib(loan)}`);
      if (guard) segments.push({ a: Math.max(0, 1 - guard / total), b: 1, color: c.guard });
      if (guard) legendItems.push([c.guard, `guard reserve ${mib(guard)}`]);
      const markers = [];
      const gi = 2 ** 30 / total;
      for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: c.rule, y0: 0.72, y1: 1 });
      HC.ribbon(canvas, { width: 1024, height: 40, segments, markers, background: c.well });
      noteText = `${gib(h.arena_mapped)} of ${gib(h.arena_full)} mapped, ${n0(h.slots_live)} of ${n0(h.slots_full)} slots, elastic tail ${gib(h.arena_elastic)}, KV ${n0(h.kv_cells)}${h.kv_ceiling ? " of " + n0(h.kv_ceiling) : ""} cells, pinned RAM ${gib(h.ram_pinned)}, SSD spill ${gib(h.ssd_spill_bytes)}`;
    } else {
      total = ll.vram_total || 0;
      const used = ll.vram_used || 0;
      const exp = (e.expert_cache_mib || 0) * 2 ** 20;
      if (total > 0) {
        const rest = Math.max(0, used - exp - squat);
        let x = 0;
        const push = (bytes, color, label) => {
          if (!(bytes > 0) || total <= 0) return;
          const w = Math.min(1 - x, bytes / total);
          if (w <= 0) return;
          segments.push({ a: x, b: x + w, color });
          x += w;
          legendItems.push([color, label]);
        };
        push(rest, c.static, `weights and workspace ${gib(rest)}`);
        push(squat, c.squat, `other programs ${mib(squat)}`);
        push(exp, c.head, `expert cache ${gib(exp)}`);
        const markers = [];
        const gi = 2 ** 30 / total;
        for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: c.rule, y0: 0.72, y1: 1 });
        HC.ribbon(canvas, { width: 1024, height: 40, segments, markers, background: c.well });
      } else {
        HC.ribbon(canvas, { width: 1024, height: 40, segments: [], markers: [], background: c.well });
      }
      noteText = total > 0
        ? "Engine page absent. NVML VRAM and the expert cache only; slabs, loans, KV cells and the guard reserve show dashes."
        : "No card reading and no engine page yet.";
    }
    if (legend) legend.innerHTML = legendItems.map(([col, label]) => `<span><i style="--c:${col}"></i>${esc(label)}</span>`).join("") +
      `<span><i style="--c:${c.free}"></i>free ${total ? gib(Math.max(0, total - (ll.vram_used || h.vram_used || 0))) : "-"}</span>`;
    if (note) note.textContent = noteText;
  }

  // ------------------------------------------------------------------------------------------------ B: the Halocline column
  function recordStats(s, h, t) {
    const el = $("wc-stats");
    if (!el) return;
    let resident = 0, prior = 0, adapted = 0, pinned = 0, spill = 0;
    const n = t.nLayers * t.nExperts;
    for (let i = 0; i < n; i++) {
      const cell = t.cells[i] || 0, tier = cell >> 6;
      if (tier >= 2) { resident++; if (tier === 2) prior++; else adapted++; }
      else if (tier === 1) pinned++;
      else spill++;
    }
    const nMinus = n || 1;
    const policy = ["measured", "dense fixed", "sparse fixed"][h.draft_policy] || "-";
    const stats = [
      ["Resident in VRAM", `${pct(resident / nMinus)}`, `${n0(resident)} of ${n0(n)}`],
      ["Prior and adapted", `${n0(prior)} / ${n0(adapted)}`, "prior / adapted experts"],
      ["Pinned DDR5 zone", `${n0(pinned)}`, "experts in host RAM"],
      ["SSD spill floor", `${n0(spill)}`, `${gib(h.ssd_spill_bytes)} exported`],
      ["Prompt loan", h.loaned ? gib(h.loaned) : "0.00 GiB", "arena bytes on loan"],
      ["KV cells", `${n0(h.kv_cells)}`, h.kv_ceiling ? `of ${n0(h.kv_ceiling)} ceiling` : "no ceiling exported"],
      ["Draft window", h.spec_S ? `S ${h.spec_S}` : "-", h.spec_S ? `MTP ${h.spec_S_mtp || "-"}, ${policy}` : "not exported"],
      ["Async swaps", `${n0(h.xq_swapped)}`, `noplace ${n0(h.xq_noplace)}, ${h.xq_saturated ? "saturated" : "no saturation"}`],
    ];
    const html = stats.map(([label, val, sub]) =>
      `<div class="wc-stat"><span>${esc(label)}</span><b>${esc(val)}</b><span>${esc(sub)}</span></div>`).join("");
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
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
      if (meta) meta.textContent = "No telemetry page for this model yet";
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
    const lensName = D.lens === "strat" ? "water column" : D.lens === "canon" ? "canonical id" : "prior drift";
    if (meta) meta.textContent = `${t.nLayers} layers, ${t.nExperts} experts, lens ${lensName}. xq swapped ${n0(h.xq_swapped)}, noplace ${n0(h.xq_noplace)}, ${h.xq_saturated ? "saturated" : "not saturated"}, ${h.xq_stage ? "in flight at stage " + n0(h.xq_stage) : "no swap in flight"}`;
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
    const canvas = $("spine-canvas"), info = $("spine-info");
    if (!canvas || !info) return;
    const c = paintColors(), h = D.telem && D.telem.header;
    const ctx = canvas.getContext("2d");
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(280, Math.round(canvas.parentElement?.clientWidth || 560));
    const ht = 104;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(ht * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(ht * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, ht);
    const nL = h ? h.n_layers : 0, qi = h ? h.qsa_interval : 0;
    if (nL > 0) {
      const pad = 12, top = 16, bh = 40, bw = (w - pad * 2) / nL;
      const detail = h.stage_detail;
      const cursor = (detail != null && detail >= 0 && detail < nL) ? detail : -1;
      for (let l = 0; l < nL; l++) {
        const qsa = qi > 0 && (l % qi === qi - 1);
        const x = Math.round(pad + l * bw) + 1, bwid = Math.max(2, Math.round(bw - 2));
        ctx.fillStyle = l === cursor ? c.warn : qsa ? c.accent : c.raised;
        ctx.beginPath();
        ctx.roundRect(x, top, bwid, bh, 2);
        ctx.fill();
      }
      ctx.fillStyle = c.fg2; ctx.font = '11px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "middle";
      ctx.textAlign = "left"; ctx.fillText("0", pad, top + bh + 14);
      ctx.textAlign = "right"; ctx.fillText(String(nL - 1), w - pad, top + bh + 14);
      ctx.textAlign = "left";
      ctx.fillStyle = c.fg3;
      const note = qi > 0 ? `QSA every ${qi} layers, ${h.qsa_layers} QSA layers, GDN the rest` : `${nL} layers`;
      ctx.fillText(note, pad, 7);
      if (cursor >= 0) { ctx.textAlign = "right"; ctx.fillStyle = c.warn; ctx.fillText(`Layer ${cursor}`, w - pad, 7); ctx.textAlign = "left"; }
    } else {
      ctx.fillStyle = c.fg3; ctx.font = '12px "Geist", sans-serif'; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("Layer spine appears when the engine exports its page", w / 2, ht / 2);
      ctx.textAlign = "left";
    }
    const ll = live(s), e = eng(s);
    const rows = h ? [
      ["Stage", h.stage || "-"],
      ["Detail layer", h.stage_detail >= 0 ? n0(h.stage_detail) : "-"],
      ["Prompt chunk", h.stage_chunk >= 0 ? "token " + n0(h.stage_chunk) : "-"],
      ["Beats, ticks", `${n0(h.stage_beats)}, ${n0(h.stage_ticks)}`],
      ["Stage age", h.stage_age_ms >= 0 ? secs(h.stage_age_ms / 1000) : "-"],
    ] : [
      ["Stage", "Waiting for the engine telemetry page"],
      ["Load state", s.active ? `${ll.state || "-"}${e.expert_slots != null ? ", " + n0(e.expert_slots) + " slots" : ""}` : "No model on the card"],
      ["QSA bypass, k_mid_ada, PLE", "Not exported"],
    ];
    const html = `<dl class="deck-kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd class="${v === "-" ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
    if (info.dataset.html !== html) { info.dataset.html = html; info.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ D: verify funnel + roofline
  function renderFunnel(s) {
    const canvas = $("funnel-canvas"), info = $("funnel-info");
    if (!canvas || !info) return;
    const c = paintColors(), h = D.telem && D.telem.header, e = eng(s), r = reqs(s).slice(-1)[0] || null;
    const S = (h && h.spec_S) || e.spec || 0;
    const Smtp = (h && h.spec_S_mtp) || e.mtp_max || S;
    const policy = h ? ["measured", "dense fixed", "sparse fixed"][h.draft_policy] || "-" : "-";
    const draftKind = e.drafter || (e.host_weight_bytes != null ? "-" : (e.spec ? "MTP" : "-"));
    const ctx = canvas.getContext("2d");
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(280, Math.round(canvas.parentElement?.clientWidth || 380));
    const ht = 124;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(ht * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(ht * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, ht);
    const pad = 12, half = (w - pad * 3) / 2;
    const lx = pad, rx = pad * 2 + half;
    ctx.font = '11px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "top";
    // verify survival by position
    ctx.fillStyle = c.fg2; ctx.fillText(`Verify S ${S || "-"}, MTP ${Smtp || "-"}`, lx, 4);
    const n = Math.max(1, Math.min(S || 8, 8));
    const bw = (half - 4) / n;
    for (let i = 0; i < n; i++) {
      const x = lx + i * bw + 2, y = 24, bh = 54;
      ctx.strokeStyle = c.rule; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(x + 0.5, y + 0.5, Math.max(2, bw - 5), bh, 2); ctx.stroke();
      ctx.fillStyle = c.fg3; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("-", x + (bw - 5) / 2, y + bh / 2);
      ctx.textBaseline = "top"; ctx.fillText(`p${i + 1}`, x + (bw - 5) / 2, y + bh + 6);
    }
    ctx.textAlign = "left"; ctx.fillStyle = c.fg3; ctx.textBaseline = "top";
    ctx.fillText("Per-position survival not exported", lx, ht - 13);
    // window cost bars
    ctx.fillStyle = c.fg2; ctx.fillText("Window cost, measured policy", rx, 4);
    const costs = (h && h.draft_cost_us) || [];
    let maxUs = 0;
    for (let t = 1; t <= Math.min(16, costs.length - 1); t++) if (costs[t] > maxUs) maxUs = costs[t];
    const nw = Math.max(1, Math.min(16, S || 8));
    const cw = half / nw;
    for (let t = 1; t <= nw; t++) {
      const us = costs[t] || 0;
      const x = rx + (t - 1) * cw + 2, bh = maxUs > 0 ? Math.max(2, Math.round((us / maxUs) * 50)) : 0;
      if (us > 0) {
        ctx.fillStyle = c.accent;
        ctx.beginPath(); ctx.roundRect(x, 86 - bh, Math.max(2, cw - 6), bh, [2, 2, 0, 0]); ctx.fill();
      } else {
        ctx.fillStyle = c.rule;
        ctx.fillRect(x, 85, Math.max(2, cw - 6), 1);
      }
      ctx.fillStyle = c.fg3; ctx.textAlign = "left"; ctx.fillText(`t${t}`, x, 92);
    }
    const lr = lastLive(s);
    const costNow = costs[Math.min(S || 8, 16)] || 0;
    const rows = [
      ["Drafts last request", r && r.drafts_offered != null ? `${n0(r.drafts_accepted)} of ${n0(r.drafts_offered)} kept, ${pct(r.drafts_accepted / r.drafts_offered)}` : "-"],
      ["Mean draft, window", slots(s).some((x) => x.draft_len != null) ? `${n1(Math.max(...slots(s).map((x) => x.draft_len || 0)))}` : "-"],
      ["Drafter, policy", `${draftKind || "-"}, ${policy}`],
      ["Window cost at S", costNow > 0 ? `${n1(costNow / 1000)} ms` : "-"],
      ["PCIe host to card", lr.pcie_rx != null ? `${n1(lr.pcie_rx)} MB/s` : "-"],
      ["Not exported", "VRAM bytes per window, DDR5 spill traffic"],
    ];
    const html = `<dl class="deck-kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd class="${v === "-" || String(v).startsWith("VRAM bytes") ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
    if (info.dataset.html !== html) { info.dataset.html = html; info.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ E: KV and conversation tree
  function renderKV(s) {
    const el = $("kv-tree");
    if (!el) return;
    const e = eng(s), m = (s && s.metrics) || {}, cv = m.conversation || {}, t = m.totals || {};
    const sl = slots(s);
    const active = sl.length
      ? sl.map((x) => `<div class="row"><span>Slot ${esc(x.id)}</span><span>${esc(x.state || "-")}, ${tok(x.ctx_used)} of ${tok(x.n_ctx)}</span></div>`).join("")
      : '<div class="row"><span>Slots</span><span>-</span></div>';
    const parked = [
      ["Parked", cv.parked != null ? `${n0(cv.parked)} chats, ${gib(cv.bytes)}` : "-"],
      ["Evictions", cv.evictions != null ? n0(cv.evictions) : "-"],
      ["Last restore", cv.restored != null ? `${tok(cv.restored)} tokens${cv.restored_ms != null ? ", " + secs(cv.restored_ms / 1000) : ""}` : "-"],
      ["Cache budget", e.conversation_cache_mib != null ? `${e.conversation_cache_mib} MiB, ${e.conversation_cache_slots ?? "-"} slots` : "-"],
    ];
    const reuse = t.prompt ? t.reused / t.prompt : null;
    const kv = [
      ["Active KV", e.kv_resident != null ? `${n0(e.kv_resident)} cells resident` : "-"],
      ["Format, MTP", `${dash(e.kv)} / ${e.mtp_kv ? esc(e.mtp_kv) : "-"}`],
      ["Elastic ceiling", e.elastic_kv_ceiling != null ? `${n0(e.elastic_kv_ceiling)} cells` : "-"],
      ["Prefix reuse", reuse != null ? `${pct(reuse)}, ${tok(t.reused)} of ${tok(t.prompt)}` : "-"],
      ["NVMe checkpoints", "-"],
    ];
    const html = `
      <div class="kv-tier"><h4>Active slots</h4>${active}${sl.length ? "" : '<div class="hint">No slots reported</div>'}</div>
      <div class="kv-tier"><h4>Parked conversations in RAM</h4>${parked.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span>${v === "-" ? "-" : v}</span></div>`).join("")}</div>
      <div class="kv-tier"><h4>KV and checkpoints</h4>${kv.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("")}<div class="hint">NVMe checkpoint status is not exported yet</div></div>`;
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  // ------------------------------------------------------------------------------------------------ F: compact fleet blades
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

  function blade(m, s, idx) {
    const sp = m.specs || {}, card = cardOf(m), pill = leasePill(s, m);
    const col = `var(--s${(idx % 6) + 1})`;
    const bpw = card && card.body ? card.body.bpw : null;
    const kld = card ? card.kld : null;
    const lease = m.lease || null;
    let pillHtml = "";
    if (pill) {
      const extra = [pill.priority, pill.turn_s ? "turn " + secs(pill.turn_s) : null].filter(Boolean).join(", ");
      pillHtml = `<span class="pill lease" data-state="${esc(pill.state || "")}" title="${esc([pill.engine, pill.source, extra].filter(Boolean).join(", "))}">${esc(leaseStateText(pill.state))}${extra ? ", " + esc(extra) : ""}</span>`;
    } else if (lease) {
      pillHtml = `<span class="pill lease" title="Berth status unavailable">Lease -</span>`;
    }
    const sub = [sp.quant || "?", sp.params || "?", sp.context ? tok(sp.context) : "ctx ?", sp.kv || "?"].join(", ");
    return `<div class="blade ${s.active === m.name ? "on" : ""}" style="--c:${col}" data-blade="${esc(m.name)}">
      <div class="bh"><span class="dot" data-s="${esc(m.state)}"></span><span class="bn">${esc(m.label || m.name)}</span></div>
      <div class="bsub">${esc(sub)}</div>
      <div class="bnum"><span>bpw <b>${bpw != null ? n1(bpw) : "-"}</b></span><span>KLD <b>${kld != null ? n5(kld) : "-"}</b></span><span class="st">${esc(m.state || "-")}</span></div>
      ${pillHtml ? `<div class="state-line">${pillHtml}</div>` : ""}
      ${stratBar(m, s)}
    </div>`;
  }

  function renderBlades(s) {
    const el = $("deck-fleet");
    if (!el) return;
    const html = (s.models || []).map((m, i) => blade(m, s, i)).join("");
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  // used by app.js full fleet cards too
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

  // ------------------------------------------------------------------------------------------------ entry
  function render(s) {
    if (!s || document.hidden) return;
    D.lastState = s;
    renderColumn(s);
    renderFunnel(s);
    renderRibbon(s);
    renderSpine(s);
    renderKV(s);
    renderBlades(s);
  }

  function bind() {
    const row = $("lens-row");
    if (row) row.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-lens]");
      if (!b) return;
      D.lens = b.dataset.lens;
      if (D.lastState) render(D.lastState);
    });
    const stage = $("wc-stage");
    if (stage) {
      stage.addEventListener("pointermove", hoverColumn);
      stage.addEventListener("pointerleave", leaveColumn);
      stage.addEventListener("pointercancel", leaveColumn);
    }
    document.addEventListener("visibilitychange", () => { if (!document.hidden && D.lastState) render(D.lastState); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.HCDeck = { applyFrame, clearTelem, render, metaHtml, bladeState: leaseStateText };
})();
