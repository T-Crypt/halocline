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
  const TIER = ["SSD spill", "pinned DDR5", "VRAM prior", "VRAM adapted/loaned"];

  function paintColors() {
    if (!D.colors) {
      D.colors = {
        static: css("--accent"), head: css("--s4"), tail: css("--s3"), loan: css("--warn"),
        guard: css("--s5"), squat: css("--bad"), free: "rgba(127,247,232,0.06)", grid: css("--grid"),
        fg: css("--fg-2"), fg3: css("--fg-3"), good: css("--good"), warn: css("--warn"),
        a2: css("--accent-2"), s6: css("--s6"), s5: css("--s5"), s4: css("--s4"), s3: css("--s3"),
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
    if (x === "active") return "HOT";
    if (x === "draining" || x === "releasing") return "DRAINING";
    if (x === "parking") return "PARKING";
    if (x === "parked") return "PARKED";
    if (x === "waiting") return "WAITING";
    if (x === "stuck") return "STUCK";
    return st ? x.toUpperCase() : "-";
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
      push(other, c.static, `weights + KV + workspace ${gib(other)}`);
      push(squat, c.squat, `other programs ${mib(squat)}`);
      push(head, c.head, `fixed head slabs ${gib(head)}`);
      if (granule > loan) push(granule - loan, c.tail, `granule zone ${gib(granule - loan)}`);
      push(loan, c.loan, `prompt loan ${gib(loan)}`);
      if (guard) segments.push({ a: Math.max(0, 1 - guard / total), b: 1, color: c.guard });
      if (guard) legendItems.push([c.guard, `guard reserve ${mib(guard)}`]);
      const markers = [];
      const gi = 2 ** 30 / total;
      for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: "rgba(127,247,232,0.18)" });
      HC.ribbon(canvas, { width: 1024, height: 36, segments, markers, background: "#03121a" });
      noteText = `arena ${gib(h.arena_mapped)} mapped / ${gib(h.arena_full)} full (${n0(h.slots_live)} of ${n0(h.slots_full)} slots) · elastic tail ${gib(h.arena_elastic)} · KV ${n0(h.kv_cells)}${h.kv_ceiling ? " / " + n0(h.kv_ceiling) + " cells" : ""} · RAM pinned ${gib(h.ram_pinned)} · SSD spill ${gib(h.ssd_spill_bytes)}`;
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
        push(rest, c.static, `weights + workspace ${gib(rest)}`);
        push(squat, c.squat, `other programs ${mib(squat)}`);
        push(exp, c.head, `expert cache ${gib(exp)}`);
        const markers = [];
        const gi = 2 ** 30 / total;
        for (let t = 1; t * gi < 0.999; t++) markers.push({ x: t * gi, color: "rgba(127,247,232,0.18)" });
        HC.ribbon(canvas, { width: 1024, height: 36, segments, markers, background: "#03121a" });
      } else {
        HC.ribbon(canvas, { width: 1024, height: 36, segments: [], markers: [], background: "#03121a" });
      }
      noteText = "engine telemetry page not present · fixed head slabs, elastic tail, loan, KV cells and guard reserve show dashes";
    }
    if (legend) legend.innerHTML = legendItems.map(([col, label]) => `<span><i style="--c:${col}"></i>${esc(label)}</span>`).join("") +
      `<span><i style="--c:${c.free}"></i>free ${total ? gib(Math.max(0, total - (ll.vram_used || h.vram_used || 0))) : "-"}</span>`;
    if (note) note.textContent = noteText;
  }

  // ------------------------------------------------------------------------------------------------ B: water column
  function renderWater(s) {
    const wrap = $("wc-img"), overlay = $("wc-overlay"), empty = $("wc-empty"), read = $("wc-read"), meta = $("wc-meta");
    if (!wrap || !overlay) return;
    const t = D.telem;
    if (!t) {
      if (empty) { empty.hidden = false; empty.textContent = "No engine telemetry page for this model yet: /dev/shm/halo-telem-<port> is absent (Phase 2 exports it). The palette, lenses and structure are ready."; }
      wrap.style.visibility = "hidden"; overlay.style.visibility = "hidden";
      if (read) read.textContent = "hover: -";
      if (meta) meta.textContent = "cells: - · L x E: -";
      D.order = null;
      return;
    }
    if (empty) empty.hidden = true;
    wrap.style.visibility = "visible"; overlay.style.visibility = "visible";
    const h = t.header;
    const res = HC.waterColumn(wrap, overlay, {
      cells: t.cells, prior: t.prior, nLayers: t.nLayers, nExperts: t.nExperts,
      lens: D.lens, vramPerLayer: t.vramPerLayer, quota: null, swaps: h.xq_now || 0,
    });
    D.order = res.order;
    if (meta) meta.textContent = `${t.nLayers} layers x ${t.nExperts} experts · lens ${D.lens === "strat" ? "water column" : D.lens === "canon" ? "canonical id" : "prior drift"} · xq: swapped ${n0(h.xq_swapped)} · noplace ${n0(h.xq_noplace)} · saturated ${h.xq_saturated ? "yes" : "no"} · in flight ${h.xq_stage ? "stage " + n0(h.xq_stage) : "no"}`;
    for (const b of document.querySelectorAll("#lens-row button[data-lens]")) b.setAttribute("aria-pressed", String(b.dataset.lens === D.lens));
  }

  function hoverWater(ev) {
    const t = D.telem, wrap = $("wc-img"), read = $("wc-read");
    if (!t || !wrap || !read) return;
    const r = wrap.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const x = Math.max(0, Math.min(0.9999, (ev.clientX - r.left) / r.width));
    const y = Math.max(0, Math.min(0.9999, (ev.clientY - r.top) / r.height));
    const l = Math.floor(x * t.nLayers), row = Math.floor(y * t.nExperts);
    const e = (D.lens === "strat" && D.order) ? D.order[l * t.nExperts + row] : row;
    const i = l * t.nExperts + e;
    const cell = t.cells[i] || 0, tier = cell >> 6, heat = cell & 63;
    const priorBit = t.prior && ((t.prior[i >> 3] >> (i & 7)) & 1) === 1;
    read.textContent = `layer ${l} · expert ${e} · slot - · tier ${TIER[tier]} · heat ${heat}/63 · prior ${priorBit ? "yes" : "no"}`;
  }

  // ------------------------------------------------------------------------------------------------ C: spine + progress
  function renderSpine(s) {
    const canvas = $("spine-canvas"), info = $("spine-info");
    if (!canvas || !info) return;
    const c = paintColors(), h = D.telem && D.telem.header;
    const e = eng(s), ll = live(s);
    const ctx = canvas.getContext("2d");
    const w = Math.max(320, Math.min(1200, Math.round(canvas.parentElement?.clientWidth || 640)));
    const ht = 118;
    if (canvas.width !== w || canvas.height !== ht) { canvas.width = w; canvas.height = ht; }
    ctx.fillStyle = "#03121a"; ctx.fillRect(0, 0, w, ht);
    const nL = h ? h.n_layers : 0, qi = h ? h.qsa_interval : 0;
    if (nL > 0) {
      const pad = 6, bw = (w - pad * 2) / nL;
      const detail = h.stage_detail;
      const cursor = (detail != null && detail >= 0 && detail < nL) ? detail : -1;
      for (let l = 0; l < nL; l++) {
        const qsa = qi > 0 && (l % qi === qi - 1);
        const x = Math.round(pad + l * bw) + 0.5;
        const bwid = Math.max(2, Math.round(bw - 2));
        ctx.fillStyle = l === cursor ? c.warn : qsa ? c.a2 : c.s3;
        ctx.fillRect(x, 20, bwid, 62);
        if (qsa) { ctx.fillStyle = c.a2; ctx.fillRect(x, 84, bwid, 4); }
      }
      ctx.fillStyle = c.fg3; ctx.font = '10px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "top";
      ctx.fillText("layer 0", pad, 92);
      ctx.textAlign = "right"; ctx.fillText(`layer ${nL - 1}`, w - pad, 92); ctx.textAlign = "left";
      ctx.fillStyle = c.fg; ctx.fillText(`QSA every ${qi} layers (${h.qsa_layers}) · GDN the rest`, pad, 4);
      if (cursor >= 0) { ctx.fillStyle = c.warn; ctx.fillText(`cursor L${cursor}`, w - 90, 4); }
    } else {
      ctx.fillStyle = c.fg3; ctx.font = '12px "Geist", sans-serif'; ctx.textBaseline = "middle";
      ctx.fillText("Layer spine waits for the engine telemetry page (Phase 2)", w / 2, ht / 2);
      ctx.textAlign = "center"; ctx.fillText("", w / 2, ht / 2 + 16);
      ctx.textAlign = "left";
    }
    const stage = h ? h.stage : null;
    const rows = h ? [
      ["stage", stage || "-"],
      ["detail / layer", h.stage_detail >= 0 ? n0(h.stage_detail) : "-"],
      ["prompt chunk", h.stage_chunk >= 0 ? "token " + n0(h.stage_chunk) : "-"],
      ["beats / ticks", `${n0(h.stage_beats)} / ${n0(h.stage_ticks)}`],
      ["stage age", h.stage_age_ms >= 0 ? secs(h.stage_age_ms / 1000) : "-"],
    ] : [
      ["stage", "waiting for engine telemetry page"],
      ["load state", s.active ? `${ll.state || "-"}${e.expert_slots != null ? " · " + n0(e.expert_slots) + " slots" : ""}` : "no model on the card"],
      ["k_mid_ada / QSA bypass / PLE / hc gates", "not exported (dash)"],
    ];
    info.innerHTML = `<dl class="deck-kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd class="${v === "-" || String(v).startsWith("waiting") || String(v).startsWith("not exported") ? "dash" : ""}">${esc(v)}</dd>`).join("")}</dl>`;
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
    const w = Math.max(320, Math.min(1200, Math.round(canvas.parentElement?.clientWidth || 640)));
    const ht = 126;
    if (canvas.width !== w || canvas.height !== ht) { canvas.width = w; canvas.height = ht; }
    ctx.fillStyle = "#03121a"; ctx.fillRect(0, 0, w, ht);
    ctx.font = '10px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = "top";
    // left half: positions 1..S (per-position survival histogram is not exported yet: honest outlines + dashes)
    const half = w / 2, pad = 10;
    const n = Math.max(1, Math.min(S || 8, 8));
    ctx.fillStyle = c.fg; ctx.fillText(`verify funnel · S=${S || "-"} · S_mtp=${Smtp || "-"}`, pad, 4);
    const bw = (half - pad * 2) / n;
    for (let i = 0; i < n; i++) {
      const x = pad + i * bw + 2, y = 26, bh = 62;
      ctx.strokeStyle = c.grid; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, bw - 6, bh);
      ctx.fillStyle = c.fg3; ctx.fillText(`-`, x + (bw - 6) / 2 - 2, y + bh / 2 - 5);
      ctx.fillStyle = c.fg2 || c.fg; ctx.fillText(`p${i + 1}`, x + 2, y + bh + 5);
    }
    ctx.fillStyle = c.fg3; ctx.fillText("per-position survival not exported (dash)", pad, 108);
    // right half: measured window cost bars (draft policy) and PCIe live
    const rx = half + pad;
    ctx.fillStyle = c.fg; ctx.fillText("window cost (measured policy) · roofline", rx, 4);
    const costs = (h && h.draft_cost_us) || [];
    let maxUs = 0;
    for (let t = 1; t <= Math.min(16, costs.length - 1); t++) if (costs[t] > maxUs) maxUs = costs[t];
    const nw = Math.max(1, Math.min(16, (S || 8)));
    const cw = (w - rx - pad) / nw;
    for (let t = 1; t <= nw; t++) {
      const us = costs[t] || 0;
      const x = rx + (t - 1) * cw + 2, bh = maxUs > 0 ? Math.max(2, Math.round((us / maxUs) * 58)) : 0;
      if (us > 0) {
        ctx.fillStyle = c.a2;
        ctx.fillRect(x, 84 - bh, Math.max(2, cw - 6), bh);
      } else {
        ctx.fillStyle = c.grid;
        ctx.fillRect(x, 44, Math.max(2, cw - 6), 1);
      }
      ctx.fillStyle = c.fg3; ctx.fillText(`t${t}`, x, 90);
    }
    const lr = lastLive(s);
    const rows = [
      ["drafts last req", r && r.drafts_offered != null ? `${n0(r.drafts_accepted)} / ${n0(r.drafts_offered)} kept (${pct(r.drafts_accepted / r.drafts_offered)})` : "-"],
      ["mean draft / window", slots(s).some((x) => x.draft_len != null) ? `${n1(Math.max(...slots(s).map((x) => x.draft_len || 0)))}` : "-"],
      ["drafter / policy", `${draftKind || "-"} / ${policy}`],
      ["VRAM bytes per window", "-", "engine does not export"],
      ["PCIe host→card", lr.pcie_rx != null ? `${n1(lr.pcie_rx)} MB/s` : "-"],
      ["DDR5 spill traffic", "-", "engine does not export"],
    ];
    info.innerHTML = `<dl class="deck-kv">${rows.map(([k, v, why]) => `<dt>${esc(k)}</dt><dd class="${v === "-" ? "dash" : ""}">${esc(v)}${why ? ` <span class="hint">(${esc(why)})</span>` : ""}</dd>`).join("")}</dl>`;
  }

  // ------------------------------------------------------------------------------------------------ E: KV and conversation tree
  function renderKV(s) {
    const el = $("kv-tree");
    if (!el) return;
    const e = eng(s), m = (s && s.metrics) || {}, cv = m.conversation || {}, t = m.totals || {};
    const sl = slots(s);
    const active = sl.length
      ? sl.map((x) => `<div class="row"><span>slot ${esc(x.id)}</span><span>${esc(x.state || "-")} · ${tok(x.ctx_used)}/${tok(x.n_ctx)}</span></div>`).join("")
      : '<div class="row"><span>slots</span><span>-</span></div>';
    const parked = [
      ["parked", cv.parked != null ? `${n0(cv.parked)} chats · ${gib(cv.bytes)}` : "-"],
      ["evictions", cv.evictions != null ? n0(cv.evictions) : "-"],
      ["last restore", cv.restored != null ? `${tok(cv.restored)} tokens${cv.restored_ms != null ? " · " + secs(cv.restored_ms / 1000) : ""}` : "-"],
      ["cache budget", e.conversation_cache_mib != null ? `${e.conversation_cache_mib} MiB · ${e.conversation_cache_slots ?? "-"} slots` : "-"],
    ];
    const reuse = t.prompt ? t.reused / t.prompt : null;
    const kv = [
      ["active KV", e.kv_resident != null ? `${n0(e.kv_resident)} cells resident` : "-"],
      ["format / MTP", `${dash(e.kv)} / ${e.mtp_kv ? esc(e.mtp_kv) : "-"}`],
      ["elastic ceiling", e.elastic_kv_ceiling != null ? `${n0(e.elastic_kv_ceiling)} cells` : "-"],
      ["prefix reuse", reuse != null ? `${pct(reuse)} (${tok(t.reused)} of ${tok(t.prompt)})` : "-"],
      ["NVMe checkpoints", "-"],
    ];
    el.innerHTML = `
      <div class="kv-tier"><h4>Active slots</h4>${active}${sl.length ? "" : '<div class="hint">dash: engine reports no slots</div>'}</div>
      <div class="kv-tier"><h4>Parked conversations (RAM)</h4>${parked.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span>${v === "-" ? "-" : v}</span></div>`).join("")}</div>
      <div class="kv-tier"><h4>KV &amp; checkpoints</h4>${kv.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("")}<div class="hint">NVMe checkpoint status is not exported yet (dash)</div></div>`;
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
      note = on && e.expert_cache_mib != null ? "static from card, VRAM experts live, rest = KV budget/free" : "from card bytes; rest = KV budget/free";
    } else if (on && total > 0) {
      const used = ll.vram_used || 0;
      expertsB = (e.expert_cache_mib || 0) * 2 ** 20;
      staticB = Math.max(0, used - expertsB);
      kvB = Math.max(0, total - staticB - expertsB);
      note = "live VRAM split; no card.json";
    }
    if (total <= 0 || staticB == null) {
      return `<div class="strat" title="no card.json and no live VRAM total: dash"><i style="width:100%;background:rgba(127,247,232,0.08)"></i></div>`;
    }
    const seg = (b, col) => b > 0 ? `<i style="width:${Math.min(100, b / total * 100).toFixed(2)}%;background:${col}"></i>` : "";
    const title = `static ${gib(staticB)} · VRAM experts ${gib(expertsB)} · KV budget/free ${gib(kvB)} of ${gib(total)} · ${note}`;
    return `<div class="strat" title="${esc(title)}">${seg(staticB, c.static)}${seg(expertsB, c.s4)}${seg(kvB, c.s6)}</div>`;
  }

  function blade(m, s, idx) {
    const sp = m.specs || {}, card = cardOf(m), pill = leasePill(s, m);
    const col = `var(--s${(idx % 6) + 1})`;
    const bpw = card && card.body ? card.body.bpw : null;
    const kld = card ? card.kld : null;
    const lease = m.lease || null;
    let pillHtml = "";
    if (pill) {
      const extra = [pill.priority, pill.turn_s ? "turn " + secs(pill.turn_s) : null].filter(Boolean).join(" · ");
      pillHtml = `<span class="pill lease" data-state="${esc(pill.state || "")}" title="${esc([pill.engine, pill.source, extra].filter(Boolean).join(" · "))}">${esc(leaseStateText(pill.state))}${extra ? " · " + esc(extra) : ""}</span>`;
    } else if (lease) {
      pillHtml = `<span class="pill lease" title="Berth status unavailable">LEASE -</span>`;
    }
    return `<div class="blade ${s.active === m.name ? "on" : ""}" style="--c:${col}" data-blade="${esc(m.name)}">
      <div class="bh"><span class="dot" data-s="${esc(m.state)}"></span><span class="bn">${esc(m.label || m.name)}</span>${pillHtml}</div>
      <div class="bsub">${esc(sp.quant || "?")} · ${esc(sp.params || "?")} · ${sp.context ? tok(sp.context) : "ctx ?"} · ${esc(sp.kv || "?")}</div>
      <div class="bnum"><span>bpw <b>${bpw != null ? n1(bpw) : "-"}</b></span><span>KLD <b>${kld != null ? n5(kld) : "-"}</b></span><span>${esc(m.state || "-")}</span></div>
      ${stratBar(m, s)}
    </div>`;
  }

  function renderBlades(s) {
    const el = $("deck-fleet");
    if (!el) return;
    el.innerHTML = (s.models || []).map((m, i) => blade(m, s, i)).join("");
  }

  // used by app.js full fleet cards too
  function metaHtml(m, s) {
    const card = cardOf(m), pill = leasePill(s, m);
    const bpw = card && card.body ? card.body.bpw : null, kld = card ? card.kld : null;
    let pillHtml = "";
    if (pill) {
      const extra = [pill.priority, pill.turn_s ? "turn " + secs(pill.turn_s) : null].filter(Boolean).join(" · ");
      pillHtml = `<span class="pill lease" data-state="${esc(pill.state || "")}">${esc(leaseStateText(pill.state))}${extra ? " · " + esc(extra) : ""}</span>`;
    } else if (m.lease) pillHtml = `<span class="pill lease">LEASE -</span>`;
    return `<div class="bnum"><span>bpw <b>${bpw != null ? n1(bpw) : "-"}</b></span><span>KLD <b>${kld != null ? n5(kld) : "-"}</b></span>${pillHtml}</div>${stratBar(m, s)}`;
  }

  // ------------------------------------------------------------------------------------------------ entry
  function render(s) {
    if (!s || document.hidden) return;
    D.lastState = s;
    renderRibbon(s);
    renderWater(s);
    renderSpine(s);
    renderFunnel(s);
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
    const wrap = $("wc-img");
    const stage = wrap && wrap.parentElement;
    if (stage) {
      stage.addEventListener("pointermove", hoverWater);
      stage.addEventListener("pointerleave", () => { const r = $("wc-read"); if (r) r.textContent = "hover: -"; });
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.HCDeck = { applyFrame, clearTelem, render, metaHtml, bladeState: leaseStateText };
})();
