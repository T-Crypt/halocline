"use strict";
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const num = v => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 0) => num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "-";
const p2 = n => String(n).padStart(2, "0");
const clock = ms => { const d = new Date(ms); return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`; };
const gib = n => num(n) ? (n / 1024 ** 3).toFixed(1) : "-";
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
const drawn = new WeakMap();
const T = (key, label) => TERMS.term(key, label);
const html = (el, h) => {                              // skip unchanged redraws
  if (drawn.get(el) !== h) {
    // a label that has the focus gets it back: the redraw replaces its button
    const f = el.contains(document.activeElement) ? document.activeElement.dataset : null;
    el.innerHTML = h; drawn.set(el, h);
    const again = f && (f.term ? `[data-term="${f.term}"]` : f.t ? `[data-t="${f.t}"]` : f.id ? `[data-id="${CSS.escape(f.id)}"]` : null);
    if (again) el.querySelector(again)?.focus({ preventScroll: true });
  }
};
const text = (el, v) => { if (el.textContent !== v) el.textContent = v; };
const HIST = 60;
const kt = n => n >= 100000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);   // 41.2k, 262k
const lim = n => n >= 10000 ? kt(n) : fmt(n);   // token limit: 8,192, 41.2k, 262k
const tick = n => n >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(Math.round(n));
const API = { openai: "OpenAI", anthropic: "Anthropic" };
const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+CPU\s+@.*$/i, "").replace(/\s+Processor$/i, "").replace(/\s+/g, " ").trim();

let apiKey = sessionStorage.getItem("halo.key") || "";
let M = null;          // the last /metrics reading, with .slots from /slots

async function get(path) {
  const r = await fetch(path, { cache: "no-store", headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} });
  if (r.status === 401) throw Object.assign(new Error("locked"), { locked: true });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

/* ---- series and charts ---- */
// the last HIST samples, padded at the start with null (no line) so the newest sample sits at the right edge
const tail = a => { const v = (a || []).slice(-HIST).map(x => num(x) ? x : null); while (v.length < HIST) v.unshift(null); return v; };
const stats = a => {
  const v = a.filter(num);
  return v.length ? { min: Math.min(...v), max: Math.max(...v), avg: v.reduce((t, x) => t + x, 0) / v.length, last: v[v.length - 1] } : null;
};
const busyStats = a => stats(a.map(x => x > 0 ? x : null));     // over the samples that ran
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000,
  8000, 10000, 16000, 20000, 32000, 50000];
const nice = v => STEPS.find(s => s >= v * 1.15) || Math.ceil(v * 1.15 / 10000) * 10000;
// polyline points in a 0..W x 0..100 box; a null sample breaks the line
function lines(a, y, W = 100) {
  const out = []; let cur = [];
  a.forEach((v, i) => {
    if (v == null) { if (cur.length) out.push(cur); cur = []; return; }
    cur.push(`${(i / (a.length - 1) * W).toFixed(2)},${y(v).toFixed(2)}`);
  });
  if (cur.length) out.push(cur);
  return out.map(c => c.length === 1 ? [c[0], c[0].replace(/^[\d.]+/, x => String(+x + .01))] : c);
}
const poly = (pts, attrs) => `<polyline points="${pts.join(" ")}" fill="none" vector-effect="non-scaling-stroke" stroke-linejoin="round" ${attrs}/>`;
const area = (pts, fill) => `<polygon points="${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100" fill="${fill}"/>`;
const baseLine = `<line x1="0" y1="100" x2="100" y2="100" stroke="var(--line)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
let gid = 0;
// a sidebar chart: filled line between lo and hi; `limit` draws a dashed line at the top
function sbChart(a, lo, hi, accent, limit) {
  const id = `sbg${++gid}`, tint = accent ? "255,122,61" : "154,164,173";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="rgba(${tint},.13)"/><stop offset="1" stop-color="rgba(${tint},.02)"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--halo-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
function spark(a, max) {
  const segs = lines(a.map(v => v == null ? null : v), v => 100 - Math.min(v, max) / max * 96 - 2);
  return `<div class="spark"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${baseLine}`
    + segs.map(p => area(p, "rgba(154,164,173,.08)") + poly(p, `stroke="var(--fg-2)" stroke-width="1.4"`)).join("") + `</svg></div>`;
}
const gy = t => t ? 100 - t * 92 - 4 : 4;             // gridline height for a fraction of the axis
const grid = fr => fr.map(t => `<line x1="0" x2="100" y1="${gy(t)}" y2="${gy(t)}" stroke="var(--line-soft)" vector-effect="non-scaling-stroke"/>`).join("");
// small tick labels at the right edge, at the top and middle gridlines, skipped where an end label sits
const ticks = (max, labels) => [[4, max], [50, max / 2]].filter(t => !labels.some(l => Math.abs(l - t[0]) < 12))
  .map(t => `<span class="tk" style="top:${t[0]}%">${tick(t[1])}</span>`).join("");

/* ---- top bar ---- */
function setState(s, label) { $("#state").dataset.s = s; text($("#state"), label); }

/* ---- session figures ---- */
const big = n => !num(n) ? "-" : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : kt(n);
const dur = ms => !num(ms) || ms <= 0 ? "-" : ms < 60000 ? `${Math.round(ms / 1000)} s` : ms < 3600000 ? `${Math.round(ms / 60000)} min` : `${(ms / 3600000).toFixed(1)} h`;
// the state word, annotated by the phase: exactly one running request (with several, one request's phase would stand for all)
function stateWord(live, name) {
  const p = live.phase;
  if (live.state !== "generating" || (live.slots || {}).active !== 1 || !p) return [name, ""];
  if (p === "thinking") return ["Thinking", ""];
  if (p === "answering") return ["Answering", ""];
  if (p.startsWith("writing a tool call") || p === "tool call complete") return ["Tool call", p.replace(/^writing a tool call: /, "Tool call: ")];
  return [name, ""];
}
// one chip in the Speed footer, only when something is cached; the rest is its tooltip
function cacheChip(conv, live) {
  if (["unloaded", "asleep", "loading"].includes(live.state) || !conv || !num(conv.parked) || conv.parked < 1) return "";
  const tip = [`${conv.parked} conversations cached, ${gib(conv.bytes)} GiB`, num(conv.evictions) ? `${conv.evictions} evicted to make room` : "",
    num(conv.restored) ? `last restore: ${fmt(conv.restored)} tokens${num(conv.restored_ms) ? ` in ${Math.round(conv.restored_ms)} ms` : ""}` : ""].filter(Boolean).join("\n");
  return `<button type="button" class="cc" data-go="eng" title="${esc(tip)}">${conv.parked} chat${conv.parked === 1 ? "" : "s"} cached · ${gib(conv.bytes)} GiB</button>`;
}
function drawTotals(t) {
  const n = t && num(t.requests) && t.requests > 0 ? t : null;
  text($("#totals"), n ? `${fmt(n.requests)} requests served · ${fmt(n.written)} tokens written` : "");
  $("#totals").hidden = !n;
  $("#totals").title = n ? `Since the server started: ${fmt(n.prompt)} prompt tokens (${fmt(n.reused)} reused), ${dur(n.prompt_ms)} reading, ${dur(n.decode_ms)} generating` : "";
}

/* ---- sidebar ---- */
const sbRow = (k, v, u, st) => `<div class="sb-row"><span class="k">${k}</span>${st ? `<span class="st">${st}</span>` : ""}<span class="num">${v}${u ? `<span class="u">${u}</span>` : ""}</span></div>`;
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const r0 = v => num(v) ? String(Math.round(v)) : "-";
function sbLoad(h, now, label = "Load") {
  const s = stats(h);
  return `<div class="sb-met grow">${sbRow(T("gpu_util", label), num(now) ? `${Math.round(now)}%` : "-", "", s ? `Min ${Math.round(s.min)} · Avg ${Math.round(s.avg)}%` : "")}${sbChart(h, 0, 100, true)}</div>`;
}
function sbPower(h, now, lim) {
  const s = stats(h), top = num(lim) && lim > 0 ? lim : Math.max(1, s ? s.max : 1);
  return `<div class="sb-met grow">${sbRow(T("power", "Power"), `${r0(now)}${num(lim) ? ` / ${Math.round(lim)}` : ""}`, "W", s ? `Avg ${Math.round(s.avg)} W` : "")}${sbChart(h, 0, top, false, num(lim))}</div>`;
}
function sbTemp(h, now) {
  const s = stats(h), lo = Math.min(40, s ? Math.floor(s.min) - 5 : 40), hi = Math.max(85, s ? Math.ceil(s.max) + 5 : 85);
  return `<div class="sb-met grow">${sbRow(T("temp", "Temp"), r0(now), "°C", s ? `Min ${Math.round(s.min)} · Max ${Math.round(s.max)} °C` : "")}${sbChart(h, lo, hi, false)}</div>`;
}
const link = g => num(g.pcie_gen_max ?? g.pcie_gen) ? `Gen${g.pcie_gen_max ?? g.pcie_gen}${num(g.pcie_width) ? ` x${g.pcie_width}` : ""}` : "";
const vramRow = g => `<div class="sb-met">${sbRow(T("vram", "VRAM"), num(g.mem_used) ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-", "GiB")}${bar(num(g.mem_total) ? g.mem_used / g.mem_total : 0)}</div>`;
function sbGpu(g, h, name, alone) {
  const right = alone ? `<span class="num">${esc(link(g))}</span>`
    : `<span class="num">${num(g.temp) ? `<b>${Math.round(g.temp)}</b><span class="u">°C</span>` : ""}${num(g.temp) && link(g) ? " · " : ""}${esc(link(g))}</span>`;
  return `<div class="sb-gpu"><div class="sb-gt"><span>${esc(name)}</span>${right}</div>${vramRow(g)}`
    + sbLoad(tail(h.util), g.util) + sbPower(tail(h.power), g.power, g.power_limit) + (alone ? sbTemp(tail(h.temp), g.temp) : "") + `</div>`;
}
function sbTable(G, H, names) {
  let h = `<div class="sb-tbl"><div class="h l">Load</div><div class="h">VRAM GiB</div><div class="h">Power W</div><div class="h">°C</div>`;
  G.forEach(g => {
    h += `<div class="t"><span>${esc(names(g))}</span><span class="num">${esc(link(g))}</span></div>`
      + `<div class="c l">${num(g.util) ? `${Math.round(g.util)}%` : "-"}</div>`
      + `<div class="c"><span>${gib(g.mem_used)}<span class="u">/${gib(g.mem_total)}</span></span></div>`
      + `<div class="c"><span>${r0(g.power)}<span class="u">/${r0(g.power_limit)}</span></span></div>`
      + `<div class="c">${r0(g.temp)}</div>`;
  });
  // the mean load and total power of all cards, sample by sample
  const series = k => tail(H[0] ? H[0][k] : []).map((_, i) => {
    const v = H.map(x => tail(x[k])[i]).filter(num);
    return v.length ? v.reduce((t, x) => t + x, 0) / (k === "util" ? v.length : 1) : null;
  });
  const sum = k => G.reduce((t, g) => t + (num(g[k]) ? g[k] : 0), 0);
  const load = G.filter(g => num(g.util)), mean = load.length ? load.reduce((t, g) => t + g.util, 0) / load.length : null;
  return h + `</div><div class="sb-agg"><div class="sb-gt"><span>All ${G.length} GPUs</span></div>`
    + sbLoad(series("util"), mean, "Mean load") + sbPower(series("power"), sum("power"), sum("power_limit") || null) + `</div>`;
}
function drawSide(hw, st, hist, eng, r) {
  gid = 0;
  const G = hw.gpus || [], H = Object.fromEntries((hist.gpus || []).map(x => [x.index, x]));
  const named = Object.fromEntries((st.gpus || []).map(g => [g.index, shortGpu(g.name)]));
  const title = g => `GPU ${g.index} · ${named[g.index] || "GPU"}`;
  html($("#gpus"), !G.length ? `<div class="sb-none">No GPU readings. The NVIDIA driver gave none: run nvidia-smi in a terminal.</div>`
    : G.length >= 3 ? sbTable(G, G.map(g => H[g.index] || {}), title)
    : G.map(g => sbGpu(g, H[g.index] || {}, G.length === 1 ? named[g.index] || title(g) : title(g), G.length === 1)).join(""));

  const cpu = shortCpu(st.cpu_name);
  text($("#cpu-name"), cpu); $("#cpu-name").title = st.cpu_name || "";
  html($("#sys"), sbRow(T("cpu", "CPU"), num(hw.cpu) ? `${Math.round(hw.cpu)}%` : "-")
    + `<div class="sb-met">${sbRow(T("ram", "RAM"), num(hw.ram_total) ? `${gib(hw.ram_used)} / ${gib(hw.ram_total)}` : "-", "GiB")}${bar(num(hw.ram_total) ? hw.ram_used / hw.ram_total : 0)}</div>`
    + sbRow(T("disk", "Disk read"), num(hw.disk_read_mb) ? hw.disk_read_mb.toFixed(1) : "-", "MB/s")
    + (st.driver ? `<div class="sb-foot">Driver ${esc(st.driver)}${st.cuda ? ` · CUDA ${esc(st.cuda)}` : ""}</div>` : ""));

  // a dense model has no experts: the card says where its weights live, and flags any that are off the GPU
  const dense = num(eng.host_weight_bytes);
  html($("#exp-h"), dense ? "Weights" : T("experts", "Experts"));
  if (dense) return drawWeights(eng);

  // the tier split of the last request's routed experts: found in VRAM, read over PCIe, computed on the CPU. PCIe shows
  // only when the engine reports it, the SSD
  // tier and the warning only while experts are read from the SSD
  // every expert in VRAM: no lookup ledger exists to read, and the split is all VRAM
  const resident = !eng.spill && num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 && eng.expert_slots >= eng.expert_total;
  const bus = r && num(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill, ssd = spill ? (r && num(r.ssd_share) ? r.ssd_share : hit == null ? null : 0) : 0;
  const tiers = [["VRAM", "var(--fg)", hit == null ? null : hit * (1 - (bus || 0))]];
  if (bus != null) tiers.push(["PCIe", "var(--fg-3)", bus]);
  tiers.push(["CPU", "var(--halo-500)", hit == null ? null : Math.max(0, (1 - hit) * (1 - (bus || 0)) - (ssd || 0))]);
  if (spill) tiers.push(["SSD", "var(--warn)", ssd]);
  $(".sb-exp").classList.toggle("spill", !!spill);
  text($("#exp-note"), spill ? "SSD in use" : resident ? "All in VRAM" : "Last request");
  const gb = spill ? `${(spill.bytes / 1024 ** 3).toFixed(1)} GiB` : "";
  html($("#experts"), `<div class="sb-stack" aria-hidden="true">${tiers.map(t => `<i style="width:${((t[2] || 0) * 100).toFixed(1)}%;background:${t[1]}"></i>`).join("")}</div>`
    + `<div class="sb-leg${spill ? " q" : ""}">${tiers.map(t => `<div style="--c:${t[1]}"><span>${t[0]}</span><b>${t[2] == null ? "-" : `${(t[2] * 100).toFixed(1)}%`}</b></div>`).join("")}</div>`
    + (spill ? `<div class="sb-note"><span><b>${spill.experts} experts on SSD (${gb})</b> ·</span> <span>free ${gb} of RAM, then load the model again</span></div>` : ""));
}

// the Weights card of a dense model, drawn like the experts card: a bar of where the weights sit (VRAM, RAM, SSD). The token
// embedding and the vision encoder kept in RAM on purpose count in the RAM segment; weights spilled to RAM or the SSD add a warning
function drawWeights(eng) {
  const B = n => num(n) && n > 0 ? n : 0, G = n => `${(n / 1024 ** 3).toFixed(1)}`;
  const spillRam = B(eng.host_weight_bytes), ssd = eng.spill ? B(eng.spill.bytes) : 0, emb = B(eng.host_embedding_bytes), vis = B(eng.host_vision_bytes);
  const gpu = num(eng.gpu_weight_bytes) ? eng.gpu_weight_bytes : null, ram = spillRam + emb + vis, bad = spillRam > 0 || ssd > 0;
  const tiers = [["VRAM", "var(--fg)", gpu || 0, gpu == null], ["RAM", "var(--halo-500)", ram, false]];
  if (ssd > 0) tiers.push(["SSD", "var(--warn)", ssd, false]);
  const total = tiers.reduce((a, t) => a + t[2], 0) || 1;
  $(".sb-exp").classList.toggle("spill", bad);
  text($("#exp-note"), ssd > 0 ? "SSD in use" : spillRam > 0 ? "RAM in use" : "On the GPU");
  const warn = ssd > 0 ? `${G(ssd)} GiB of weights on SSD` : `${G(spillRam)} GiB of weights in RAM`;
  html($("#experts"), `<div class="sb-stack" aria-hidden="true">${tiers.map(t => `<i style="width:${(t[2] / total * 100).toFixed(1)}%;background:${t[1]}"></i>`).join("")}</div>`
    + `<div class="sb-leg">${tiers.map(t => `<div style="--c:${t[1]}"><span>${t[0]}</span><b>${t[3] ? "-" : `${G(t[2])} GiB`}</b></div>`).join("")}</div>`
    + (bad ? `<div class="sb-note"><span><b>${warn}</b> · slower decode</span></div>` : ""));
}

/* ---- Engine: the model, pack, caches, drafter and experts, all from /metrics.engine ---- */
const mib = n => num(n) ? `${fmt(n)}<small>MiB</small>` : null;
const cells = n => num(n) ? `${fmt(n)}<small>cells</small>` : null;
const pctf = f => num(f) ? `${(f * 100).toFixed(1)}%` : null;
// the INFO line names the drafter on the dense path; the sparse path names only its verify window
function drafterOf(eng) {
  if (eng.drafter) return eng.drafter;
  return num(eng.spec) && eng.spec > 0 && !num(eng.host_weight_bytes) ? "mtp" : "none";
}
const row = (k, v) => v == null || v === "" ? "" : `<dt>${k}</dt><dd>${v}</dd>`;
function facts(rows) {
  const kept = rows.filter(r => r);
  return kept.length ? `<dl>${kept.join("")}</dl>` : `<div class="empty">Not reported by this engine.</div>`;
}
function enginePane(eng, live, hw, hst, conv, reqs) {
  const dense = num(eng.host_weight_bytes), kind = drafterOf(eng), last = reqs[0] || {};
  const sparse = !dense && (num(eng.expert_slots) || num(eng.expert_cache_mib) || num(eng.arena_mib) || !!eng.spill);
  const kvKnown = !!eng.kv || num(eng.kv_resident) || num(eng.elastic_kv_ceiling);
  const drafterKnown = !!eng.drafter || num(eng.spec) || num(eng.mtp_max) || num(eng.mtp_window) ||
                       num(eng.mtp_ring) || num(eng.lookup);
  const convKnown = num(conv.parked) || num(conv.bytes) || num(eng.conversation_cache_mib) ||
                    num(eng.conversation_cache_slots);
  const g = (hw.gpus || [])[0] || {}, gs = (hst.gpus || [])[0] || {};
  const sec = (title, rows) => `<section><h3>${title}</h3>${facts(rows)}</section>`;
  const onCard = num(eng.expert_slots) ? `${fmt(eng.expert_slots)}${num(eng.expert_cache_mib) ? ` · ${mib(eng.expert_cache_mib)}` : ""}` : null;
  const primary = num(eng.expert_slots_primary) && eng.expert_slots_primary !== eng.expert_slots
    ? `${fmt(eng.expert_slots_primary)}${num(eng.expert_cache_primary_mib) ? ` · ${mib(eng.expert_cache_primary_mib)}` : ""}` : null;
  const spill = eng.spill ? `${fmt(eng.spill.experts)} · ${gib(eng.spill.bytes)} GiB` : null;
  const hit = num(last.hit_rate) ? `${pctf(last.hit_rate)}${num(last.pcie_share) ? ` · PCIe ${pctf(last.pcie_share)}` : ""}${num(last.ssd_share) ? ` · SSD ${pctf(last.ssd_share)}` : ""}` : null;
  const convRows = [
    row("Parked", num(conv.parked) ? `${fmt(conv.parked)} chat${conv.parked === 1 ? "" : "s"}` : null),
    row("Held", num(conv.bytes) ? `${gib(conv.bytes)}<small>GiB</small>` : null),
    row("Evictions", num(conv.evictions) ? fmt(conv.evictions) : null),
    row("Last restore", num(conv.restored) ? `${kt(conv.restored)} tokens${num(conv.restored_ms) ? ` in ${Math.round(conv.restored_ms)} ms` : ""}` : null),
    row("Budget", mib(eng.conversation_cache_mib)),
    row("Slots", num(eng.conversation_cache_slots) ? fmt(eng.conversation_cache_slots) : null),
    row("RAM floor", num(eng.conversation_cache_min_free_mib) ? mib(eng.conversation_cache_min_free_mib) : null),
    row("Token floor", num(eng.conversation_cache_min_tokens) ? fmt(eng.conversation_cache_min_tokens) : null)];
  const machine = [
    row("CPU", hst.cpu_name ? esc(shortCpu(hst.cpu_name)) : null),
    row("Cores", num(hst.cores) || num(hst.threads) ? `${num(hst.cores) ? hst.cores : "-"} / ${num(hst.threads) ? hst.threads : "-"}` : null),
    row("RAM", num(hw.ram_total) ? `${gib(hw.ram_used)} / ${gib(hw.ram_total)}<small>GiB</small>` : null),
    row("GPU", gs.name ? esc(shortGpu(gs.name)) : null),
    row(T("clocks", "Clocks"), num(g.clock_sm_mhz) ? `${fmt(g.clock_sm_mhz)} / ${num(g.clock_mem_mhz) ? fmt(g.clock_mem_mhz) : "-"}<small>MHz</small>` : null),
    row(T("pcie_link", "PCIe link"), link(g) || null),
    row(T("pcie", "PCIe traffic"), num(g.pcie_rx_mb) || num(g.pcie_tx_mb) ? `in ${num(g.pcie_rx_mb) ? g.pcie_rx_mb.toFixed(1) : "-"} · out ${num(g.pcie_tx_mb) ? g.pcie_tx_mb.toFixed(1) : "-"}<small>MB/s</small>` : null),
    row(T("disk", "Disk"), num(hw.disk_read_mb) ? `read ${hw.disk_read_mb.toFixed(1)} · write ${num(hw.disk_write_mb) ? hw.disk_write_mb.toFixed(1) : "-"}<small>MB/s</small>` : null),
    row(T("power", "Power"), num(g.power) ? `${r0(g.power)}${num(g.power_limit) ? ` / ${r0(g.power_limit)}` : ""}<small>W</small>` : null),
    row("Temperature", num(g.temp) ? `${r0(g.temp)}<small>°C</small>` : null),
    row("Driver", hst.driver ? `${esc(hst.driver)}${hst.cuda ? ` · CUDA ${esc(hst.cuda)}` : ""}` : null)];
  return `<div class="fx">`
    + sec("Model", [
        row("Name", esc(eng.model || "-")),
        row("Pack", eng.path ? `<span class="p">${esc(eng.path)}</span>` : null),
        row(T("quant", "Quant"), eng.quant ? esc(eng.quant) : null),
        row(T("context", "Context"), num(eng.max_context) ? `${lim(eng.max_context)}<small>tokens</small>` : null),
        row(T("slots", "Slots"), num((live.slots || {}).total) ? fmt(live.slots.total) : null),
        row("Built", eng.engine || eng.version ? esc(eng.engine || eng.version) : null),
        row("GPU bus", eng.gpus ? `<span class="p">${esc(eng.gpus)}</span>` : null),
        row("Images", eng.vision ? "On" : "Off"),
        row("Video", eng.video ? "On" : eng.vision ? "Off" : null),
        row("State", `${esc(live.state || "idle")}${live.state === "loading" && num((live.load || {}).percent) ? ` · ${live.load.percent}%` : ""}`),
        dense ? row("Weights on the card", num(eng.gpu_weight_bytes) ? `${gib(eng.gpu_weight_bytes)}<small>GiB</small>` : null) : "",
        dense ? row("Weights in RAM", num(eng.host_weight_bytes) && eng.host_weight_bytes > 0 ? `${gib(eng.host_weight_bytes)}<small>GiB</small>` : "None") : "",
        dense ? row("Embedding in RAM", num(eng.host_embedding_bytes) ? `${gib(eng.host_embedding_bytes)}<small>GiB</small>` : null) : "",
        dense && num(eng.host_vision_bytes) && eng.host_vision_bytes > 0 ? row("Vision in RAM", `${gib(eng.host_vision_bytes)}<small>GiB</small>`) : ""])
    + (kvKnown ? sec("KV cache", [
        row(T("kv", "Format"), eng.kv ? esc(String(eng.kv).toUpperCase()) : null),
        row(T("kv_resident", "On the card"), num(eng.kv_resident) ? (eng.kv_resident > 0 ? cells(eng.kv_resident) : "all") : null),
        row(T("elastic", "Elastic ceiling"), num(eng.elastic_kv_ceiling) ? cells(eng.elastic_kv_ceiling) : null),
        row("Parked", num(conv.parked) ? `${fmt(conv.parked)}<small>chats</small>` : null),
        row("Parked bytes", num(conv.bytes) ? `${gib(conv.bytes)}<small>GiB</small>` : null)]) : "")
    + (drafterKnown ? sec("Drafter", [
        row("Kind", kind === "none" ? "None" : esc(kind.toUpperCase())),
        row(T("spec", "Draft depth"), num(eng.spec) && eng.spec > 0 ? `${fmt(eng.spec)}<small>tokens</small>` : null),
        row(T("mtp_kv", "Draft KV"), eng.mtp_kv ? esc(String(eng.mtp_kv).toUpperCase()) : null),
        row("MTP window", num(eng.mtp_window) ? cells(eng.mtp_window) : null),
        row("MTP ring", num(eng.mtp_ring) ? cells(eng.mtp_ring) : null),
        row(T("mtp_max", "Drafter's own limit"), num(eng.mtp_max) && eng.mtp_max > 0 ? `${fmt(eng.mtp_max)}<small>tokens</small>` : null),
        row(T("lookup", "Suffix lookup"), num(eng.spec) && eng.spec > 0 && num(eng.lookup) && eng.lookup > 0 ? `${fmt(eng.lookup)}<small>tokens</small>` : null)]) : "")
    + (sparse ? sec("Experts", [
        row(T("experts", "Experts"), num(eng.expert_total) ? fmt(eng.expert_total) : null),
        row(T("expert_cache", "In VRAM"), onCard),
        row("Main card", primary),
        row(T("arena", "RAM arena"), num(eng.arena_mib) ? mib(eng.arena_mib) : null),
        row(T("spill", "On the SSD"), spill || (eng.expert_total != null ? "None" : null)),
        row(T("pcie_frac", "PCIe split"), num(eng.pcie_frac) && eng.pcie_frac >= 0 ? pctf(eng.pcie_frac) : null),
        row(T("hit", "Last request's hits"), hit)]) : "")
    + (convKnown ? sec(T("conv_cache", "Conversation cache"), convRows) : "")
    + sec("Machine", machine)
    + `</div>`;
}
// the one line under the Speed figures: the engine's shape, with the details in its tooltip
function engineChip(eng) {
  const kind = drafterOf(eng), bits = [];
  if (eng.kv) bits.push(`KV ${String(eng.kv).toUpperCase()}`);
  if (kind !== "none") bits.push(kind === "mtp" ? `MTP${num(eng.spec) && eng.spec > 0 ? ` ${eng.spec}` : ""}` : kind.toUpperCase());
  if (num(eng.expert_slots)) bits.push(`${kt(eng.expert_slots)} experts`);
  if (!bits.length) return "";
  const tip = [num(eng.max_context) ? `${lim(eng.max_context)} token context` : "",
    eng.kv ? `KV ${eng.kv}${num(eng.kv_resident) ? `, ${fmt(eng.kv_resident)} resident cells` : ""}` : "",
    kind === "none" ? "no drafter" : `${kind === "mtp" ? "MTP drafter" : "Block drafter"}${num(eng.spec) && eng.spec > 0 ? `, window ${eng.spec}` : ""}${num(eng.mtp_ring) ? `, ring ${fmt(eng.mtp_ring)}` : ""}`,
    num(eng.expert_slots) ? `${fmt(eng.expert_slots)} experts in VRAM${num(eng.expert_total) ? ` of ${fmt(eng.expert_total)} routed` : ""}` : "",
    num(eng.arena_mib) ? `${fmt(eng.arena_mib)} MiB expert arena in RAM` : ""].filter(Boolean).join("\n");
  return `<button type="button" class="cc" data-go="eng" title="${esc(tip)}">${esc(bits.join(" · "))}</button>`;
}

/* ---- Speed ---- */
const SC = ["#FF7A3D", "#FFB547", "#F3D3B5", "#D9582A", "#FFD08A", "#C98A6B", "#FF9A66", "#B8401A"], SD = ["", "7 3", "1.5 3", "8 3 1.5 3"];
const off = new Set();       // decode lines switched off: "t" (total) and slot numbers
let offFor = 0;              // the slot count `off` was set up for
let chip = "";
function drawHero(live, hist, reqs, best, slots, total) {
  const multi = total > 1, generating = live.state === "generating", reading = live.state === "reading";
  // the live rate while generating, else the newest finished request's that has one
  const r = reqs[0], rd = reqs.find(x => num(x.decode_tok_s)), last = rd ? rd.decode_tok_s : null;
  const liveDec = generating && num(live.tok_s), dec = liveDec ? live.tok_s : last;
  text($("#dec-k"), liveDec ? (multi ? " · All slots" : "") : last != null ? " · Last request" : "");
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);

  if (offFor !== total) { offFor = total; off.clear(); if (total >= 4) off.add("t"); }
  const ss = multi ? Array.from({ length: total }, (_, k) => tail((hist.slot_tok_s || [])[k])) : [tail(hist.tok_s)];
  const agg = tail(hist.tok_s);
  $("#chips").hidden = !multi;
  if (multi) {
    const items = [["t", "Total", "var(--fg)", ""]].concat(ss.map((_, k) => [String(k), `s${k + 1}`, SC[k % 8], SD[k % 4]]));
    html($("#chips"), `<div class="cks" role="group" aria-label="Decode lines">${items.map(x => `<button type="button" class="ck" data-k="${x[0]}" aria-pressed="${!off.has(x[0])}" style="color:${x[2]}"><i class="bx"></i>`
      + `<svg viewBox="0 0 12 6"><line x1="0" x2="12" y1="3" y2="3" stroke="${x[2]}" stroke-width="1.8" ${x[3] ? `stroke-dasharray="${x[3]}"` : ""}/></svg>${x[1]}</button>`).join("")}</div>`);
  }
  const showT = multi && !off.has("t"), vis = ss.map((_, k) => !multi || !off.has(String(k)));
  const peak = a => Math.max(0, ...a.filter(num));
  const max = nice(Math.max(showT ? peak(agg) : 0, ...ss.map((a, k) => vis[k] ? peak(a) : 0), 40));
  const y = v => 100 - 4 - Math.min(v, max) / max * 92;
  let svg = grid([0, .25, .5, .75]);
  const labels = [];
  ss.forEach((a, k) => {
    if (!vis[k]) return;
    lines(a, y).forEach(p => { svg += poly(p, `stroke="${SC[k % 8]}" stroke-width="${multi ? 1.3 : 1.7}" ${multi && SD[k % 4] ? `stroke-dasharray="${SD[k % 4]}"` : ""}`); });
  });
  const anyS = vis.some(Boolean) && multi;
  if (showT) lines(agg, y).forEach(p => { svg += poly(p, `stroke="${anyS ? "var(--fg)" : "var(--accent)"}" stroke-width="1.8"`); });
  let lab = "";
  const end = a => { const s = stats(a); return s ? y(s.last) : null; };
  if (showT && end(agg) != null) { labels.push(end(agg)); lab += `<span class="cl" style="top:${end(agg).toFixed(1)}%;color:${anyS ? "var(--fg)" : "var(--accent)"}">All</span>`; }
  if (!multi && end(ss[0]) != null) { labels.push(end(ss[0])); lab += `<span class="cl" style="top:${end(ss[0]).toFixed(1)}%;color:${SC[0]}">s1</span>`; }
  html($("#dec-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Decode tokens per second, last 60 seconds">${svg}</svg>${lab}${ticks(max, labels)}`);

  // the live read rate while reading, else the newest finished request's that read part of its prompt
  const readOf = x => (x.prompt_tokens || 0) - (x.reused || 0);
  const rp = reqs.find(x => x.prompt_ms > 0 && readOf(x) > 0), lastPre = rp ? readOf(rp) / (rp.prompt_ms / 1000) : null;
  const livePre = reading && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : lastPre;
  text($("#pre-k"), livePre ? "" : lastPre != null ? " · Last request" : "");
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  const pa = tail(hist.prefill_tok_s_mean).map(v => v > 0 ? v : v === 0 ? 0 : null);
  const pmax = nice(Math.max(1000, ...pa.filter(num)));
  html($("#pre-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Prefill tokens per second, last 60 seconds">${grid([0, .5])}`
    + lines(pa, v => 100 - 4 - Math.min(v, pmax) / pmax * 92).map(p => poly(p, `stroke="var(--fg)" stroke-width="1.6"`)).join("") + `</svg>${ticks(pmax, [])}`);
  html($("#pre-last"), r && num(r.prompt_tokens) ? `<b>${fmt(r.prompt_tokens)}</b> tok${num(r.prompt_ms) ? ` in <b>${(r.prompt_ms / 1000).toFixed(2)}</b> s` : ""}` : "-");
  text($("#pre-hit"), r && r.prompt_tokens > 0 && num(r.reused) ? `${Math.round(r.reused / r.prompt_tokens * 100)}%` : "-");

  const bd = best.decode, bp = best.prefill;
  html($("#foot-dec"), `<span>${T("decode_best", "Best")} <b>${bd ? fmt(bd.tok_s, 1) : "-"}</b> tok/s</span>${chip}`);
  html($("#foot-pre"), `${T("prefill_best", "Best")} <b>${bp ? fmt(bp.tok_s) : "-"}</b> tok/s`);
  $("#foot-dec").title = bd ? `Fastest whole request since the server started: ${bd.id}, ${fmt(bd.output_tokens)} tokens, ${clock(bd.time * 1000)}` : "";
  $("#foot-pre").title = bp ? `Fastest prompt read since the server started: ${bp.id}, ${fmt(bp.read_tokens)} tokens read, ${clock(bp.time * 1000)}` : "";
}
$("#chips").addEventListener("click", e => {
  const b = e.target.closest(".ck"); if (!b) return;
  off.has(b.dataset.k) ? off.delete(b.dataset.k) : off.add(b.dataset.k);
  draw();
});

/* ---- main card: Slots (Context for one slot) | Requests | Queue ---- */
let tab = sessionStorage.getItem("halo.tab") || "slots";
$("#tabs").addEventListener("click", e => {
  const b = e.target.closest("button[data-t]"); if (!b) return;
  openTab(b.dataset.t);
});
function openTab(t) { tab = t; try { sessionStorage.setItem("halo.tab", tab); } catch (err) { /* private mode */ } draw(); }
$("#tabs").addEventListener("keydown", e => {
  const all = [...$("#tabs").children], k = all.indexOf(document.activeElement);
  const to = { ArrowRight: k + 1, ArrowLeft: k - 1 + all.length, Home: 0, End: all.length - 1 }[e.key];
  if (k < 0 || to === undefined) return;
  e.preventDefault(); openTab(all[to % all.length].dataset.t);
  $("#tabs").querySelector('[aria-selected="true"]').focus();
});
document.addEventListener("click", e => { const b = e.target.closest("[data-go]"); if (b) openTab(b.dataset.go); });

/* ---- Connect: the address, the names and what the server says it offers, from /props, /v1/status and /health ---- */
const LINKS = [["Running guide", "https://github.com/T-Crypt/halocline/blob/main/docs/running.md"],
  ["Settings", "https://github.com/T-Crypt/halocline/blob/main/docs/configuration/index.md"],
  ["API key", "https://github.com/T-Crypt/halocline/blob/main/docs/configuration/index.md#api-key"],
  ["Known problems", "https://github.com/T-Crypt/halocline/issues?q=is%3Aissue+is%3Aopen+label%3Abug"],
  ["Report a problem", "https://github.com/T-Crypt/halocline/issues/new?template=bug.yml"],
  ["Discord", "https://discord.gg/CkAG4sW58G"]];
const CAPS = { answer_now: "answer now", logprobs: "token log probabilities", documents: "documents in messages", video: "video" };
let offer = null, offerAt = 0, needsKey = null;
async function loadOffer() {
  offerAt = Date.now();
  const [props, status] = await Promise.all([get("props").catch(() => null), get("v1/status").catch(() => null)]);
  offer = { props, status };
  if (tab === "use") draw();
}
function connectPane(eng) {
  if (Date.now() - offerAt > 30000) loadOffer();
  const base = location.href.split("#")[0].split("?")[0].replace(/\/$/, ""), p = (offer || {}).props, s = (offer || {}).status;
  const none = offer ? '<span class="dim">not reported</span>' : '<span class="dim">reading</span>', r = (k, v) => row(k, v == null || v === "" ? none : v);
  const params = p && p.default_generation_settings ? Object.entries(p.default_generation_settings.params || {}).filter(([k]) => k !== "n_predict") : null;
  const caps = p && p.halo && Array.isArray(p.halo.capabilities) ? p.halo.capabilities.map(c => esc(CAPS[c] || c)).join(", ") : null;
  const tpl = p && p.chat_template_caps, so = s && s.structured_output, pre = t => `<pre class="snip" tabindex="0">${esc(t)}</pre>`;
  const key = needsKey ? "YOUR_KEY" : "none";
  return `<div class="fx use"><section><h3>Address</h3><dl>`
    + r("OpenAI", `<span class="p">${esc(base)}/v1</span>`) + r("Anthropic", `<span class="p">${esc(base)}</span>`) + r("Model name", eng.model ? esc(eng.model) : null)
    + r(T("api_key", "API key"), needsKey == null ? null : needsKey ? "needed from this device" : "not asked from this device") + `</dl>`
    + pre(`OPENAI_BASE_URL=${base}/v1\nOPENAI_API_KEY=${key}`) + pre(`ANTHROPIC_BASE_URL=${base}\nANTHROPIC_AUTH_TOKEN=${key}\nANTHROPIC_MODEL=${eng.model || "MODEL"}`) + `</section>`
    + `<section><h3>What it offers</h3><dl>` + r("APIs", s && Array.isArray(s.dialects) ? s.dialects.map(esc).join("<br>") : null)
    + r("Images", p && p.modalities ? (p.modalities.vision ? "yes" : "no") : null) + r("Video", p && p.modalities ? (p.modalities.video ? "yes" : "no") : null)
    + r(T("tools", "Tool calls"), tpl ? ((tpl.supports_tools ?? tpl.supports_tool_calls) ? "yes" : "no") : null)
    + r("JSON formats", so && Array.isArray(so.formats) ? so.formats.map(esc).join(", ") : null) + r("Also", caps)
    + r(T("slots", "At once"), p && num(p.total_slots) ? fmt(p.total_slots) : null) + r("Version", eng.version || eng.engine ? esc(eng.version || eng.engine) : null)
    + (eng.lossy ? r(T("lossy", "Changes output"), esc(String(eng.lossy).split(",").join(", "))) : "") + `</dl></section>`
    + `<section><h3>${T("sampling", "Sampling defaults")}</h3>${params ? params.length ? `<dl>${params.map(([k, v]) => row(esc(k), esc(v))).join("")}</dl>` : '<div class="empty">The model file names none; the engine\'s own apply.</div>' : `<div class="empty">${none}</div>`}</section>`
    + `<section><h3>Help</h3><ul class="links">${LINKS.map(([t, u]) => `<li><a href="${u}" target="_blank" rel="noreferrer">${t}</a></li>`).join("")}</ul></section></div>`;
}
const accept = s => s.drafts_offered > 20 ? Math.round(s.drafts_accepted / s.drafts_offered * 100) : null;
const prefixHit = s => num(s.reused) && s.prompt_tokens > 0 ? Math.round(s.reused / s.prompt_tokens * 100) : null;
// every slot keeps its row: an idle one shows its last figures dimmed, so the grid never changes shape
function slotRows(rows, series) {
  const dense = rows.length > 4, max = nice(Math.max(20, ...rows.flatMap(s => series[s.id].filter(num))));
  let h = `<div class="sl${dense ? " dense" : ""}"><div class="rw h"><span style="grid-column:1">Slot</span><span class="e" style="grid-column:2">${T("decode", "tok/s")}</span><span class="sk" style="grid-column:3">Last 60 s</span><span class="e" style="grid-column:4">Output tok</span><span class="e cx" style="grid-column:5">${T("context", "Context")}</span><span class="e" style="grid-column:6">${T("drafts", "Kept")}</span></div>`;
  rows.forEach(s => {
    const a = series[s.id], st = busyStats(a), api = API[s.api] || s.api || "", acc = accept(s), hit = prefixHit(s);
    const pre = s.state === "prefill", run = s.is_processing;
    const rate = !run ? "-" : pre ? (num(s.prefill_done) && s.prompt_tokens ? `${Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100))}%` : "…") : fmt(s.tok_s);
    h += `<div class="rw${run ? "" : " idle"}"${pre ? ` title="Reading the prompt"` : ""}><span class="p nm" style="grid-column:1">Slot ${s.id + 1}${dense ? `<span class="u"> · ${run ? esc(api) : "Idle"}</span>` : ""}</span>`
      + `<span class="p rate e" style="grid-column:2">${rate}</span>${spark(a, max)}`
      + `<span class="p e" style="grid-column:4">${run ? `${fmt(s.generated)}${num(s.max_tokens) ? `<span class="u">/${lim(s.max_tokens)}</span>${bar(s.generated / s.max_tokens)}` : ""}` : "-"}</span>`
      + `<span class="p e cx" style="grid-column:5">${kt(s.ctx_used || 0)}<span class="u">/${kt(s.n_ctx || 0)}</span>${bar(s.n_ctx ? s.ctx_used / s.n_ctx : 0)}</span>`
      + `<span class="p e" style="grid-column:6">${acc != null ? `${acc}<span class="u">%</span>` : "-"}</span>`
      + (dense ? "" : `<span class="s" style="grid-column:1">${run ? esc(api) : "Idle"}</span>`
        + `<span class="s e" style="grid-column:2">${pre ? "Read" : st ? `Avg ${Math.round(st.avg)}` : ""}</span>`
        + `<span class="s e" style="grid-column:4">${num(s.ttft_s) ? `TTFT ${s.ttft_s.toFixed(1)} s` : ""}</span>`
        + `<span class="s e cx" style="grid-column:5">${hit != null ? `Hit ${hit}%` : ""}</span>`
        + `<span class="s e" style="grid-column:6">${num(s.draft_len) ? `Draft ${s.draft_len.toFixed(1)}` : ""}</span>`) + `</div>`;
  });
  return h + `</div>`;
}
function requestsPane(live, reqs, multi) {
  const rows = [];
  if (!multi && (live.state === "reading" || live.state === "generating"))
    rows.push({ t: Date.now() / 1000 - (live.elapsed_s || 0), id: "Running", out: live.generated, tps: live.tok_s, dur: live.elapsed_s, live: true });
  reqs.forEach(r => rows.push({ t: r.time, id: r.id, slot: r.slot, out: r.output_tokens, tps: r.decode_tok_s, dur: r.duration_s, finish: r.finish, ttft: r.ttft_s, wait: r.queue_s }));
  if (!rows.length) return `<div class="empty">No requests since this server started. The Connect tab has its address and model name.</div>`;
  return `<table><thead><tr><th>Time</th><th>ID</th>${multi ? "<th>Slot</th>" : ""}<th class="r">Output</th><th class="r">${T("decode", "tok/s")}</th><th class="r">${T("ttft", "TTFT")}</th><th class="r">${T("queue", "Wait")}</th><th class="r">Duration</th></tr></thead><tbody>`
    + rows.map(r => {
      // a request that did not simply stop is marked on its id, with the reason
      const odd = r.finish && r.finish !== "stop" ? (r.finish === "error" ? "err" : "warn") : "";
      return `<tr${r.live ? ` class="live"` : ""}><td>${clock(r.t * 1000)}</td><td class="${odd}">${esc(r.id)}${odd ? ` · ${esc(r.finish)}` : ""}</td>`
        + (multi ? `<td class="dim">${num(r.slot) ? `s${r.slot + 1}` : "-"}</td>` : "")
        + `<td class="r">${num(r.out) ? fmt(r.out) : "-"}</td><td class="r">${num(r.tps) ? r.tps.toFixed(1) : "-"}</td>`
        + `<td class="r">${num(r.ttft) ? `${r.ttft.toFixed(1)} s` : "-"}</td><td class="r">${num(r.wait) ? `${r.wait.toFixed(1)} s` : "-"}</td>`
        + `<td class="r">${num(r.dur) ? `${r.dur.toFixed(1)} s` : "-"}</td></tr>`;
    }).join("") + `</tbody></table>`;
}
const mss = s => `${Math.floor(s / 60)}:${p2(Math.floor(s % 60))}`;
function queuePane(live) {
  const q = live.queue || [], n = live.queued || 0;
  if (!n && !q.length) return `<div class="empty">No request is waiting.</div>`;
  const toks = q.reduce((t, r) => t + (num(r.prompt_tokens) ? r.prompt_tokens : 0), 0);
  return `<div class="qsum"><span><b>${fmt(Math.max(n, q.length))}</b> prompt${Math.max(n, q.length) === 1 ? "" : "s"} waiting</span><span><b>${fmt(toks)}</b> tok to read</span></div>`
    + `<table><thead><tr><th>API</th><th class="r">Prompt tok</th><th class="r">Waiting</th></tr></thead><tbody>`
    + q.map(r => `<tr><td>${esc(API[r.api] || r.api || "-")}</td><td class="r">${num(r.prompt_tokens) ? fmt(r.prompt_tokens) : "-"}</td><td class="r">${mss(r.waited_s || 0)}</td></tr>`).join("")
    + `</tbody></table>`;
}
/* ---- Context: one slot's window, used against free, and the tokens of each recent request ---- */
const kc = n => n >= 1048576 ? `${n / 1048576 >= 10 ? Math.round(n / 1048576) : +(n / 1048576).toFixed(1)}M` : kt(n).replace("k", "K");
const pctOf = (a, b) => b ? Math.round(a / b * 100) : 0;
// stacked columns, one per recent request, oldest first: prompt read (the uncached part) / generated, scaled to the largest
function ctxHistory(reqs) {
  const h = reqs.slice(0, 24).reverse().map(r => { return { p: (r.prompt_tokens || 0) - clamp(r.reused || 0, 0, r.prompt_tokens || 0), g: r.output_tokens || 0 }; });
  if (!h.length) return "";
  const W = 480, H = 100, step = W / h.length, bw = step * .68;
  const top = nice(Math.max(1, ...h.map(r => r.p + r.g)) / 1.15);
  let g = "";
  h.forEach((r, i) => {
    let y = H; const x = i * step + (step - bw) / 2;
    [["p", "rgba(154, 164, 173, .5)"], ["g", "var(--accent)"]].forEach(([k, col]) => {
      const hh = r[k] / top * H; y -= hh;
      g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${hh.toFixed(1)}" fill="${col}"/>`;
    });
  });
  return `<div class="cx-hist"><div class="hh"><b>Tokens per request</b><span>${h.length === 1 ? "Last request" : `Last ${h.length} requests`}</span></div><div class="cx-chart">`
    + `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Tokens per request">`
    + `<line x1="0" x2="${W}" y1="${H}" y2="${H}" stroke="var(--line)"/><line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="var(--line-soft)" stroke-dasharray="2 4"/>${g}</svg>`
    + `<span class="tk" style="top:0">${kc(top)}</span><span class="tk" style="top:50%">${kc(top / 2)}</span><span class="tk" style="top:100%">0</span>`
    + `<div class="xl"><span>Oldest</span><span>Latest</span></div></div></div>`;
}
function contextPane(s, reqs, eng) {
  const n = s.n_ctx || eng.context || 0, used = s.ctx_used || 0;
  return `<div class="cx1"><div class="cx-head"><div class="v">${kc(used)}<small>/ ${kc(n)} · ${pctOf(used, n)}%</small></div></div>`
    + `<div class="cx-bar"><i style="width:${n ? clamp(used / n * 100, 0, 100).toFixed(2) : 0}%"></i></div>`
    + `<div class="cx-scale"><span>0</span><span>${kc(n / 2)}</span><span>${kc(n)}</span></div>`
    + ctxHistory(reqs) + `</div>`;
}
function drawMain(live, hist, reqs, slots, total, M) {
  const multi = total > 1, n = live.queued || 0;
  const T = (multi ? [["slots", "Slots"]] : reqs.length || (slots[0] && slots[0].ctx_used > 0) ? [["ctx", "Context"]] : [])
    .concat([["req", "Requests"], ["queue", `Queue (${n})`], ["eng", "Engine"], ["use", "Connect"]]);
  const cur = T.some(t => t[0] === tab) ? tab : T[0][0];
  html($("#tabs"), T.map(t => `<button type="button" role="tab" data-t="${t[0]}" aria-selected="${t[0] === cur}" tabindex="${t[0] === cur ? 0 : -1}">${t[1]}</button>`).join(""));
  let h;
  if (cur === "slots") {
    const series = slots.map((_, k) => tail((hist.slot_tok_s || [])[k]));
    h = slotRows(slots, series);
  } else if (cur === "ctx") h = contextPane(slots[0] || {}, reqs, M.engine || {});
  else if (cur === "eng") h = enginePane(M.engine || {}, live, M.hardware || {}, M.hardware_static || {},
                                         M.conversation || {}, reqs);
  else if (cur === "use") h = connectPane(M.engine || {});
  else h = cur === "req" ? requestsPane(live, reqs, multi) : queuePane(live);
  html($("#pane"), h);
}

/* ---- several models: the picker names the model and choosing an unloaded one loads it ---- */
const WORD = { loaded: "Loaded", unloaded: "Load", loading: "Loading", failed: "Failed" };
const rowWord = m => m.asleep && m.status.value === "loaded" ? "Asleep" : WORD[m.status.value] || m.status.value;
function setPicker(open) {
  const root = $("#models");
  open ? root.setAttribute("data-open", "") : root.removeAttribute("data-open");
  root.firstElementChild.setAttribute("aria-expanded", String(open));
}
function loadModel(id) {
  fetch("v1/load", { method: "POST", headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
                     body: JSON.stringify({ model: id }) }).catch(() => {});
}
function buildPicker(root) {
  const btn = document.createElement("button"); btn.type = "button"; btn.setAttribute("aria-haspopup", "true"); btn.setAttribute("aria-expanded", "false");
  btn.append(document.createElement("span"));
  const pop = document.createElement("div"); pop.className = "pop"; pop.setAttribute("role", "menu");
  root.append(btn, pop);
  const live = () => [...pop.children].filter(o => !o.disabled);
  btn.onclick = () => {
    const on = !root.hasAttribute("data-open");
    setPicker(on);
    if (on) (pop.querySelector('[aria-checked="true"]:not(:disabled)') || live()[0])?.focus();
  };
  pop.onclick = e => {
    const o = e.target.closest(".opt"); if (!o || o.disabled) return;
    setPicker(false); btn.focus();
    if (o.classList.contains("go")) loadModel(o.dataset.v);
  };
  root.onkeydown = e => {
    const opts = live(), k = opts.indexOf(document.activeElement);
    if (e.key === "Escape") { setPicker(false); btn.focus(); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!root.hasAttribute("data-open")) { setPicker(true); (pop.querySelector('[aria-checked="true"]:not(:disabled)') || opts[0])?.focus(); return; }
      opts[(k + (e.key === "ArrowDown" ? 1 : -1) + opts.length) % opts.length]?.focus();
    }
  };
  document.addEventListener("click", e => { if (!e.target.closest("#models")) setPicker(false); });
}
function drawModels(models, shown) {
  const root = $("#models"), many = models.length > 1;
  root.hidden = !many; $("#crumb-sep").hidden = !many; $("#model").hidden = many;
  if (!many) return;
  if (!root.firstElementChild) buildPicker(root);
  const busy = models.some(m => m.status.value === "loading");
  const name = (models.find(m => m.status.value === "loading") || {}).id || shown || "";
  text(root.firstElementChild.firstElementChild, name);
  const pop = root.querySelector(".pop"), sig = models.map(m => `${m.id}|${rowWord(m)}`).join() + "|" + name;
  if (pop.dataset.sig === sig) return;
  pop.dataset.sig = sig;
  const focused = pop.contains(document.activeElement) ? document.activeElement.dataset.v : null;
  pop.replaceChildren(...models.map(m => {
    const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "menuitemradio");
    const v = m.status.value, go = v === "unloaded" || v === "failed";
    b.className = go ? "opt go" : "opt"; b.dataset.v = m.id; b.disabled = busy;
    b.setAttribute("aria-checked", String(m.id === name));
    const n = document.createElement("b"), w = document.createElement("span");
    n.textContent = m.id; w.textContent = rowWord(m);
    b.append(n, w);
    return b;
  }));
  if (focused) [...pop.children].find(b => b.dataset.v === focused && !b.disabled)?.focus();
}

/* ---- the whole page ---- */
function draw() {
  if (!M) return;
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || [];
  const total = (live.slots || {}).total || 1, slots = M.slots || [];
  const name = (live.state || "idle")[0].toUpperCase() + (live.state || "idle").slice(1);
  const ld = live.state === "loading" ? live.load || {} : null, weights = ld && ld.kind !== "wake";
  const models = M.models || [];
  const none = models.length > 0 && !models.some(m => m.status.value === "loaded" || m.status.value === "loading");
  const [sw, swTip] = stateWord(live, name);
  $("#state").title = swTip;
  setState(live.state || "idle", weights ? "Loading" : ld ? "Waking up" : live.queued > 0 ? `${name} · ${live.queued} queued` : none ? models.some(m => m.status.value === "failed") ? "Load failed" : "No model" : sw);
  const pct = weights && num(ld.percent) ? ld.percent : null;
  text($("#pct"), pct === null ? "" : `${pct}%`); $("#pct").hidden = pct === null;
  $("#pbar").hidden = !weights; $("#pbar").firstElementChild.style.width = `${pct || 0}%`;
  text($("#model"), eng.model || "");
  drawModels(models, eng.model);
  chip = engineChip(eng) + cacheChip(M.conversation, live);
  drawTotals(M.totals);
  drawSide(M.hardware || {}, M.hardware_static || {}, hist, eng, reqs[0]);
  drawHero(live, hist, reqs, M.best || {}, slots, total);
  drawMain(live, hist, reqs, slots, total, M);
}

/* ---- logs ---- */
// the engine's long conversation cache lines, shortened for the panel (the log and the API keep the raw line)
function shortLog(msg) {
  const k = n => n >= 1000 ? `${Math.round(n / 1000)}k` : String(n), g = b => `${(b / 1024 ** 3).toFixed(1)} GiB`;
  let m = /conversation cache: parked (\d+) tokens in [\d.]+ ms; parked=(\d+) bytes=(\d+)/.exec(msg);
  if (m) return `cache: parked ${k(+m[1])} tokens · ${m[2]} cached · ${g(+m[3])}`;
  m = /conversation cache: restored (\d+) tokens \(\w+\) in ([\d.]+) ms/.exec(msg);
  return m ? `cache: restored ${k(+m[1])} tokens in ${Math.round(+m[2])} ms` : msg;
}
const logEl = $("#log"), MAXLOG = 400;
let logCount = 0, follow = true;
function lineEl(e) {
  const d = document.createElement("div");
  if (e.lvl !== "info") d.className = e.lvl;
  const t = document.createElement("i"); t.textContent = clock(e.t * 1000);
  const shown = shortLog(e.msg);
  d.append(t, `  ${e.src === "srv" ? "[server] " : ""}${shown}`);
  if (shown !== e.msg) d.title = e.msg;
  return d;
}
function append(lines) {
  logEl.querySelector(".empty")?.remove();
  logEl.append(...lines.map(lineEl));
  while (logEl.childElementCount > MAXLOG) logEl.firstChild.remove();
  logCount += lines.length; text($("#log-count"), `${fmt(logCount)} lines`);
  if (follow) logEl.scrollTop = logEl.scrollHeight;
}
logEl.addEventListener("scroll", () => { follow = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 12; });
function clearLog(note) {
  logCount = 0; text($("#log-count"), "");
  const d = document.createElement("div"); d.className = "empty"; d.textContent = note; logEl.replaceChildren(d);
}

/* ---- polling ---- */
let lastLog = 0, seenAt = 0;
function notice(t) { text($("#notice"), t); $("#notice").hidden = !t; document.body.classList.toggle("stale", !!t && !!seenAt); }
async function pollMetrics() {
  try {
    const m = await get("metrics");
    m.slots = await get("slots").catch(() => []);
    M = m; $("#auth").hidden = true; seenAt = Date.now(); notice(""); draw();
  } catch (e) {
    $("#auth").hidden = !e.locked; M = null;
    text($("#auth-why"), e.locked && apiKey ? "The server refused that key. Its start log names the key's file." : "");
    setState("offline", e.locked ? "Locked" : "Offline");
    notice(e.locked ? "" : seenAt ? `The server stopped answering. The figures below are from ${clock(seenAt)}. This page retries by itself; if it stays, look at the terminal or the console that started the server.`
      : "The server does not answer yet. This page retries by itself.");
  }
  setTimeout(pollMetrics, 1000);
}
async function pollLog() {
  try {
    const r = await get(`api/logs?after=${lastLog}`);
    if (r.last < lastLog) { lastLog = 0; clearLog("The server restarted."); }
    else if (r.lines.length) { lastLog = r.last; append(r.lines); }
    else if (!logCount && !logEl.firstChild) clearLog("No log lines yet.");
  } catch (e) { /* the metrics poll reports the connection */ }
  setTimeout(pollLog, 1000);
}
$("#auth").onsubmit = e => {
  e.preventDefault(); apiKey = $("#key").value.trim(); sessionStorage.setItem("halo.key", apiKey); offerAt = 0; text($("#auth-why"), "Checking the key");
};

$("#host").textContent = location.host;
fetch("health").then(r => r.json()).then(h => { $("#keyed").hidden = !h.api_key; needsKey = !!h.api_key; }).catch(() => {});
pollMetrics(); pollLog();
