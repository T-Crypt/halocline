// Halocline console charts: canvas line/area, bars, scatter, timeline band, sparkline; SVG gauge; CPU pixel water column.
// No dependencies, no WebGL or WebGPU, no backdrop filters. Every figure is drawn from real data; anything an engine
// does not export stays a dash.
"use strict";
(function () {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const tip = () => document.getElementById("tip");
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const MONO = '11px "Geist Mono", ui-monospace, monospace';
  const SANS = '12px "Geist", system-ui, sans-serif';

  // Resolve any CSS colour (oklch tokens included) to RGBA once, for pixel buffers and alpha fills.
  const rgbCache = new Map();
  let probe = null;
  function rgbOf(color) {
    const key = String(color || "").trim();
    if (rgbCache.has(key)) return rgbCache.get(key);
    if (!probe) { probe = document.createElement("canvas"); probe.width = probe.height = 1; }
    const c = probe.getContext("2d", { willReadFrequently: true });
    c.clearRect(0, 0, 1, 1);
    c.fillStyle = "#000";
    c.fillStyle = key;
    c.fillRect(0, 0, 1, 1);
    const d = c.getImageData(0, 0, 1, 1).data;
    const out = [d[0], d[1], d[2], d[3]];
    rgbCache.set(key, out);
    return out;
  }
  const alpha = (color, a) => { const [r, g, b] = rgbOf(color); return `rgba(${r},${g},${b},${a})`; };
  const solid = (color, a = 1) => { const [r, g, b] = rgbOf(color); return a >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${a})`; };

  function showTip(x, y, html) {
    const t = tip();
    t.innerHTML = html;
    t.hidden = false;
    const r = t.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > innerHeight - 8) top = y - r.height - 14;
    t.style.left = left + "px";
    t.style.top = top + "px";
  }
  function hideTip() { tip().hidden = true; }

  // A canvas sized to its box at the device's pixel ratio. draw(ctx, w, h) paints; the spec is kept for resizes.
  const boxes = new WeakMap();
  let active = null;
  document.addEventListener("pointerdown", (ev) => { if (active && ev.target !== active.c) active.leave(); });
  addEventListener("scroll", () => { if (active) active.leave(); }, { passive: true });
  const ro = new ResizeObserver((entries) => { for (const e of entries) { const b = boxes.get(e.target); if (b) b.paint(); } });
  function box(el) {
    let b = boxes.get(el);
    if (b) return b;
    const c = document.createElement("canvas");
    el.appendChild(c);
    b = { el, c, ctx: c.getContext("2d"), spec: null, draw: null, hover: null };
    b.paint = () => {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h || !b.draw) return;
      const dpr = devicePixelRatio || 1;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
      b.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      b.ctx.clearRect(0, 0, w, h);
      b.draw(b.ctx, w, h, b.hoverAt);
    };
    const h = el.closest(".panel, .tile, .inst")?.querySelector("h2, h3, .tile-h");
    b.name = h ? (h.querySelector(".term")?.textContent || h.lastChild?.textContent || h.textContent || "Chart").trim() : "Chart";
    c.setAttribute("role", "img"); c.setAttribute("aria-label", b.name); c.tabIndex = 0;
    const look = (cx, cy) => { active = b; const r = c.getBoundingClientRect(); b.hoverAt = { x: cx - r.left, y: cy - r.top, cx, cy }; b.paint(); };
    const leave = () => { if (b.hoverAt) { b.hoverAt = null; hideTip(); b.paint(); } };
    b.leave = leave;
    c.addEventListener("pointermove", (ev) => look(ev.clientX, ev.clientY));
    c.addEventListener("pointerdown", (ev) => look(ev.clientX, ev.clientY));
    c.addEventListener("pointerleave", (ev) => { if (ev.pointerType === "mouse") leave(); });
    c.addEventListener("blur", leave);
    c.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") return leave();
      if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
      ev.preventDefault();
      const r = c.getBoundingClientRect(), step = Math.max(6, r.width / 60) * (ev.key === "ArrowLeft" ? -1 : 1);
      const x = Math.max(0, Math.min(r.width - 11, (b.hoverAt ? b.hoverAt.x : r.width) + step));
      look(r.left + x, r.top + r.height / 2);
      c.setAttribute("aria-label", `${b.name}: ${tip().hidden ? "no point here" : [...tip().querySelectorAll(".tt, .tr")].map((e) => [...(e.children.length ? e.children : [e])].map((k) => k.textContent).join(" ")).join(", ")}`);
    });
    boxes.set(el, b);
    ro.observe(el);
    return b;
  }

  function describe(b, text) {
    const label = text ? `${b.name}: ${text}` : b.name;
    if (!b.hoverAt && b.c.getAttribute("aria-label") !== label) b.c.setAttribute("aria-label", label);
  }

  function niceMax(v) {
    if (!(v > 0)) return 4;
    const step = v / 4, p = Math.pow(10, Math.floor(Math.log10(step)));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= step) return 4 * m * p;
    return 40 * p;
  }
  const fmtDefault = (v) => v == null ? "-" : Math.abs(v) >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 0 : 1) + "k" : (Math.round(v * 10) / 10).toString();
  function timeFmt(t, span) {
    const d = new Date(t * 1000);
    if (span > 2 * 86400) return d.toLocaleDateString([], { month: "short", day: "numeric" });
    if (span > 3600) return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  }

  // ------------------------------------------------------------------------------------------------ line / area
  // spec: {xs: [t...], series: [{name, color, values, fill}], yMax?, yMin?, fmt?, unit?, compact?, xLabels?, empty?}
  function line(el, spec) {
    const b = box(el);
    b.spec = spec;
    b.draw = (ctx, w, h, hov) => {
      const s = b.spec, xs = s.xs || [];
      const fmt = s.fmt || fmtDefault;
      const pad = s.compact ? { l: 2, r: 2, t: 6, b: 2 } : { l: 44, r: 12, t: 12, b: 24 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      let max = s.yMax, min = s.yMin ?? 0;
      if (max == null) {
        let m = 0;
        for (const se of s.series) for (const v of se.values) if (v != null && v > m) m = v;
        max = niceMax(m * 1.08);
      }
      const n = xs.length;
      const t0 = s.xMin ?? xs[0], t1 = s.xMax ?? xs[n - 1];
      const X = (i) => pad.l + (n <= 1 ? pw : ((xs[i] - t0) / ((t1 - t0) || 1)) * pw);
      const Y = (v) => pad.t + ph - ((v - min) / ((max - min) || 1)) * ph;
      ctx.font = MONO;
      ctx.lineWidth = 1;
      const rows = s.compact ? 2 : 4;
      for (let i = 0; i <= rows; i++) {
        const v = min + (max - min) * (i / rows), y = Math.round(Y(v)) + 0.5;
        ctx.strokeStyle = css("--color-grid");
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        if (!s.compact) { ctx.fillStyle = css("--color-muted"); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(fmt(v), pad.l - 8, y); }
      }
      if (!s.compact && n > 1) {
        ctx.fillStyle = css("--color-muted"); ctx.textBaseline = "top";
        const ticks = Math.max(2, Math.min(5, Math.floor(pw / 140)));
        for (let i = 0; i <= ticks; i++) {
          const t = t0 + (t1 - t0) * (i / ticks), x = pad.l + pw * (i / ticks);
          ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
          ctx.fillText(s.xTick ? s.xTick(t) : s.xLabel ? s.xLabel(t) : timeFmt(t, t1 - t0), x, h - pad.b + 7);
        }
      }
      if (!n || (s.empty && s.series.every((se) => se.values.every((v) => v == null || v === 0)))) {
        ctx.fillStyle = css("--color-muted"); ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.font = SANS;
        ctx.fillText(s.empty || "No data yet", pad.l + pw / 2, pad.t + ph / 2);
        if (!n) return;
      }
      for (const se of s.series) {
        const col = se.color;
        if (se.bars) {
          const bw = Math.max(2, Math.min(8, pw / Math.max(n, 1) * 0.76));
          ctx.fillStyle = css("--color-grid");
          ctx.fillRect(pad.l, Math.round(Y(min)) - 0.5, pw, 1);
          se.values.forEach((v, i) => {
            if (!v) return;
            const x = X(i), y = Y(Math.min(v, max));
            ctx.fillStyle = col;
            ctx.beginPath(); ctx.roundRect(x - bw / 2, y, bw, Y(min) - y, [2, 2, 0, 0]); ctx.fill();
          });
          continue;
        }
        let run = [];
        const runs = [];
        se.values.forEach((v, i) => { if (v == null) { if (run.length) runs.push(run); run = []; } else run.push(i); });
        if (run.length) runs.push(run);
        for (const r of runs) {
          if (se.fill !== false) {
            ctx.fillStyle = alpha(col, 0.12);
            ctx.beginPath();
            ctx.moveTo(X(r[0]), Y(min));
            for (const i of r) ctx.lineTo(X(i), Y(Math.min(se.values[i], max)));
            ctx.lineTo(X(r[r.length - 1]), Y(min));
            ctx.closePath(); ctx.fill();
          }
          ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.lineCap = "round";
          ctx.beginPath();
          r.forEach((i, k) => { const x = X(i), y = Y(Math.min(se.values[i], max)); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
          ctx.stroke();
          if (r.length === 1) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(r[0]), Y(se.values[r[0]]), 3, 0, 7); ctx.fill(); }
        }
      }
      if (hov && n && hov.x >= pad.l - 4 && hov.x <= w - pad.r + 4) {
        let best = 0, bd = Infinity;
        for (let i = 0; i < n; i++) { const d = Math.abs(X(i) - hov.x); if (d < bd) { bd = d; best = i; } }
        const x = Math.round(X(best)) + 0.5;
        ctx.strokeStyle = css("--color-rule-2"); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
        let rows2 = "";
        for (const se of s.series) {
          const v = se.values[best];
          if (v == null) continue;
          ctx.fillStyle = css("--color-well"); ctx.beginPath(); ctx.arc(x, Y(Math.min(v, max)), 5, 0, 7); ctx.fill();
          ctx.fillStyle = se.color; ctx.beginPath(); ctx.arc(x, Y(Math.min(v, max)), 3, 0, 7); ctx.fill();
          rows2 += `<div class="tr"><span><i class="swatch" style="--c:${se.color}"></i>${esc(se.name)}</span><b>${esc(fmt(v))}${s.unit ? " " + esc(s.unit) : ""}</b></div>`;
        }
        const label = s.xLabel ? s.xLabel(xs[best]) : new Date(xs[best] * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
        const extra = s.tipExtra ? s.tipExtra(best) : "";
        showTip(hov.cx, hov.cy, `<div class="tt">${esc(label)}</div>${rows2 || '<div class="tr"><span>no reading</span></div>'}${extra}`);
      }
    };
    b.paint();
    const fmt = spec.fmt || fmtDefault, last = (v) => { for (let i = v.length - 1; i >= 0; i--) if (v[i] != null) return v[i]; return null; };
    const now = spec.series.map((x) => [x.name, last(x.values), Math.max(...x.values.filter((v) => v != null))]).filter((x) => x[1] != null);
    describe(b, now.length ? now.map(([n, v, m]) => `${n || "newest"} ${fmt(v)}${spec.unit ? " " + spec.unit : ""}, highest ${fmt(m)}`).join("; ") : spec.empty || "no data yet");
  }

  // ------------------------------------------------------------------------------------------------ bars
  // spec: {labels, values, colors, fmt?, unit?, sub?: [text]}
  function bars(el, spec) {
    const b = box(el);
    b.spec = spec;
    b.draw = (ctx, w, h, hov) => {
      const s = b.spec, n = s.values.length, fmt = s.fmt || fmtDefault;
      const pad = { l: 44, r: 12, t: 20, b: 36 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const max = niceMax(Math.max(0, ...s.values.map((v) => v || 0)) * 1.05);
      ctx.font = MONO;
      for (let i = 0; i <= 4; i++) {
        const y = Math.round(pad.t + ph - ph * i / 4) + 0.5;
        ctx.strokeStyle = css("--color-grid"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = css("--color-muted"); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(fmt(max * i / 4), pad.l - 8, y);
      }
      if (!n) return;
      const slot = pw / n, bw = Math.min(24, slot * 0.56);
      let hit = -1;
      for (let i = 0; i < n; i++) {
        const v = s.values[i] || 0, bh = (v / max) * ph, x = pad.l + slot * i + (slot - bw) / 2, y = pad.t + ph - bh;
        const on = hov && hov.x >= pad.l + slot * i && hov.x < pad.l + slot * (i + 1);
        if (on) hit = i;
        ctx.globalAlpha = hov != null && !on ? 0.5 : 1;
        ctx.fillStyle = (s.colors && s.colors[i]) || css("--color-accent");
        roundTop(ctx, x, y, bw, bh, 2); ctx.fill();
        ctx.globalAlpha = 1;
        ctx.fillStyle = css("--color-muted"); ctx.textAlign = "center"; ctx.textBaseline = "bottom";
        if (v) { ctx.font = MONO; ctx.fillText(fmt(v), x + bw / 2, y - 4); }
        ctx.fillStyle = css("--color-ink-2"); ctx.textBaseline = "top"; ctx.font = SANS;
        ctx.fillText(clip(ctx, s.labels[i], slot - 6), x + bw / 2, pad.t + ph + 7);
        if (s.sub) { ctx.fillStyle = css("--color-muted"); ctx.fillText(clip(ctx, s.sub[i] || "", slot - 6), x + bw / 2, pad.t + ph + 22); }
        ctx.font = MONO;
      }
      if (hit >= 0) showTip(hov.cx, hov.cy, `<div class="tt">${esc(s.labels[hit])}</div><div class="tr"><span>${esc(s.name || "")}</span><b>${esc(fmt(s.values[hit]))}${s.unit ? " " + esc(s.unit) : ""}</b></div>`);
      else if (hov) hideTip();
    };
    b.paint();
    describe(b, spec.labels.map((l, i) => `${l} ${spec.values[i] ? (spec.fmt || fmtDefault)(spec.values[i]) + (spec.unit ? " " + spec.unit : "") : "none"}`).join("; "));
  }
  function roundTop(ctx, x, y, w, h, r) {
    r = Math.min(r, h, w / 2);
    ctx.beginPath(); ctx.moveTo(x, y + h); ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r); ctx.lineTo(x + w, y + h); ctx.closePath();
  }
  function clip(ctx, text, width) {
    text = String(text);
    if (ctx.measureText(text).width <= width) return text;
    while (text.length > 2 && ctx.measureText(text + "…").width > width) text = text.slice(0, -1);
    return text + "…";
  }

  // ------------------------------------------------------------------------------------------------ scatter
  // spec: {points: [{x, y, color, label, html}], xLog?, xFmt?, yFmt?, xName, yName}
  function scatter(el, spec) {
    const b = box(el);
    b.spec = spec;
    b.draw = (ctx, w, h, hov) => {
      const s = b.spec, pts = s.points;
      const pad = { l: 48, r: 14, t: 12, b: 36 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const xf = s.xFmt || fmtDefault, yf = s.yFmt || fmtDefault;
      let xmax = 1, ymax = 0, xmin = s.xLog ? 1e9 : 0;
      for (const p of pts) { if (p.x > xmax) xmax = p.x; if (p.y > ymax) ymax = p.y; if (s.xLog && p.x > 0 && p.x < xmin) xmin = p.x; }
      if (s.xLog) { xmin = Math.pow(10, Math.floor(Math.log10(Math.max(1, xmin === 1e9 ? 1 : xmin)))); xmax = Math.pow(10, Math.ceil(Math.log10(xmax))); }
      else xmax = s.xMax != null ? s.xMax : niceMax(xmax);
      ymax = s.yMax != null ? s.yMax : niceMax(ymax * 1.05);
      const X = (v) => pad.l + (s.xLog ? (Math.log10(Math.max(v, xmin)) - Math.log10(xmin)) / ((Math.log10(xmax) - Math.log10(xmin)) || 1) : v / xmax) * pw;
      const Y = (v) => pad.t + ph - (v / ymax) * ph;
      ctx.font = MONO;
      for (let i = 0; i <= 4; i++) {
        const y = Math.round(pad.t + ph - ph * i / 4) + 0.5;
        ctx.strokeStyle = css("--color-grid"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = css("--color-muted"); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(yf(ymax * i / 4), pad.l - 8, y);
      }
      ctx.textBaseline = "top";
      if (s.xLog) {
        for (let v = xmin; v <= xmax; v *= 10) {
          const x = X(v); ctx.textAlign = v * 10 > xmax ? "right" : "center"; ctx.fillText(xf(v), x, pad.t + ph + 7);
          ctx.strokeStyle = css("--color-grid"); ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, pad.t); ctx.lineTo(Math.round(x) + 0.5, pad.t + ph); ctx.stroke();
        }
      } else for (let i = 0; i <= 4; i++) { ctx.textAlign = "center"; ctx.fillText(xf(xmax * i / 4), pad.l + pw * i / 4, pad.t + ph + 7); }
      ctx.fillStyle = css("--color-muted"); ctx.textAlign = "right"; ctx.font = SANS;
      ctx.fillText(s.xName || "", w - pad.r, h - 14);
      let near = null, nd = 14;
      for (const p of pts) {
        const x = X(p.x), y = Y(p.y);
        if (hov) { const d = Math.hypot(hov.x - x, hov.y - y); if (d < nd) { nd = d; near = p; } }
        ctx.fillStyle = css("--color-well"); ctx.beginPath(); ctx.arc(x, y, 5.5, 0, 7); ctx.fill();
        ctx.globalAlpha = 0.85; ctx.fillStyle = p.color; ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
      }
      if (near) {
        ctx.strokeStyle = css("--color-ink"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X(near.x), Y(near.y), 6.5, 0, 7); ctx.stroke();
        showTip(hov.cx, hov.cy, near.html || `<div class="tr"><span>${esc(s.xName)}</span><b>${esc(xf(near.x))}</b></div><div class="tr"><span>${esc(s.yName)}</span><b>${esc(yf(near.y))}</b></div>`);
      } else if (hov) hideTip();
      if (!pts.length) { ctx.fillStyle = css("--color-muted"); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = SANS; ctx.fillText("No carded models in this fleet", pad.l + pw / 2, pad.t + ph / 2); }
    };
    b.paint();
  }

  // ------------------------------------------------------------------------------------------------ timeline band
  // spec: {t0, t1, segments: [{t0, t1, color, label}], marks: [{t, label}]}
  function band(el, spec) {
    const b = box(el);
    b.spec = spec;
    b.draw = (ctx, w, h, hov) => {
      const s = b.spec, pad = { l: 44, r: 12, t: 8, b: 22 };
      const pw = w - pad.l - pad.r, bh = h - pad.t - pad.b;
      const X = (t) => pad.l + ((t - s.t0) / ((s.t1 - s.t0) || 1)) * pw;
      ctx.fillStyle = css("--color-rule"); ctx.fillRect(pad.l, pad.t, pw, bh);
      let hit = null;
      for (const g of s.segments) {
        const x0 = Math.max(pad.l, X(g.t0)), x1 = Math.min(w - pad.r, X(g.t1));
        if (x1 <= x0) continue;
        ctx.fillStyle = g.color; ctx.fillRect(x0, pad.t, Math.max(1, x1 - x0 - 2), bh);
        if (hov && hov.x >= x0 && hov.x <= x1) hit = g;
      }
      for (const m of s.marks || []) {
        const x = Math.round(X(m.t)) + 0.5;
        ctx.strokeStyle = css("--color-warn"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t - 4); ctx.lineTo(x, pad.t + bh + 4); ctx.stroke();
      }
      ctx.font = MONO; ctx.fillStyle = css("--color-muted"); ctx.textBaseline = "top";
      for (let i = 0; i <= 4; i++) { const t = s.t0 + (s.t1 - s.t0) * i / 4; ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center"; ctx.fillText(timeFmt(t, s.t1 - s.t0), pad.l + pw * i / 4, h - pad.b + 7); }
      if (hit) {
        const dur = hit.t1 - hit.t0;
        showTip(hov.cx, hov.cy, `<div class="tt">${esc(new Date(hit.t0 * 1000).toLocaleString())}</div><div class="tr"><span><i class="swatch" style="--c:${hit.color}"></i>${esc(hit.label)}</span><b>${dur >= 3600 ? (dur / 3600).toFixed(1) + " h" : Math.round(dur / 60) + " min"}</b></div>`);
      } else if (hov) hideTip();
    };
    b.paint();
  }

  // ------------------------------------------------------------------------------------------------ sparkline
  function spark(el, values, color) {
    line(el, { xs: values.map((_, i) => i), series: [{ name: "", color, values }], compact: true, yMin: 0 });
    const b = boxes.get(el);
    b.c.style.pointerEvents = "none";
    b.c.tabIndex = -1;
    b.c.setAttribute("aria-label", `Decode speed of the last ${values.length} requests`);
  }

  // ------------------------------------------------------------------------------------------------ gauge (SVG arc)
  // {value 0..1 or null, label, text, color, sub, term}
  const gauges = new WeakMap();
  function gauge(el, g) {
    const r = 40, cx = 50, cy = 50, a0 = Math.PI * 0.8, a1 = Math.PI * 2.2;
    const pt = (a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    const arc = (from, to) => { const [x0, y0] = pt(from), [x1, y1] = pt(to); return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 ${to - from > Math.PI ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`; };
    const v = g.value == null ? null : Math.max(0, Math.min(1, g.value));
    const fill = v == null || v === 0 ? "" : `<path d="${arc(a0, a0 + (a1 - a0) * Math.max(v, 0.005))}" stroke="${g.color}" stroke-width="6" fill="none" stroke-linecap="round"/>`;
    const html = `<svg viewBox="0 0 100 84" role="img" aria-label="${esc(g.label)} ${esc(g.text)}">
      <path d="${arc(a0, a1)}" stroke="${css("--color-rule-2")}" stroke-width="6" fill="none" stroke-linecap="round"/>${fill}
      <text x="50" y="54" text-anchor="middle" fill="${css("--color-ink")}" font-family="Geist Mono, monospace" font-size="17" font-weight="500">${esc(g.text)}</text>
      ${g.sub ? `<text x="50" y="68" text-anchor="middle" fill="${css("--color-muted")}" font-family="Geist, sans-serif" font-size="10">${esc(g.sub)}</text>` : ""}
    </svg><div class="gl">${window.TERMS && g.term ? TERMS.term(g.term, g.label) : esc(g.label)}</div>`;
    if (gauges.get(el) === html) return;
    const focused = el.contains(document.activeElement);
    gauges.set(el, html);
    el.innerHTML = html;
    if (focused) el.querySelector(".term")?.focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------------------------------------ local-host safe renders
  // No WebGL, no WebGPU, no backdrop filters: dense visuals are Uint32Array / ImageData drawn once per SSE tick.
  // Palette: 4 tiers x 64 heat levels, packed ABGR (little-endian Uint32Array in ImageData).
  // 0 SSD spill (hadal), 1 pinned DDR5 (twilight), 2 VRAM prior (sunlit), 3 VRAM adapted or loaned (foam).
  const PALETTE_RAMPS = [
    [[28, 8, 14], [196, 58, 80]],       // 0 SSD spill: oxblood to crimson
    [[10, 20, 38], [92, 140, 212]],     // 1 pinned DDR5: midnight to cerulean
    [[4, 32, 44], [108, 234, 212]],     // 2 VRAM prior: deep sea to sea-glass
    [[22, 54, 58], [190, 248, 234]],    // 3 VRAM adapted or loaned: soft foam
  ];
  function packABGR(r, g, b, a = 255) {
    return (((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
  }
  let paletteCache = null;
  function palette() {
    if (paletteCache) return paletteCache;
    const out = new Uint32Array(256);
    for (let t = 0; t < 4; t++) {
      const [lo, hi] = PALETTE_RAMPS[t];
      for (let q = 0; q < 64; q++) {
        const f = q / 63;
        out[t * 64 + q] = packABGR(
          Math.round(lo[0] + (hi[0] - lo[0]) * f),
          Math.round(lo[1] + (hi[1] - lo[1]) * f),
          Math.round(lo[2] + (hi[2] - lo[2]) * f), 255);
      }
    }
    paletteCache = out;
    return out;
  }
  // The water palette adds a wet glow at the top of the heat range; the tier test reads PALETTE_RAMPS only.
  let waterPalCache = null;
  let waterPalRamps = null;
  function waterPalette() {
    if (waterPalCache && waterPalRamps === PALETTE_RAMPS) return waterPalCache;
    const base = palette(), out = new Uint32Array(256);
    for (let t = 0; t < 4; t++) {
      for (let q = 0; q < 64; q++) {
        const c = base[t * 64 + q], r = c & 255, g = (c >>> 8) & 255, b = (c >>> 16) & 255;
        const glow = t >= 2 ? Math.max(0, (q - 42) / 21) * 0.24 : Math.max(0, (q - 52) / 11) * 0.14;
        out[t * 64 + q] = packABGR(
          Math.round(r + (255 - r) * glow),
          Math.round(g + (255 - g) * glow),
          Math.round(b + (255 - b) * glow), 255);
      }
    }
    waterPalCache = out;
    waterPalRamps = PALETTE_RAMPS;
    return out;
  }
  const driftGain = () => packABGR(255, 204, 120, 255);
  const driftLost = () => packABGR(226, 84, 104, 255);

  // Base64 -> Uint8Array, zlib inflate (DecompressionStream), optional XOR against the previous payload.
  function b64Bytes(text) {
    const bin = atob(text || "");
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  async function inflate(bytes) {
    if (typeof DecompressionStream === "undefined") throw new Error("no DecompressionStream");
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  function xorInto(prev, next) {
    if (!prev || prev.length !== next.length) return next;
    const out = new Uint8Array(next.length);
    for (let i = 0; i < next.length; i++) out[i] = prev[i] ^ next[i];
    return out;
  }
  async function decodeFrame(frame, prevPayload) {
    const raw = await inflate(b64Bytes(frame.d));
    return frame.full || !prevPayload || prevPayload.length !== raw.length ? raw : xorInto(prevPayload, raw);
  }

  // The 24 GiB arena ribbon: proportional byte bands, optional hatch, labels under each band and 1 GiB ticks.
  let ribbonScratch = null;
  function ribbon(canvas, spec) {
    const w = Math.max(64, Math.min(2048, spec.width || 1280)), h = Math.max(48, Math.min(160, spec.height || 72));
    const barH = Math.min(h - 24, spec.barH || 40);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ribbonScratch || ribbonScratch.w !== w || ribbonScratch.barH !== barH) {
      const im = ctx.createImageData(w, barH);
      ribbonScratch = { w, barH, img: im, px: new Uint32Array(im.data.buffer) };
    }
    const img = ribbonScratch.img;
    const px = ribbonScratch.px;
    const [br, bg, bb] = rgbOf(spec.background || css("--color-well"));
    const bgc = packABGR(br, bg, bb);
    px.fill(bgc);
    for (const seg of spec.segments || []) {
      const x0 = Math.max(0, Math.round(Math.min(seg.a, seg.b) * w));
      const x1 = Math.min(w, Math.round(Math.max(seg.a, seg.b) * w));
      if (x1 <= x0 && seg.minPx == null) continue;
      const end = Math.max(x1, Math.min(w, x0 + (seg.minPx == null ? 1 : seg.minPx)));
      const [r, g, b] = rgbOf(seg.color);
      const col = packABGR(r, g, b);
      const hat = seg.hatch ? packABGR(Math.round(r * 0.55 + br * 0.45), Math.round(g * 0.55 + bg * 0.45), Math.round(b * 0.55 + bb * 0.45)) : col;
      const y0 = seg.y0 == null ? 0 : Math.round(seg.y0 * barH), y1 = seg.y1 == null ? barH : Math.round(seg.y1 * barH);
      for (let y = Math.max(0, y0); y < Math.min(barH, y1); y++) {
        const row = y * w;
        if (seg.hatch) { for (let x = x0; x < end; x++) px[row + x] = ((x + y) % 10) < 5 ? hat : col; }
        else { for (let x = x0; x < end; x++) px[row + x] = col; }
      }
    }
    for (const m of spec.markers || []) {
      const x = Math.max(0, Math.min(w - 1, Math.round(m.x * w)));
      const [r, g, b] = rgbOf(m.color || css("--color-rule-2"));
      const col = packABGR(r, g, b);
      const y0 = Math.max(0, Math.round((m.y0 == null ? 0 : m.y0) * barH));
      const y1 = Math.min(barH, Math.round((m.y1 == null ? 1 : m.y1) * barH));
      for (let y = y0; y < y1; y++) px[y * w + x] = col;
    }
    ctx.putImageData(img, 0, 0);
    ctx.fillStyle = solid(spec.background || css("--color-well"));
    ctx.fillRect(0, barH, w, h - barH);
    // band separators
    ctx.fillStyle = solid(css("--color-well"), 0.85);
    for (const seg of spec.segments || []) {
      const x = Math.round(Math.min(1, Math.max(0, seg.a)) * w);
      ctx.fillRect(Math.max(0, x - 1), 0, 1, barH);
    }
    // under-band labels, clipped to the band width
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    for (const seg of spec.segments || []) {
      if (!seg.label) continue;
      const x0 = Math.round(seg.a * w), x1 = Math.round(seg.b * w), bw = x1 - x0;
      if (bw < 30) continue;
      ctx.save();
      ctx.beginPath(); ctx.rect(x0 + 2, barH, Math.max(0, bw - 4), h - barH); ctx.clip();
      const cx = (x0 + x1) / 2;
      ctx.font = '12px "Geist", system-ui, sans-serif';
      ctx.fillStyle = solid(css("--color-ink-2"));
      if (ctx.measureText(seg.label).width <= bw - 8) ctx.fillText(seg.label, cx, barH + Math.round((h - barH) * 0.32));
      if (seg.sub) {
        ctx.font = MONO;
        if (ctx.measureText(seg.sub).width <= bw - 8) {
          ctx.fillStyle = solid(css("--color-muted"));
          ctx.fillText(seg.sub, cx, barH + Math.round((h - barH) * 0.74));
        }
      }
      ctx.restore();
    }
    ctx.textAlign = "left";
  }

  // The Halocline column. One vertical core sample per layer:
  //   above the pycnocline the VRAM-resident experts (sunlit, hottest first in the water-column lens),
  //   below it the pinned DDR5 zone and the hadal SSD spill floor. The boundary is each layer's live quota.
  // lens: "strat" (VRAM-resident sorted to the top of each column), "canon" (expert id order),
  //       "drift" (gained amber, lost crimson, everything else dim).
  // Smooth pass: blendP mixes the target palette colour with the last displayed RGB (fromRGB -> outRGB) per cell,
  // so heat and tier changes cross-fade and retargets continue from the displayed frame. Quota and prior counts are
  // passed in already interpolated. No per-frame allocations in the pixel loops.
  function wcOrder(cells, nL, nE) {
    const order = new Uint16Array(nL * nE);
    const idx = new Array(nE);
    for (let l = 0; l < nL; l++) {
      const base = l * nE;
      for (let e = 0; e < nE; e++) idx[e] = e;
      idx.sort((a, b) => {
        const ca = cells[base + a], cb = cells[base + b];
        const ta = ca >> 6, tb = cb >> 6;
        if (ta !== tb) { const wa = ta === 2 ? 3 : ta === 3 ? 2 : ta; const wb = tb === 2 ? 3 : tb === 3 ? 2 : tb; return wb - wa; }
        const ha = ca & 63, hb = cb & 63;
        return (ta === 3 ? ha - hb : hb - ha) || a - b;
      });
      for (let r = 0; r < nE; r++) order[base + r] = idx[r];
    }
    return order;
  }
  let wcScratch = null;
  function waterColumn(canvas, overlay, d) {
    const nL = Math.max(1, d.nLayers | 0), nE = Math.max(1, d.nExperts | 0), n = nL * nE;
    const cells = d.cells, prior = d.prior, pal = waterPalette();
    const inflight = d.inflight || null;
    const inflightColor = packABGR(255, 176, 80, 255);
    const dpr = Math.min(devicePixelRatio || 1, 1.5);
    const cw = Math.max(80, canvas.clientWidth || 640), ch = Math.max(80, canvas.clientHeight || 360);
    const W = Math.min(1400, Math.round(cw * dpr)), H = Math.min(900, Math.round(ch * dpr));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext("2d");
    const x0 = Math.round(W * (44 / cw)), x1 = W - Math.round(W * (12 / cw));
    const y0 = Math.round(H * (8 / ch)), y1 = H - Math.round(H * (20 / ch));
    const pw = Math.max(1, x1 - x0), ph = Math.max(1, y1 - y0);
    const colW = pw / nL;
    if (!wcScratch || wcScratch.W !== W || wcScratch.H !== H || wcScratch.ph !== ph || wcScratch.nL !== nL) {
      wcScratch = {
        W, H, nL, ph,
        img: ctx.createImageData(W, H),
        cols: Array.from({ length: nL }, () => new Uint32Array(ph)),
        bx: new Int32Array(nL * 2),
      };
    }
    const img = wcScratch.img, px = new Uint32Array(img.data.buffer);
    const cols = wcScratch.cols, bx = wcScratch.bx;
    const [wr, wg, wb] = rgbOf(css("--color-well"));
    px.fill(packABGR(wr, wg, wb));
    const p = d.blendP == null ? 1 : Math.max(0, Math.min(1, d.blendP));
    const from = d.fromRGB, out = d.outRGB;
    const blending = !!(from && out && from.length >= n * 3 && out.length >= n * 3);
    const gain = driftGain(), lost = driftLost();
    const dim = (c, f) => { const r = ((c & 255) * f) | 0, g = (((c >>> 8) & 255) * f) | 0, b = (((c >>> 16) & 255) * f) | 0; return packABGR(r, g, b); };
    let order = null;
    if (d.lens === "strat") {
      if (d.order && d.order.length >= n) order = d.order;
      else {
        if (wcScratch.orderFor !== cells || wcScratch.orderLens !== "strat") {
          wcScratch.order = wcOrder(cells, nL, nE);
          wcScratch.orderFor = cells; wcScratch.orderLens = "strat";
        }
        order = wcScratch.order;
      }
    }
    for (let l = 0; l < nL; l++) {
      const col = cols[l], base = l * nE;
      bx[l * 2] = Math.round(x0 + l * colW);
      bx[l * 2 + 1] = Math.min(x1, Math.round(x0 + (l + 1) * colW));
      for (let r = 0; r < nE; r++) {
        const e = order ? order[base + r] : r;
        const i = base + e;
        const cell = cells[i] || 0, tier = cell >> 6, heat = cell & 63;
        let c = pal[cell];
        if (d.lens === "drift") {
          const bit = (prior && ((prior[i >> 3] >> (i & 7)) & 1)) === 1;
          const vram = tier >= 2;
          if (vram && !bit) c = gain;
          else if (!vram && bit) c = lost;
          else if (!vram) c = dim(pal[cell], 0.42);
        }
        if (inflight && inflight.has(i)) c = inflightColor;
        let tr = c & 255, tg = (c >>> 8) & 255, tb = (c >>> 16) & 255;
        if (blending) {
          const o = i * 3;
          if (p < 1) {
            const fr = from[o], fg = from[o + 1], fb = from[o + 2];
            tr = Math.round(fr + (tr - fr) * p);
            tg = Math.round(fg + (tg - fg) * p);
            tb = Math.round(fb + (tb - fb) * p);
          }
          out[o] = tr; out[o + 1] = tg; out[o + 2] = tb;
          c = packABGR(tr, tg, tb, 255);
        }
        const ya = Math.floor(r * ph / nE), yb = Math.min(ph, Math.floor((r + 1) * ph / nE));
        for (let y = ya; y < yb; y++) col[y] = c;
      }
    }
    for (let py = 0; py < ph; py++) {
      const row = (y0 + py) * W;
      for (let l = 0; l < nL; l++) {
        const xa = bx[l * 2], xb = bx[l * 2 + 1], c = cols[l][py];
        for (let x = xa; x < xb; x++) px[row + x] = c;
      }
    }
    ctx.putImageData(img, 0, 0);

    // vector overlay: the pycnocline, the prior waterline, zone labels, sparks and layer ticks
    if (overlay) {
      const ow = Math.round(cw), oh = Math.round(ch), odpr = Math.min(devicePixelRatio || 1, 2);
      if (overlay.width !== Math.round(ow * odpr) || overlay.height !== Math.round(oh * odpr)) { overlay.width = Math.round(ow * odpr); overlay.height = Math.round(oh * odpr); }
      const oc = overlay.getContext("2d");
      oc.setTransform(odpr, 0, 0, odpr, 0, 0);
      oc.clearRect(0, 0, ow, oh);
      const px0 = 44, px1 = ow - 12, py0 = 8, py1 = oh - 20, phh = py1 - py0, pww = px1 - px0;
      const xAt = (l) => px0 + (l + 0.5) / nL * pww;
      oc.strokeStyle = css("--color-rule");
      oc.lineWidth = 1;
      for (let l = 1; l < nL; l++) {
        const x = Math.round(px0 + l * pww / nL) + 0.5;
        oc.beginPath(); oc.moveTo(x, py0); oc.lineTo(x, py1); oc.stroke();
      }
      oc.strokeStyle = alpha(css("--water-vram"), 0.45);
      oc.beginPath(); oc.moveTo(px0, py0 + 0.5); oc.lineTo(px1, py0 + 0.5); oc.stroke();
      const yAt = (count) => py0 + Math.max(0, Math.min(1, count / nE)) * phh;
      const quotas = [];
      for (let l = 0; l < nL; l++) {
        const q = d.quota && d.quota[l] != null ? d.quota[l] : (d.vramPerLayer && d.vramPerLayer[l] != null ? d.vramPerLayer[l] : 0);
        quotas.push(q);
      }
      const smooth = (pts) => {
        oc.beginPath();
        oc.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) {
          const [x0p, y0p] = pts[i - 1], [x1p, y1p] = pts[i];
          const mx = (x0p + x1p) / 2, my = (y0p + y1p) / 2;
          if (i === 1) oc.lineTo(mx, my); else oc.quadraticCurveTo(x0p, y0p, mx, my);
        }
        const last = pts[pts.length - 1];
        oc.lineTo(last[0], last[1]);
      };
      // prior waterline: the experts resident at READY, per layer
      const pri = [];
      for (let l = 0; l < nL; l++) {
        let c;
        if (d.priorCounts && d.priorCounts[l] != null) c = d.priorCounts[l];
        else {
          c = 0;
          if (prior) for (let e = 0; e < nE; e++) { const i = l * nE + e; if ((prior[i >> 3] >> (i & 7)) & 1) c++; }
        }
        pri.push([xAt(l), yAt(c)]);
      }
      oc.save();
      oc.setLineDash([2, 3]);
      oc.strokeStyle = alpha(css("--water-foam"), 0.55);
      oc.lineWidth = 1;
      smooth(pri);
      oc.stroke();
      oc.restore();
      // pycnocline: each layer's live VRAM quota
      const q = quotas.map((c, l) => [xAt(l), yAt(c)]);
      oc.lineJoin = "round"; oc.lineCap = "round";
      oc.strokeStyle = alpha(css("--water-vram"), 0.22); oc.lineWidth = 5;
      smooth(q); oc.stroke();
      oc.strokeStyle = css("--water-vram"); oc.lineWidth = 1.5;
      smooth(q); oc.stroke();
      // hot expert sparks near the surface and the boundary
      const foam = css("--water-foam");
      for (let l = 0; l < nL; l++) {
        const base = l * nE;
        let rPrior = -1, rAdapt = -1, hPrior = -1, hAdapt = -1;
        if (order) {
          for (let r = 0; r < nE; r++) {
            const e = order[base + r], cell = cells[base + e] || 0, t = cell >> 6;
            if (t === 2 && rPrior < 0) { rPrior = r; hPrior = cell & 63; }
            if (t === 3) rAdapt = r;
          }
          if (rAdapt >= 0) hAdapt = (cells[base + order[base + rAdapt]] || 0) & 63;
        } else {
          for (let e = 0; e < nE; e++) {
            const cell = cells[base + e] || 0, t = cell >> 6;
            if (t === 2 && (cell & 63) > hPrior) { hPrior = cell & 63; rPrior = e; }
            if (t === 3 && (cell & 63) > hAdapt) { hAdapt = cell & 63; rAdapt = e; }
          }
        }
        const spark = (r, heat) => {
          if (r < 0 || heat < 26) return;
          const f = Math.max(0, Math.min(1, (heat - 26) / 37));
          const sx = xAt(l), sy = py0 + ((r + 0.5) / nE) * phh;
          oc.fillStyle = alpha(foam, 0.14 + 0.18 * f);
          oc.beginPath(); oc.arc(sx, sy, 2.6 + 1.6 * f, 0, 7); oc.fill();
          oc.fillStyle = alpha(foam, 0.45 + 0.5 * f);
          oc.beginPath(); oc.arc(sx, sy, 1 + 0.8 * f, 0, 7); oc.fill();
        };
        spark(rPrior, hPrior);
        spark(rAdapt, hAdapt);
      }
      // xq async-swap sparks across the pycnocline: eased pulses passed in by the deck
      if (d.sparks && d.sparks.length) {
        const sw = css("--water-swap");
        for (const sp of d.sparks) {
          const a = sp.alpha == null ? 1 : Math.max(0, Math.min(1, sp.alpha));
          if (a <= 0.01) continue;
          const l = Math.max(0, Math.min(nL - 1, sp.layer));
          const qv = quotas[Math.round(l)] != null ? quotas[Math.round(l)] : 0;
          const sx = xAt(l) + (sp.dx || 0);
          const sy = yAt(qv) + (sp.dy || 0);
          oc.fillStyle = alpha(sw, 0.26 * a);
          oc.beginPath(); oc.arc(sx, sy, 3.2 + 1.4 * a, 0, 7); oc.fill();
          oc.fillStyle = alpha(sw, 0.92 * a);
          oc.beginPath(); oc.arc(sx, sy, 1.4, 0, 7); oc.fill();
        }
      } else if ((d.swaps || 0) > 0) {
        const sw = css("--water-swap");
        const m = Math.min(18, d.swaps | 0);
        for (let i = 0; i < m; i++) {
          const l = (i * 11 + (d.swaps | 0) * 3) % nL;
          const sy = yAt(quotas[l]) + (((i * 7 + (d.swaps | 0)) % 9) - 4) * 0.7;
          const sx = xAt(l) + ((i % 3) - 1) * 1.5;
          oc.fillStyle = alpha(sw, 0.28); oc.beginPath(); oc.arc(sx, sy, 3.4, 0, 7); oc.fill();
          oc.fillStyle = solid(sw); oc.beginPath(); oc.arc(sx, sy, 1.4, 0, 7); oc.fill();
        }
      }
      // amber notches on layers holding adapted or loaned experts while a prompt loan is out
      if ((d.loaned || 0) > 0) {
        oc.fillStyle = css("--water-loan");
        for (let l = 0; l < nL; l++) {
          const base = l * nE; let adapted = false;
          for (let e = 0; e < nE; e++) if ((cells[base + e] >> 6) === 3) { adapted = true; break; }
          if (!adapted) continue;
          const x = xAt(l), y = yAt(quotas[l]);
          oc.fillRect(x - 1, y - 1, 2, 4);
        }
      }
      // zone labels over the two water masses
      let nRes = 0, nPin = 0;
      if (d.counts) { nRes = Math.round(d.counts.res || 0); nPin = Math.round(d.counts.pin || 0); }
      else for (let i = 0; i < n; i++) { const tt = (cells[i] || 0) >> 6; if (tt >= 2) nRes++; else if (tt === 1) nPin++; }
      const chip = (text, x, y, color) => {
        oc.font = '12px "Geist", system-ui, sans-serif'; oc.textAlign = "center"; oc.textBaseline = "middle";
        const tw = oc.measureText(text).width;
        oc.fillStyle = solid(css("--color-well"), 0.78);
        oc.beginPath(); oc.roundRect(x - tw / 2 - 8, y - 10, tw + 16, 20, 5); oc.fill();
        oc.fillStyle = solid(color);
        oc.fillText(text, x, y);
      };
      let avgQ = 0; for (const c of quotas) avgQ += c; avgQ = quotas.length ? avgQ / quotas.length : 0;
      if (yAt(avgQ) - py0 > 36) chip(`Sunlit VRAM experts, ${nRes.toLocaleString()}`, px0 + pww * 0.5, py0 + 16, css("--color-ink"));
      if (py1 - yAt(avgQ) > 36) chip(`Twilight pinned experts, ${nPin.toLocaleString()}`, px0 + pww * 0.5, Math.min(py1 - 16, yAt(avgQ) + 32), css("--color-ink-2"));
      // layer ticks and zone words
      oc.font = MONO; oc.textBaseline = "middle";
      oc.fillStyle = css("--color-muted"); oc.textAlign = "left";
      oc.fillText("vram", 8, py0 + 12);
      oc.fillText("ram", 8, Math.min(py1 - 30, Math.max(py0 + 46, (yAt(avgQ) + py1 - 26) / 2)));
      oc.fillText("ssd", 8, py1 - 10);
      const step = Math.max(1, Math.round(nL / 6));
      oc.textAlign = "center"; oc.textBaseline = "top";
      for (let l = 0; l < nL; l += step) {
        const x = Math.round(xAt(l)) + 0.5;
        oc.strokeStyle = css("--color-rule-2"); oc.lineWidth = 1;
        oc.beginPath(); oc.moveTo(x, py1); oc.lineTo(x, py1 + 3); oc.stroke();
        oc.fillStyle = css("--color-muted"); oc.fillText(String(l), x, py1 + 6);
      }
      const lastX = Math.round(xAt(nL - 1)) + 0.5;
      oc.strokeStyle = css("--color-rule-2"); oc.beginPath(); oc.moveTo(lastX, py1); oc.lineTo(lastX, py1 + 3); oc.stroke();
      oc.textAlign = "right"; oc.fillStyle = css("--color-muted"); oc.fillText(String(nL - 1), lastX, py1 + 6);
    }
    return { nL, nE };
  }

  // The three-tier memory column: static isometric plates (the SVG beside it) with live bands and labels on top.
  // spec: {tiers: {vram, ram, nvme: {bands:[{f0,f1,color,hatch}], ghost, rings}}, notes: {vram, ram, nvme}}
  const ISO_GEO = {
    vram: { top: [320, 60], right: [600, 140], left: [40, 140] },
    ram: { top: [320, 368], right: [600, 448], left: [40, 448] },
    nvme: { top: [320, 580], right: [600, 660], left: [40, 660] },
  };
  function isoPt(g, u, v) {
    return [g.top[0] + u * (g.right[0] - g.top[0]) + v * (g.left[0] - g.top[0]),
            g.top[1] + u * (g.right[1] - g.top[1]) + v * (g.left[1] - g.top[1])];
  }
  function isoPoly(ctx, pts) {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
  }
  function isoHatch(ctx, pts, color) {
    ctx.save(); isoPoly(ctx, pts); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = 1;
    for (let d = -320; d < 700; d += 8) { ctx.beginPath(); ctx.moveTo(d, 40); ctx.lineTo(d + 300, 340); ctx.stroke(); }
    ctx.restore();
  }
  function isoLabel(ctx, text, x, y, color, sub, k) {
    const f = 12 * (k || 1), fm = 11 * (k || 1);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.font = `${f}px "Geist", system-ui, sans-serif`;
    let tw = ctx.measureText(text).width;
    if (sub) { ctx.font = `${fm}px "Geist Mono", ui-monospace, monospace`; tw = Math.max(tw, ctx.measureText(sub).width); }
    const hgt = sub ? 32 * (k || 1) : 22 * (k || 1);
    ctx.fillStyle = solid(css("--color-well"), 0.82);
    ctx.beginPath(); ctx.roundRect(x - tw / 2 - 8, y - hgt / 2, tw + 16, hgt, 5); ctx.fill();
    ctx.font = `${f}px "Geist", system-ui, sans-serif`; ctx.fillStyle = solid(color);
    ctx.fillText(text, x, sub ? y - 7 * (k || 1) : y);
    if (sub) { ctx.font = `${fm}px "Geist Mono", ui-monospace, monospace`; ctx.fillStyle = solid(css("--color-muted")); ctx.fillText(sub, x, y + 8 * (k || 1)); }
  }
  function isoColumn(canvas, spec) {
    const dpr = Math.min(devicePixelRatio || 1, 1.5);
    const W = Math.round(640 * dpr), H = Math.round(760 * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, 640, 760);
    const sp = spec || {}, tiers = sp.tiers || {};
    for (const key of ["vram", "ram", "nvme"]) {
      const g = ISO_GEO[key], t = tiers[key] || {};
      const diamond = [g.top, g.right, isoPt(g, 1, 1), g.left];
      ctx.save();
      isoPoly(ctx, diamond); ctx.clip();
      ctx.fillStyle = solid(css("--color-well"), 0.55); ctx.fillRect(0, 0, 640, 760);
      for (const band of t.bands || []) {
        const pts = [isoPt(g, band.f0, 0), isoPt(g, band.f1, 0), isoPt(g, band.f1, 1), isoPt(g, band.f0, 1)];
        isoPoly(ctx, pts);
        ctx.fillStyle = solid(band.color, 0.94); ctx.fill();
        if (band.hatch) isoHatch(ctx, pts, solid(css("--color-well"), 0.55));
        ctx.strokeStyle = solid(css("--color-well"), 0.9); ctx.lineWidth = 1; ctx.stroke();
      }
      if (t.rings) {
        ctx.strokeStyle = alpha(css("--color-accent"), 0.35); ctx.lineWidth = 1;
        const cxm = (g.top[0] + g.left[0] + g.right[0] + isoPt(g, 1, 1)[0]) / 4;
        const cym = (g.top[1] + g.left[1] + g.right[1] + isoPt(g, 1, 1)[1]) / 4;
        for (const rx of [36, 62, 88]) { ctx.beginPath(); ctx.ellipse(cxm, cym, rx, rx * 0.32, 0, 0, Math.PI * 2); ctx.stroke(); }
      }
      if (t.ghost) {
        ctx.setLineDash([4, 4]); ctx.strokeStyle = solid(css("--color-rule-2")); ctx.lineWidth = 1;
        isoPoly(ctx, diamond); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.restore();
    }
    // static labels and live summaries, drawn over the fills; larger on a phone so they stay legible
    const k = (canvas.clientWidth || 640) < 420 ? 1.6 : 1;
    isoLabel(ctx, "Tier 1, RTX 4090, 24.0 GiB VRAM", 320, 58, css("--color-ink"), (sp.notes && sp.notes.vram) || "", k);
    isoLabel(ctx, "Halocline boundary plane", 320, 300, css("--color-ink-2"), "", k);
    isoLabel(ctx, "Tier 2, pinned DDR5, 64 GiB", 320, 366, css("--color-ink"), (sp.notes && sp.notes.ram) || "", k);
    isoLabel(ctx, "Tier 3, NVMe .halo mmap, PLE store", 320, 578, css("--color-ink"), (sp.notes && sp.notes.nvme) || "", k);
  }

  window.HC = { line, bars, scatter, band, spark, gauge, esc, fmt: fmtDefault, niceMax, hideTip, palette, decodeFrame, ribbon, waterColumn, waterOrder: wcOrder, isoColumn, PALETTE_RAMPS };
})();
