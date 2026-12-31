// Halocline console charts: canvas line/area, bars, scatter, timeline band, sparkline; SVG gauge. No dependencies.
// Every chart keeps its last spec and redraws on resize; line, bar, scatter and band charts carry a hover tooltip.
"use strict";
(function () {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const tip = () => document.getElementById("tip");
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const MONO = '11px "Geist Mono", ui-monospace, monospace';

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
  let active = null;                          // the chart whose tooltip is open: a tap elsewhere or a scroll closes it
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
    // the chart's name is its panel's heading; describe() adds the newest figures
    const h = el.closest(".panel, .tile")?.querySelector("h2, h3, .tile-h");
    b.name = h ? (h.querySelector(".term")?.textContent || h.firstChild?.textContent || h.textContent).trim() : "Chart";
    c.setAttribute("role", "img"); c.setAttribute("aria-label", b.name); c.tabIndex = 0;
    const look = (cx, cy) => { active = b; const r = c.getBoundingClientRect(); b.hoverAt = { x: cx - r.left, y: cy - r.top, cx, cy }; b.paint(); };
    const leave = () => { if (b.hoverAt) { b.hoverAt = null; hideTip(); b.paint(); } };
    b.leave = leave;
    // a mouse shows a point's figures by hovering, a finger by a tap or a sideways drag, the keyboard by arrow keys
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

  // the smallest round number >= v that splits into four round ticks (4, 8, 20, 40, 100, 200, 400 ...)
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
      const pad = s.compact ? { l: 2, r: 2, t: 6, b: 2 } : { l: 44, r: 10, t: 8, b: 20 };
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
      // grid
      ctx.font = MONO;
      ctx.lineWidth = 1;
      const rows = s.compact ? 2 : 4;
      for (let i = 0; i <= rows; i++) {
        const v = min + (max - min) * (i / rows), y = Math.round(Y(v)) + 0.5;
        ctx.strokeStyle = css("--grid");
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        if (!s.compact) { ctx.fillStyle = css("--fg-3"); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(fmt(v), pad.l - 6, y); }
      }
      if (!s.compact && n > 1) {
        ctx.fillStyle = css("--fg-3"); ctx.textBaseline = "top";
        const ticks = Math.max(2, Math.min(6, Math.floor(pw / 140)));
        for (let i = 0; i <= ticks; i++) {
          const t = t0 + (t1 - t0) * (i / ticks), x = pad.l + pw * (i / ticks);
          ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
          ctx.fillText(s.xTick ? s.xTick(t) : s.xLabel ? s.xLabel(t) : timeFmt(t, t1 - t0), x, h - pad.b + 5);
        }
      }
      if (!n || s.series.every((se) => se.values.every((v) => v == null || v === 0)) && s.empty) {
        ctx.fillStyle = css("--fg-3"); ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.font = '12px "Geist", sans-serif';
        ctx.fillText(s.empty || "No data yet", pad.l + pw / 2, pad.t + ph / 2);
        if (!n) return;
      }
      for (const se of s.series) {
        const col = se.color;
        if (se.bars) {
          const bw = Math.max(2, Math.min(8, pw / Math.max(n, 1) * 0.8));
          ctx.fillStyle = css("--grid");
          ctx.fillRect(pad.l, Math.round(Y(min)) - 0.5, pw, 1);
          se.values.forEach((v, i) => {
            if (!v) return;
            const x = X(i), y = Y(Math.min(v, max));
            ctx.fillStyle = col;
            ctx.beginPath(); ctx.roundRect(x - bw / 2, y, bw, Y(min) - y, [2, 2, 0, 0]); ctx.fill();
          });
          continue;
        }
        // runs of non-null values
        let run = [];
        const runs = [];
        se.values.forEach((v, i) => { if (v == null) { if (run.length) runs.push(run); run = []; } else run.push(i); });
        if (run.length) runs.push(run);
        for (const r of runs) {
          if (se.fill !== false) {
            const g = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
            g.addColorStop(0, col + "55"); g.addColorStop(1, col + "00");
            ctx.fillStyle = g;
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
      // hover: crosshair at the nearest sample, a ringed dot per series, the tooltip
      if (hov && n && hov.x >= pad.l - 4 && hov.x <= w - pad.r + 4) {
        let best = 0, bd = Infinity;
        for (let i = 0; i < n; i++) { const d = Math.abs(X(i) - hov.x); if (d < bd) { bd = d; best = i; } }
        const x = Math.round(X(best)) + 0.5;
        ctx.strokeStyle = css("--line-2"); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
        let rows2 = "";
        for (const se of s.series) {
          const v = se.values[best];
          if (v == null) continue;
          ctx.fillStyle = css("--surface"); ctx.beginPath(); ctx.arc(x, Y(Math.min(v, max)), 5, 0, 7); ctx.fill();
          ctx.fillStyle = se.color; ctx.beginPath(); ctx.arc(x, Y(Math.min(v, max)), 3.2, 0, 7); ctx.fill();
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
      const pad = { l: 44, r: 10, t: 18, b: 34 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const max = niceMax(Math.max(0, ...s.values.map((v) => v || 0)) * 1.05);
      ctx.font = MONO;
      for (let i = 0; i <= 4; i++) {
        const y = Math.round(pad.t + ph - ph * i / 4) + 0.5;
        ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = css("--fg-3"); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(fmt(max * i / 4), pad.l - 6, y);
      }
      if (!n) return;
      const slot = pw / n, bw = Math.min(64, slot * 0.6);
      let hit = -1;
      for (let i = 0; i < n; i++) {
        const v = s.values[i] || 0, bh = (v / max) * ph, x = pad.l + slot * i + (slot - bw) / 2, y = pad.t + ph - bh;
        const on = hov && hov.x >= pad.l + slot * i && hov.x < pad.l + slot * (i + 1);
        if (on) hit = i;
        ctx.fillStyle = s.colors[i] + (on || hov == null ? "" : "b0");
        roundTop(ctx, x, y, bw, bh, 4); ctx.fill();
        ctx.fillStyle = css("--fg"); ctx.textAlign = "center"; ctx.textBaseline = "bottom";
        if (v) ctx.fillText(fmt(v), x + bw / 2, y - 3);
        ctx.fillStyle = css("--fg-2"); ctx.textBaseline = "top";
        ctx.font = '11.5px "Geist", sans-serif';
        ctx.fillText(clip(ctx, s.labels[i], slot - 6), x + bw / 2, pad.t + ph + 6);
        if (s.sub) { ctx.fillStyle = css("--fg-3"); ctx.fillText(clip(ctx, s.sub[i] || "", slot - 6), x + bw / 2, pad.t + ph + 20); }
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
      const pad = { l: 44, r: 12, t: 10, b: 34 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const xf = s.xFmt || fmtDefault, yf = s.yFmt || fmtDefault;
      let xmax = 1, ymax = 1, xmin = s.xLog ? 1e9 : 0;
      for (const p of pts) { if (p.x > xmax) xmax = p.x; if (p.y > ymax) ymax = p.y; if (s.xLog && p.x > 0 && p.x < xmin) xmin = p.x; }
      if (s.xLog) { xmin = Math.pow(10, Math.floor(Math.log10(Math.max(1, xmin === 1e9 ? 1 : xmin)))); xmax = Math.pow(10, Math.ceil(Math.log10(xmax))); }
      else xmax = niceMax(xmax);
      ymax = niceMax(ymax * 1.05);
      const X = (v) => pad.l + (s.xLog ? (Math.log10(Math.max(v, xmin)) - Math.log10(xmin)) / ((Math.log10(xmax) - Math.log10(xmin)) || 1) : v / xmax) * pw;
      const Y = (v) => pad.t + ph - (v / ymax) * ph;
      ctx.font = MONO;
      for (let i = 0; i <= 4; i++) {
        const y = Math.round(pad.t + ph - ph * i / 4) + 0.5;
        ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = css("--fg-3"); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(yf(ymax * i / 4), pad.l - 6, y);
      }
      ctx.textBaseline = "top";
      if (s.xLog) {
        for (let v = xmin; v <= xmax; v *= 10) { const x = X(v); ctx.textAlign = v * 10 > xmax ? "right" : "center"; ctx.fillText(xf(v), x, pad.t + ph + 5);
          ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, pad.t); ctx.lineTo(Math.round(x) + 0.5, pad.t + ph); ctx.stroke(); }
      } else for (let i = 0; i <= 4; i++) { ctx.textAlign = "center"; ctx.fillText(xf(xmax * i / 4), pad.l + pw * i / 4, pad.t + ph + 5); }
      ctx.fillStyle = css("--fg-3"); ctx.textAlign = "right"; ctx.font = '11px "Geist", sans-serif';
      ctx.fillText(s.xName || "", w - pad.r, h - 12);
      let near = null, nd = 14;
      for (const p of pts) {
        const x = X(p.x), y = Y(p.y);
        if (hov) { const d = Math.hypot(hov.x - x, hov.y - y); if (d < nd) { nd = d; near = p; } }
        ctx.fillStyle = css("--surface"); ctx.beginPath(); ctx.arc(x, y, 5.2, 0, 7); ctx.fill();
        ctx.fillStyle = p.color + "d0"; ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill();
      }
      if (near) {
        ctx.strokeStyle = css("--fg"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X(near.x), Y(near.y), 6.5, 0, 7); ctx.stroke();
        showTip(hov.cx, hov.cy, near.html || `<div class="tr"><span>${esc(s.xName)}</span><b>${esc(xf(near.x))}</b></div><div class="tr"><span>${esc(s.yName)}</span><b>${esc(yf(near.y))}</b></div>`);
      } else if (hov) hideTip();
      if (!pts.length) { ctx.fillStyle = css("--fg-3"); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = '12px "Geist", sans-serif'; ctx.fillText("No requests in this range", pad.l + pw / 2, pad.t + ph / 2); }
    };
    b.paint();
  }

  // ------------------------------------------------------------------------------------------------ timeline band
  // spec: {t0, t1, segments: [{t0, t1, color, label}], marks: [{t, label}]}
  function band(el, spec) {
    const b = box(el);
    b.spec = spec;
    b.draw = (ctx, w, h, hov) => {
      const s = b.spec, pad = { l: 44, r: 10, t: 6, b: 20 };
      const pw = w - pad.l - pad.r, bh = h - pad.t - pad.b;
      const X = (t) => pad.l + ((t - s.t0) / ((s.t1 - s.t0) || 1)) * pw;
      ctx.fillStyle = "rgba(127,247,232,0.04)"; ctx.fillRect(pad.l, pad.t, pw, bh);
      let hit = null;
      for (const g of s.segments) {
        const x0 = Math.max(pad.l, X(g.t0)), x1 = Math.min(w - pad.r, X(g.t1));
        if (x1 <= x0) continue;
        ctx.fillStyle = g.color; ctx.fillRect(x0, pad.t, Math.max(1, x1 - x0 - 2), bh);
        if (hov && hov.x >= x0 && hov.x <= x1) hit = g;
      }
      for (const m of s.marks || []) {
        const x = Math.round(X(m.t)) + 0.5;
        ctx.strokeStyle = css("--warn"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t - 3); ctx.lineTo(x, pad.t + bh + 3); ctx.stroke();
      }
      ctx.font = MONO; ctx.fillStyle = css("--fg-3"); ctx.textBaseline = "top";
      for (let i = 0; i <= 5; i++) { const t = s.t0 + (s.t1 - s.t0) * i / 5; ctx.textAlign = i === 0 ? "left" : i === 5 ? "right" : "center"; ctx.fillText(timeFmt(t, s.t1 - s.t0), pad.l + pw * i / 5, h - pad.b + 5); }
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
  // {value 0..1 or null, label, text, color}
  const gauges = new WeakMap();
  function gauge(el, g) {
    const r = 40, cx = 50, cy = 50, a0 = Math.PI * 0.8, a1 = Math.PI * 2.2;
    const pt = (a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    const arc = (from, to) => { const [x0, y0] = pt(from), [x1, y1] = pt(to); return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 ${to - from > Math.PI ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`; };
    const v = g.value == null ? null : Math.max(0, Math.min(1, g.value));
    const fill = v == null || v === 0 ? "" : `<path d="${arc(a0, a0 + (a1 - a0) * Math.max(v, 0.005))}" stroke="${g.color}" stroke-width="7" fill="none" stroke-linecap="round"/>`;
    const html = `<svg viewBox="0 0 100 84" role="img" aria-label="${esc(g.label)} ${esc(g.text)}">
      <path d="${arc(a0, a1)}" stroke="rgba(127,247,232,0.08)" stroke-width="7" fill="none" stroke-linecap="round"/>${fill}
      <text x="50" y="54" text-anchor="middle" fill="${css("--fg")}" font-family="Geist Mono, monospace" font-size="17" font-weight="500">${esc(g.text)}</text>
      ${g.sub ? `<text x="50" y="68" text-anchor="middle" fill="${css("--fg-3")}" font-family="Geist, sans-serif" font-size="10">${esc(g.sub)}</text>` : ""}
    </svg><div class="gl">${window.TERMS && g.term ? TERMS.term(g.term, g.label) : esc(g.label)}</div>`;
    if (gauges.get(el) === html) return;
    const focused = el.contains(document.activeElement);        // the redraw replaces the label button
    gauges.set(el, html);
    el.innerHTML = html;
    if (focused) el.querySelector(".term")?.focus({ preventScroll: true });
  }


  // ------------------------------------------------------------------------------------------------ local-host safe renderers
  // No WebGL, no WebGPU, no backdrop filters: dense visuals are Uint32Array / ImageData drawn once per SSE tick.
  // Palette: 4 tiers x 64 heat levels, packed ABGR (little-endian Uint32Array in ImageData).
  const PALETTE_RAMPS = [
    [[26, 10, 16], [214, 48, 84]],      // 0 SSD spill (hadal floor): crimson
    [[8, 26, 46], [78, 158, 214]],      // 1 pinned DDR5 (twilight): cerulean
    [[4, 42, 54], [127, 247, 232]],     // 2 VRAM prior (sunlit): deep teal to glow
    [[30, 72, 72], [216, 255, 250]],    // 3 VRAM adapted / loaned: foam cyan
  ];
  function packABGR(r, g, b, a = 255) {
    return ((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255);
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
  const hexABGR = (hex) => {
    const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})/i.exec(String(hex || "").trim());
    return m ? packABGR(parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16), 255) : packABGR(20, 40, 50, 255);
  };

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

  // The 24 GiB arena ribbon: one row of pixels, segments by byte fraction, ticks and amber markers.
  function ribbon(canvas, spec) {
    const w = Math.max(64, Math.min(2048, spec.width || 1024)), h = Math.max(12, spec.height || 34);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d", { alpha: false });
    const img = ctx.createImageData(w, h);
    const px = new Uint32Array(img.data.buffer);
    const bg = hexABGR(spec.background || "#041118");
    px.fill(bg);
    for (const seg of spec.segments || []) {
      const x0 = Math.max(0, Math.round(Math.min(seg.a, seg.b) * w));
      const x1 = Math.min(w, Math.round(Math.max(seg.a, seg.b) * w));
      if (x1 <= x0 && seg.minPx == null) continue;
      const end = Math.max(x1, Math.min(w, x0 + (seg.minPx == null ? 1 : seg.minPx)));
      const col = hexABGR(seg.color);
      const y0 = seg.y0 == null ? 0 : Math.round(seg.y0 * h), y1 = seg.y1 == null ? h : Math.round(seg.y1 * h);
      for (let y = Math.max(0, y0); y < Math.min(h, y1); y++) {
        const row = y * w;
        for (let x = x0; x < end; x++) px[row + x] = col;
      }
    }
    for (const m of spec.markers || []) {
      const x = Math.max(0, Math.min(w - 1, Math.round(m.x * w)));
      const col = hexABGR(m.color || "#e9c341");
      const y0 = Math.max(0, Math.round((m.y0 == null ? 0 : m.y0) * h));
      const y1 = Math.min(h, Math.round((m.y1 == null ? 1 : m.y1) * h));
      for (let y = y0; y < y1; y++) px[y * w + x] = col;
    }
    ctx.putImageData(img, 0, 0);
  }

  // The Halocline water column: L columns (layers) x E rows (experts), CPU ImageData, plus a vector contour canvas.
  // lens: "strat" (VRAM-resident experts sorted to the top of each column), "canon" (expert id order),
  //       "drift" (expert id order, prior bitmap: gained amber, lost crimson, kept palette, non-VRAM dim).
  function waterColumn(canvas, overlay, d) {
    const nL = Math.max(1, d.nLayers | 0), nE = Math.max(1, d.nExperts | 0);
    const cells = d.cells, prior = d.prior, pal = palette();
    if (canvas.width !== nL || canvas.height !== nE) { canvas.width = nL; canvas.height = nE; }
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(nL, nE);
    const px = new Uint32Array(img.data.buffer);
    let order = null;
    if (d.lens === "strat") {
      order = new Uint16Array(nL * nE);
      const idx = new Array(nE);
      for (let l = 0; l < nL; l++) {
        const base = l * nE;
        for (let e = 0; e < nE; e++) idx[e] = e;
        idx.sort((a, b) => {
          const ca = cells[base + a], cb = cells[base + b];
          const ta = ca >> 6, tb = cb >> 6;
          if (ta !== tb) return tb - ta;
          return (cb & 63) - (ca & 63) || a - b;
        });
        for (let r = 0; r < nE; r++) order[base + r] = idx[r];
      }
    }
    const amberGain = packABGR(255, 196, 84, 255);
    const crimLost = packABGR(229, 72, 107, 255);
    for (let l = 0; l < nL; l++) {
      const base = l * nE;
      for (let r = 0; r < nE; r++) {
        const e = order ? order[base + r] : r;
        const cell = cells[base + e] || 0, tier = cell >> 6, heat = cell & 63;
        let col = pal[cell];
        if (d.lens === "drift") {
          const bit = (prior && ((prior[(base + e) >> 3] >> ((base + e) & 7)) & 1)) === 1;
          const vram = tier >= 2;
          if (vram && !bit) col = amberGain;
          else if (!vram && bit) col = crimLost;
          else if (!vram) {
            // dim the non-VRAM sea, keeping the tier hue faintly visible
            const c = pal[tier * 64 + heat];
            const a = (c >>> 24) & 255, b = (c >>> 16) & 255, g = (c >>> 8) & 255, rr = c & 255;
            col = packABGR((rr * 0.28) | 0, (g * 0.28) | 0, (b * 0.28) | 0, 255);
          }
        }
        px[r * nL + l] = col;
      }
    }
    ctx.putImageData(img, 0, 0);
    // the pycnocline contour: one point per layer at its VRAM-resident count / nExperts (or quota if supplied)
    if (overlay) {
      const ow = Math.max(1, Math.min(2048, Math.round(overlay.clientWidth || nL * 8)));
      const oh = Math.max(1, Math.min(1024, Math.round(overlay.clientHeight || nE)));
      if (overlay.width !== ow || overlay.height !== oh) { overlay.width = ow; overlay.height = oh; }
      const oc = overlay.getContext("2d");
      oc.clearRect(0, 0, ow, oh);
      const vpl = d.vramPerLayer || [];
      const quota = d.quota == null ? null : d.quota;
      const pt = (l) => {
        const count = quota != null ? quota : (vpl[l] || 0);
        const f = Math.max(0, Math.min(1, count / nE));
        // in stratified view rows are sorted by tier, so top = 0; otherwise the boundary is still the quota row
        return [ow * (l + 0.5) / nL, oh * f];
      };
      oc.lineWidth = 1.5;
      oc.strokeStyle = "rgba(127,247,232,0.95)";
      oc.shadowColor = "rgba(127,247,232,0.55)";
      oc.shadowBlur = 5;
      oc.beginPath();
      for (let l = 0; l < nL; l++) { const [x, y] = pt(l); if (l === 0) oc.moveTo(x, y); else oc.lineTo(x, y); }
      oc.stroke();
      oc.shadowBlur = 0;
      if ((d.swaps || 0) > 0) {
        oc.fillStyle = "rgba(242,166,43,0.95)";
        for (let l = 0; l < nL; l++) {
          const base = l * nE;
          let hasAdapted = false;
          for (let e = 0; e < nE; e++) if ((cells[base + e] >> 6) === 3) { hasAdapted = true; break; }
          if (!hasAdapted) continue;
          const [x, y] = pt(l);
          oc.fillRect(x - 1, Math.max(0, y - 2), 2, 3);
        }
      }
    }
    return { order, nL, nE };
  }

  window.HC = { line, bars, scatter, band, spark, gauge, esc, fmt: fmtDefault, niceMax, hideTip, palette, decodeFrame, ribbon, waterColumn, PALETTE_RAMPS };
})();
