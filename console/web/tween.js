// Halocline console: shared tween engine for live snapshots.
// One requestAnimationFrame loop runs only while a tween is active and the tab is visible; it stops when every
// channel has settled. One cubic ease-out; retargets start from the currently displayed value, so a frame that lands
// mid-flight never snaps back. Prefers-reduced-motion applies target values at once and never starts the loop.
// DOM work is limited to textContent of [data-tn] spans and transform: scaleX() on bars. No external dependencies.
(function (root) {
  "use strict";
  const DUR = 720;          // ms for live telemetry retargets (600-900 range)
  const DUR_SHORT = 320;
  const easeOutCubic = (t) => {
    if (!(t > 0)) return 0;
    if (t >= 1) return 1;
    const u = 1 - t;
    return 1 - u * u * u;
  };
  const isNum = (v) => typeof v === "number" && isFinite(v);
  const okTarget = (t) => isNum(t) || (Array.isArray(t) && t.length > 0 && t.every(isNum));
  const clone = (v) => (Array.isArray(v) ? v.slice() : v);
  const same = (a, b) => {
    if (Array.isArray(a) && Array.isArray(b)) {
      if (a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
      return true;
    }
    return a === b;
  };
  const mix = (a, b, f) => {
    if (Array.isArray(a) && Array.isArray(b) && a.length === b.length) {
      const out = new Array(a.length);
      for (let i = 0; i < a.length; i++) out[i] = isNum(a[i]) && isNum(b[i]) ? a[i] + (b[i] - a[i]) * f : b[i];
      return out;
    }
    return isNum(a) && isNum(b) ? a + (b - a) * f : b;
  };

  // One displayed value channel. Scalars or fixed-length numeric arrays. A dash (null) is not a number:
  // a value that appears from a dash shows at once, and a dash that appears is shown at once.
  class Channel {
    constructor(initial) {
      this.from = null;
      this.to = null;
      this.value = null;
      this.t0 = -1;
      this.dur = DUR;
      if (okTarget(initial)) { this.from = clone(initial); this.to = clone(initial); this.value = clone(initial); }
    }
    active() { return this.t0 >= 0; }
    retarget(target, now, dur, reduced) {
      if (!okTarget(target)) {
        this.from = this.to = this.value = null;
        this.t0 = -1;
        return;
      }
      // The same snapshot arriving again must not restart a tween that is already heading to that target.
      if (okTarget(this.to) && same(this.to, target)) {
        if (reduced || !this.active()) { this.value = clone(target); this.t0 = -1; }
        return;
      }
      const cur = this.value;
      if (!okTarget(cur)) {
        this.from = clone(target);
        this.to = clone(target);
        this.value = clone(target);
        this.t0 = -1;
        return;
      }
      if (same(cur, target) || reduced) {
        this.from = clone(target);
        this.to = clone(target);
        this.value = clone(target);
        this.t0 = -1;
        return;
      }
      this.from = clone(cur);
      this.to = clone(target);
      this.t0 = now;
      this.dur = Math.max(0, dur == null ? DUR : dur);
      if (this.dur === 0) { this.value = clone(target); this.t0 = -1; }
    }
    step(now) {
      if (this.t0 < 0) return false;
      const t = (now - this.t0) / this.dur;
      if (t >= 1) { this.value = clone(this.to); this.t0 = -1; return false; }
      this.value = mix(this.from, this.to, easeOutCubic(t));
      return true;
    }
    settle() {
      if (this.t0 >= 0) { this.value = clone(this.to); this.t0 = -1; }
    }
  }

  // The single frame loop. Paints run at most fps frames a second (default 30) and only while something moves.
  class Engine {
    constructor(opts) {
      opts = opts || {};
      this.tracked = new Set();
      this.chans = new Set();
      this.paints = [];
      this.fps = opts.fps || 30;
      this.minDt = 1000 / this.fps;
      this.reduced = !!opts.reduced;
      const hasRaf = typeof requestAnimationFrame === "function";
      this.request = opts.requestFrame || (hasRaf ? (fn) => requestAnimationFrame(fn) : (fn) => setTimeout(() => fn(Date.now()), 33));
      this.cancel = opts.cancelFrame || (hasRaf ? (id) => cancelAnimationFrame(id) : (id) => clearTimeout(id));
      this.hiddenFn = opts.hidden || (() => typeof document !== "undefined" && document.hidden);
      this.nowFn = opts.now || (() => (typeof performance !== "undefined" && performance.now ? performance.now() : Date.now()));
      this.raf = 0;
      this.running = false;
      this.lastPaint = -1e9;
      this.frames = 0;
      this.paintsCount = 0;
      this.lastCostMs = 0;
      this.totalCostMs = 0;
      this.maxCostMs = 0;
      this.lastTs = 0;
      this._tick = this._tick.bind(this);
    }
    now() { return this.nowFn(); }
    track(obj) { this.tracked.add(obj); if (obj instanceof Channel) this.chans.add(obj); return obj; }
    channel(initial) { return this.track(new Channel(initial)); }
    addPaint(fn) { this.paints.push(fn); return fn; }
    anyActive() {
      for (const t of this.tracked) if (t.active()) return true;
      return false;
    }
    activeCount() {
      let n = 0;
      for (const t of this.tracked) if (t.active()) n++;
      return n;
    }
    retarget(obj, target, dur) {
      obj.retarget(target, this.now(), dur == null ? DUR : dur, this.reduced);
      const active = obj.active();
      if (active && !this.reduced) this.kick();
      return active;
    }
    kick() {
      if (this.reduced) { this.paintNow(); return; }
      if (this.hiddenFn()) { this.stop(); return; }
      if (this.running) return;
      this.running = true;
      this.lastPaint = -1e9;
      this.raf = this.request(this._tick);
    }
    stop() {
      if (this.raf && this.cancel) this.cancel(this.raf);
      this.raf = 0;
      this.running = false;
      this.lastPaint = -1e9;
    }
    settleAll() {
      for (const obj of this.tracked) if (obj.settle) obj.settle();
    }
    paintAll(ts) {
      const t0 = this.now();
      for (const fn of this.paints) {
        try { fn(ts); } catch (e) { /* one bad paint must not stop the rest */ }
      }
      const cost = this.now() - t0;
      this.lastCostMs = cost;
      if (cost > this.maxCostMs) this.maxCostMs = cost;
      this.totalCostMs += cost;
      this.paintsCount++;
    }
    // Draw the current displayed state once, without waiting for a frame. Used after a snapshot arrives.
    paintNow() {
      const now = this.now();
      for (const t of this.tracked) if (t.active() && t.step) t.step(now);
      this.paintAll(now);
    }
    _tick(ts) {
      this.raf = 0;
      if (this.hiddenFn()) { this.running = false; return; }
      const now = typeof ts === "number" ? ts : this.now();
      this.frames++;
      this.lastTs = now;
      const due = now - this.lastPaint >= this.minDt - 0.5;
      if (due || !this.anyActive()) {
        for (const t of this.tracked) if (t.active() && t.step) t.step(now);
        this.lastPaint = now;
        this.paintAll(now);
      }
      if (this.anyActive()) {
        this.raf = this.request(this._tick);
      } else {
        this.running = false;
      }
    }
    stats() {
      return {
        running: this.running, raf: this.raf, active: this.activeCount(), frames: this.frames,
        paints: this.paintsCount, lastCostMs: Math.round(this.lastCostMs * 100) / 100,
        avgCostMs: this.paintsCount ? Math.round((this.totalCostMs / this.paintsCount) * 100) / 100 : 0,
        maxCostMs: Math.round(this.maxCostMs * 100) / 100, reduced: this.reduced, fps: this.fps,
      };
    }
  }

  // Number formatting shared by tweened spans. A null value is always the dash "-".
  const FMT = {
    int: (v) => Math.round(v).toLocaleString(),
    n0: (v) => Math.round(v).toLocaleString(),
    n1: (v) => (Math.round(v * 10) / 10).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
    n2: (v) => Number(v).toFixed(2),
    n5: (v) => Number(v).toFixed(5),
    pct: (v) => Math.round(v * 100) + "%",
    pct1: (v) => (v * 100).toFixed(1) + "%",
    pct100: (v) => Math.round(v) + "%",
    gib: (v) => (Number(v) / 2 ** 30).toFixed(2) + " GiB",
    mib: (v) => (Number(v) / 2 ** 20).toFixed(0) + " MiB",
    gb1: (v) => (Number(v) / 1e9).toFixed(1) + " GB",
    gbs: (v) => Number(v).toFixed(1) + " GB/s",
    tok: (v) => v >= 1e6 ? (v / 1e6).toFixed(2) + "M" : v >= 1e4 ? (v / 1e3).toFixed(1) + "k" : Math.round(v).toLocaleString(),
    toks: (v) => (Math.round(v * 10) / 10).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
    ms: (v) => (Math.round(v * 10) / 10).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " ms",
    secs: (v) => v < 1 ? Math.round(v * 1000) + " ms" : v < 120 ? Number(v).toFixed(1) + " s" : Math.round(v / 60) + " min",
    mhz: (v) => Math.round(v).toLocaleString() + " MHz",
    w: (v) => Math.round(v) + " W",
    c: (v) => Math.round(v) + " °C",
    mbps: (v) => (Math.round(v * 10) / 10).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " MB/s",
  };
  const fmtVal = (v, kind) => (v == null ? "-" : (FMT[kind] || FMT.n1)(v));

  // `[data-tn="key"][data-tf="kind"]` spans read one channel each; the binder updates textContent only on change.
  class TextBinder {
    constructor(engine) { this.engine = engine; this.ch = new Map(); }
    channel(key) {
      let ch = this.ch.get(key);
      if (!ch) { ch = this.engine.channel(null); this.ch.set(key, ch); }
      return ch;
    }
    set(key, target, dur) {
      const ch = this.channel(key);
      this.engine.retarget(ch, target, dur);
      return ch;
    }
    value(key) { const ch = this.ch.get(key); return ch ? ch.value : null; }
    text(key, kind) { return fmtVal(this.value(key), kind); }
    paint(root) {
      const scope = root || (typeof document !== "undefined" ? document : null);
      if (!scope) return;
      for (const el of scope.querySelectorAll("[data-tn]")) {
        const key = el.getAttribute("data-tn");
        const ch = this.ch.get(key);
        if (!ch) continue;
        const s = fmtVal(ch.value, el.getAttribute("data-tf"));
        if (el.textContent !== s) el.textContent = s;
      }
    }
  }

  const api = {
    DUR, DUR_SHORT, easeOutCubic, isNum, okTarget, mix, same, Channel, Engine, TextBinder, fmt: FMT, fmtVal,
  };
  if (typeof document !== "undefined" && typeof window !== "undefined") {
    const shared = new Engine({ fps: 30, reduced: false });
    api.engine = shared;
    api.binder = () => new TextBinder(shared);
    if (typeof window.matchMedia === "function") {
      const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
      shared.reduced = mq.matches;
      const onChange = (e) => {
        shared.reduced = e.matches;
        if (e.matches) { shared.settleAll(); if (!document.hidden) shared.paintNow(); }
      };
      if (mq.addEventListener) mq.addEventListener("change", onChange);
      else if (mq.addListener) mq.addListener(onChange);
    }
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) { shared.stop(); }
      else { shared.settleAll(); shared.paintNow(); }
    });
  }
  if (root) root.HTween = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : (typeof globalThis !== "undefined" ? globalThis : this));
