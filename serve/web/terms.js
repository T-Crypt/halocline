"use strict";
/* The glossary of both pages, the engine's own and the console's: what each figure is, its unit, and what to do about
   a bad one. A term is a button, so the explanation opens on hover, on a tap and from the keyboard; Escape closes it.
   Every sentence restates docs/running.md, docs/configuration/ or the code that computes the figure. */
(function () {
  // key: [title, unit, text]
  const TERMS = {
    decode: ["Decode", "tokens per second", "How fast the model writes its reply. The live figure covers the last 2 seconds; a finished request's is its reply over its decode time."],
    decode_mean: ["Mean decode", "tokens per second", "While a reply runs: the mean since its first token. For a model: the mean over its stored requests, a short reply counting as much as a long one."],
    decode_best: ["Best decode", "tokens per second", "The fastest whole request. The engine counts replies of at least 256 tokens; the console's stored best counts every request."],
    prefill: ["Prefill", "tokens per second", "How fast the engine reads a prompt before it writes. Only newly read tokens count, not those reused from the cache."],
    prefill_best: ["Best prefill", "tokens per second", "The fastest prompt read. The engine counts reads of at least 4,096 new tokens; the console's stored best counts every request."],
    ttft: ["Time to first token", "seconds", "From the start of a request's turn to the first token of its reply. A long prompt with little reuse makes it long. The wait before its turn is the queue time."],
    queue: ["Queue", "requests, or seconds of waiting", "Requests waiting for a free slot, and the time one waited for its turn. The engine serves one request at a time unless it starts with --parallel."],
    load: ["Load", "seconds", "Time a request spent waiting for the model to load after its turn came."],
    context: ["Context", "tokens", "The conversation the model holds: prompt and reply together. A request that does not fit is refused, never cut. --max-context sets the limit, and parallel slots share it."],
    reuse: ["Prefix reuse", "percent of the prompt", "Prompt tokens the engine already held from an earlier turn and did not read again. High in a long chat; 0 % for a new conversation."],
    drafts: ["Drafts kept", "percent", "Draft acceptance: a small draft head proposes tokens, the model checks them, and this share was right. More kept drafts mean faster decode. They do not change the output unless relaxed drafting is on."],
    draft_len: ["Tokens per window", "tokens", "How many tokens one pass of the model yields on average with drafting. 1 means that no draft helped."],
    spec: ["Draft depth", "tokens", "The most tokens one verify window holds (--spec). 0 or 1 turns drafting off."],
    mtp_max: ["Drafter's own limit", "tokens", "Caps the windows the draft head fills by itself (--mtp-max-t). 0 means the draft depth."],
    lookup: ["Suffix lookup", "tokens", "Fills a draft from an earlier repeat in the text, once at least this many tokens match (--suffix-draft). 0 uses the draft head alone."],
    draft_vocab: ["Draft vocabulary", "tokens", "The draft head picks from this short list of common tokens instead of the full vocabulary. The main model still picks from all."],
    mtp: ["MTP drafting", "tokens", "The model's own draft head (multi-token prediction) and the most tokens it may propose at once."],
    mtp_kv: ["Draft KV", "number format", "How the draft head stores its own cache. It changes nothing in the scored output."],
    kv: ["KV format", "number format", "How the engine stores the past tokens' keys and values. fp16 is the most exact. int8, k8v4 and q4_0 take less VRAM, so a longer context fits, and score further from the full-precision model."],
    kv_resident: ["KV on the card", "cells", "Positions of the KV cache kept in VRAM; the rest waits in RAM and is read over PCIe (--kv-resident). One cell is one token's position."],
    elastic: ["Elastic ceiling", "cells", "The most KV cells all conversations together can take. The cache grows as a conversation does and takes VRAM from the expert cache."],
    quant: ["Quant", "weight format", "How the weights are compressed. Fewer bits take less memory and stay less close to the full-precision model."],
    params: ["Parameters", "billions", "Model size. In 125B-A6B, 125 billion weights exist and about 6 billion work on each token (a mixture of experts). A dense model uses all of them."],
    vision: ["Vision", "", "Whether the model takes images (--vision), and where the image encoder runs: dynamic on the card, or cpu."],
    tools: ["Tools", "", "Whether the model's chat template takes tool definitions and tool calls. For a model that is not loaded, only the fleet file's meta table can say."],
    gate: ["Gate", "", "Whether the owner marked this model as through the KLD and greedy-identity quality checks (meta.gated in the fleet file). The console does not run those checks."],
    release: ["Release", "", "The build directory whose engine serves this model, from the fleet file."],
    branch: ["Branch", "", "The source branch of that build, as the fleet file names it."],
    experts: ["Experts", "count", "The parts of a sparse model. Each token uses a few of them. The busiest stay in VRAM and the rest in RAM."],
    hit: ["Expert hit", "percent", "Of the experts a reply needed from VRAM or the CPU, the share that was already in VRAM. Higher is faster. Experts read over PCIe count apart."],
    pcie_share: ["PCIe share", "percent", "Of all experts a reply needed, the share the card read from RAM over the PCIe bus."],
    ssd_share: ["SSD share", "percent", "Of all experts a reply needed, the share read from the model file on the SSD. Above 0 decode slows: free some RAM and load the model again."],
    pcie_frac: ["PCIe split", "percent of missed experts", "Of the experts missing in VRAM, the share the card reads over PCIe; the CPU computes the rest. The engine sets it at start. It applies only when the device-planned tail is off."],
    spill: ["Experts on the SSD", "count and GiB", "Experts that fitted neither VRAM nor RAM. Each one a reply needs is read from the SSD, which slows decode. Free that much RAM and load again."],
    arena: ["Expert RAM", "GiB", "Page-locked RAM for the experts that are not in VRAM. The card and the CPU read it directly."],
    expert_cache: ["Expert cache", "GiB", "VRAM that holds the busiest experts. The engine sizes it from what is free after weights, KV and the reserve."],
    conv_cache: ["Conversation cache", "chats and GiB", "Conversations parked in RAM, so an earlier chat continues without reading its prompt again. --conversation-cache-mib sets the budget; 0 is off."],
    vram: ["VRAM", "GiB", "Memory on the card. An engine fills it on purpose: free VRAM becomes expert cache. A nearly full bar is normal."],
    vram_free: ["VRAM left free", "MiB", "What the engine left free at its start. Under the floor, requests can stall."],
    ram: ["Host RAM", "GiB", "The machine's memory, every program together. The RAM guard keeps --ram-reserve-mib free: below it, parked conversations go to disk or are dropped."],
    gpu_util: ["GPU utilisation", "percent", "The share of the last sample in which the card ran work. It says busy or idle, not how fast."],
    power: ["Power", "watts", "What the card draws now against its limit. The limit caps speed, so a speed figure is comparable only at the same limit."],
    temp: ["Temperature", "°C", "The card's core temperature, as the driver reports it."],
    pcie: ["PCIe traffic", "MB per second", "Data moving from RAM to the card. A sparse model reads experts this way while it answers."],
    pcie_link: ["PCIe link", "", "Generation and lanes in use now. The link drops to a lower generation when the card idles, and rises under load."],
    clocks: ["Clocks", "MHz", "The speeds the card's cores and memory run at now. Both fall when the card idles."],
    disk: ["Disk", "MB per second", "What all programs read and write on this machine's disks."],
    cpu: ["CPU", "percent", "Load over all threads. A sparse model computes the experts that are not in VRAM on the CPU."],
    workers: ["CPU workers", "threads", "Threads that compute experts on the CPU (--pool-workers)."],
    slots: ["Slots", "count", "How many requests the engine serves at once (--parallel). The context is shared between them unless --slot-full-context is set."],
    finish: ["End", "", "Why a reply ended. stop: the model finished. length: it hit max_tokens. cancel or disconnect: the client left. error: see the log."],
    split: ["Time split", "", "One request's time: waiting for its turn, waiting for a load, reading the prompt, writing the reply."],
    lossy: ["Settings that change output", "", "Flags in use that trade accuracy for speed or memory, as the engine lists them."],
    sampling: ["Sampling defaults", "", "What the engine uses when a request leaves a field out. A value in the request wins."],
    api_key: ["API key", "", "A client sends it as Authorization: Bearer KEY or x-api-key: KEY. A request from the network needs it since 0.5.4. The engine keeps its default key in ~/.config/halo/api.key."],
  };
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // the markup of a term. skip: leave it out of the tab order (a dense grid repeats its labels on every card)
  function term(key, label, skip) {
    if (!TERMS[key]) return esc(label);
    return `<button type="button" class="term" data-term="${key}"${skip ? ' tabindex="-1"' : ""}>${esc(label)}</button>`;
  }

  let pop = null, shown = null, pinned = false, timer = null;
  function box() {
    if (pop) return pop;
    pop = document.createElement("div");
    pop.id = "term-pop"; pop.className = "term-pop"; pop.setAttribute("role", "tooltip"); pop.hidden = true;
    pop.addEventListener("pointerenter", () => clearTimeout(timer));
    pop.addEventListener("pointerleave", () => { if (!pinned) later(hide, 150); });
    document.body.appendChild(pop);
    return pop;
  }
  const later = (f, ms) => { clearTimeout(timer); timer = setTimeout(f, ms); };
  function show(b) {
    const t = TERMS[b.dataset.term];
    if (!t) return;
    clearTimeout(timer);
    const p = box();
    if (shown && shown !== b) shown.removeAttribute("aria-describedby");
    shown = b;
    b.setAttribute("aria-describedby", "term-pop");
    p.innerHTML = `<b>${esc(t[0])}</b>${t[1] ? `<span class="tu">${esc(t[1])}</span>` : ""}<p>${esc(t[2])}</p>`;
    p.hidden = false;
    place();
  }
  function place() {
    const r = shown.getBoundingClientRect(), p = pop, q = p.getBoundingClientRect();
    p.style.left = Math.max(8, Math.min(innerWidth - q.width - 8, r.left)) + "px";
    p.style.top = (r.bottom + 6 + q.height > innerHeight && r.top - q.height - 6 > 0 ? r.top - q.height - 6 : r.bottom + 6) + "px";
  }
  function hide() {
    clearTimeout(timer);
    if (pop) pop.hidden = true;
    if (shown) shown.removeAttribute("aria-describedby");
    shown = null; pinned = false;
  }
  const at = (e) => e.target.closest ? e.target.closest(".term") : null;
  // a redraw under a resting mouse fires pointerover too: it must not take the place of the label the keyboard is on
  let mx = null, my = null;
  document.addEventListener("pointerover", (e) => {
    const b = at(e), still = e.clientX === mx && e.clientY === my;
    mx = e.clientX; my = e.clientY;
    if (b && e.pointerType === "mouse" && !pinned && !(still && shown && shown === document.activeElement)) later(() => show(b), 120);
  });
  document.addEventListener("pointerout", (e) => { if (at(e) && e.pointerType === "mouse" && !pinned) later(hide, 150); });
  document.addEventListener("click", (e) => {
    const b = at(e);
    if (!b) { if (!e.target.closest || !e.target.closest(".term-pop")) hide(); return; }
    e.preventDefault();
    // the page redraws once a second, so "the same term" is its key, not the element
    if (pinned && shown && shown.dataset.term === b.dataset.term) return hide();
    show(b); pinned = true;
  });
  // a redraw that hands the focus to a new button of the same term keeps its explanation attached
  const same = (b) => shown && pop && !pop.hidden && shown.dataset.term === b.dataset.term;
  document.addEventListener("focusin", (e) => { const b = at(e); if (b && (same(b) || b.matches(":focus-visible"))) show(b); });
  document.addEventListener("focusout", (e) => { if (at(e) && !pinned) later(hide, 150); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && pop && !pop.hidden) hide(); });
  // the browser scrolls a focused label into view, so its explanation follows it; a hovered one closes
  addEventListener("scroll", (e) => {
    if (!shown || e.target !== document) return;
    const r = shown.getBoundingClientRect();
    if (shown.isConnected && r.bottom > 0 && r.top < innerHeight && (pinned || shown === document.activeElement)) place(); else hide();
  }, { passive: true, capture: true });

  window.TERMS = { term, all: TERMS, hide };
})();
