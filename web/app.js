/* Panel de inspección visual multiagente. JavaScript sin dependencias ni compilación. */
(() => {
  "use strict";
  const GRID_LO = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50];
  const GRID_HI = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00];
  const STEP_MS = 450, HOLD_MS = 3200;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 2) => x.toLocaleString("es-ES", { minimumFractionDigits: d, maximumFractionDigits: d });
  const usd = (x, d = 2) => `${fmt(x, d)} $`;
  const pct = (x, d = 1) => `${fmt(100 * x, d)} %`;
  const LABEL = { normal: "normal", defective: "defectuosa" };

  const state = { mode: "replay", data: null, pieces: [], idx: -1, lo: 0.2, hi: 0.5,
    paused: false, timer: null, log: [], avgStrongCost: 0.0029, busy: false };

  // ---------- política del router (misma lógica que agents/router.py) ----------
  function route(p, lo, hi) {
    if (p === null || p === undefined) return "escalate";
    if (p < lo) return "normal";
    if (p >= hi) return "defective";
    return "escalate";
  }

  // r = [p, cheapDefective, cheapCost, strongDefective (-1 = sin respuesta), strongCost]
  function decideRow(r, truthDefective, lo, hi) {
    const action = route(r[0], lo, hi);
    let final, cost = r[2];
    if (action === "normal") final = 0;
    else if (action === "defective") final = 1;
    else {
      cost += r[4];
      final = r[3] === -1 ? (r[0] >= 0.5 ? 1 : 0) : r[3];
    }
    return { correct: final === truthDefective, cost, esc: action === "escalate" };
  }

  function stats(lo, hi) {
    const all = state.data.all; let acc = 0, cost = 0, esc = 0;
    for (const row of all) for (const r of row.r) {
      const d = decideRow(r, row.t, lo, hi);
      acc += d.correct; cost += d.cost; esc += d.esc;
    }
    const n = all.length * all[0].r.length;
    return { acc: acc / n, cost: cost / n, esc: esc / n };
  }

  function single(which) {
    const all = state.data.all; let acc = 0, cost = 0;
    for (const row of all) for (const r of row.r) {
      const label = which === "cheap" ? r[1] : r[3];
      acc += label === row.t; cost += which === "cheap" ? r[2] : r[4];
    }
    const n = all.length * all[0].r.length;
    return { acc: acc / n, cost: cost / n, esc: which === "cheap" ? 0 : 1 };
  }

  // ---------- decisión de una pieza reproducida ----------
  function decisionFor(piece) {
    if (piece.live) return piece.live;
    const c = piece.cheap, s = piece.strong, lo = state.lo, hi = state.hi;
    const action = route(c.p, lo, hi);
    let final, cost = c.cost, lat = c.lat, verifier = null;
    if (action === "normal") final = "normal";
    else if (action === "defective") final = "defective";
    else {
      cost += s.cost; lat += s.lat; verifier = s;
      final = s.label ? s.label : (c.p >= 0.5 ? "defective" : "normal");
    }
    return { action, final, cost, lat, verifier, p: c.p, reason: null };
  }

  // ---------- pintado ----------
  function band(p) {
    const lo = state.lo * 100, hi = state.hi * 100;
    return `<div class="bandwrap"><div class="bandlabels"><span>normal</span><span>duda → escalar</span><span>defectuosa</span></div>
      <div class="band"><i style="left:0;width:${lo}%;background:var(--band-ok)"></i>
      <i style="left:${lo}%;width:${hi - lo}%;background:var(--band-warn)"></i>
      <i style="left:${hi}%;right:0;background:var(--band-bad)"></i></div>
      <div class="mark" style="left:calc(${Math.max(0, Math.min(1, p)) * 100}% - 1px)"></div></div>`;
  }

  function renderBelt() {
    const el = $("belt"); el.innerHTML = "";
    for (let k = -2; k <= 2; k++) {
      const piece = state.pieces[state.idx + k];
      if (!piece) { const empty = document.createElement("div"); empty.className = "tile next"; el.appendChild(empty); continue; }
      const t = document.createElement("div");
      t.className = "tile" + (k === 0 ? " cur" : k > 0 ? " next" : "");
      let tag = "";
      if (k <= 0) {
        const d = decisionFor(piece), ok = d.final === piece.truth;
        if (k < 0) t.classList.add(ok ? "done-ok" : "done-bad");
        tag = d.action === "escalate" ? "escalada" : (k < 0 ? (ok ? "ok" : "fallo") : "");
      }
      t.innerHTML = `<img src="${piece.image}" alt="Pieza ${piece.object}">${tag ? `<span class="tag">${tag}</span>` : ""}`;
      el.appendChild(t);
    }
  }

  function renderFlow(reveal = true) {
    const piece = state.pieces[state.idx]; if (!piece) return;
    const d = decisionFor(piece), esc = d.action === "escalate";
    const ok = d.final === piece.truth;
    const live = !!piece.live;
    const vText = esc && d.verifier
      ? `${LABEL[d.verifier.label] || "sin respuesta"}${d.verifier.p != null ? ` · p = ${fmt(d.verifier.p)}` : ""}`
      : esc && live ? `${LABEL[piece.live.verifier_label] || "sin respuesta"}` : "no hizo falta";
    const routeChip = esc ? `<span class="chip warn">escala al verificador</span>`
      : `<span class="chip ok">acepta «${LABEL[d.action]}»</span>`;
    let note = "";
    if (!ok) note = esc ? "Ni siquiera el verificador acertó en esta pieza."
      : "El modelo barato estaba seguro y se equivocó: el router no tiene forma de saberlo. Es el límite de escalar solo las dudas.";
    else if (esc && d.verifier && d.verifier.label !== (piece.cheap ? piece.cheap.label : null) && piece.cheap)
      note = "Aquí el verificador corrige al modelo barato: justo para esto sirve escalar.";
    const cheapName = (state.data.meta.models || {}).cheap || "Haiku", strongName = (state.data.meta.models || {}).strong || "Sonnet";
    const p = d.p;
    $("flow").innerHTML = `
      <div class="photo"><img src="${piece.image}" alt="Foto de la pieza"><div class="muted small" style="margin-top:6px">${piece.object} · real: <b>${LABEL[piece.truth]}</b></div></div>
      <div class="steps">
        <div class="step" data-s="1"><span><b>1 · Visión</b> <small>${cheapName}</small></span><span class="mono">p(defectuosa) = <b>${p == null ? "—" : fmt(p)}</b></span></div>
        <div class="step" data-s="2"><div style="width:100%">${p == null ? "" : band(p)}
          <div style="display:flex;justify-content:space-between;margin-top:8px"><span><b>2 · Router</b> <small class="muted">lo = ${fmt(state.lo)} · hi = ${fmt(state.hi)}</small></span>${routeChip}</div></div></div>
        <div class="step ${esc ? "" : "skip"}" data-s="3"><span><b>3 · Verificador</b> <small>${strongName}</small></span><span class="mono">${vText}</span></div>
        <div class="step final" data-s="4"><span><span class="big">Decisión: ${LABEL[d.final] || "sin decisión"}</span> <span class="chip ${ok ? "ok" : "bad"}">${ok ? "correcto" : "fallo"}</span></span>
          <span class="muted mono">${fmt(d.cost * 1000)} m$ · ${fmt(d.lat)} s</span></div>
        ${note ? `<p class="note">${note}</p>` : ""}
      </div>`;
    if (reveal && !reduceMotion) {
      const steps = [...document.querySelectorAll("#flow .step, #flow .note")].slice(1);
      steps.forEach((s) => s.classList.add("hidden"));
      steps.forEach((s, i) => setTimeout(() => s.classList.remove("hidden"), STEP_MS * (i + 1)));
    }
    $("counter").textContent = `pieza ${state.idx + 1} / ${state.pieces.length || "∞"}`;
  }

  function pareto(cur) {
    const W = 560, H = 250, x0 = 46, x1 = 540, y0 = 16, y1 = 208, xmax = 3.2, ymin = 76, ymax = 90;
    const X = (c) => x0 + (c * 1000 / xmax) * (x1 - x0), Y = (a) => y1 - ((100 * a - ymin) / (ymax - ymin)) * (y1 - y0);
    let dots = "";
    for (const lo of GRID_LO) for (const hi of GRID_HI) { if (lo > hi) continue; const s = stats(lo, hi);
      dots += `<circle cx="${X(s.cost)}" cy="${Y(s.acc)}" r="4" fill="var(--blue)" opacity=".35"/>`; }
    const h = single("cheap"), s = single("strong");
    const grid = [76, 83, 90].map((v) => `<line x1="${x0}" x2="${x1}" y1="${Y(v / 100)}" y2="${Y(v / 100)}" stroke="var(--border)"/><text x="4" y="${Y(v / 100) + 4}" font-size="12" fill="var(--muted)">${v} %</text>`).join("");
    const ticks = [0, 1, 2, 3].map((v) => `<text x="${x0 + (v / xmax) * (x1 - x0) - 4}" y="${y1 + 15}" font-size="12" fill="var(--muted)">${v}</text>`).join("");
    $("pareto").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Acierto frente a coste por cada 1.000 decisiones">
      ${grid}${ticks}<text x="${x0 + 150}" y="${H - 8}" font-size="12" fill="var(--muted)">coste por 1.000 decisiones ($)</text>${dots}
      <rect x="${X(h.cost) - 5}" y="${Y(h.acc) - 5}" width="10" height="10" fill="var(--orange)"/><text x="${X(h.cost) + 9}" y="${Y(h.acc) + 4}" font-size="12.5" fill="var(--text)">Haiku solo</text>
      <rect x="${X(s.cost) - 5}" y="${Y(s.acc) - 5}" width="10" height="10" fill="var(--orange)"/><text x="${X(s.cost) - 82}" y="${Y(s.acc) - 10}" font-size="12.5" fill="var(--text)">Sonnet solo</text>
      <circle cx="${X(cur.cost)}" cy="${Y(cur.acc)}" r="8" fill="var(--aqua)" stroke="var(--card)" stroke-width="2"/>
      <text x="${Math.min(X(cur.cost) + 12, W - 70)}" y="${Y(cur.acc) + 22}" font-size="12.5" font-weight="600" fill="var(--ok)">tu umbral</text></svg>`;
  }

  function renderStats() {
    const r = stats(state.lo, state.hi), h = single("cheap"), s = single("strong");
    const n = state.data.meta.n_eval;
    const meter = (title, m, share, color, sub, hl) => `<div class="meter ${hl ? "hl" : ""}"><div class="lbl">${title}</div>
      <div class="acc">${pct(m.acc)}</div><div class="lbl">acierto</div><div class="cost mono">${usd(m.cost * n)}</div>
      <div class="bar"><i style="width:${Math.max(2, share * 100)}%;background:${color}"></i></div><div class="lbl">${sub}</div></div>`;
    const save = 1 - r.cost / s.cost;
    let batch = "";
    if (state.log.length) {
      const routerCost = state.log.reduce((a, e) => a + e.cost, 0), sonnetCost = state.log.reduce((a, e) => a + e.sonnetCost, 0);
      batch = `<div class="meter"><div class="lbl">Este lote (${state.log.length} ${state.log.length === 1 ? "pieza reproducida" : "piezas reproducidas"}): coste del router frente a usar siempre Sonnet</div>
        <div style="display:flex;justify-content:space-between;margin-top:6px"><span>Router</span><b class="mono">${usd(routerCost, 4)}</b></div>
        <div class="bar"><i style="width:${Math.max(2, 100 * routerCost / sonnetCost)}%;background:var(--aqua)"></i></div>
        <div style="display:flex;justify-content:space-between"><span class="muted">Todo con Sonnet</span><span class="mono muted">${usd(sonnetCost, 4)}</span></div>
        <div class="bar"><i style="width:100%;background:var(--muted);opacity:.5"></i></div></div>`;
    }
    $("cards3").innerHTML = meter("Todo con Haiku", h, h.cost / s.cost, "var(--orange)", `${fmt(h.cost * 1000)} $ por 1.000 · ${n} piezas`, false)
      + meter("Router (tus umbrales)", r, r.cost / s.cost, "var(--aqua)", `${pct(r.esc, 0)} escaladas · ahorra ${pct(Math.max(0, save), 0)}`, true)
      + meter("Todo con Sonnet", s, 1, "var(--orange)", `${fmt(s.cost * 1000)} $ por 1.000 · ${n} piezas`, false);
    $("batch").innerHTML = batch;
    pareto(r);
  }

  function renderAll(reveal = false) { renderBelt(); renderFlow(reveal); renderStats(); }

  // ---------- reproducción ----------
  function logCurrent() {
    const piece = state.pieces[state.idx], d = decisionFor(piece);
    if (piece.logged) state.log = state.log.filter((e) => e.id !== piece.id);
    state.log.push({ id: piece.id, cost: d.cost, sonnetCost: piece.strong ? piece.strong.cost : state.avgStrongCost });
    piece.logged = true;
  }

  async function advance() {
    if (state.busy) return;
    if (state.mode === "live") {
      state.busy = true;
      try {
        const res = await fetch(`/api/live/next?lo=${state.lo}&hi=${state.hi}`, { method: "POST" });
        if (!res.ok) throw new Error((await res.json()).detail || res.status);
        const d = await res.json();
        state.pieces.push({ id: d.index, object: d.object, truth: d.label_true === "anomaly" ? "defective" : "normal",
          image: d.image_url, live: { action: d.route === "accept_normal" ? "normal" : d.route === "accept_defective" ? "defective" : "escalate",
            final: d.final_label, cost: d.cost_usd, lat: d.latency_s, verifier: null, p: d.p_cheap, reason: d.reason }, verifier_label: d.verifier_label });
        state.pieces[state.pieces.length - 1].live.verifier_label = d.verifier_label;
        state.idx = state.pieces.length - 1;
      } catch (e) { $("flow").innerHTML = `<p class="note">No se pudo inspeccionar la siguiente pieza: ${String(e.message || e)}</p>`; state.busy = false; return; }
      state.busy = false;
    } else {
      state.idx = (state.idx + 1) % state.pieces.length;
      if (state.idx === 0) { state.log = []; state.pieces.forEach((p) => { p.logged = false; }); }
    }
    logCurrent(); renderAll(true);
  }

  function schedule() {
    clearTimeout(state.timer);
    if (!state.paused) state.timer = setTimeout(async () => { await advance(); schedule(); }, HOLD_MS + 4 * STEP_MS);
  }
  function setPaused(p) { state.paused = p; $("btnPlay").textContent = p ? "▶ Reanudar" : "⏸ Pausa"; schedule(); }

  // ---------- arranque ----------
  async function load() {
    let cfg = { mode: "replay" };
    try { const r = await fetch("/api/config"); if (r.ok) cfg = await r.json(); } catch (_) { /* servidor estático */ }
    state.mode = cfg.mode === "live" && cfg.live_ready ? "live" : "replay";
    let data;
    try { const r = await fetch("/api/replay"); if (!r.ok) throw new Error(); data = await r.json(); }
    catch (_) { data = await (await fetch("replay/replay.json")).json(); }
    state.data = data; state.lo = data.meta.lo; state.hi = data.meta.hi;
    const sc = data.pieces.map((p) => p.strong.cost); state.avgStrongCost = sc.reduce((a, b) => a + b, 0) / sc.length;
    state.pieces = state.mode === "live" ? [] : data.pieces.map((p) => ({ ...p, image: `replay/${p.image}` }));
    const chip = $("modeChip");
    chip.className = "chip " + (state.mode === "live" ? "warn" : "ok");
    chip.textContent = state.mode === "live" ? "● EN VIVO · usa la API de pago" : "● REPLAY · sin red ni API key";
    const q = new URLSearchParams(location.search);  // ?lo=0.15&hi=0.5&pausa=1&tema=claro
    if (q.has("lo")) state.lo = Math.min(1, Math.max(0, parseFloat(q.get("lo"))));
    if (q.has("hi")) state.hi = Math.min(1, Math.max(state.lo, parseFloat(q.get("hi"))));
    if (q.get("tema") === "claro") document.documentElement.dataset.theme = "light";
    if (q.get("tema") === "oscuro") document.documentElement.dataset.theme = "dark";
    state.paused = q.get("pausa") === "1";
    $("btnPlay").textContent = state.paused ? "▶ Reanudar" : "⏸ Pausa";
    $("lo").value = state.lo; $("hi").value = state.hi; syncLabels();
    await advance(); schedule();
  }
  function syncLabels() { $("loVal").textContent = fmt(state.lo); $("hiVal").textContent = fmt(state.hi); }

  function onSlider() {
    state.lo = parseFloat($("lo").value); state.hi = parseFloat($("hi").value);
    if (state.lo > state.hi) { if (document.activeElement === $("lo")) { state.hi = state.lo; $("hi").value = state.hi; } else { state.lo = state.hi; $("lo").value = state.lo; } }
    syncLabels();
    if (state.pieces.length) { logCurrent(); renderAll(false); } else renderStats();
  }

  $("lo").addEventListener("input", onSlider); $("hi").addEventListener("input", onSlider);
  $("btnPlay").addEventListener("click", () => setPaused(!state.paused));
  $("btnNext").addEventListener("click", async () => { await advance(); schedule(); });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); setPaused(!state.paused); }
    if (e.code === "ArrowRight") { advance().then(schedule); }
  });
  load();
})();
