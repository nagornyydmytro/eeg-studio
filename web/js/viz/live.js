// Живой сигнал на экране «Сигнал»: масштаб колесом, прокрутка назад по последним двум минутам, общий курсор со спектрограммой, этапы опыта, помехи и линейка амплитуды.
(function () {
  const V = VZ, E = EEG, L = (E.live = { win: 10, hold: null, cur: null, gain: 1, mode: 'auto' });
  const scope = $('#scope'), spec = $('#spectrogram'), MAX = 60;
  let sd = [], sdAt = 0, qual = [], spans = [], img = null, lim = null, drag = null;
  E.on('source', () => { qual = []; spans = []; img = null; lim = null; L.hold = null; });
  E.on('profile', () => { qual = []; spans = []; img = null; L.hold = null; });
  E.on('exp_event', (m) => {
    if (m.kind === 'segment_start') spans.push({ a: m.sample, b: null, key: m.phase === 'rest' ? 'rest' : String(m.class_id), label: m.label || E.PHN[m.phase] || '' });
    if (m.kind === 'segment_end') { const s = spans[spans.length - 1]; if (s && s.b == null) s.b = m.sample; }
    spans = spans.filter((s) => (s.b ?? E.total) > E.total - E.bufLen);
  });
  E.on('spectrum', (m) => {
    const bad = (m.quality || []).map((q) => (q.level === 'good' || !q.notes.length ? null : { lost: q.level === 'flat' || q.level === 'poor', t: q.notes[0] })), last = qual[qual.length - 1];
    if (m.live) { const a = Math.max(E.total - 2 * E.fs, last ? last.b : 0); if (E.total > a) qual.push({ a, b: E.total, bad }); }
    qual = qual.filter((q) => q.b > E.total - E.bufLen && q.a <= E.total);
    if (E.spec.length) { const c = E.spec[E.spec.length - 1]; if (c.s == null) c.s = E.total - 2 * E.fs; }  // спектр считается по последним четырём секундам: середина окна
    img = null;
  });
  const keyColor = (k) => { const T = V.theme(); if (k === 'rest') return T.tx3; let h = 0; for (const c of k) h = (h * 31 + c.charCodeAt(0)) >>> 0; const all = [...new Set(spans.filter((s) => s.key !== 'rest').map((s) => s.key))].sort(); return T.ch[[4, 1, 0, 3, 2, 5][Math.max(0, all.indexOf(k)) % 6]]; };
  const geom = (w, dpr) => { const l = 82 * dpr, r = 52 * dpr, end = L.hold ?? E.renderPos, N = L.win * E.fs, a = end - N; return { l, r, end, a, N, X: (s) => l + ((s - a) / N) * (w - l - r), S: (x) => a + ((x - l) / (w - l - r)) * N }; };

  E.drawScope = (dt) => {
    const { g, w, h, dpr } = CH.fit(scope), T = V.theme(); g.clearRect(0, 0, w, h); if (!E.buf) return;
    const fs = E.fs, target = E.total - .05 * fs;
    if (E.renderPos > E.total || target - E.renderPos > fs * 1.5) E.renderPos = target; else E.renderPos += Math.max(0, (target - E.renderPos) * Math.min(1, dt * 9));  // плавное движение с небольшим запасом
    if (L.hold != null && (L.hold > E.total || L.hold - L.win * fs < E.total - E.bufLen)) L.hold = L.hold > E.total ? null : Math.min(E.total, E.total - E.bufLen + L.win * fs);
    const G = geom(w, dpr), ch = [...Array(E.nch).keys()].filter((i) => E.enabled[i]), top = 20 * dpr, bot = 18 * dpr, lh = (h - top - bot) / Math.max(1, ch.length), W = w - G.l - G.r;
    const su = ((E.state || {}).source || {}).unit || '', unit = /АЦП/.test(su) ? 'АЦП' : /мкВ/.test(su) ? 'мкВ' : ''; const pu = $('#psdUnit'), pt = `log₁₀ мощности${unit ? `, ${unit}²/Гц` : ''}; частота, Гц`; if (pu && pu.textContent !== pt) pu.textContent = pt;
    if (performance.now() - sdAt > 400) { sdAt = performance.now(); for (const c of ch) { const a = E.buf[c]; let s2 = 0, n = 0; for (let k = 0, m = Math.min(10 * fs, E.total); k < m; k += 4) { const v = a[(E.total - 1 - k + E.bufLen * 4) % E.bufLen]; s2 += v * v; n++; } const q = Math.sqrt(s2 / Math.max(1, n)) || 1; sd[c] = sd[c] ? sd[c] * .6 + q * .4 : q; } }
    g.save(); g.beginPath(); g.rect(G.l, 0, W, h); g.clip();
    for (const s of spans) { const a = Math.max(G.l, G.X(s.a)), b = Math.min(G.l + W, G.X(s.b ?? E.total)); if (b <= a || s.key === 'rest') continue; g.fillStyle = keyColor(s.key); g.globalAlpha = .08; g.fillRect(a, 0, b - a, h - bot); g.globalAlpha = 1; g.fillRect(a, 0, b - a, 3 * dpr); V.font(g, dpr, 11, 600); g.fillStyle = T.tx2; g.textAlign = 'left'; g.textBaseline = 'middle'; if (b - a > 30 * dpr) g.fillText(s.label, a + 5 * dpr, 12 * dpr, b - a - 8 * dpr); }
    g.restore();
    const tE = G.end / fs, { at } = V.timeTicks(-L.win, 0, W / (84 * dpr)); g.lineWidth = Math.max(1, dpr); V.font(g, dpr, 11); g.textAlign = 'center'; g.textBaseline = 'bottom';
    if (L.hold == null) { const st = V.timeStep(L.win, W / (84 * dpr)); for (let t = Math.ceil((tE - L.win) / st) * st; t <= tE; t += st) { const x = G.X(t * fs); g.strokeStyle = T.grid; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h - bot); g.stroke(); } } else for (const t of at) { const x = G.X(G.end + t * fs); g.strokeStyle = T.grid; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h - bot); g.stroke(); }
    g.fillStyle = T.tx3; const back = (E.total - G.end) / fs; at.forEach((t) => { if (t < -L.win * .02 || L.hold != null) g.fillText(`${V.nf(t - (L.hold != null ? back : 0), 1)} с`, Math.max(G.l + 14 * dpr, G.X(G.end + t * fs)), h - 3 * dpr); });
    const common = L.mode === 'common' ? V.median(ch.map((c) => sd[c] || 20)) : null;
    ch.forEach((c, i) => {
      const y0 = top + i * lh, cy = y0 + lh / 2, half = lh * .47, limv = (L.mode === 'auto' || common ? 3.6 * (common || sd[c] || 20) : +L.mode) / L.gain, sc = half / limv, a = E.buf[c], q = E.quality[c];
      g.strokeStyle = T.line; g.lineWidth = Math.max(1, dpr); g.beginPath(); g.moveTo(0, y0); g.lineTo(w, y0); g.stroke();
      g.save(); g.beginPath(); g.rect(G.l, y0, W, lh); g.clip();
      let lx = -1e9; for (const z of qual) { const b = z.bad[c]; if (!b || z.b < G.a || z.a > G.end) continue; const x1 = Math.max(G.l, G.X(z.a)), x2 = Math.min(G.l + W, G.X(z.b)); g.fillStyle = b.lost ? T.poor : T.fair; g.globalAlpha = .12; g.fillRect(x1, y0, x2 - x1, lh); g.globalAlpha = 1; g.fillRect(x1, y0 + lh - 3 * dpr, x2 - x1, 2 * dpr); if (x1 - lx > 170 * dpr) { V.font(g, dpr, 10, 600); g.fillStyle = T.tx2; g.textAlign = 'left'; g.textBaseline = 'bottom'; g.fillText(b.t, x1 + 4 * dpr, y0 + lh - 5 * dpr); lx = x1; } }
      g.strokeStyle = T.ch[c % 6]; g.lineWidth = 1.35 * dpr; g.lineJoin = 'bevel'; g.beginPath();
      const cols = Math.floor(W / (1.2 * dpr)), spc = G.N / cols; let first = true;
      for (let k = 0; k < cols; k++) {
        const s0 = Math.floor(G.a + k * spc), s1 = Math.max(s0 + 1, Math.floor(G.a + (k + 1) * spc)); if (s1 <= E.total - E.bufLen || s0 < 0 || s1 > E.total) { first = true; continue; }
        let mn = Infinity, mx = -Infinity; for (let s = s0; s < s1; s++) { const v = a[s % E.bufLen]; if (v < mn) mn = v; if (v > mx) mx = v; }
        const x = G.l + (k / cols) * W, y1 = cy - Math.max(-half, Math.min(half, mx * sc)), y2 = cy - Math.max(-half, Math.min(half, mn * sc)); first ? g.moveTo(x, y1) : g.lineTo(x, y1); first = false; if (y2 - y1 > .6) g.lineTo(x, y2);
      }
      g.stroke(); g.restore();
      if (c === E.selCh) { g.fillStyle = T.ch[c % 6]; g.fillRect(0, y0 + lh * .2, 3 * dpr, lh * .6); }
      g.fillStyle = !q ? T.tx3 : q.level === 'good' ? T.good : q.level === 'fair' ? T.fair : T.poor; g.beginPath(); g.arc(14 * dpr, cy - dpr, 3.6 * dpr, 0, 7); g.fill();
      g.textAlign = 'left'; g.textBaseline = 'alphabetic'; g.fillStyle = T.tx; V.font(g, dpr, 14, 600); g.fillText(E.positions[c] || 'K' + (c + 1), 25 * dpr, cy); g.fillStyle = T.tx3; V.font(g, dpr, 10.5); g.fillText(q && q.level === 'flat' ? 'молчит' : `K${c + 1}`, 25 * dpr, cy + 14 * dpr);
      const len = V.round(limv * .8), px = len * sc, bx = w - G.r + 8 * dpr; g.strokeStyle = T.tx2; g.lineWidth = 1.5 * dpr; g.beginPath(); g.moveTo(bx, cy - px / 2); g.lineTo(bx, cy + px / 2); g.stroke(); V.font(g, dpr, 10); g.textBaseline = 'middle'; g.fillText(V.nf(len), bx + 5 * dpr, cy - (lh > 34 * dpr ? 6 * dpr : 0)); if (lh > 34 * dpr) g.fillText(unit, bx + 5 * dpr, cy + 7 * dpr);
      if (L.cur != null) { const s = Math.round(G.S(L.cur * w)); if (s >= Math.max(0, E.total - E.bufLen) && s < E.total && lh > 30 * dpr) { const v = a[s % E.bufLen], t = V.nf(v, Math.abs(v) < 10 ? 1 : 0) + ' ' + unit; V.font(g, dpr, 11, 600); const tw = g.measureText(t).width, x = L.cur * w, left = x > w - G.r - 70 * dpr; g.fillStyle = T.s1; g.globalAlpha = .85; g.fillRect(left ? x - tw - 9 * dpr : x + 3 * dpr, y0 + 3 * dpr, tw + 6 * dpr, 15 * dpr); g.globalAlpha = 1; g.fillStyle = T.tx; g.textAlign = left ? 'right' : 'left'; g.fillText(t, left ? x - 6 * dpr : x + 6 * dpr, y0 + 11 * dpr); } }
    });
    for (const m of E.evMarks) if (m.color === '--tx2') { const x = G.X(m.sample); if (x < G.l || x > G.l + W) continue; g.strokeStyle = T.tx2; g.setLineDash([4 * dpr, 4 * dpr]); g.lineWidth = dpr; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h - bot); g.stroke(); g.setLineDash([]); g.fillStyle = T.tx; V.font(g, dpr, 11, 600); g.textAlign = 'left'; g.textBaseline = 'middle'; g.fillText(m.label, x + 5 * dpr, 12 * dpr); }
    cursor(g, w, h - bot, dpr, G);
    if (E.state && !E.state.live && L.hold == null) { g.fillStyle = T.bg; g.globalAlpha = .55; g.fillRect(G.l, 0, W, h); g.globalAlpha = 1; g.fillStyle = T.tx; V.font(g, dpr, 18, 600); g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(E.state.paused ? 'Пауза. Потяните график, чтобы посмотреть назад' : 'Нет данных от источника', G.l + W / 2, h / 2); if (!E.state.paused && E.state.source_error) { V.font(g, dpr, 13); g.fillText(E.state.source_error, G.l + W / 2, h / 2 + 26 * dpr); } }
    const b = $('#toLive'); b.hidden = L.hold == null; if (E.spec.length) drawSpecNow();
  };
  const cursor = (g, w, h, dpr, G, t) => { if (L.cur == null) return; const x = L.cur * w; if (x < G.l || x > w - G.r) return; const T = V.theme(); g.strokeStyle = T.tx2; g.lineWidth = Math.max(1, dpr); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); };

  // Спектрограмма стоит на той же оси времени; её цветовая шкала меняется медленно, чтобы одно моргание не гасило всю картину.
  function drawSpecNow() {
    const S = E.spec.filter((c) => c.s != null), { g, w, h, dpr } = CH.fit(spec), T = V.theme(); g.clearRect(0, 0, w, h); if (S.length < 2) return;
    if (!img || img.T !== T) { const nq = S[0].length, z = new Float32Array(nq * S.length); S.forEach((c, i) => { for (let f = 0; f < nq; f++) z[f * S.length + i] = c[f]; }); const q = V.quant(z.filter((_, i) => i % 5 === 0), .05, .985); lim = lim && Math.abs(lim[1] - q[1]) < 3 ? lim.map((v, i) => v + (q[i] - v) * .05) : q; const step = V.median(S.slice(1).map((c, i) => c.s - S[i].s)) || E.fs / 4, runs = []; S.forEach((c, i) => { if (!i || c.s - S[i - 1].s > 3 * step || c.s < S[i - 1].s) runs.push([i, i]); runs[runs.length - 1][1] = i; }); img = { T, cv: V.image(z, nq, S.length, lim[0], lim[1], T.lut), runs, step, S, nq }; }
    const G = geom(w, dpr); g.save(); g.beginPath(); g.rect(G.l, 0, w - G.l - G.r, h); g.clip(); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    for (const [i, j] of img.runs) { const a = G.X(img.S[i].s - img.step / 2), b = G.X(img.S[j].s + img.step / 2); if (b > G.l && a < w) g.drawImage(img.cv, i, 0, j - i + 1, img.nq, a, 4, b - a, h - 8); }
    g.restore(); g.fillStyle = T.tx3; V.font(g, dpr, 10.5); g.textAlign = 'right'; g.textBaseline = 'middle'; const fm = E.specFreqs[img.nq - 1] || 45; [0, 10, 20, 30, 40].forEach((f) => g.fillText(f + ' Гц', G.l - 6 * dpr, Math.max(7 * dpr, Math.min(h - 7 * dpr, 4 + (1 - f / fm) * (h - 8)))));
    V.scaleBar(g, dpr, w - G.r + 8 * dpr, 10 * dpr, h - 20 * dpr, T.lut, [[1, V.nf(lim[1] * 10, 0) + ' дБ'], [0, V.nf(lim[0] * 10, 0)]]); cursor(g, w, h, dpr, G);
  }

  // ---------- управление ----------
  const setWin = (s) => { L.win = Math.min(MAX, Math.max(.5, s)); const o = $('#timeScale'), v = String(Math.round(L.win * 10) / 10); let c = $('option[data-any]', o); if ([...o.options].some((x) => !('any' in x.dataset) && x.value === v)) { if (c) c.remove(); } else { if (!c) { c = document.createElement('option'); c.dataset.any = ''; o.appendChild(c); } c.value = v; c.textContent = V.nf(+v, 1) + ' с'; } o.value = v; };
  const back = (d) => { const e = (L.hold ?? E.total) + d * E.fs; L.hold = e >= E.total - .2 * E.fs && d > 0 ? null : Math.max(Math.min(E.total, L.win * E.fs), E.total - E.bufLen + L.win * E.fs, e); };
  $('#timeScale').onchange = (e) => setWin(+e.target.value);
  $('#ampScale').onchange = (e) => { L.mode = e.target.value; L.gain = 1; };
  $('#toLive').onclick = () => (L.hold = null);
  for (const cv of [scope, spec]) {
    const at = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, r]; };
    cv.addEventListener('wheel', (e) => { if (e.ctrlKey) return; e.preventDefault(); const d = Math.sign(e.deltaY || e.deltaX); e.altKey ? (L.gain = Math.min(30, Math.max(.1, L.gain * (d > 0 ? .8 : 1.25)))) : e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) ? back(d * L.win * .15) : setWin(L.win * (d > 0 ? 1.25 : .8)); }, { passive: false });
    cv.addEventListener('pointerdown', (e) => { if (e.button) return; const [u, v, r] = at(e), gut = 82 * CH.k() / r.width; if (cv === scope && u < gut) { const ch = [...Array(E.nch).keys()].filter((i) => E.enabled[i]), t = 20 * CH.k() / r.height, b = 18 * CH.k() / r.height, i = Math.floor(((v - t) / (1 - t - b)) * ch.length); if (ch[i] != null) E.pickCh(ch[i]); return; } cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, end: L.hold ?? E.total, w: r.width - 134 * CH.k() }; });
    cv.addEventListener('pointermove', (e) => { L.cur = at(e)[0]; if (drag && (drag.on ||= Math.abs(e.clientX - drag.x) > 3)) { L.hold = drag.end; back(((drag.x - e.clientX) / drag.w) * L.win); } });
    for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => (drag = null));
    cv.addEventListener('pointerleave', () => { if (!drag) L.cur = null; });
    cv.addEventListener('dblclick', () => { L.hold = null; L.gain = 1; });
    cv.addEventListener('keydown', (e) => { const f = { ArrowLeft: () => back(-L.win * .2), ArrowRight: () => back(L.win * .2), ArrowUp: () => (L.gain = Math.min(30, L.gain * 1.25)), ArrowDown: () => (L.gain = Math.max(.1, L.gain * .8)), '+': () => setWin(L.win * .7), '=': () => setWin(L.win * .7), '-': () => setWin(L.win * 1.4), End: () => (L.hold = null), Escape: () => (L.hold = null) }[e.key]; if (f && !e.ctrlKey) { e.preventDefault(); f(); } });
  }
})();
