// Рисование: цвета темы, оси, кривые min/max, участки, тепловые карты, подсказка. Размеры — в условных пикселях (CH.fit: dpr уже включает масштаб интерфейса).
(function () {
  const V = VZ, E = EEG;
  let th = null;
  // Цвета темы читаются один раз на смену темы: getComputedStyle в каждом кадре дорог.
  V.theme = () => {
    if (th) return th;
    const c = E.css, ff = getComputedStyle(document.body).fontFamily;
    return (th = { tx: c('--tx'), tx2: c('--tx2'), tx3: c('--vz-tx3') || c('--tx3'), grid: c('--grid'), line: c('--line'), line2: c('--line-2'), bg: c('--bg'), s1: c('--s1'), s2: c('--s2'), s3: c('--s3'), good: c('--good'), fair: c('--fair'), poor: c('--poor'),
      ch: [0, 1, 2, 3, 4, 5].map((i) => c('--c' + i)), neg: c('--dv-neg'), mid: c('--dv-mid'), pos: c('--dv-pos'), lut: CH.lut(), div: null, ff, dark: document.documentElement.dataset.theme !== 'light' });
  };
  E.on('theme', () => (th = null));
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  V.divLut = () => {
    const T = V.theme(); if (T.div) return T.div;
    const [a, m, b] = [T.neg, T.mid, T.pos].map(rgb), out = new Uint8ClampedArray(768);
    for (let i = 0; i < 256; i++) { const u = i / 127.5 - 1, q = u < 0 ? a : b, k = Math.abs(u) ** .8; for (let j = 0; j < 3; j++) out[i * 3 + j] = m[j] + (q[j] - m[j]) * k; }
    return (T.div = out);
  };
  V.font = (g, dpr, size = 11, w = 400) => { g.font = `${w} ${size * dpr}px ${V.theme().ff}`; };
  V.color = (lut, u) => { const i = Math.round(Math.min(1, Math.max(0, u)) * 255) * 3; return `rgb(${lut[i]},${lut[i + 1]},${lut[i + 2]})`; };
  V.ink = (lut, u) => { const i = Math.round(Math.min(1, Math.max(0, u)) * 255) * 3; return lut[i] * .299 + lut[i + 1] * .587 + lut[i + 2] * .114 > 140 ? '#0b0c0e' : '#ffffff'; };

  // цвет условия постоянен во всех панелях записи: берётся по месту в списке условий, отдых — серый
  V.condColor = (info, key) => { const T = V.theme(); if (key === 'rest' || key === 'out') return T.tx2; if (key === 'in' || key === 'all') return T.ch[0]; const i = info.conds.filter((c) => c.key !== 'rest').findIndex((c) => c.key === key); return T.ch[[4, 1, 0, 3, 2, 5][Math.max(0, i) % 6]]; };
  V.dash = (info, key) => { const i = info.conds.filter((c) => c.key !== 'rest').findIndex((c) => c.key === key); return key === 'rest' || key === 'out' ? [5, 4] : i === 1 ? [] : i > 2 ? [2, 3] : []; };

  // Кривая из наименьших и наибольших значений: соседние корзины сливаются, если их больше, чем точек экрана.
  V.wave = (g, d, i, X, view, cy, sc, half, step) => {
    const n = d.min.shape[1], mn = V.row(d.min, i), mx = V.row(d.max, i), w = (d.t1 - d.t0) / n, k0 = Math.max(0, Math.floor((view[0] - d.t0) / w) - 1), k1 = Math.min(n, Math.ceil((view[1] - d.t0) / w) + 1);
    const Y = (v) => cy - Math.max(-half, Math.min(half, v * sc)), px = X(d.t0 + w) - X(d.t0), m = Math.max(1, Math.floor(step / px));
    let first = true; g.beginPath();
    for (let k = k0 - (k0 % m); k < k1; k += m) {
      let a = Infinity, b = -Infinity; for (let q = Math.max(0, k); q < Math.min(n, k + m); q++) { if (mn[q] < a) a = mn[q]; if (mx[q] > b) b = mx[q]; }
      if (!(b >= a)) { first = true; continue; }
      const x = X(d.t0 + (k + m / 2) * w), y1 = Y(b), y2 = Y(a);
      if (first) { g.moveTo(x, y1); first = false; } else g.lineTo(x, y1);
      if (y2 - y1 > .5) g.lineTo(x, y2);
    }
    g.stroke();
  };
  V.line = (g, x, y, X, Y, brk) => { let on = false; g.beginPath(); for (let i = 0; i < x.length; i++) { if (!isFinite(y[i]) || (brk && i && brk(x[i - 1], x[i]))) { on = false; if (!isFinite(y[i])) continue; } on ? g.lineTo(X(x[i]), Y(y[i])) : g.moveTo(X(x[i]), Y(y[i])); on = true; } g.stroke(); };
  V.ribbon = (g, x, lo, hi, X, Y, color, a = .18) => {
    let run = []; const flush = () => { if (run.length > 1) { g.beginPath(); run.forEach((i, k) => (k ? g.lineTo(X(x[i]), Y(hi[i])) : g.moveTo(X(x[i]), Y(hi[i])))); run.reverse().forEach((i) => g.lineTo(X(x[i]), Y(lo[i]))); g.closePath(); g.fill(); } run = []; };
    g.save(); g.fillStyle = color; g.globalAlpha = a; for (let i = 0; i < x.length; i++) isFinite(lo[i]) && isFinite(hi[i]) ? run.push(i) : flush(); flush(); g.restore();
  };
  const hatches = new Map();
  V.hatch = (g, color, dpr) => { const k = color + dpr; if (!hatches.has(k)) { const s = Math.max(4, Math.round(6 * dpr)), c = document.createElement('canvas'); c.width = c.height = s; const q = c.getContext('2d'); q.strokeStyle = color; q.lineWidth = dpr; q.beginPath(); q.moveTo(-1, s + 1); q.lineTo(s + 1, -1); q.moveTo(-1, 1); q.lineTo(1, -1); q.moveTo(s - 1, s + 1); q.lineTo(s + 1, s - 1); q.stroke(); hatches.set(k, c); } return g.createPattern(hatches.get(k), 'repeat'); };

  // Карта «строки × столбцы» с привязкой к осям; значения вне [lo, hi] упираются в край шкалы, пропуск остаётся пустым.
  V.image = (vals, rows, cols, lo, hi, lut, alpha) => {
    const c = document.createElement('canvas'); c.width = cols; c.height = rows; const g = c.getContext('2d'), im = g.createImageData(cols, rows), k = 255 / (hi - lo || 1);
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) { const v = vals[r * cols + q], p = ((rows - 1 - r) * cols + q) * 4; if (!isFinite(v)) continue; const i = Math.max(0, Math.min(255, Math.round((v - lo) * k))) * 3; im.data[p] = lut[i]; im.data[p + 1] = lut[i + 1]; im.data[p + 2] = lut[i + 2]; im.data[p + 3] = alpha ? alpha(r * cols + q) : 255; }
    g.putImageData(im, 0, 0); return c;
  };
  V.scaleBar = (g, dpr, x, y, h, lut, labels) => { const n = 64; for (let i = 0; i < n; i++) { g.fillStyle = V.color(lut, 1 - i / (n - 1)); g.fillRect(x, y + (h * i) / n, 7 * dpr, h / n + 1); } g.fillStyle = V.theme().tx3; V.font(g, dpr, 10); g.textAlign = 'left'; labels.forEach(([u, s]) => { g.textBaseline = u > .9 ? 'top' : u < .1 ? 'bottom' : 'middle'; g.fillText(s, x + 11 * dpr, y + h * (1 - u)); }); };

  // Оси графика: сетка, подписи, названия. Возвращает X, Y и поле.
  V.axes = (g, w, h, dpr, o) => {
    const T = V.theme(), m = { l: 46 * dpr, r: 14 * dpr, t: (o.yl && o.yl.length < 5 ? 22 : 12) * dpr, b: 34 * dpr, ...(o.m || {}) }, X = (v) => m.l + ((v - o.x[0]) / (o.x[1] - o.x[0])) * (w - m.l - m.r), Y = (v) => h - m.b - ((v - o.y[0]) / (o.y[1] - o.y[0])) * (h - m.t - m.b);
    V.font(g, dpr, 11); g.lineWidth = Math.max(1, dpr); g.strokeStyle = T.grid; g.fillStyle = T.tx3; g.textAlign = 'right'; g.textBaseline = 'middle';
    for (const v of o.yt || V.ticks(...o.y, Math.max(2, Math.floor((h - m.t - m.b) / (34 * dpr))))) { const y = Y(v); g.beginPath(); g.moveTo(m.l, y); g.lineTo(w - m.r, y); g.stroke(); g.fillText((o.yf || V.nf)(v), m.l - 6 * dpr, y); }
    g.textBaseline = 'top'; g.textAlign = 'center';
    for (const v of o.xt || V.ticks(...o.x, Math.max(2, Math.min(o.xn || 12, Math.floor((w - m.l - m.r) / (56 * dpr)))))) { const x = X(v); g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, h - m.b); g.stroke(); g.fillText((o.xf || V.nf)(v), x, h - m.b + 5 * dpr); }
    if (o.xl) { g.textAlign = 'right'; g.textBaseline = 'bottom'; g.fillText(o.xl, w - m.r, h - 2 * dpr); }
    if (o.yl && o.yl.length < 5) { g.textAlign = 'right'; g.textBaseline = 'top'; g.fillText(o.yl, m.l - 6 * dpr, 2 * dpr); }
    else if (o.yl) { g.save(); g.translate(m.l - 52 * dpr, (m.t + h - m.b) / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(o.yl, 0, 0); g.restore(); }
    return { X, Y, m, clip: (f) => { g.save(); g.beginPath(); g.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b); g.clip(); f(); g.restore(); } };
  };
  // подписи у концов линий не налезают друг на друга
  V.apart = (ys, gap) => { const o = ys.map((y, i) => [y, i]).sort((a, b) => a[0] - b[0]); for (let k = 1; k < o.length; k++) if (o[k][0] - o[k - 1][0] < gap) o[k][0] = o[k - 1][0] + gap; const out = []; o.forEach(([y, i]) => (out[i] = y)); return out; };

  // Голова сверху: круг, нос, уши, оси
  V.headShape = (g, cx, cy, R, dpr) => {
    const T = V.theme(), r = R * 1.07; g.strokeStyle = T.line2; g.lineWidth = 1.6 * dpr; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.stroke(); g.beginPath(); g.moveTo(cx - .15 * r, cy - .985 * r); g.lineTo(cx, cy - 1.13 * r); g.lineTo(cx + .15 * r, cy - .985 * r); g.stroke();
    for (const s of [-1, 1]) { g.beginPath(); g.ellipse(cx + s * r * 1.03, cy, .05 * r, .14 * r, 0, s < 0 ? Math.PI / 2 : -Math.PI / 2, s < 0 ? 1.5 * Math.PI : Math.PI / 2); g.stroke(); }
    g.strokeStyle = T.grid; g.lineWidth = dpr; g.beginPath(); g.moveTo(cx - R, cy); g.lineTo(cx + R, cy); g.moveTo(cx, cy - R); g.lineTo(cx, cy + R); g.stroke();
  };

  // ---------- подсказка у курсора ----------
  V.tip = (html, x, y) => {
    let t = $('#vzTip'); if (!html) { if (t) t.hidden = true; return; }
    if (!t) { t = document.createElement('div'); t.id = 'vzTip'; t.className = 'vz-tip'; document.body.appendChild(t); }
    t.hidden = false; t.innerHTML = html; const r = t.getBoundingClientRect(); t.style.left = Math.min(innerWidth - r.width - 8, x + 14) + 'px'; t.style.top = Math.max(8, Math.min(innerHeight - r.height - 8, y + 14)) + 'px';
  };
  V.get = async (path) => V.unpack(await (await E.api('/api/viz/' + path)).arrayBuffer());
})();
