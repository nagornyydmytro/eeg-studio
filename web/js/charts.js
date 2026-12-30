// Мини-библиотека графиков на canvas 2D (без внешних зависимостей, работает офлайн).
window.CH = {};
const C = CH;

// Масштаб интерфейса относительно базового размера корневого шрифта (на 2560/3840 текст и линии крупнее).
C.k = () => parseFloat(getComputedStyle(document.documentElement).fontSize) / 14.4;
C.real = () => Math.min(window.devicePixelRatio || 1, 2.5);
C.s = (n) => n * C.real() * C.k();
C.fit = (cv) => {
  const real = C.real();
  const w = Math.max(1, Math.round(cv.clientWidth * real)), h = Math.max(1, Math.round(cv.clientHeight * real));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const g = cv.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  return { g, w, h, dpr: real * C.k() };  // dpr включает масштаб интерфейса: размеры в «условных пикселях»
};

// Перцептивная палитра для спектрограммы/тепловых карт (тёмный → яркий), светлая тема — инвертированная яркость.
const STOPS_DARK = [[0, [10, 12, 22]], [0.2, [38, 28, 96]], [0.45, [112, 40, 128]], [0.7, [226, 92, 90]], [0.9, [253, 190, 80]], [1, [252, 250, 200]]];
const STOPS_LIGHT = [[0, [250, 248, 238]], [0.2, [250, 214, 160]], [0.45, [240, 140, 110]], [0.7, [176, 64, 130]], [0.9, [88, 40, 140]], [1, [24, 20, 70]]];
C.lut = () => {
  const stops = document.documentElement.dataset.theme === 'light' ? STOPS_LIGHT : STOPS_DARK;
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0; while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1];
    const u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let j = 0; j < 3; j++) out[i * 3 + j] = c0[j] + (c1[j] - c0[j]) * u;
  }
  return out;
};

// Тепловая карта из матрицы rows×cols (значения нормируются по [lo,hi]).
C.heat = (cv, mat, lo, hi, opt = {}) => {
  const { g, w, h } = C.fit(cv);
  g.clearRect(0, 0, w, h);
  const rows = mat.length, cols = rows ? mat[0].length : 0;
  if (!rows || !cols) return;
  const off = document.createElement('canvas'); off.width = cols; off.height = rows;
  const og = off.getContext('2d'), img = og.createImageData(cols, rows), lut = C.lut();
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const v = Math.min(1, Math.max(0, (mat[r][c] - lo) / (hi - lo || 1)));
    const li = Math.round(v * 255) * 3, p = (r * cols + c) * 4;
    img.data[p] = lut[li]; img.data[p + 1] = lut[li + 1]; img.data[p + 2] = lut[li + 2]; img.data[p + 3] = 255;
  }
  og.putImageData(img, 0, 0);
  const m = opt.margin || { l: 0, r: 0, t: 0, b: 0 };
  g.imageSmoothingEnabled = opt.smooth !== false; g.imageSmoothingQuality = 'high';
  g.drawImage(off, m.l, m.t, w - m.l - m.r, h - m.t - m.b);
  return { g, w, h };
};

C.axisText = (g, dpr, size = 11) => { g.font = `${size * dpr}px ${getComputedStyle(document.body).fontFamily}`; g.fillStyle = EEG.css('--tx3'); };

// Линейный график нескольких серий. series: [{x:[], y:[], color, dash}]
// круглые деления оси: шаг 1, 2, 2,5 или 5 с нужным порядком, не чаще n на всю длину
C.ticks = (lo, hi, n) => {
  const raw = (hi - lo) / Math.max(1, n) * 0.8, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((k) => k * p).find((s) => s >= raw), out = [];
  for (let k = Math.ceil(lo / step - 1e-6); k * step <= hi + step * 1e-6; k++) out.push(k * step || 0);
  out.digits = [0, 1, 2, 3, 4, 5, 6].find((d) => Math.abs(step * 10 ** d - Math.round(step * 10 ** d)) < 1e-6) ?? 6; return out;
};
C.num = (v, d) => (Math.abs(v) < 1e-12 ? 0 : v).toLocaleString('ru-RU', { maximumFractionDigits: d, minimumFractionDigits: d });
C.lines = (cv, series, o = {}) => {
  const { g, w, h, dpr } = C.fit(cv);
  g.clearRect(0, 0, w, h);
  const m = { l: 38 * dpr, r: 10 * dpr, t: 8 * dpr, b: 22 * dpr, ...(o.margin || {}) };
  let xmin = o.xmin ?? Infinity, xmax = o.xmax ?? -Infinity, ymin = o.ymin ?? Infinity, ymax = o.ymax ?? -Infinity;
  for (const s of series) { for (const v of s.x) { if (o.xmin === undefined) xmin = Math.min(xmin, v); if (o.xmax === undefined) xmax = Math.max(xmax, v); } for (const v of s.y) { if (o.ymin === undefined) ymin = Math.min(ymin, v); if (o.ymax === undefined) ymax = Math.max(ymax, v); } }
  if (!isFinite(xmin) || xmin === xmax) { xmin = 0; xmax = 1; }
  if (!isFinite(ymin) || ymin === ymax) { ymin = 0; ymax = 1; }
  const X = (v) => m.l + ((v - xmin) / (xmax - xmin)) * (w - m.l - m.r), Y = (v) => h - m.b - ((v - ymin) / (ymax - ymin)) * (h - m.t - m.b);
  C.axisText(g, dpr);
  g.strokeStyle = EEG.css('--grid'); g.lineWidth = dpr; g.textBaseline = 'middle';
  const yt = C.ticks(ymin, ymax, o.yticks || 5);
  for (const v of yt) {
    const y = Y(v);
    g.beginPath(); g.moveTo(m.l, y); g.lineTo(w - m.r, y); g.stroke();
    g.textAlign = 'right'; g.fillText((o.yfmt || ((q) => C.num(q, yt.digits)))(v), m.l - 6 * dpr, y);
  }
  g.textAlign = 'center'; g.textBaseline = 'top';
  const xt = C.ticks(xmin, xmax, o.xticks || 6);
  for (const v of xt) { g.textAlign = X(v) > w - m.r - 14 * dpr ? 'right' : 'center'; /* последняя метка не обрезается краем */ g.fillText((o.xfmt || ((q) => C.num(q, xt.digits)))(v), X(v), h - m.b + 5 * dpr); }
  if (o.bands) for (const [name, lo, hi] of o.bands) {
    g.fillStyle = EEG.bandColor(name); g.globalAlpha = 0.07; g.fillRect(X(lo), m.t, X(hi) - X(lo), h - m.t - m.b); g.globalAlpha = 1;
  }
  for (const s of series) {
    g.beginPath(); g.strokeStyle = s.color; g.lineWidth = (s.width || 1.6) * dpr; g.lineJoin = 'round';
    g.setLineDash(s.dash ? s.dash.map((d) => d * dpr) : []);
    s.x.forEach((vx, i) => { const px = X(vx), py = Y(s.y[i]); i ? g.lineTo(px, py) : g.moveTo(px, py); });
    g.stroke(); g.setLineDash([]);
    if (s.dots) { g.fillStyle = s.color; s.x.forEach((vx, i) => { g.beginPath(); g.arc(X(vx), Y(s.y[i]), 3 * dpr, 0, 7); g.fill(); }); }
  }
  return { X, Y, m };
};

// Горизонтальные столбики с подписями и (опц.) планками разброса.
C.hbars = (cv, items, o = {}) => {
  const { g, w, h, dpr } = C.fit(cv);
  g.clearRect(0, 0, w, h);
  const n = items.length; if (!n) return;
  const ins = 14 * dpr, lw = 160 * dpr, pad = 8 * dpr, rh = Math.min(34 * dpr, (h - pad * 2) / n);
  C.axisText(g, dpr, 12);
  const max = o.max ?? 1;
  items.forEach((it, i) => {
    const y = pad + i * rh + rh * 0.5;
    g.textAlign = 'left'; g.textBaseline = 'middle'; g.fillStyle = it.best ? EEG.css('--tx') : EEG.css('--tx2');
    g.fillText(it.label, ins, y, lw - ins - 8 * dpr);
    const bw = (w - lw - (56 * dpr + ins)) * Math.max(0, it.value) / max;
    g.fillStyle = EEG.css('--s3'); g.fillRect(lw, y - rh * 0.22, w - lw - (56 * dpr + ins), rh * 0.44);
    g.fillStyle = it.best ? EEG.css('--tx') : EEG.css('--tx3'); g.fillRect(lw, y - rh * 0.22, bw, rh * 0.44);
    if (it.err) { g.strokeStyle = EEG.css('--tx'); g.lineWidth = dpr; const x1 = lw + (w - lw - (56 * dpr + ins)) * (it.value - it.err) / max, x2 = lw + (w - lw - (56 * dpr + ins)) * (it.value + it.err) / max; g.beginPath(); g.moveTo(x1, y); g.lineTo(x2, y); g.stroke(); }
    g.fillStyle = EEG.css('--tx2'); g.textAlign = 'right'; g.fillText((it.value * 100).toFixed(0) + '%', w - ins, y);
  });
};

// Матрица ошибок
C.confusion = (cv, cm, classes, showCounts = true) => {
  const { g, w, h, dpr } = C.fit(cv);
  g.clearRect(0, 0, w, h);
  const n = classes.length; if (!n) return;
  const lab = 96 * dpr, top = 28 * dpr, size = Math.min(w - lab - 8 * dpr, h - top - 8 * dpr), cell = size / n;
  const fit = (t) => { t = (window.EEG_I18N && EEG_I18N.tr) ? EEG_I18N.tr(t) : t; while (t.length > 2 && g.measureText(t).width > cell - 6 * dpr) t = t.slice(0, -2).trimEnd() + '…'; return t; };  // подписи столбцов не налезают друг на друга
  const x0 = lab + (w - lab - size) / 2, y0 = top;
  const lut = C.lut();
  C.axisText(g, dpr, 11);
  g.textAlign = 'center'; g.textBaseline = 'bottom';
  classes.forEach((c, j) => g.fillText(fit(c), x0 + cell * (j + 0.5), y0 - 6 * dpr));
  g.textAlign = 'right'; g.textBaseline = 'middle';
  classes.forEach((c, i) => g.fillText(c, x0 - 8 * dpr, y0 + cell * (i + 0.5), lab - 10 * dpr));
  for (let i = 0; i < n; i++) {
    const rs = cm[i].reduce((a, b) => a + b, 0) || 1;
    for (let j = 0; j < n; j++) {
      const v = cm[i][j] / rs, li = Math.round(Math.min(1, v) * 255) * 3;
      g.fillStyle = `rgb(${lut[li]},${lut[li + 1]},${lut[li + 2]})`;
      g.fillRect(x0 + cell * j + 1, y0 + cell * i + 1, cell - 2, cell - 2);
      g.fillStyle = v > 0.55 ? (document.documentElement.dataset.theme === 'light' ? '#fff' : '#111') : EEG.css('--tx');
      if (document.documentElement.dataset.theme === 'dark') g.fillStyle = v > 0.6 ? '#101216' : '#e9eaec';
      g.textAlign = 'center'; g.font = `${13 * dpr}px ${getComputedStyle(document.body).fontFamily}`;
      g.fillText(`${Math.round(v * 100)}%`, x0 + cell * (j + 0.5), y0 + cell * (i + 0.5) - (showCounts ? 6 : 0) * dpr);
      g.font = `${10 * dpr}px ${getComputedStyle(document.body).fontFamily}`; g.globalAlpha = 0.7;
      if (showCounts) g.fillText(`${cm[i][j]}`, x0 + cell * (j + 0.5), y0 + cell * (i + 0.5) + 10 * dpr); g.globalAlpha = 1;
    }
  }
};

// Фон-арт плитки: детерминированная «волна» по строке.
C.hash = (s) => { let h = 2166136261; for (const ch of s) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
C.rng = (seed) => () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
