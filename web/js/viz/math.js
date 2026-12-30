// Расчёты для графиков без рисования: окно времени, метки осей, карта головы, норма, раскладка. Проверяются в tests/js/viz.test.mjs.
window.VZ = {};
(function () {
  const V = VZ;

  // Ответ viz_api: длина и JSON-описание, затем числа float32 подряд; {"$": i} в описании — i-й массив.
  V.unpack = (buf) => {
    const n = new DataView(buf).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    let at = 4 + n;
    const arr = h.a.map((shape) => { const len = shape.reduce((a, b) => a * b, 1), v = new Float32Array(buf, at, len); at += len * 4; v.shape = shape; return v; });
    const walk = (v) => (Array.isArray(v) ? v.map(walk) : v && typeof v === 'object' ? ('$' in v ? arr[v.$] : Object.fromEntries(Object.entries(v).map(([k, q]) => [k, walk(q)]))) : v);
    return walk(h.d);
  };
  // строка массива: row(P, i, j) для shape [I, J, K]
  V.row = (v, ...ix) => { let k = 0, size = v.length; ix.forEach((i, d) => { size /= v.shape[d]; k += i * size; }); return v.subarray(k, k + size); };

  // ---------- окно времени ----------
  V.MIN_SPAN = 0.2;
  V.clamp = (a, b, dur) => { const w = Math.min(dur, Math.max(V.MIN_SPAN, b - a)), s = Math.max(0, Math.min(dur - w, a)); return [s, s + w]; };
  V.zoom = ([a, b], at, k, dur) => { const w = Math.min(dur, Math.max(V.MIN_SPAN, (b - a) * k)), u = (at - a) / (b - a); return V.clamp(at - u * w, at - u * w + w, dur); };
  V.pan = ([a, b], dt, dur) => V.clamp(a + dt, b + dt, dur);

  // ---------- метки осей ----------
  V.step = (span, max) => { const raw = span / Math.max(1, max), p = 10 ** Math.floor(Math.log10(raw)); return [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw * 0.999); };
  V.ticks = (a, b, max) => { if (!(b > a)) return [a]; const s = V.step(b - a, max), out = []; for (let i = Math.ceil(a / s - 1e-9); i * s <= b + s * 1e-9; i++) out.push(+(i * s).toFixed(10)); return out; };
  const TS = [.05, .1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
  V.timeStep = (span, max) => TS.find((s) => span / s <= max) || 14400;
  V.timeTicks = (a, b, max) => { const s = V.timeStep(b - a, max), out = []; for (let i = Math.ceil(a / s - 1e-9); i * s <= b + 1e-9; i++) out.push(+(i * s).toFixed(4)); return { step: s, at: out }; };
  V.fmtT = (t, step = 1) => { const n = step >= 1 ? 0 : step >= .1 ? 1 : 2, r = Math.round(Math.max(0, t) * 10 ** n) / 10 ** n, h = Math.floor(r / 3600), m = Math.floor(r / 60) % 60, s = (r % 60).toFixed(n).padStart(n ? n + 3 : 2, '0').replace('.', ','); return h ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`; };
  V.nf = (v, d) => (v == null || !isFinite(v) ? '—' : (+v).toLocaleString('ru-RU', { maximumFractionDigits: d ?? (Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2) }).replace('-', '−'));
  V.round = (v) => { const p = 10 ** Math.floor(Math.log10(v || 1)); return [5, 2, 1].map((k) => k * p).find((s) => s <= v * 1.0001) || p; };  // длина масштабной линейки: 1, 2 или 5

  // ---------- числа ----------
  V.quant = (v, ...ps) => { const a = Array.from(v).filter(isFinite).sort((x, y) => x - y); return ps.map((p) => (a.length ? a[Math.min(a.length - 1, Math.max(0, Math.round(p * (a.length - 1))))] : 0)); };
  V.median = (v) => { const a = v.filter((x) => x != null && isFinite(x)).sort((x, y) => x - y); return a.length ? (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2 : null; };
  // среднее уровня в дБ: усредняется мощность, а не децибелы
  V.meanDb = (t, v, a, b, bad) => { let s = 0, n = 0; for (let i = 0; i < t.length; i++) if (t[i] >= a && t[i] <= b && isFinite(v[i]) && !(bad && bad(t[i]))) { s += 10 ** (v[i] / 10); n++; } return n ? 10 * Math.log10(s / n) : null; };
  V.inSpans = (spans, t) => { let lo = 0, hi = spans.length - 1; while (lo <= hi) { const m = (lo + hi) >> 1, s = spans[m]; if (t < s.a) hi = m - 1; else if (t >= s.b) lo = m + 1; else return s; } return null; };
  // индекс ближайшего значения в возрастающем ряду
  V.near = (t, x) => { let lo = 0, hi = t.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (t[m] <= x) lo = m; else hi = m; } return Math.abs(t[hi] - x) < Math.abs(t[lo] - x) ? hi : lo; };

  // ---------- голова ----------
  V.hull = (pts) => {
    const p = pts.map((q) => q).sort((a, b) => a[0] - b[0] || a[1] - b[1]), X = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    if (p.length < 3) return p;
    const half = (q) => { const h = []; for (const v of q) { while (h.length > 1 && X(h[h.length - 2], h[h.length - 1], v) <= 1e-9) h.pop(); h.push(v); } h.pop(); return h; };
    return [...half(p), ...half(p.reverse())];
  };
  V.area = (h) => Math.abs(h.reduce((s, p, i) => { const q = h[(i + 1) % h.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
  V.inHull = (h, x, y) => { let sg = 0; for (let i = 0; i < h.length; i++) { const p = h[i], q = h[(i + 1) % h.length], c = (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]); if (Math.abs(c) < 1e-9) continue; if (sg && Math.sign(c) !== sg) return false; sg = Math.sign(c); } return h.length > 2; };
  // Заливка между электродами — догадка, а не измерение. Разрешена от восьми электродов ЭЭГ, которые охватывают не меньше трети круга головы.
  V.TOPO_MIN = 8; V.TOPO_AREA = 1.0;
  V.topo = (pts) => {
    if (pts.length < V.TOPO_MIN) return { ok: false, why: `Карта между электродами не строится: электродов ${pts.length}, нужно от ${V.TOPO_MIN}. Показаны только измеренные точки.` };
    const h = V.hull(pts); return V.area(h) < V.TOPO_AREA ? { ok: false, why: 'Карта между электродами не строится: они стоят слишком тесно. Показаны только измеренные точки.' } : { ok: true, hull: h };
  };
  V.interp = (pts, vals) => (x, y) => { let s = 0, w = 0; for (let i = 0; i < pts.length; i++) { const d = (pts[i][0] - x) ** 2 + (pts[i][1] - y) ** 2; if (d < 1e-9) return vals[i]; const q = 1 / d ** 1.5; s += q * vals[i]; w += q; } return s / w; };

  // ---------- личная норма ----------
  // Для каждой записи — медиана и размах только ПРЕДЫДУЩИХ пригодных записей; меньше трёх — нормы ещё нет.
  V.norm = (v, min = 3) => v.map((_, i) => { const p = v.slice(0, i).filter((x) => x != null); return p.length < min ? null : { mid: V.median(p), lo: Math.min(...p), hi: Math.max(...p), n: p.length }; });
  // Среднее и 95 % интервал Стьюдента; меньше трёх значений — интервала нет.
  const T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145, 2.131, 2.12, 2.11, 2.101, 2.093, 2.086];
  V.ci = (v) => { const n = v.length, m = v.reduce((a, b) => a + b, 0) / n; if (n < 3) return { m, n }; const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1)), h = (T95[n - 1] || 1.96 + 2.6 / (n - 1)) * sd / Math.sqrt(n); return { m, n, lo: m - h, hi: m + h }; };
  // точки с близкими значениями расходятся в стороны, чтобы ни одна не пряталась под другой
  V.spread = (y, r) => { const put = []; return y.map((v) => { for (let k = 0; ; k++) { const x = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * r * 1.1; if (put.every((q) => (q[0] - x) ** 2 + (q[1] - v) ** 2 >= r * r)) { put.push([x, v]); return x; } } }); };

  // ---------- раскладка исследователя ----------
  V.SIZES = ['s', 'm', 'l'];
  // Сохранённая раскладка приводится к доступным панелям: незнакомые убираются, порядок и размеры остаются, новые панели не включаются сами.
  V.layout = (saved, avail, def) => {
    const src = Array.isArray(saved) ? saved.filter((p) => p && typeof p === 'object') : def, seen = new Set(), out = [];
    for (const p of src) if (avail.includes(p.id) && !seen.has(p.id)) { seen.add(p.id); out.push({ id: p.id, size: V.SIZES.includes(p.size) ? p.size : 'm' }); }
    return out.length || (Array.isArray(saved) && !saved.length) ? out : def.filter((p) => avail.includes(p.id));
  };
  V.move = (list, id, d) => { const i = list.findIndex((p) => p.id === id), j = i + d; if (i < 0 || j < 0 || j >= list.length) return list; const q = [...list]; [q[i], q[j]] = [q[j], q[i]]; return q; };
})();
