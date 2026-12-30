// Рисунки методов (поле figures отчёта) без рисования: приведение к одному виду, границы осей, ближайшая точка, группы каналов и условий.
// Договор — docs/dev/INTERNATIONAL_CONTRACTS.md; то же приведение для PNG и PDF делает eeg_studio/report_figures.py. Проверяется в tests/js/figures.test.mjs.
(function () {
  const V = window.VZ, KINDS = ['line', 'bars', 'points', 'heatmap', 'topo', 'matrix'];
  const num = (v) => (v == null || v === '' || !isFinite(v) ? NaN : +v), nums = (a) => (Array.isArray(a) ? a.map(num) : null), fin = (a) => a.filter((v) => isFinite(v));

  // Отметка: число, [x, подпись] или {x | y | x0, x1, label}
  const mark = (m) => (typeof m === 'number' ? { x: m, label: '' } : Array.isArray(m) ? { x: num(m[0]), label: String(m[1] ?? '') } : m && typeof m === 'object' ? { ...m, label: String(m.label ?? '') } : null);
  V.fig = (f) => {
    const bad = (why) => ({ ok: false, why, kind: f && f.kind, title: (f && f.title) || '' });
    if (!f || !KINDS.includes(f.kind)) return bad('Такой вид рисунка эта версия студии не показывает');
    const o = { ok: true, kind: f.kind, title: f.title || '', sub: f.sub || '', xlabel: f.xlabel || '', ylabel: f.ylabel || '', zlabel: f.zlabel || '', marks: (f.marks || []).map(mark).filter(Boolean) };
    if (f.kind === 'topo') {
      o.values = Object.fromEntries(Object.entries(f.values || {}).map(([k, v]) => [k, num(v)])); o.div = fin(Object.values(o.values)).some((v) => v < 0);
      return Object.keys(o.values).length ? o : bad('Нет значений по электродам');
    }
    if (f.kind === 'heatmap' || f.kind === 'matrix') {
      const z = (f.z || []).map(nums); if (!z.length || !z[0] || !z[0].length || z.some((r) => !r || r.length !== z[0].length)) return bad('Таблица рисунка пуста или неровная');
      const axis = (a, n) => (Array.isArray(a) && a.length === n ? a : [...Array(n)].map((_, i) => i + 1));
      Object.assign(o, { z, x: axis(f.x, z[0].length), y: axis(f.y, z.length), sig: Array.isArray(f.sig) && f.sig.length === z.length ? f.sig : null });
      o.xcat = o.x.some((v) => typeof v !== 'number'); o.ycat = o.y.some((v) => typeof v !== 'number'); const v = fin(z.flat()); if (!v.length) return bad('В таблице рисунка нет чисел');
      o.div = v.some((q) => q < 0); const [a, b] = o.div ? V.quant(v.map(Math.abs), 1, .985) : V.quant(v, .01, .99), top = b || a || 1;
      o.lim = f.kind === 'matrix' ? (o.div ? [-a || -1, a || 1] : [Math.min(0, ...v), Math.max(...v) || 1]) : o.div ? [-top, top] : b > a ? [a, b] : [a, a + 1]; return o;
    }
    const gx = Array.isArray(f.x) ? f.x : null, raw = (f.series || []).filter((s) => s && Array.isArray(s.y) && s.y.length); if (!raw.length) return bad('В рисунке нет ни одного ряда');
    o.cat = !!gx && gx.some((v) => typeof v !== 'number') || (!!gx && raw.every((s) => Array.isArray(s.y[0]))); o.cats = o.cat ? gx.map(String) : null;
    o.series = raw.map((s, i) => {
      const cells = Array.isArray(s.y[0]), n = s.y.length, x = o.cat ? s.y.map((_, k) => k) : nums(Array.isArray(s.x) && s.x.length === n ? s.x : gx && gx.length === n ? gx : s.y.map((_, k) => k + 1));
      const q = { label: String(s.label ?? s.condition ?? `Ряд ${i + 1}`), channel: s.channel ?? null, condition: s.condition ?? null, key: s.key ?? null, x };
      if (cells) { q.pts = s.y.map((c) => fin(nums(c) || [])); const c = q.pts.map((v) => (v.length ? V.ci(v) : { m: NaN })); q.y = c.map((v) => v.m); q.lo = c.map((v) => num(v.lo)); q.hi = c.map((v) => num(v.hi)); } else { q.y = nums(s.y); q.lo = nums(s.lo) || q.y.map(() => NaN); q.hi = nums(s.hi) || q.y.map(() => NaN); if (Array.isArray(s.points)) q.pts = s.points.map((c) => fin(nums(c) || [])); }
      return q;
    });
    o.channels = [...new Set(o.series.map((s) => s.channel).filter((c) => c != null))]; o.conds = [...new Set(o.series.map((s) => s.condition ?? s.label))];
    o.grouped = o.channels.length > 1 && o.series.every((s) => s.channel != null);  // каналы и условия включаются отдельно
    return o;
  };

  // Границы осей по видимым рядам; у столбиков в шкалу всегда входит ноль
  V.figRange = (F, vis = F.series) => {
    const xs = F.cat ? [-.5, F.cats.length - .5] : fin(vis.flatMap((s) => s.x)), ys = fin(vis.flatMap((s) => [...s.y, ...s.lo, ...s.hi, ...(s.pts || []).flat()])).concat(F.kind === 'bars' ? [0] : [], fin(F.marks.map((m) => num(m.y))));
    const span = (v, k, z) => { let a = Math.min(...v), b = Math.max(...v); if (!v.length) return [0, 1]; const p = (b - a) * k || Math.abs(a) * .1 || 1; return [z && a === 0 ? 0 : a - p, z && b === 0 ? 0 : b + p]; };
    return { x: F.cat ? xs : span(xs, F.kind === 'points' ? .04 : 0), y: span(ys, .08, F.kind === 'bars') };
  };
  // Масштаб по оси: k < 1 — ближе; за границы данных окно не выходит и не становится уже сотой их части
  V.axZoom = ([a, b], at, k, [lo, hi]) => { const w = Math.min(hi - lo, Math.max((hi - lo) / 100, (b - a) * k)), u = (at - a) / (b - a), s = Math.max(lo, Math.min(hi - w, at - u * w)); return [s, s + w]; };
  V.axPan = ([a, b], d, [lo, hi]) => { const w = b - a, s = Math.max(lo, Math.min(hi - w, a + d)); return [s, s + w]; };
  V.nearIn = (v, x) => { let k = -1, d = Infinity; v.forEach((q, i) => { const e = Math.abs(q - x); if (e < d) { d = e; k = i; } }); return k; };
  // Таблица тех же чисел
  V.figTable = (F) => {
    if (F.kind === 'topo') return { head: ['Электрод', F.zlabel || F.ylabel || 'Значение'], rows: Object.entries(F.values) };
    if (F.z) return { head: [[F.ylabel, F.xlabel].filter(Boolean).join(' / ') || ' ', ...F.x], rows: F.z.map((r, i) => [F.y[i], ...r]) };
    const ci = (s) => s.lo.some(isFinite), one = F.series.every((s) => s.x.length === F.series[0].x.length && s.x.every((v, i) => v === F.series[0].x[i]));
    const name = (s) => (s.channel != null && F.grouped ? `${s.channel}, ${s.condition ?? s.label}` : s.label), at = (v) => (F.cat ? F.cats[v] : v);
    if (one) return { head: [F.xlabel || (F.cat ? 'Условие' : 'x'), ...F.series.flatMap((s) => [name(s), ...(ci(s) ? ['от', 'до'] : [])])], rows: F.series[0].x.map((x, i) => [at(x), ...F.series.flatMap((s) => [s.y[i], ...(ci(s) ? [s.lo[i], s.hi[i]] : [])])]) };
    return { head: ['Ряд', F.xlabel || 'x', F.ylabel || 'Значение'], rows: F.series.flatMap((s) => s.x.map((x, i) => [name(s), at(x), s.y[i]])) };
  };
  V.pText = (p) => (p == null || !isFinite(p) ? '—' : p < .001 ? '< 0,001' : V.nf(p, 3));
})();
