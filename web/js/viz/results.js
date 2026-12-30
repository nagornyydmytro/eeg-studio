// Графики раздела «Результаты»: динамика с личной нормой, участники точками, спектры нескольких записей с доверительной полосой.
(function () {
  const V = VZ, E = EEG, nf = V.nf, BR = { delta: 'Дельта', theta: 'Тета', alpha: 'Альфа', beta: 'Бета', gamma: 'Гамма' }, BANDS = { delta: [1, 4], theta: [4, 8], alpha: [8, 13], beta: [13, 30], gamma: [30, 45] };
  // Подсказка у ближайшей точки: hit = [[x, y, html, действие]] в точках холста
  const hover = (cv) => {
    if (cv._vz) return; cv._vz = true;
    const near = (e) => { const r = cv.getBoundingClientRect(), k = cv.width / r.width, x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k, h = cv._hit || []; let b = null, d = (26 * k) ** 2; for (const q of h) { const z = (q[0] - x) ** 2 + (q[1] - y) ** 2; if (z < d) { d = z; b = q; } } return b; };
    cv.addEventListener('pointermove', (e) => { const q = near(e); cv.style.cursor = q && q[3] ? 'pointer' : ''; V.tip(q ? q[2] : '', e.clientX, e.clientY); });
    cv.addEventListener('pointerleave', () => V.tip('')); cv.addEventListener('click', (e) => { const q = near(e); if (q && q[3]) { V.tip(''); q[3](); } });
  };
  const dot = (g, T, x, y, r, c, open) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = open ? T.s1 : c; g.fill(); g.strokeStyle = open ? c : T.s1; g.lineWidth = open ? r * .42 : r * .3; g.stroke(); };

  // Динамика. Норма каждой записи — размах и середина предыдущих сравнимых (минимум трёх); сама запись в свою норму не входит.
  // r = [{t, y, dim, label}], dim — данных мало: точка видна, но в норму не идёт.
  V.trend = (cv, r, o) => {
    const { g, w, h, dpr } = CH.fit(cv), T = V.theme(), n = r.length; g.clearRect(0, 0, w, h); cv._hit = []; if (!n) return; hover(cv);
    const N = V.norm(r.map((q) => (q.dim ? null : q.y))), last = V.norm([...r.map((q) => (q.dim ? null : q.y)), 0])[n], y = r.map((q) => q.y), a = Math.min(...y), b = Math.max(...y), pad = (b - a) * .18 || Math.abs(a) * .2 || 1;
    const A = V.axes(g, w, h, dpr, { x: [.5, n + .5 + (last ? .5 : 0)], y: [a - pad, b + pad], xt: [], m: { l: 58 * dpr, t: 18 * dpr } }), X = (i) => A.X(i + 1);
    A.clip(() => { for (let i = 0; i <= n; i++) { const q = i < n ? N[i] : last; if (!q) continue; const x1 = A.X(i + .5), x2 = i < n ? A.X(i + 1.5) : w; g.fillStyle = T.tx; g.globalAlpha = .07; g.fillRect(x1, A.Y(q.hi), x2 - x1, Math.max(2 * dpr, A.Y(q.lo) - A.Y(q.hi))); g.globalAlpha = 1; g.strokeStyle = T.tx2; g.lineWidth = 1.5 * dpr; g.beginPath(); g.moveTo(x1, A.Y(q.mid)); g.lineTo(x2, A.Y(q.mid)); g.stroke(); } });
    g.strokeStyle = T.ch[0]; g.lineWidth = 2 * dpr; g.lineJoin = 'round'; g.beginPath(); r.forEach((q, i) => (i ? g.lineTo(X(i), A.Y(q.y)) : g.moveTo(X(i), A.Y(q.y)))); g.stroke();
    r.forEach((q, i) => { const z = N[i], out = z && !q.dim && (q.y > z.hi || q.y < z.lo); if (out) { g.strokeStyle = T.tx; g.lineWidth = 1.5 * dpr; g.beginPath(); g.arc(X(i), A.Y(q.y), 9 * dpr, 0, 7); g.stroke(); } dot(g, T, X(i), A.Y(q.y), 5 * dpr, T.ch[0], q.dim); cv._hit.push([X(i), A.Y(q.y), `${E.esc(q.label)}<br><b>${nf(q.y, 2)}</b> ${E.esc(o.unit || '')}<br>${q.dim ? 'данных мало, в норму не входит' : z ? `норма ${nf(z.lo, 2)}…${nf(z.hi, 2)}, ${out ? 'значение вне её' : 'значение внутри'}` : 'нормы ещё нет'}`, o.open && (() => o.open(i))]); });
    V.font(g, dpr, 11); g.fillStyle = T.tx3; g.textAlign = 'center'; g.textBaseline = 'top'; const step = Math.max(1, Math.ceil(n / ((w - A.m.l) / (64 * dpr)))); r.forEach((q, i) => { if (!(i % step)) g.fillText(new Date(q.t * 1000).toLocaleDateString('ru-RU', { day: 'numeric', month: 'short' }), X(i), h - A.m.b + 8 * dpr); });
    return last;
  };

  // Участники: одна точка — одна запись; у каждого своя строка, поэтому имя подписано, а цвет не нужен.
  V.people = (cv, who, o) => {
    const { g, w, h, dpr } = CH.fit(cv), T = V.theme(), all = who.flatMap((p) => p.v.map((q) => q.y)), C = who.map((p) => V.ci(p.v.map((q) => q.y))); g.clearRect(0, 0, w, h); cv._hit = []; if (!all.length) return; hover(cv);
    const f = [...all, ...C.flatMap((c) => (c.lo == null ? [] : [c.lo, c.hi]))], a = Math.min(...f), b = Math.max(...f), pad = (b - a) * .08 || Math.abs(a) * .2 || 1, A = V.axes(g, w, h, dpr, { x: [a - pad, b + pad], y: [0, who.length], yt: [], xl: o.label, xn: 9, m: { l: 130 * dpr } });
    who.forEach((p, i) => {
      const y = A.Y(who.length - i - .5), lh = (h - A.m.t - A.m.b) / who.length, c = C[i]; V.font(g, dpr, 12.5, 600); g.fillStyle = T.tx; g.textAlign = 'left'; g.textBaseline = 'middle'; g.fillText(p.name, 12 * dpr, y - 7 * dpr, 110 * dpr); V.font(g, dpr, 10.5); g.fillStyle = T.tx3; g.fillText(`записей ${p.v.length}`, 12 * dpr, y + 9 * dpr);
      if (i) { g.strokeStyle = T.line; g.lineWidth = dpr; g.beginPath(); g.moveTo(0, y - lh / 2); g.lineTo(w, y - lh / 2); g.stroke(); }
      if (c.lo != null) { g.fillStyle = T.tx; g.globalAlpha = .1; g.beginPath(); g.roundRect(A.X(c.lo), y - lh * .3, A.X(c.hi) - A.X(c.lo), lh * .6, 4 * dpr); g.fill(); g.globalAlpha = 1; }
      g.strokeStyle = T.tx; g.lineWidth = 2 * dpr; g.beginPath(); g.moveTo(A.X(c.m), y - lh * .3); g.lineTo(A.X(c.m), y + lh * .3); g.stroke();
      const R = 5 * dpr, dy = V.spread(p.v.map((q) => A.X(q.y)), 2 * R); p.v.forEach((q, j) => { const yy = y + Math.max(-lh * .42, Math.min(lh * .42, dy[j])); dot(g, T, A.X(q.y), yy, R, T.ch[0]); cv._hit.push([A.X(q.y), yy, `${E.esc(p.name)}, ${E.esc(q.label)}<br><b>${nf(q.y, 2)}</b>${c.lo == null ? '' : `<br>среднее ${nf(c.m, 2)} (${nf(c.lo, 2)}…${nf(c.hi, 2)})`}`]); });
    });
  };

  // ---------- несколько записей: спектры и пары точек ----------
  const S = { ch: null, cond: null, band: 'alpha' };
  V.compare = async (box, sids, label) => {
    let D; try { const r = await E.api('/api/viz/overlay', { sessions: sids }); D = V.unpack(await r.arrayBuffer()); } catch (e) { if (box.isConnected) box.innerHTML = `<div class="mut">Спектры рядом не построены: ${E.esc(e.message)}.</div>`; return null; }
    if (!box.isConnected) return null; if (!D.names.includes(S.ch)) S.ch = D.names[0]; if (!D.conds.some((c) => c.key === S.cond)) S.cond = D.conds[0].key;
    const op = (l, on) => l.map(([k, t]) => `<option value="${E.esc(k)}" ${k === on ? 'selected' : ''}>${E.esc(t)}</option>`).join('');
    box.innerHTML = `<div class="rep-tools"><label class="sel"><span>Электрод</span><select data-s="ch">${op(D.names.map((n) => [n, n]), S.ch)}</select></label><label class="sel"><span>Задание</span><select data-s="cond">${op(D.conds.map((c) => [c.key, c.label]), S.cond)}</select></label><label class="sel"><span>Ритм</span><select data-s="band">${op(Object.entries(BR), S.band)}</select></label></div>
      <div class="vz-two"><div class="panel"><div class="panel-t"><span>Спектры с доверительной полосой</span><span class="mut">дБ; ${D.unit === 'trials' ? '95 % интервал по заданиям' : '95 % интервал по окнам, настоящий разброс шире'}</span></div><canvas class="cm-cv" data-c="sp" role="img" aria-label="Спектры выбранных записей"></canvas></div>
      <div class="panel"><div class="panel-t"><span>Ритм по заданиям в каждой записи</span><span class="mut">линия — одна запись, дБ</span></div><canvas class="cm-cv" data-c="pr" role="img" aria-label="Мощность ритма по заданиям в каждой записи"></canvas></div></div>`;
    const paint = () => {
      const c = D.names.indexOf(S.ch), f = Array.from(D.f), ix = f.map((_, i) => i).filter((i) => f[i] <= 45), x = ix.map((i) => f[i]), col = (i) => E.chColor(i), T = V.theme();
      { const cv = $('[data-c=sp]', box), { g, w, h, dpr } = CH.fit(cv); g.clearRect(0, 0, w, h); const R = D.records.map((r) => { const q = r.rows.find((z) => z.key === S.cond), at = (m) => { const v = V.row(m, c); return ix.map((i) => v[i]); }; return { y: at(q.mean), a: at(q.lo), b: at(q.hi), n: q.n }; }), all = R.flatMap((r) => [...r.y, ...r.a.filter(isFinite), ...r.b.filter(isFinite)]), A = V.axes(g, w, h, dpr, { x: [0, 45], y: [Math.min(...all) - 1, Math.max(...all) + 1], xl: 'частота, Гц', yl: 'дБ' }), [p, z] = BANDS[S.band]; g.fillStyle = T.tx; g.globalAlpha = .05; g.fillRect(A.X(p), A.m.t, A.X(z) - A.X(p), h - A.m.t - A.m.b); g.globalAlpha = 1;
        A.clip(() => { R.forEach((r, i) => V.ribbon(g, x, r.a, r.b, A.X, A.Y, col(i), .13)); R.forEach((r, i) => { g.strokeStyle = col(i); g.lineWidth = 2 * dpr; g.setLineDash(i > 5 ? [6 * dpr, 4 * dpr] : []); V.line(g, x, r.y, A.X, A.Y); g.setLineDash([]); }); });
        cv.onpointermove = (e) => { const b = cv.getBoundingClientRect(), v = ((e.clientX - b.left) * (cv.width / b.width) - A.X(0)) / (A.X(1) - A.X(0)); if (v < 0 || v > 45) return V.tip(''); const i = V.near(x, v); V.tip(`${nf(x[i], 1)} Гц<br>` + R.map((r, k) => `${k + 1}. ${E.esc(label(D.records[k].session))}: <b>${nf(r.y[i], 1)}</b>${isFinite(r.a[i]) ? ` (${nf(r.a[i], 1)}…${nf(r.b[i], 1)})` : ''}`).join('<br>'), e.clientX, e.clientY); }; cv.onpointerleave = () => V.tip(''); }
      { const cv = $('[data-c=pr]', box), { g, w, h, dpr } = CH.fit(cv), K = D.conds, [p, z] = BANDS[S.band], P = D.records.map((r) => K.map((k) => { const v = V.row(r.rows.find((q) => q.key === k.key).mean, c); let s = 0, n = 0; f.forEach((q, i) => { if (q >= p && q < z) { s += 10 ** (v[i] / 10); n++; } }); return 10 * Math.log10(s / n); })), all = P.flat(), pad = (Math.max(...all) - Math.min(...all)) * .15 || 1; g.clearRect(0, 0, w, h); hover(cv); cv._hit = [];
        const A = V.axes(g, w, h, dpr, { x: [-.4, K.length - .6], y: [Math.min(...all) - pad, Math.max(...all) + pad], xt: [], yl: 'дБ' }); V.font(g, dpr, 11.5, 500); g.fillStyle = T.tx2; g.textAlign = 'center'; g.textBaseline = 'top'; K.forEach((k, i) => g.fillText(k.label, A.X(i), h - A.m.b + 8 * dpr, (w - A.m.l) / K.length - 6 * dpr));
        P.forEach((v, i) => { g.strokeStyle = col(i); g.lineWidth = 2 * dpr; g.setLineDash(i > 5 ? [6 * dpr, 4 * dpr] : []); g.beginPath(); v.forEach((q, j) => (j ? g.lineTo(A.X(j), A.Y(q)) : g.moveTo(A.X(j), A.Y(q)))); g.stroke(); g.setLineDash([]); v.forEach((q, j) => { dot(g, T, A.X(j), A.Y(q), 5 * dpr, col(i)); cv._hit.push([A.X(j), A.Y(q), `${i + 1}. ${E.esc(label(D.records[i].session))}<br>${E.esc(K[j].label)}: <b>${nf(q, 1)} дБ</b>`]); }); g.fillStyle = T.tx2; g.textAlign = 'left'; g.textBaseline = 'middle'; V.font(g, dpr, 10.5, 600); g.fillText(i + 1, A.X(K.length - 1) + 10 * dpr + (i % 3) * 11 * dpr, A.Y(v[v.length - 1])); }); }
    };
    $$('[data-s]', box).forEach((s) => (s.onchange = () => { S[s.dataset.s] = s.value; paint(); })); paint(); return paint;
  };
})();
