// Общий рисовальщик для полей figures и stats отчёта: наведение, масштаб, каналы и условия, таблица чисел, снимок. Вид панели — обычные .panel, .lgd, .seg.
(function () {
  const V = VZ, E = EEG, nf = V.nf, live = new Set(), ORDER = [4, 1, 0, 3, 2, 5], GREY = /^(покой|отдых|база|фон|rest|baseline)$/i, DASH = [[], [7, 4], [2, 3], [9, 3, 2, 3]];
  const tint = (F, s) => { if (F.colors) return F.colors[s.key ?? s.condition ?? s.label]; const T = V.theme(), n = s.condition ?? s.label; if (s.key === 'rest' || GREY.test(n)) return T.tx2; const c = F.conds.filter((q) => !GREY.test(q)); return T.ch[ORDER[Math.max(0, c.indexOf(n)) % 6]]; };
  const dash = (F, s) => (F.grouped ? DASH[F.channels.indexOf(s.channel) % 4] : F.conds.indexOf(s.condition ?? s.label) > 5 ? DASH[1] : []);

  // ---------- таблица чисел: окно и CSV ----------
  V.tableModal = (title, t, file) => {
    if (!t || !t.rows.length) return E.toast('Данных для таблицы ещё нет');
    const m = document.createElement('div'), back = document.activeElement; m.className = 'modal'; m.innerHTML = `<div class="modal-card img-card" role="dialog" aria-label="${E.esc(title)}"><div class="img-bar"><b>${E.esc(title)}${t.sub ? ', ' + E.esc(t.sub) : ''}</b><span><button class="btn ghost sm" data-csv>CSV</button><button class="btn sm" data-no>Закрыть</button></span></div><div class="img-scroll" tabindex="0"><table class="tb"><thead><tr>${t.head.map((h) => `<th>${E.esc(h)}</th>`).join('')}</tr></thead><tbody>${t.rows.slice(0, 2000).map((r) => `<tr>${r.map((c) => `<td>${E.esc(typeof c === 'number' ? V.nf(c, 3) : c ?? '—')}</td>`).join('')}</tr>`).join('')}</tbody></table></div></div>`;
    const close = () => { m.remove(); document.removeEventListener('keydown', esc); if (back && back.isConnected) back.focus(); }, esc = (e) => { if (e.key === 'Escape') close(); };
    document.addEventListener('keydown', esc); document.body.appendChild(m); $('.img-scroll', m).focus(); m.onclick = (e) => { if (e.target === m) close(); }; $('[data-no]', m).onclick = close;
    $('[data-csv]', m).onclick = () => { const cell = (c) => (typeof c === 'number' ? String(+c.toPrecision(6)).replace('.', ',') : `"${String(c ?? '').replace(/^[=+@\t\r-]/, "'$&").replace(/"/g, '""')}"`); V.saveBlob(new Blob(['\ufeff' + [t.head, ...t.rows].map((r) => r.map(cell).join(';')).join('\r\n')], { type: 'text/csv' }), file); };
  };

  class Figure {
    constructor(host, fig, o = {}) {
      this.F = V.fig(fig); this.o = o; this.host = host; this.off = new Set(); this.v = null; const F = this.F; live.add(this);
      host.classList.add('panel', 'fg', 'fg-' + (F.kind || 'none'));
      const xy = ['line', 'bars', 'points', 'heatmap'].includes(F.kind);
      host.innerHTML = `<div class="panel-t"><span>${E.esc(F.title)}</span><span class="mut vz-sub" title="${E.esc(F.sub)}">${E.esc(F.sub || (F.zlabel ? F.zlabel : ''))}</span><span class="vz-ctl">${F.kind === 'topo' && V.Head3 ? '<span class="seg sm" role="group"><button data-h="2" class="on" aria-pressed="true">Схема</button><button data-h="3" aria-pressed="false">Объёмно</button></span>' : ''}
          ${F.ok && xy ? '<button class="lnk" data-reset hidden>весь график</button><span class="seg sm fg-z" role="group" aria-label="Масштаб"><button data-z="1.6" aria-label="Мельче">−</button><button data-z="0.625" aria-label="Крупнее">+</button></span>' : ''}${F.ok ? '<button class="lnk" data-tab title="Те же данные таблицей">числа</button>' : ''}</span></div>
        <div class="vz-cv" tabindex="0" role="group" aria-label="${E.esc(F.title)}"><canvas></canvas><canvas class="ov"></canvas><div class="vz-note" ${F.ok ? 'hidden' : ''}>${E.esc(F.why || '')}</div></div><div class="lgd vz-lg fg-lg" hidden></div>`;
      this.box = $('.vz-cv', host); [this.cv, this.ov] = $$('canvas', this.box); if (!F.ok) return;
      if (F.grouped) F.channels.slice(1).forEach((c) => this.off.add('c:' + c));  // сразу виден один канал, остальные включаются
      $('[data-tab]', host).onclick = () => V.tableModal(F.title, V.figTable(F), `eeg-${o.file || 'figure'}.csv`);
      $$('[data-z]', host).forEach((b) => (b.onclick = () => this.zoom(+b.dataset.z)));
      $$('[data-h]', host).forEach((b) => (b.onclick = () => this.solid(b.dataset.h === '3')));
      if (xy) { $('[data-reset]', host).onclick = () => this.reset(); this.events(); } else { this.box.addEventListener('pointermove', (e) => this.hover(e)); this.box.addEventListener('pointerleave', () => V.tip('')); }
      this.legend(); this.ro = new ResizeObserver(() => this.redraw()); this.ro.observe(this.box);
    }
    vis() { return (this.F.series || []).filter((s) => !this.off.has('s:' + (s.condition ?? s.label)) && !(this.F.grouped && this.off.has('c:' + s.channel))); }
    legend() {
      const F = this.F, el = $('.fg-lg', this.host), T = V.theme(), notes = F.marks.some((m) => isFinite(m.x0)) ? F.marks.filter((m) => isFinite(m.x0) && m.label) : []; if (!F.series) return;
      const btn = (k, sw, t) => `<button class="fg-b" data-k="${E.esc(k)}" aria-pressed="${!this.off.has(k)}">${sw}${E.esc(t)}</button>`, sw = (c, d) => `<svg width="20" height="8" aria-hidden="true"><path d="M1 4H19" stroke="${c}" stroke-width="3" stroke-dasharray="${(d || []).join(' ')}"/></svg>`, box = (c) => `<i style="background:${c}"></i>`;
      const one = (n) => F.series.find((s) => (s.condition ?? s.label) === n), solo = F.conds.length < 2 && !F.grouped;
      el.innerHTML = (F.grouped ? `<span class="fg-g" role="group" aria-label="Каналы">${F.channels.map((c, i) => btn('c:' + c, sw(T.tx2, DASH[i % 4]), c)).join('')}</span>` : '') + (solo ? '' : `<span class="fg-g" role="group" aria-label="Условия">${F.conds.map((n) => btn('s:' + n, F.kind === 'line' ? sw(tint(F, one(n)), F.grouped ? [] : dash(F, one(n))) : box(tint(F, one(n))), n)).join('')}</span>`)
        + (F.series.some((s) => s.lo.some(isFinite)) ? `<span>${F.kind === 'line' ? 'полоса — 95 % интервал' : F.series.some((s) => s.pts) && F.kind === 'points' ? 'черта — среднее, серое поле — его 95 % интервал' : 'отрезок — 95 % интервал'}</span>` : '') + notes.map((m) => `<span><i style="background:var(--s3)"></i>${E.esc(m.label)}</span>`).join('');
      el.hidden = !el.innerHTML;
      $$('.fg-b', el).forEach((b) => (b.onclick = () => { const k = b.dataset.k, grp = $$('.fg-b', b.parentElement).filter((q) => !this.off.has(q.dataset.k)); if (this.off.has(k)) this.off.delete(k); else if (grp.length > 1) this.off.add(k); b.setAttribute('aria-pressed', !this.off.has(k)); this.redraw(); }));
    }
    solid(on) {
      $$('[data-h]', this.host).forEach((b) => { const y = (b.dataset.h === '3') === on; b.classList.toggle('on', y); b.setAttribute('aria-pressed', y); });
      if (this.h3) { this.h3.close(); this.h3 = null; } this.box.classList.toggle('solid', on);
      if (on) { this.h3 = new V.Head3(this.box, { values: this.F.values, unit: this.F.zlabel, fill: true }); if (!this.h3.ok) { this.h3 = null; this.solid(false); E.toast('Объёмная голова на этом компьютере недоступна, показана схема'); } }
      this.redraw();
    }

    // ---------- окно ----------
    full() { return V.figFull(this); }
    set(x) { const f = this.full().x; this.v = x && x[1] - x[0] < (f[1] - f[0]) * .999 ? x : null; $('[data-reset]', this.host).hidden = !this.v; this.box.classList.toggle('zoomed', !!this.v); this.redraw(); }
    zoom(k, at) { const f = this.full().x, v = this.v || f; this.set(V.axZoom(v, at ?? (v[0] + v[1]) / 2, k, f)); }
    reset() { this.set(null); }
    events() {
      const b = this.box, px = (e) => { const r = b.getBoundingClientRect(); return [(e.clientX - r.left) * CH.real(), (e.clientY - r.top) * CH.real()]; }, inv = (x) => { const A = this.A, [a, z] = this.vx; return a + ((x - A.X(a)) / (A.X(z) - A.X(a))) * (z - a); };
      let d = null;
      // колесо приближает только выбранный рисунок: иначе страница отчёта не прокручивалась бы
      b.addEventListener('wheel', (e) => { if (document.activeElement !== b || e.ctrlKey || !this.A) return; e.preventDefault(); this.zoom(e.deltaY > 0 ? 1.25 : .8, inv(px(e)[0])); }, { passive: false });
      b.addEventListener('pointerdown', (e) => { if (e.button || !this.A) return; b.focus({ preventScroll: true }); b.setPointerCapture(e.pointerId); const [x] = px(e); d = { x, v: this.v, sel: !this.v, moved: false }; });
      b.addEventListener('pointermove', (e) => {
        const [x] = px(e); if (!d) return this.hover(e); if (!(d.moved ||= Math.abs(x - d.x) > 5)) return;
        V.tip(''); if (d.sel) { d.at = x; this.over([d.x, x]); } else { const w = this.A.X(this.vx[1]) - this.A.X(this.vx[0]); this.v = V.axPan(d.v, ((d.x - x) / w) * (d.v[1] - d.v[0]), this.full().x); this.redraw(); }
      });
      const end = () => { if (d && d.sel && d.moved && Math.abs(d.at - d.x) > 8) { const q = [inv(d.x), inv(d.at)].sort((p, r) => p - r), f = this.full().x; this.set([Math.max(f[0], q[0]), Math.min(f[1], q[1])]); } d = null; this.over(); };
      b.addEventListener('pointerup', end); b.addEventListener('pointercancel', () => { d = null; this.over(); }); b.addEventListener('pointerleave', () => { if (!d) { V.tip(''); this.at = null; this.over(); } }); b.addEventListener('dblclick', () => this.reset());
      b.addEventListener('keydown', (e) => { const f = this.full().x, v = this.v || f, w = v[1] - v[0], go = (k) => this.set(V.axPan(v, k * w, f)), q = { '+': () => this.zoom(.7), '=': () => this.zoom(.7), '-': () => this.zoom(1.4), 0: () => this.reset(), Escape: () => this.reset(), ArrowLeft: () => go(-.2), ArrowRight: () => go(.2) }[e.key]; if (q && !e.ctrlKey && !e.altKey && !(e.key === 'Escape' && !this.v)) { e.preventDefault(); e.stopPropagation(); q(); } });
    }

    // ---------- рисование ----------
    redraw() { if (this._r) return; this._r = requestAnimationFrame(() => { this._r = 0; this.paint(); }); }
    paint() {
      if (!this.host.isConnected || !this.F.ok || !this.box.clientWidth) return; if (this.h3) return this.h3.redraw();
      const { g, w, h, dpr } = CH.fit(this.cv); g.clearRect(0, 0, w, h); V.drawFig(this, g, w, h, dpr); this.over();
    }
    over(sel) {
      const { g, w, h, dpr } = CH.fit(this.ov), T = V.theme(), A = this.A; g.clearRect(0, 0, w, h); if (!A) return;
      if (sel) { g.fillStyle = T.tx; g.globalAlpha = .1; g.fillRect(Math.max(A.m.l, Math.min(...sel)), A.m.t, Math.abs(sel[1] - sel[0]), h - A.m.t - A.m.b); g.globalAlpha = 1; return; }
      if (this.at == null || this.F.kind !== 'line') return; const x = A.X(this.at); if (x < A.m.l - 1 || x > w - A.m.r + 1) return; g.strokeStyle = T.tx3; g.lineWidth = Math.max(1, dpr); g.beginPath(); g.moveTo(x, A.m.t); g.lineTo(x, h - A.m.b); g.stroke();
      this.vis().forEach((s) => { const i = V.nearIn(s.x, this.at); if (i < 0 || !isFinite(s.y[i])) return; g.beginPath(); g.arc(A.X(s.x[i]), A.Y(s.y[i]), 4.5 * dpr, 0, 7); g.fillStyle = tint(this.F, s); g.fill(); g.strokeStyle = T.s1; g.lineWidth = 2 * dpr; g.stroke(); });
    }
    hover(e) {
      if (this.h3) return; const r = this.box.getBoundingClientRect(), t = V.figTip(this, (e.clientX - r.left) * CH.real(), (e.clientY - r.top) * CH.real()); V.tip(t, e.clientX, e.clientY); this.over();
    }
    close() { live.delete(this); if (this.ro) this.ro.disconnect(); if (this.h3) this.h3.close(); }
  }
  V.figFull = (q) => { const F = q.F; if (F.z) { const h = (a) => (a.length > 1 ? (a[a.length - 1] - a[0]) / (a.length - 1) / 2 : .5); return { x: F.xcat ? [-.5, F.x.length - .5] : [F.x[0] - h(F.x), F.x[F.x.length - 1] + h(F.x)], y: F.ycat ? [-.5, F.y.length - .5] : [F.y[0] - h(F.y), F.y[F.y.length - 1] + h(F.y)] }; } return V.figRange(F, q.vis()); };
  V.Figure = Figure;
  // Подсказка под точкой холста; у линий запоминает ближайшее значение x (q.at) для отметок на кривых
  V.figTip = (q, x, y) => {
    const F = q.F, A = q.A, nm = (s) => (F.grouped ? `${s.channel}, ${s.condition ?? s.label}` : s.label), u = F.ylabel ? ' ' + F.ylabel : ''; q.at = null;
    if (F.kind !== 'line') return (q.hit && q.hit(x, y)) || ''; if (!A || x < A.m.l || x > q.cv.width - A.m.r) return '';
    const [a, b] = q.vx, v = a + ((x - A.X(a)) / (A.X(b) - A.X(a))) * (b - a), vis = q.vis(), s0 = vis[0]; if (!s0) return ''; q.at = s0.x[V.nearIn(s0.x, v)];
    return `${F.cat ? E.esc(F.cats[q.at]) : nf(q.at, 3)}${F.cat || !F.xlabel ? '' : ' <span class="mut">' + E.esc(F.xlabel) + '</span>'}<br>` + vis.map((s) => { const i = V.nearIn(s.x, q.at); return `<i class="sw" style="background:${tint(F, s)}"></i>${E.esc(nm(s))}: <b>${nf(s.y[i])}${E.esc(u)}</b>${isFinite(s.lo[i]) ? ` (${nf(s.lo[i])}…${nf(s.hi[i])})` : ''}`; }).join('<br>');
  };
  E.on('theme', () => live.forEach((f) => { if (!f.host.isConnected) return f.close(); if (f.F.ok) { f.legend(); f.redraw(); } }));

  // подписи категорий: переносятся по словам, а если тесно — через одну
  const cats = (g, dpr, A, h, names, W) => {
    const T = V.theme(); V.font(g, dpr, 11); g.fillStyle = T.tx2; g.textAlign = 'center'; g.textBaseline = 'top';
    const two = (s) => { s = String(s); if (g.measureText(s).width <= W) return [s]; const w = s.split(' '); let a = ''; while (w.length > 1 && g.measureText(a ? a + ' ' + w[0] : w[0]).width <= W) a += (a ? ' ' : '') + w.shift(); return a ? [a, w.join(' ')] : [s]; };
    const step = Math.max(1, Math.ceil((26 * dpr) / W)); names.forEach((s, i) => { if (!(i % step) && A.X(i) >= A.m.l - 1 && A.X(i) <= g.canvas.width - A.m.r + 1) two(s).forEach((l, k) => g.fillText(l, A.X(i), h - A.m.b + (6 + 13 * k) * dpr, W * step)); });
  };
  const marks = (g, A, F, w, h, dpr) => {
    const T = V.theme(); F.marks.forEach((m) => {
      if (isFinite(m.x0)) { g.fillStyle = T.tx; g.globalAlpha = .055; g.fillRect(A.X(m.x0), A.m.t, A.X(m.x1) - A.X(m.x0), h - A.m.t - A.m.b); g.globalAlpha = 1; return; }
      g.strokeStyle = T.tx2; g.lineWidth = Math.max(1, dpr); g.setLineDash([5 * dpr, 4 * dpr]); g.beginPath(); if (m.y != null) { g.moveTo(A.m.l, A.Y(m.y)); g.lineTo(w - A.m.r, A.Y(m.y)); } else { g.moveTo(A.X(m.x), A.m.t); g.lineTo(A.X(m.x), h - A.m.b); } g.stroke(); g.setLineDash([]);
      if (m.label) { V.font(g, dpr, 10.5, 500); g.fillStyle = T.tx2; g.textBaseline = 'top'; g.textAlign = 'left'; m.y != null ? g.fillText(m.label, A.m.l + 5 * dpr, A.Y(m.y) + 3 * dpr) : g.fillText(m.label, A.X(m.x) + 5 * dpr, A.m.t + 2 * dpr); }
    });
  };
  const dot = (g, x, y, r, c, a = 1) => { const T = V.theme(); g.globalAlpha = a; g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = c; g.fill(); g.globalAlpha = 1; g.strokeStyle = T.s1; g.lineWidth = r * .32; g.stroke(); };
  const whisk = (g, x, a, b, c, dpr) => { g.strokeStyle = c; g.lineWidth = 1.6 * dpr; g.beginPath(); g.moveTo(x, a); g.lineTo(x, b); g.moveTo(x - 4 * dpr, a); g.lineTo(x + 4 * dpr, a); g.moveTo(x - 4 * dpr, b); g.lineTo(x + 4 * dpr, b); g.stroke(); };

  V.drawFig = (q, g, w, h, dpr) => {
    const F = q.F, T = V.theme(), nm = (s) => (F.grouped ? `${s.channel}, ${s.condition ?? s.label}` : s.label); q.hit = null; q.A = null;
    if (F.kind === 'topo') return topo(q, g, w, h, dpr);
    if (F.kind === 'matrix') return matrix(q, g, w, h, dpr);
    const R = q.full(); q.vx = q.v || R.x;
    if (F.z) return heat(q, g, w, h, dpr, R);
    const vis = q.vis(), long = F.cat && F.cats.some((c) => String(c).length > 12), A = (q.A = V.axes(g, w, h, dpr, { x: q.vx, y: R.y, xl: F.xlabel, yl: F.ylabel, ...(F.cat ? { xt: [] } : {}), m: { l: 58 * dpr, t: (F.ylabel && F.ylabel.length < 5 ? 24 : 16) * dpr, b: (F.cat ? (long ? 38 : 26) + (F.xlabel ? 14 : 0) : 40) * dpr, r: 16 * dpr } }));
    const cw = A.X(1) - A.X(0); if (F.cat) cats(g, dpr, A, h, F.cats, cw - 6 * dpr); A.clip(() => marks(g, A, F, w, h, dpr));
    if (F.kind === 'line') {
      if (R.y[0] < 0 && R.y[1] > 0) { g.strokeStyle = T.line2; g.lineWidth = Math.max(1, dpr); g.beginPath(); g.moveTo(A.m.l, A.Y(0)); g.lineTo(w - A.m.r, A.Y(0)); g.stroke(); }
      A.clip(() => { vis.forEach((s) => V.ribbon(g, s.x, s.lo, s.hi, A.X, A.Y, tint(F, s), .17)); vis.forEach((s) => { g.strokeStyle = tint(F, s); g.lineWidth = 2.1 * dpr; g.lineJoin = 'round'; g.setLineDash(dash(F, s).map((d) => d * dpr)); V.line(g, s.x, s.y, A.X, A.Y); g.setLineDash([]); }); });
      if (F.cat || vis.every((s) => s.x.length <= 24)) A.clip(() => vis.forEach((s) => s.x.forEach((x, i) => isFinite(s.y[i]) && dot(g, A.X(x), A.Y(s.y[i]), 4.2 * dpr, tint(F, s))))); return;
    }
    const H = [], n = vis.length, slot = F.cat ? cw * .74 / Math.max(1, n) : 0, at = (s, i) => A.X(s.x[i]) + (F.cat ? (vis.indexOf(s) - (n - 1) / 2) * slot : 0);
    if (F.kind === 'bars') {
      const step = F.cat ? slot : Math.max(2 * dpr, (A.X(1) - A.X(0)) * .7 / Math.max(1, n)), bw = Math.min(F.cat ? slot * .86 : step, 64 * dpr);
      A.clip(() => vis.forEach((s) => s.y.forEach((v, i) => { if (!isFinite(v)) return; const x = at(s, i), y = A.Y(v), y0 = A.Y(0), c = tint(F, s); g.fillStyle = c; g.globalAlpha = .88; g.beginPath(); const r = Math.min(4 * dpr, bw / 3, Math.abs(y0 - y)); g.roundRect(x - bw / 2, Math.min(y, y0), bw, Math.max(1, Math.abs(y0 - y)), v >= 0 ? [r, r, 0, 0] : [0, 0, r, r]); g.fill(); g.globalAlpha = 1;
        (s.pts && s.pts[i] ? s.pts[i] : []).forEach((p, k) => dot(g, x + ((k % 5) - 2) * bw * .1, A.Y(p), 2.8 * dpr, T.tx, .55)); if (isFinite(s.lo[i])) whisk(g, x, A.Y(s.lo[i]), A.Y(s.hi[i]), T.tx, dpr); H.push([x, Math.min(y, y0), Math.max(y, y0), bw, s, i]); })));
      g.strokeStyle = T.line2; g.lineWidth = Math.max(1, dpr); g.beginPath(); g.moveTo(A.m.l, A.Y(0)); g.lineTo(w - A.m.r, A.Y(0)); g.stroke();
      q.hit = (x, y) => { const z = H.find((b) => Math.abs(b[0] - x) <= b[3] / 2 + 2 && y > A.m.t && y < h - A.m.b); return z && `${E.esc(F.cat ? F.cats[z[5]] : nf(z[4].x[z[5]]))}<br>${E.esc(nm(z[4]))}: <b>${nf(z[4].y[z[5]])} ${E.esc(F.ylabel)}</b>${isFinite(z[4].lo[z[5]]) ? ` (${nf(z[4].lo[z[5]])}…${nf(z[4].hi[z[5]])})` : ''}`; }; return;
    }
    // точки: каждое задание отдельно; у категорий ещё среднее и его интервал
    const r = 4.4 * dpr;
    A.clip(() => vis.forEach((s) => { const c = tint(F, s);
      if (s.pts) s.pts.forEach((v, i) => { const x = at(s, i), dx = V.spread(v.map((p) => A.Y(p)), 1.9 * r), lim = slot * .42; if (isFinite(s.lo[i])) { g.fillStyle = T.tx; g.globalAlpha = .08; g.beginPath(); g.roundRect(x - lim, A.Y(s.hi[i]), 2 * lim, A.Y(s.lo[i]) - A.Y(s.hi[i]), 4 * dpr); g.fill(); g.globalAlpha = 1; } v.forEach((p, k) => { const X = x + Math.max(-lim, Math.min(lim, dx[k])); dot(g, X, A.Y(p), r, c, .85); H.push([X, A.Y(p), s, i, p]); }); if (isFinite(s.y[i])) { g.strokeStyle = T.tx; g.lineWidth = 2.2 * dpr; g.beginPath(); g.moveTo(x - lim, A.Y(s.y[i])); g.lineTo(x + lim, A.Y(s.y[i])); g.stroke(); H.push([x, A.Y(s.y[i]), s, i, null]); } });
      else s.y.forEach((v, i) => { if (!isFinite(v)) return; const X = at(s, i); if (isFinite(s.lo[i])) whisk(g, X, A.Y(s.lo[i]), A.Y(s.hi[i]), c, dpr); dot(g, X, A.Y(v), r * 1.1, c, .9); H.push([X, A.Y(v), s, i, v]); }); }));
    q.hit = (x, y) => { let b = null, d = (22 * dpr) ** 2; H.forEach((p) => { const e = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (e < d) { d = e; b = p; } }); if (!b) return ''; const [, , s, i, v] = b, cat = F.cat ? E.esc(F.cats[i]) : `${E.esc(F.xlabel || 'номер')}: ${nf(s.x[i])}`; return v == null ? `${cat}<br>среднее <b>${nf(s.y[i])} ${E.esc(F.ylabel)}</b>${isFinite(s.lo[i]) ? ` (${nf(s.lo[i])}…${nf(s.hi[i])})` : ''}, точек ${s.pts[i].length}` : `${cat}<br>${E.esc(nm(s))}: <b>${nf(v)} ${E.esc(F.ylabel)}</b>`; };
  };

  function heat(q, g, w, h, dpr, R) {
    const F = q.F, T = V.theme(), lut = F.div ? V.divLut() : T.lut, ny = F.y.length, nx = F.x.length, A = (q.A = V.axes(g, w, h, dpr, { x: q.vx, y: R.y, xl: F.xlabel, yl: F.ylabel, ...(F.xcat ? { xt: [] } : {}), ...(F.ycat ? { yt: [] } : {}), m: { l: 58 * dpr, r: 72 * dpr, t: 24 * dpr, b: 40 * dpr } }));
    if (F._t !== T) { F._t = T; F._im = V.image(Float32Array.from(F.z.flat()), ny, nx, F.lim[0], F.lim[1], lut, F.sig ? (i) => (F.sig[Math.floor(i / nx)][i % nx] ? 255 : 80) : null); }
    A.clip(() => { g.imageSmoothingEnabled = !F.sig && !F.xcat && !F.ycat; g.imageSmoothingQuality = 'high'; g.drawImage(F._im, A.X(R.x[0]), A.Y(R.y[1]), A.X(R.x[1]) - A.X(R.x[0]), A.Y(R.y[0]) - A.Y(R.y[1])); marks(g, A, F, w, h, dpr); });
    if (F.xcat) cats(g, dpr, A, h, F.x, A.X(1) - A.X(0) - 4 * dpr); if (F.ycat) { V.font(g, dpr, 11); g.fillStyle = T.tx2; g.textAlign = 'right'; g.textBaseline = 'middle'; F.y.forEach((s, i) => g.fillText(s, A.m.l - 6 * dpr, A.Y(i), A.m.l - 8 * dpr)); }
    const [lo, hi] = F.lim; V.scaleBar(g, dpr, w - 60 * dpr, A.m.t, h - A.m.t - A.m.b, lut, [[1, nf(hi, Math.abs(hi) < 10 ? 1 : 0) + ' ' + F.zlabel], ...(F.div ? [[.5, '0']] : []), [0, nf(lo, Math.abs(lo) < 10 ? 1 : 0)]]);
    q.hit = (x, y) => { if (x < A.m.l || x > w - A.m.r || y < A.m.t || y > h - A.m.b) return ''; const fx = q.vx[0] + ((x - A.m.l) / (w - A.m.l - A.m.r)) * (q.vx[1] - q.vx[0]), fy = R.y[1] - ((y - A.m.t) / (h - A.m.t - A.m.b)) * (R.y[1] - R.y[0]), i = F.xcat ? Math.round(fx) : V.nearIn(F.x, fx), j = F.ycat ? Math.round(fy) : V.nearIn(F.y, fy), v = (F.z[j] || [])[i]; return `${E.esc(F.xcat ? F.x[i] : nf(F.x[i]))} <span class="mut">${E.esc(F.xlabel)}</span>, ${E.esc(F.ycat ? F.y[j] : nf(F.y[j]))} <span class="mut">${E.esc(F.ylabel)}</span><br><b>${nf(v)} ${E.esc(F.zlabel)}</b>${F.sig && !F.sig[j][i] ? '<br>ненадёжно' : ''}`; };
  }
  function matrix(q, g, w, h, dpr) {
    const F = q.F, T = V.theme(), lut = F.div ? V.divLut() : T.lut, nx = F.x.length, ny = F.y.length; V.font(g, dpr, 11);
    const L = Math.min(w * .3, Math.max(...F.y.map((s) => g.measureText(s).width)) + 14 * dpr), top = 26 * dpr, r = 66 * dpr, c = Math.min((w - L - r) / nx, (h - top - 10 * dpr) / ny), x0 = L + (w - L - r - c * nx) / 2, y0 = top + (h - top - 10 * dpr - c * ny) / 2, [lo, hi] = F.lim, U = (v) => (v - lo) / (hi - lo || 1);
    g.fillStyle = T.tx2; g.textAlign = 'center'; g.textBaseline = 'bottom'; const st = Math.max(1, Math.ceil((22 * dpr) / c)); F.x.forEach((s, i) => i % st || g.fillText(s, x0 + c * (i + .5), y0 - 6 * dpr, c * st)); g.textAlign = 'right'; g.textBaseline = 'middle'; F.y.forEach((s, j) => j % st || g.fillText(s, x0 - 8 * dpr, y0 + c * (j + .5), L));
    F.z.forEach((row, j) => row.forEach((v, i) => { const x = x0 + c * i, y = y0 + c * j, k = Math.max(1, dpr); if (!isFinite(v)) { g.fillStyle = T.s2; g.fillRect(x + k, y + k, c - 2 * k, c - 2 * k); return; } g.fillStyle = V.color(lut, U(v)); g.beginPath(); g.roundRect(x + k, y + k, c - 2 * k, c - 2 * k, 3 * dpr); g.fill(); if (c > 34 * dpr) { V.font(g, dpr, 11.5, 600); g.fillStyle = V.ink(lut, U(v)); g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(nf(v, Math.abs(v) < 10 ? 2 : 0), x + c / 2, y + c / 2); } }));
    V.scaleBar(g, dpr, x0 + c * nx + 16 * dpr, y0, c * ny, lut, [[1, nf(hi, 2) + ' ' + F.zlabel], ...(F.div ? [[.5, '0']] : []), [0, nf(lo, 2)]]);
    q.hit = (x, y) => { const i = Math.floor((x - x0) / c), j = Math.floor((y - y0) / c), v = (F.z[j] || [])[i]; return v === undefined ? '' : `${E.esc(F.y[j])} и ${E.esc(F.x[i])}: <b>${isFinite(v) ? nf(v, 3) : 'не считается'}</b> ${E.esc(F.zlabel)}`; };
  }
  function topo(q, g, w, h, dpr) {
    const F = q.F, T = V.theme(), P = (n) => (E.posXY || {})[n], ks = Object.keys(F.values).filter(P), v = ks.map((k) => F.values[k]).filter(isFinite); if (!E.posXY) { E.findProtocol().then(() => q.redraw()); return; }
    const top = F.div ? Math.max(...v.map(Math.abs)) || 1 : Math.max(...v), lo = F.div ? -top : Math.min(...v), hi = Math.max(top, lo + 1e-9), U = (z) => (F.div ? (z - lo) / (hi - lo) : .12 + .76 * ((z - lo) / (hi - lo || 1))), lut = F.div ? V.divLut() : T.lut, R = Math.min(w * .4, h * .42), cx = w / 2 - 16 * dpr, cy = h / 2 + R * .05, r = Math.min(20 * dpr, R * .16);
    V.headShape(g, cx, cy, R, dpr); const at = ks.map((k) => [cx + P(k)[0] * R, cy - P(k)[1] * R]);
    ks.forEach((k, i) => { const [x, y] = at[i], z = F.values[k]; g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = isFinite(z) ? V.color(lut, U(z)) : T.s2; g.fill(); g.strokeStyle = T.line2; g.lineWidth = 1.2 * dpr; g.stroke(); V.font(g, dpr, 11, 600); g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = isFinite(z) ? V.ink(lut, U(z)) : T.tx2; g.fillText(nf(z, Math.abs(z) < 10 ? 1 : 0), x, y); g.fillStyle = T.tx; g.fillText(k, x, y + r + 9 * dpr); });
    V.scaleBar(g, dpr, w - 58 * dpr, h * .2, h * .6, lut, [[F.div ? 1 : .88, nf(hi, 1) + ' ' + F.zlabel], ...(F.div ? [[.5, '0']] : []), [F.div ? 0 : .12, nf(lo, 1)]]);
    q.hit = (x, y) => { const i = at.findIndex(([a, b]) => (a - x) ** 2 + (b - y) ** 2 < (r * 1.4) ** 2); return i < 0 ? '' : `${E.esc(ks[i])}: <b>${nf(F.values[ks[i]])} ${E.esc(F.zlabel)}</b>`; };
  }

  // ---------- таблица показателей ----------
  // Отрезок интервала в шкале своей строки: у строк разные единицы, поэтому между собой длины не сравниваются
  const strip = (s) => { const [a, b] = s.ci || []; if (a == null || b == null) return ''; const v = s.value, lo = Math.min(a, 0, v), hi = Math.max(b, 0, v), far = Math.min(a, v) > 0 ? Math.min(a, v) / hi > .6 : Math.max(b, v) < 0 && Math.max(b, v) / lo > .6, L = far ? Math.min(a, v) - (b - a) * .4 : lo, H = far ? Math.max(b, v) + (b - a) * .4 : hi, X = (q) => (6 + 108 * (q - L) / (H - L || 1)).toFixed(1);
    return `<svg class="fg-ci" viewBox="0 0 120 18" aria-hidden="true">${far ? '' : `<path d="M${X(0)} 2V16" class="z"/>`}<path d="M${X(a)} 9H${X(b)}M${X(a)} 5V13M${X(b)} 5V13"/><circle cx="${X(v)}" cy="9" r="4"/></svg>`; };
  V.statsPanel = (stats) => {
    const l = (stats || []).filter((s) => s && s.value != null); if (!l.length) return '';
    const has = (k) => l.some((s) => s[k] != null), u = (s) => (s.unit ? ' ' + E.esc(s.unit) : '');
    return `<div class="panel auto fg-st"><div class="panel-t"><span>Показатели и неопределённость</span></div><div class="lab-scroll"><table class="tb"><thead><tr><th>Показатель</th><th class="n">Значение</th>${has('ci') ? '<th class="n">95 % интервал</th><th></th>' : ''}${has('effect') ? '<th class="n">Размер эффекта</th>' : ''}${has('p') ? '<th class="n">p</th>' : ''}${has('n') ? '<th class="n">n</th>' : ''}</tr></thead><tbody>${l.map((s) => `<tr><td><b>${E.esc(s.label || s.id)}</b>${s.test ? `<small>${E.esc(s.test)}</small>` : ''}</td><td class="n"><b>${nf(s.value)}</b>${u(s)}</td>${has('ci') ? `<td class="n">${s.ci ? `${nf(s.ci[0])} … ${nf(s.ci[1])}` : '—'}</td><td>${strip(s)}</td>` : ''}${has('effect') ? `<td class="n">${s.effect && s.effect.value != null ? `${E.esc(s.effect.name)} = ${nf(s.effect.value)}` : '—'}</td>` : ''}${has('p') ? `<td class="n">${V.pText(s.p)}</td>` : ''}${has('n') ? `<td class="n">${s.n ?? '—'}</td>` : ''}</tr>`).join('')}</tbody></table></div></div>`;
  };
  // Все рисунки отчёта в свой блок; прежние рисунки этого блока закрываются
  V.figures = (host, r) => { live.forEach((f) => { if (!f.host.isConnected || host.contains(f.host)) f.close(); }); host.innerHTML = V.statsPanel(r.stats) + (r.figures || []).map(() => '<section></section>').join(''); return $$(':scope > section', host).map((el, i) => new Figure(el, r.figures[i], { file: `${r.session || 'figure'}-${i + 1}` })); };
})();
