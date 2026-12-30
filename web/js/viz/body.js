// Живые пульс, сила мышцы и движения глаз на экране «Сигнал» (сообщение body, расчёт — body_live.py, пояснения — docs/BODY_METHODS.md).
// Доли мозговых ритмов для таких каналов смысла не имеют, поэтому панель встаёт на место «Диапазонов» и уходит сама, когда сообщения кончаются.
(function () {
  const E = EEG, B = (E.body = {}), SPAN = { ecg: 60, eog: 20 };
  const T = { ecg: 'Пульс', emg: 'Сила сигнала мышцы', eog: 'Движения глаз' };
  const nf = (v, d = 0) => CH.num(v, d), unit = () => { const u = ((E.state || {}).source || {}).unit || ''; return /АЦП/.test(u) ? 'АЦП' : /мкВ/.test(u) ? 'мкВ' : ''; };
  let m = null, at = 0, hist = [], beat = 0;

  // точки графика: у сердца по одной на удар, у глаз по одной на сообщение; у мышцы ход присылает сервер
  B.push = (h, q, t, last) => {
    if (q.kind === 'ecg') { const b = t - q.ago_s; if (b - last > 0.3) { h.push([b, q.rr_ms]); last = b; } } else if (q.kind === 'eog') h.push([t, q.now]);
    while (h.length && t - h[0][0] > SPAN[q.kind]) h.shift();
    return last;
  };
  // {число, единица, пояснения} — словами, без оценок: нормы и диагнозы здесь не считаются
  B.text = (q, u) => (q.kind === 'ecg' ? { n: nf(q.bpm), u: 'уд/мин', s: [`последний интервал ${nf(q.rr_ms)} мс`, `пригодных ударов ${nf(100 * q.good)} %`] }
    : q.kind === 'emg' ? { n: nf(q.level, q.level < 10 ? 1 : 0), u, s: [`за 10 с от ${nf(q.low, q.low < 10 ? 1 : 0)} до ${nf(q.top, q.top < 10 ? 1 : 0)}`, `медианная частота ${nf(q.mdf)} Гц`] }
      : { n: nf(q.moves), u: `за ${nf(q.span_s)} с`, s: ['движений и морганий', `наибольшее отклонение ${nf(q.top)} ${u}`] });

  function chart() {
    const cv = $('#blCv'); if (!cv || !m || !m.ok || !cv.offsetParent) return;
    const t = at / 1000, c = E.chColor(m.channel), s = (v) => nf(v) + ' с'; let x, y, o;
    if (m.kind === 'emg') { y = m.env; x = y.map((_, i) => (i - y.length + 1) / 10); o = { xmin: -5, ymin: 0, ymax: Math.max(m.top, ...y, 1e-6) * 1.08 }; }
    else {
      x = hist.map((p) => p[0] - t); y = hist.map((p) => p[1]); o = { xmin: -SPAN[m.kind] };
      if (m.kind === 'eog') { const k = Math.max(m.top, ...y.map(Math.abs), 1e-6) * 1.08; Object.assign(o, { ymin: -k, ymax: k }); }
      else { const a = Math.min(...y), b = Math.max(...y), mid = (a + b) / 2, k = Math.max(100, (b - a) * .6); Object.assign(o, { ymin: mid - k, ymax: mid + k }); }
    }
    if (x.length) CH.lines(cv, [{ x, y, color: c, width: 1.8, dots: m.kind === 'ecg' && y.length < 40 }], { xmax: 0, xticks: 4, yticks: 3, xfmt: s, ...o });
  }
  function draw() {
    const box = $('#bodyLive'); if (!m) return;
    const ok = m.ok && m.live !== false, k = m.kind + ok;
    if (box.dataset.k !== k) { box.dataset.k = k; box.innerHTML = ok ? '<div class="bl-n"><div><b id="blN"></b><span id="blU"></span></div><p id="blS"></p></div><div class="bl-c"><span class="mut" id="blT"></span><canvas id="blCv" role="img"></canvas></div>' : '<div class="empty" id="blWhy"></div>'; }
    $('#blHead').textContent = T[m.kind]; $('#blCh').textContent = E.positions[m.channel] || 'K' + (m.channel + 1);
    if (!ok) { const w = m.live === false ? 'нет сигнала' : m.why || ''; $('#blWhy').textContent = w.charAt(0).toUpperCase() + w.slice(1); return; }
    const q = B.text(m, unit()); $('#blN').textContent = q.n; $('#blU').textContent = q.u; $('#blS').innerHTML = q.s.map((v) => `<span>${E.esc(v)}</span>`).join('');
    const name = { ecg: 'интервалы между ударами, мс', emg: `сила сигнала, ${unit()}`, eog: `отклонение взгляда, ${unit()}` }[m.kind]; $('#blT').textContent = name; $('#blCv').setAttribute('aria-label', name); chart();
  }
  const show = (on) => { $('#bodyPanel').classList.toggle('hidden', !on); $('#bandPanel').classList.toggle('hidden', on); if (!on) window.dispatchEvent(new Event('resize')); };
  const clear = () => { if (!m) return; m = null; hist = []; beat = 0; show(false); };
  E.on('body', (q) => {
    const first = !m; if (m && (m.kind !== q.kind || m.channel !== q.channel)) { hist = []; beat = 0; }
    m = q; at = performance.now(); if (q.ok) beat = B.push(hist, q, at / 1000, beat);
    if (first) show(true); if (E.view === 'signal') draw();
  });
  setInterval(() => { if (m && performance.now() - at > 2500) clear(); }, 500);
  ['source', 'profile'].forEach((t) => E.on(t, clear));
  E.on('theme', () => E.view === 'signal' && draw()); window.addEventListener('resize', () => E.view === 'signal' && chart());
})();
