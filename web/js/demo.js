// Демонстрация: отдельный участник с синтетическими записями (demo_mode.py). Полоса сверху один раз называет источник данных, поэтому повторные пометки внутри экранов скрыты (viz.css).
(function () {
  const E = EEG, D = (E.demo = {});
  E.NOTICE = 'EEG Studio — исследовательский инструмент. Он не предназначен для медицинской диагностики и лечения.';  // единственное общее предупреждение: первый запуск и «О студии»
  let poll = null;
  D.on = () => !!(E.state && E.state.profile && E.state.profile.demo);
  // Плитки ведут к подготовленным записям: они датированы раньше создания демонстрации. Опыты, проведённые внутри неё, остаются в «Результатах»
  D.showcase = (rs, m, made) => rs.find((r) => r.protocol === m && !(r.started > made)) || {};
  const card = () => $('#confirmCard'), hide = () => { clearInterval(poll); poll = null; $('#confirmModal').classList.add('hidden'); };

  D.open = E.guard(async () => {
    const s = await E.api('/api/demo/start', {}); if (s.app) return entered(s.app);
    card().innerHTML = `<h3>Готовлю демонстрацию</h3><p class="demo-txt">Записи, отчёты, модель, лампа и нейрофидбэк на синтетических данных. Личные участники и плата не затрагиваются.</p>
      <div class="demo-pr"><div class="track"><i></i></div><div class="mut"><span id="demoTxt"></span><b id="demoPct"></b></div></div>
      <div class="mc-actions"><button class="btn ghost" id="cNo">Отмена</button></div>`;
    $('#confirmModal').classList.remove('hidden');
    $('#cNo').onclick = E.guard(async () => { hide(); await E.api('/api/demo/cancel', {}); });
    const tick = async () => {
      let s; try { s = await E.api('/api/demo'); } catch (e) { return; }  // сервер занят: следующий опрос
      if (!poll) return;
      if (s.state === 'making') { $('.demo-pr i').style.width = 100 * s.share + '%'; $('#demoTxt').textContent = s.text; $('#demoPct').textContent = Math.round(100 * s.share) + ' %'; return; }
      hide();
      if (s.state === 'ready') return E.guard(async () => entered((await E.api('/api/demo/start', {})).app))();
      if (s.error) E.toast(s.error);
    };
    clearInterval(poll); poll = setInterval(tick, 700); tick();
  });
  const entered = (st) => { E.applyState(st); E.emit('profile', { state: st }); E.show('home'); };

  D.leave = E.guard(async (remove) => {
    if (remove) {
      card().innerHTML = '<h3>Удалить демонстрацию?</h3><p class="demo-txt">Будут стёрты только её синтетические записи, отчёты и модели. Подготовить её заново можно в любой момент.</p><div class="mc-actions"><button class="btn ghost" id="cNo">Отмена</button><button class="btn" id="cYes">Удалить</button></div>';
      $('#confirmModal').classList.remove('hidden');
      const ok = await new Promise((r) => { $('#cNo').onclick = () => r(false); $('#cYes').onclick = () => r(true); }); hide(); if (!ok) return;
    }
    entered((await E.api('/api/demo/exit', { remove })).app);
  });
  $$('#demoBar [data-demo]').forEach((b) => (b.onclick = () => D.leave(b.dataset.demo === 'remove')));

  // ---------- обзор: что можно посмотреть и попробовать ----------
  const line = (f, c = '--c0', w = 2) => { let d = ''; for (let x = 0; x <= 320; x += 2) d += `${x ? 'L' : 'M'}${x} ${f(x).toFixed(1)}`; return `<path d="${d}" fill="none" stroke="var(${c})" stroke-width="${w}" stroke-linejoin="round"/>`; };
  const g = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2), svg = (b) => `<svg viewBox="0 0 320 130" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${b}</svg>`;
  const mix = (c, p) => `color-mix(in srgb, var(${c}) ${p}%, transparent)`;
  const ART = {
    report: () => svg(line((x) => 104 - 16 * g(x, 40, 60) - 12 * g(x, 150, 16), '--tx3', 1.6) + line((x) => 104 - 18 * g(x, 40, 60) - 66 * g(x, 150, 15) - 9 * g(x, 230, 18))),
    sound: () => svg('<path d="M20 78H300" stroke="var(--line-2)"/>' + line((x) => 78 + 8 * g(x, 78, 9) - 7 * g(x, 108, 12), '--tx3', 1.6) + line((x) => 78 + 13 * g(x, 78, 9) - 10 * g(x, 108, 12) - 48 * g(x, 178, 24), '--c1')),
    replay: () => svg([0, 1, 2, 3].map((k) => line((x) => 26 + k * 27 + (4 + 6 * g(x, 190, 50)) * Math.sin(x * (0.24 + 0.05 * k) + k) + 3 * Math.sin(x * 0.07 + 2 * k), '--c' + k, 1.5)).join('')),
    run: () => svg([0, 1, 2, 3, 4, 5].map((i) => `<rect x="${28 + i * 45}" y="${i % 2 ? 34 : 70}" width="37" height="${i % 2 ? 60 : 24}" rx="5" fill="${i === 3 ? 'var(--c0)' : mix('--c0', i % 2 ? 42 : 20)}"/>`).join('') + '<path d="M181.5 20V106" stroke="var(--tx)" stroke-width="1.6"/>'),
    lamp: () => `<div class="demo-lamp">${E.lamp.bulb(true)}</div>`,
    neuro: () => svg('<path d="M20 66H300" stroke="var(--tx3)" stroke-dasharray="4 5"/>' + line((x) => 92 - 52 / (1 + Math.exp(-(x - 150) / 28)) + 9 * Math.sin(x * 0.09) + 4 * Math.sin(x * 0.21), '--c2')),
    map: () => svg(Array.from({ length: 64 }, (_, i) => { const c = i % 16, r = i >> 4, v = g(c, 10, 2.6) * g(r, 1.6, 0.9); return `<rect x="${24 + c * 17.2}" y="${20 + r * 23}" width="15.5" height="21" rx="2.5" fill="${mix('--c0', 9 + 88 * v)}"/>`; }).join('')),
    person: () => svg('<path d="M20 104H300" stroke="var(--line-2)"/>' + [58, 72, 63, 82, 96].map((v, i) => `${i ? `<path d="M${50 + (i - 1) * 55} ${118 - [58, 72, 63, 82, 96][i - 1]}L${50 + i * 55} ${118 - v}" stroke="var(--c0)" stroke-width="2"/>` : ''}<circle cx="${50 + i * 55}" cy="${118 - v}" r="4.5" fill="var(--c0)"/>`).join('')),
  };
  const replay = async (sid) => { E.applyState(await E.api('/api/source', { kind: 'replay', session_id: sid })); E.show('signal'); };
  D.home = E.guard(async () => {
    const pid = E.state.profile.id; if ($('#hmBody').dataset.demo === pid && $('.demo-tour')) return;
    const rs = (await E.api('/api/history')).results, by = (m) => D.showcase(rs, m, E.state.profile.created); if (E.view !== 'home' || !D.on()) return;
    const hand = by('mi_lr').session, T = [
      ['report', 'Отчёт об опыте', 'Альфа-ритм при закрытых глазах: вывод, графики, статистика', () => E.openResult(by('alpha_eyes').session)],
      ['sound', 'Ответ мозга на звук', 'Волна на редкий тон среди частых', () => E.openResult(by('aep').session)],
      ['map', 'Исследователь', 'Спектрограмма, объёмная голова, связь каналов', () => E.openExplorer(hand)],
      ['replay', 'Проиграть запись', 'Сохранённый сигнал идёт как живой', () => replay(hand)],
      ['run', 'Провести опыт', 'Симулятор вместо платы, отчёт в конце', async () => E.openWizard(await E.findProtocol('alpha_eyes'), { sim: true })],
      ['lamp', 'Лампа воображения', 'Обученная модель и её честная проверка', () => E.openResult(by('mi_lamp').session)],
      ['neuro', 'Нейрофидбэк', 'Обратная связь и проверка, работает ли она', () => E.show('neuro')],
      ['person', 'Карточка участника', 'Показатели и их история по всем опытам', () => E.show('people')],
    ].filter(([k]) => k !== 'sound' || by('aep').session);
    $('#hmChips').innerHTML = ''; $('#hmBody').dataset.demo = pid;
    $('#hmBody').innerHTML = `<h2 class="demo-h">Посмотрите студию в работе</h2><div class="demo-tour">${T.map(([k, t, s], i) => `<button class="tile" data-i="${i}"><div class="art">${ART[k]()}</div><div class="meta"><div class="t">${t}</div><div class="s">${s}</div></div></button>`).join('')}</div>`;
    $$('.demo-tour [data-i]').forEach((b) => (b.onclick = E.guard(T[b.dataset.i][3])));
  });
  E.on('state', () => { const on = D.on(); document.body.classList.toggle('demo', on); $('#demoBar').classList.toggle('hidden', !on); if (!on) delete $('#hmBody').dataset.demo; });
})();
