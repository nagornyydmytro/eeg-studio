// Главная: кто выбран, что с платой, последний результат и одно следующее действие. Всё берётся из состояния сервера, ничего не придумывается.
(function () {
  const E = EEG;
  const H = (E.home = {});
  const STEPS = ['Участник', 'Согласие', 'Плата', 'Опыт'];
  const GOALS = [['alpha_eyes', 'Посмотреть мозг'], ['emg_grip', 'Мышцы'], ['ecg_rest', 'Сердце'], ['eog_h', 'Глаза'], ['mi_lamp', 'Лампа воображения']];

  // Незаконченный опыт с лампой: этапы начаты, но управление лампой ещё не пройдено
  H.lampOpen = (l) => !!l && l.history.length > 0 && !l.history.some((x) => x.stage === 'control' && x.complete);
  // Опыт, который логично провести сейчас: начатая лампа, затем совет последнего отчёта (advice.py), иначе первый простой опыт
  H.experiment = (c) => {
    if (H.lampOpen(c.lamp)) return { id: 'lamp', step: 3, short: 'лампа', title: `${c.lamp.name || 'Лампа воображения'}: ${c.lamp.title.toLowerCase()}`, text: c.lamp.why || 'Опыт начат. Следующий этап проходит с тем же подключением.', button: 'Продолжить' };
    if (c.advice) return { id: 'advice', step: 3, short: c.advice.title, title: c.advice.title, text: c.advice.text, button: c.advice.button === c.advice.title ? 'Подготовить' : c.advice.button };
    return { id: 'first', step: 3, short: 'альфа-ритм', title: 'Начните с альфа-ритма', text: 'Самый простой опыт: вы сидите то с открытыми, то с закрытыми глазами. Хватает трёх электродов.', button: 'Подготовить' };
  };
  // c: {running, recording, person: {named, consent}, others, board, boardError, lamp, advice}
  H.next = (c) => {
    if (c.running) return { id: 'resume', step: 3, title: 'Идёт опыт', text: 'Запись продолжается. Вернитесь на экран опыта, чтобы видеть задания.', button: 'Вернуться к опыту' };
    if (c.recording) return { id: 'recording', step: 3, title: 'Идёт запись', text: 'Остановить её можно на экране «Сигнал».', button: 'Открыть сигнал' };
    if (!c.person.named) return c.others ? { id: 'choose', step: 0, title: 'Выберите участника', text: 'Записи и отчёты каждого человека хранятся отдельно.', button: 'Выбрать' }
      : { id: 'create', step: 0, title: 'Создайте участника', text: 'Записи и отчёты каждого человека хранятся отдельно и только на этом компьютере.', button: 'Создать участника' };
    if (!c.person.consent) return { id: 'consent', step: 1, title: 'Нужно согласие на запись', text: 'Участник читает пять коротких пунктов и подтверждает их. Отозвать согласие можно в любой момент.', button: 'Прочитать и подтвердить' };
    const exp = H.experiment(c); if (c.board === 'board') return exp;
    const lost = c.board === 'lost';
    return { id: 'connect', step: 2, title: lost ? 'Плата не отвечает' : 'Подключите плату', text: c.boardError || (lost ? 'Студия сама пробует подключиться снова. Проверьте, что плата включена и лежит рядом.' : 'Включите плату. Она должна работать от своего аккумулятора, кабель USB отсоединён.'), error: !!c.boardError, button: lost ? 'Подключить снова' : 'Подключить плату', also: exp };
  };

  let D = null, sig = '', seq = 0;
  const context = () => {
    const s = E.state, p = s.profile || {}, live = (s.profiles || []).filter((x) => !x.archived && x.id !== p.id), e = s.experiment, consent = !!(p.consent && p.consent.given), last = D && D.last;
    return { running: !!(e && !e.finished && !e.aborted), recording: !!s.recording, person: { named: p.name !== 'По умолчанию' || consent || !!last, consent }, others: live.length, board: E.boardState(s).id, boardError: E.board.error, lamp: D && D.lamp, advice: D && D.advice };
  };
  const goExp = async (id) => {
    if (id === 'lamp') return E.openWizard(await E.findProtocol(D.lamp.protocol), { repeat: true, montage: D.lamp.montage });
    if (id === 'first') return E.openProtocol('alpha_eyes');
    const n = D.advice; if (!n.same) return E.openProtocol(n.protocol, n.montage);
    E.openWizard(await E.findProtocol(n.protocol), { repeat: !n.check && n.montage === D.last.montage, montage: n.montage });
  };
  const RUN = { resume: () => E.resumeRun(), recording: () => E.show('signal'), create: () => E.addPerson(), choose: () => E.show('people'), consent: () => E.show('people'), connect: () => E.connectBoard() };

  const load = E.guard(async () => {
    const my = ++seq, pid = (E.state.profile || {}).id; if (!D || D.pid !== pid) { D = null; $('#hmBody').innerHTML = '<div class="empty">Смотрю, что уже сделано…</div>'; }
    try {
      const [g, all] = await Promise.all([E.guides(), E.findProtocol()]), busy = E.state.recording, d = { pid, guides: g.guides, last: null, lamp: null, advice: null };
      if (!busy) {  // во время записи отчёты не считаем
        const h = await E.api('/api/history'); d.last = h.results[0] || null;
        const staged = new Map(all.filter((p) => p.staged).map((p) => [p.id, p.title])), lamp = h.results.find((r) => staged.has(r.protocol));  // последняя начатая лампа, с любой парой команд
        if (lamp) d.lamp = await E.api(`/api/mi/state?protocol=${encodeURIComponent(lamp.protocol)}&montage=${encodeURIComponent(lamp.montage || '')}`).then((l) => ({ ...l, name: staged.get(lamp.protocol) })).catch(() => null);
        if (d.last) d.advice = await E.api('/api/results/' + d.last.session).then((r) => r.next).catch(() => null);
      } else if (D) Object.assign(d, { last: D.last, lamp: D.lamp, advice: D.advice });
      if (my !== seq) return; D = d; sig = ''; paint();
    } catch (e) {
      if (my !== seq || E.view !== 'home') return;
      $('#hmBody').innerHTML = E.empty('replay', 'Не удалось загрузить главную', E.esc(e.message)) ; $('#hmBody .empty').insertAdjacentHTML('beforeend', '<button class="btn sm" id="hmRetry">Повторить</button>'); $('#hmRetry').onclick = load;
    }
  });

  function paint() {
    if (E.view !== 'home' || !D || !E.state) return;
    if (E.demo.on()) return E.demo.home();
    const c = context(), n = H.next(c), st = E.boardState(E.state), p = E.state.profile || {}, s = JSON.stringify([n, st, p.name, E.board.busy, E.state.battery, D.last && D.last.session, E.adv]);
    if (s === sig) return; sig = s;
    const focus = document.activeElement && document.activeElement.id, wait = n.id === 'connect' && E.board.busy, l = D.last;
    $('#hmChips').innerHTML = `${c.person.named ? '' : '<div class="seg" id="hmLang"></div>'}<button class="chip" id="hmWho" title="Участники">${icon('people')}<span>${c.person.named ? E.who(p.name) : 'Участник не выбран'}</span></button>
      <button class="chip" id="hmDev" title="Оборудование"><span class="chip-dot ${st.dot}"></span><span>${st.title}${E.state.battery != null ? ` · ${E.state.battery} %` : ''}</span></button>`;
    if ($('#hmLang')) E.languagePick($('#hmLang'));  // первый запуск: язык на виду, потом он в настройках
    $('#hmWho').onclick = () => E.show('people'); $('#hmDev').onclick = () => E.show('hardware');
    $('#hmBody').innerHTML = `${localStorage.getItem('eeg-notice') ? '' : `<div class="rep-next" id="hmNote"><span>${E.NOTICE}</span><button class="btn ghost sm" id="hmOk">Понятно</button></div>`}<div class="hm-top"><div class="panel hm-next"><div class="wz-steps">${STEPS.map((t, i) => `<span class="${i === n.step ? 'on' : i < n.step ? 'done' : ''}"><i>${i < n.step ? icon('check') : i + 1}</i>${t}</span>`).join('')}</div>
          <h2>${E.esc(n.title)}</h2><p class="${n.error ? 'err' : ''}">${E.esc(wait ? 'Ищу плату по Bluetooth. Обычно это занимает до 15 секунд.' : n.text)}</p>
          <div class="hm-act"><button class="btn big" id="hmGo" ${wait ? 'disabled' : ''}>${wait ? 'Ищу плату…' : E.esc(n.button)}</button>${n.also ? `<button class="btn ghost" id="hmAlso" title="${E.esc(n.also.text)}">Подготовиться: ${E.esc(n.also.short)}</button>` : ''}${l ? '' : `<button class="btn ghost" id="hmDemo" title="Готовые отчёты, запись и опыты на синтетических данных: плата не нужна">${icon('play')}<span>Демонстрация</span></button>`}</div></div>
        <button class="panel hm-live" id="hmSig" title="Открыть экран «Сигнал»"><span class="panel-t"><span>Сигнал сейчас</span><span class="mut">${st.id === 'sim' ? 'симулятор: сигнал искусственный' : st.id === 'replay' ? 'сохранённая запись' : st.id === 'board' ? 'с платы' : 'нет сигнала'}</span></span><canvas id="hmCv"></canvas></button></div>
      ${l ? `<div class="rep-next"><span>Последний результат: <b>${E.esc(l.verdict.title)}</b> <span class="mut">${E.esc(l.title)}, ${E.fmtDate(l.started)}${l.simulated ? ', синтетика' : ''}</span></span><button class="btn ghost" id="hmLast">Открыть отчёт</button></div>` : ''}
      <h3 class="hm-h">Что хотите сделать</h3>
      <div class="hm-goals">${GOALS.filter(([id]) => D.guides[id]).map(([id, t]) => { const g = D.guides[id], m = g.montages[0], pr = E.protocols.protocols.find((x) => x.id === id), sec = E.cue.on && g.timing.voice_s != null ? g.timing.voice_s : g.timing.record_s;
        return `<button class="tile" data-id="${id}"><div class="art">${E.fig.body(m)}</div><div class="meta"><div class="t">${t}</div><div class="s">${E.esc(pr.title)}</div><div class="s">около ${Math.max(1, Math.round(m.prep_min + sec / 60))} мин с подготовкой, ${E.plural(m.n_electrodes, 'электрод', 'электрода', 'электродов')}</div></div></button>`; }).join('')}</div>`;
    if ($('#hmOk')) $('#hmOk').onclick = () => { localStorage.setItem('eeg-notice', '1'); $('#hmNote').remove(); };
    if ($('#hmDemo')) $('#hmDemo').onclick = E.demo.open;
    $('#hmGo').onclick = E.guard(() => (RUN[n.id] ? RUN[n.id]() : goExp(n.id)));
    if ($('#hmAlso')) $('#hmAlso').onclick = E.guard(() => goExp(n.also.id));
    if ($('#hmLast')) $('#hmLast').onclick = () => E.openResult(l.session);
    $('#hmSig').onclick = () => E.show('signal');
    $$('.hm-goals [data-id]').forEach((b) => (b.onclick = () => E.openProtocol(b.dataset.id)));
    if (focus && /^hm/.test(focus) && $('#' + focus)) $('#' + focus).focus({ preventScroll: true });
  }
  E.on('view', (v) => { if (v === 'home') { load(); E.recoveredBox($('#hmSaved')).catch(() => {}); } });
  E.on('state', () => { if (E.view === 'home') (D && D.pid !== (E.state.profile || {}).id ? load : paint)(); });
  ['stream', 'board', 'people'].forEach((t) => E.on(t, paint));
  E.on('recording_saved', () => { if (E.view === 'home') load(); });
})();
