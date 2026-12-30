// «Оборудование» → «Первое подключение»: найти плату, узнать программу на ней, снять копию, записать официальную, вернуть прежнюю.
// Ход и решения живут на сервере (firmware.py); страница показывает их и спрашивает согласие.
(function () {
  const E = EEG, VIEW = 'hwsetup', S = { d: null, cable: false, ask: null, off: '', timer: 0 };
  const load = async () => {
    clearTimeout(S.timer); if (E.view !== VIEW || document.hidden) return;
    try { S.d = await E.api('/api/firmware'); S.off = ''; } catch (e) { S.off = e.message; }
    paint(); S.timer = setTimeout(load, S.d && S.d.job ? 700 : 2000);  // порт появляется сам, когда вставили кабель
  };
  const send = (path, body) => E.guard(async () => { S.d = await E.api('/api/firmware/' + path, body || {}); S.ask = null; paint(); load(); })();
  E.on('view', (v) => { if (v === VIEW) load(); else clearTimeout(S.timer); });
  document.addEventListener('visibilitychange', load);
  ['state', 'board'].forEach((t) => E.on(t, () => { if (E.view === VIEW) paint(); }));

  const STEP = { '': 'Готовлюсь', download: 'Скачиваю и сверяю с официальной суммой', ask: 'Спрашиваю плату', read: 'Читаю память платы и сохраняю копию', write: 'Записываю программу. Кабель не трогайте' };
  const btn = (act, text, ghost, off) => `<button class="btn ${ghost ? 'ghost' : ''}" data-act="${act}" ${off ? 'disabled' : ''}>${text}</button>`;
  const card = (h, x, acts = '') => `<div class="panel hc-big"><h2>${h}</h2>${x}${acts ? `<div class="pp-acts row-acts">${acts}</div>` : ''}</div>`;
  const src = (o) => `<li><span><b translate="no">${E.esc(o.title)}</b><br><a href="${E.esc(o.page)}" target="_blank" rel="noreferrer"><span translate="no">${E.esc(o.author)}</span></a></span><em translate="no">${E.esc(o.licence)}</em></li>`;
  const boot = `<ol class="wz-ol"><li>Удерживайте кнопку BOOT.</li><li>Нажмите и отпустите RESET.</li><li>Отпустите BOOT и повторите.</li></ol>`;

  function step(d) {
    const live = E.boardState(E.state), port = d.ports.length === 1, b = d.board;
    if (live.id === 'board') return card('Плата подключена', '<p>Сигнал идёт. Дальше проверьте входы касанием, затем выберите первый опыт.</p>', `<button class="btn" data-go="hwcheck">Проверить входы</button><button class="btn ghost" data-go="experiments">Выбрать опыт</button>`);
    if (d.job) return card(STEP[d.job.step] || STEP[''], `<div class="pbar hc-p"><span></span><span class="track"><i style="width:${d.job.pct || 0}%"></i></span><b>${d.job.pct == null ? '' : Math.round(d.job.pct) + ' %'}</b></div>`, d.job.kind === 'write' ? '' : btn('stop', 'Остановить', true));
    if (S.ask) return ask(d);
    if (d.done && !d.done.ok) return card('Прежняя программа возвращена', `<p>${E.esc(d.done.title)}. Память платы совпала с копией. Для работы со студией понадобится официальная программа.</p>`, btn('check', 'Проверить ещё раз', true, !port));
    if (d.done) return card('Программа записана и сверена', `<ol class="wz-ol"><li>Отсоедините кабель USB.</li><li>Выключите и снова включите плату.</li><li>Светодиод 1 должен гореть красным: плата ждёт связи.</li></ol>${air()}`, btn('air', E.board.busy ? 'Ищу плату…' : 'Подключить по Bluetooth', false, E.board.busy) + btn('check', 'Проверить ещё раз', true, !port));
    const err = d.error ? `<p class="hc-wrong"><b>${E.esc(d.error.title)}.</b> ${E.esc(d.error.help)}</p>` : '';
    if (d.interrupted) return card('Запись не закончена', `${err}<p>Программа на плате <b translate="no">${E.esc(d.interrupted.name)}</b> записана не полностью. Плата не испорчена: загрузчик хранится в самой микросхеме. Подключите её кабелем и повторите запись или верните прежнюю копию.</p>${port ? '' : wait(d)}`,
      (d.interrupted.npg ? btn('ask:official', 'Записать ещё раз', false, !port) : '') + btn('ask:' + d.interrupted.backup, 'Вернуть прежнюю копию', d.interrupted.npg, !port) + btn('check', 'Подключена другая плата', true, !port));
    if (!S.cable && !b && !d.error) return card('Что показывает плата?', `<p>Включите её. С нужной программой первый светодиод горит красным. Если огни переливаются радугой или не горят, программу надо проверить по кабелю.</p>${air()}`,
      btn('air', E.board.busy ? 'Ищу плату…' : 'Горит красный: подключить', false, E.board.busy) + btn('cable', 'Радуга или что-то другое', true));
    if (!d.supported) return card('Проверка по кабелю пока работает только в Windows', '<p>На другой системе запишите программу средством производителя: NPG Lite Flasher.</p>', btn('back', 'Назад', true));
    if (!d.ready) return card('Нужны два файла с официальных страниц', `${err}<p>Студия скачает программу платы и средство записи, сверит их контрольные суммы и сохранит у себя. Скачивание с GitHub: ${d.download_mb} МБ. Записи и сведения об участниках не передаются.</p><ul class="wz-safe">${src(d.official)}${src(d.tool)}</ul>`, btn('fetch', 'Скачать') + btn('back', 'Назад', true));
    if (b && !d.error && !b.npg && !b.fw.ok) return card('Модель платы не подтверждена', `<p>Плата <b translate="no">${E.esc(b.name)}</b>: ${E.esc(b.fw.title)}, микросхема <span translate="no">${E.esc(b.chip)}</span>. Студия не может убедиться, что это NPG Lite проверенной ревизии, поэтому записывать на неё не будет. Копия памяти сохранена. Обновить такую плату можно только средством производителя.</p>`, btn('check', 'Проверить ещё раз', true, !port));
    if (b && !d.error) {
      const board = `<b translate="no">${E.esc(b.name)}</b>`;
      return b.fw.ok ? card('На плате нужная программа', `<p>Плата ${board}: ${E.esc(b.fw.title)}. Копия её памяти сохранена. Отсоедините кабель, выключите и включите плату и подключите её по Bluetooth.</p>${air()}`, btn('air', E.board.busy ? 'Ищу плату…' : 'Подключить по Bluetooth', false, E.board.busy))
        : card('Программу нужно заменить', `<p>Плата ${board}: ${E.esc(b.fw.title)}. С ней студия работать не может. Копия памяти платы сохранена, её можно вернуть в любой момент.</p>${port ? '' : wait(d)}`, btn('ask:official', 'Записать официальную программу', false, !port));
    }
    return card('Проверить плату по кабелю', `${err}${d.error && d.error.code === 'boot' ? boot : ''}<p>Снимите электроды с тела, подключите плату кабелем USB и включите её. Студия узнает, какая программа на ней стоит, и сохранит копию памяти. На плате при этом ничего не меняется.</p>${wait(d)}`, btn('check', 'Проверить плату', false, !port) + btn('back', 'Назад', true));
  }
  const wait = (d) => `<div class="ck ${d.ports.length === 1 ? 'ok' : 'warn'}"><i></i><div><b>${d.ports.length === 1 ? 'Плата видна по кабелю' : d.ports.length ? 'Подключено несколько плат. Оставьте одну' : 'Жду плату на кабеле'}</b></div></div>`;
  const air = () => (E.board.error ? `<p class="hc-wrong"><b>Не получилось.</b> ${E.esc(E.board.error)}</p>` : '');

  function ask(d) {
    const own = d.backups.find((x) => x.id === S.ask), what = own ? `копия от ${own.saved}: ${own.title}` : d.official.title;
    return card(own ? 'Вернуть прежнюю программу' : 'Записать официальную программу', `<p>${E.esc(what)}</p>${d.confirm.map((c) => `<label class="switch"><input type="checkbox" data-ok="${c.id}"><i></i><span>${E.esc(c.text)}</span></label>`).join('')}`,
      btn('write', 'Записать на плату', false, true) + btn('cancel', 'Отмена', true));
  }

  function side(d) {
    const own = d.backups.filter((x) => x.same), can = d.ports.length === 1 && !d.job && d.ready && !S.ask && d.board;
    return `<div class="panel auto"><div class="panel-t"><span>Копии памяти этой платы</span></div>${own.length ? `<div class="set-list">${own.map((x) => `<div class="set-row"><div><b>${E.esc(x.title)}</b><span>${E.esc(x.saved)}</span></div><button class="btn ghost sm" data-act="ask:${E.esc(x.id)}" ${can ? '' : 'disabled'}>Вернуть</button></div>`).join('')}</div>`
      : '<p class="mut hw-doc hc-pad">Копия появится после проверки платы по кабелю.</p>'}</div>`;
  }

  let drawn = '';
  function paint() {
    const d = S.d, box = $('#hsBody'); if (!box || E.view !== VIEW || !E.state) return;
    if (!d) { box.innerHTML = `<p class="mut">${E.esc(S.off || 'Загружаю…')}</p>`; return; }
    const html = `<div class="hw-col">${step(d)}</div><div class="hw-col">${side(d)}</div>`; if (html === drawn && box.firstElementChild) return;
    const bar = $('.pbar i', box), track = d.job && bar && drawn.replace(/width:[^"]*|<b>[^<]*<\/b>/g, '') === html.replace(/width:[^"]*|<b>[^<]*<\/b>/g, '');
    drawn = html;
    if (track) { bar.style.width = (d.job.pct || 0) + '%'; $('.pbar b', box).textContent = d.job.pct == null ? '' : Math.round(d.job.pct) + ' %'; return; }  // полоса движется плавно
    box.innerHTML = html;
    const boxes = $$('[data-ok]', box); boxes.forEach((c) => (c.onchange = () => { $('[data-act=write]', box).disabled = !boxes.every((x) => x.checked); }));
    $$('[data-act]', box).forEach((b) => (b.onclick = () => {
      const [a, id] = b.dataset.act.split(':');
      if (a === 'air') return E.connectBoard();
      if (a === 'write') return send('write', { target: S.ask, confirm: Object.fromEntries(boxes.map((c) => [c.dataset.ok, c.checked])) });
      if (a === 'ask') S.ask = id; else if (a === 'cancel') S.ask = null; else if (a === 'cable') S.cable = true; else if (a === 'back') S.cable = false; else return send(a);
      drawn = ''; paint();
    }));
  }
})();
