// «Оборудование»: плата (связь, батарея, каналы, схема контактов) и настройки студии. Живой график и состояние платы использует и главная.
(function () {
  const E = EEG;
  // Состояние источника одним словом: board — плата с сигналом, lost — плата без сигнала, sim, replay, none
  E.boardState = (s) => {
    const src = s && s.source; if (!src) return { id: 'none', title: 'Источник не выбран', dot: 'off' };
    if (src.device_id && src.kind !== 'npg' && !src.simulated && src.kind !== 'dataset') return s.live ? { id: 'board', title: 'Устройство подключено', dot: '', other: true } : { id: 'lost', title: 'Устройство не отвечает', dot: 'off', other: true };
    if (src.device_id && src.kind !== 'npg') return { id: 'sim', title: src.name, dot: 'sim', other: true };
    if (src.kind === 'npg') return s.live ? { id: 'board', title: 'Плата подключена', dot: '' } : { id: 'lost', title: 'Плата не отвечает', dot: 'off' };
    if (src.kind === 'replay') return { id: 'replay', title: 'Воспроизведение записи', dot: 'sim' };
    return { id: 'sim', title: 'Симулятор, без платы', dot: 'sim' };
  };
  // Подключение одним нажатием; ход и ошибка видны на главной и в «Оборудовании»
  const B = (E.board = { busy: false, error: '', many: false });
  E.connectBoard = async () => {
    if (B.busy) return;
    Object.assign(B, { busy: true, error: '', many: false }); E.emit('board');
    try { 
      E.applyState(await E.api('/api/board/connect', {}));
      for (let k = 0; k < 25 && !E.state.live; k++) await new Promise((r) => setTimeout(r, 200));  // первые отсчёты приходят не сразу: это ещё не «не отвечает»
      if (E.state.live) E.toast('Плата подключена');
    } catch (e) { B.error = e.message; B.many = /несколько плат/.test(e.source || e.message); }
    B.busy = false; E.emit('board');
  };
  E.useSimulator = E.guard(async () => { E.applyState(await E.api('/api/source', { kind: 'simulator' })); });

  // Последние секунды сигнала: каждый канал в своей полосе и в своём масштабе
  E.drawLive = (cv, sec = 5, names = E.positions, ch = [...Array(E.nch).keys()]) => {
    if (!cv || !E.buf || !cv.clientWidth) return;
    const { g, w, h, dpr } = CH.fit(cv); g.clearRect(0, 0, w, h);
    const N = Math.round(E.fs * sec), lh = h / ch.length, at = (a, s) => a[((s % E.bufLen) + E.bufLen) % E.bufLen], x0 = 46 * dpr;
    ch.forEach((c, k) => {
      const a = E.buf[c]; let sd = 0, n = 0; for (let q = 1; q <= Math.min(N, E.total); q += 8) { const v = at(a, E.total - q); sd += v * v; n++; }
      const sc = (lh * .42) / (4 * (Math.sqrt(sd / Math.max(1, n)) || 1)), step = N / (w - x0);
      g.strokeStyle = E.chColor(c); g.lineWidth = 1.3 * dpr; g.beginPath(); let pen = false;
      for (let x = 0; x < w - x0; x++) { const s = E.total - N + Math.floor(x * step); if (s < 0) continue; const y = Math.max(k * lh, Math.min((k + 1) * lh, lh * (k + .5) - at(a, s) * sc)); pen ? g.lineTo(x0 + x, y) : g.moveTo(x0 + x, y); pen = true; }
      g.stroke(); CH.axisText(g, dpr, 12); g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillText(names[c] || 'К' + (c + 1), 10 * dpr, lh * (k + .5));
    });
  };
  // Какие входы заняты электродами: по подтверждённой схеме, иначе по именам (вход без электрода называется «Ch2»). Если имён нет, показываются все
  E.usedChannels = (names, n, m) => {
    const all = [...Array(n).keys()], ok = m && m.channels.every((c, i) => c < n && (m.signal !== 'eeg' || names[c] === m.names[i])), named = all.filter((c) => names[c] && !/^Ch\d+$/.test(names[c]));
    return ok ? [...m.channels] : named.length ? named : all;
  };
  E.montageOf = (list, names) => list.find((m) => m.signal === 'eeg' && names.every((x, c) => { const i = m.channels.indexOf(c); return i < 0 ? /^Ch\d+$/.test(x) : x === m.names[i]; }));
  let raf = 0, used = [];
  const live = () => { cancelAnimationFrame(raf); const id = { hardware: '#hwCv', home: '#hmCv' }[E.view]; if (!id) return; E.drawLive($(id), 5, E.positions, E.view === 'hardware' && used.length ? used : undefined); raf = requestAnimationFrame(live); };
  E.on('view', live);

  // ---------- плата ----------
  let montages = [], mid = null, own = null, ready = null, safety = [], docs = [], shown = '';
  const LEVEL = { good: ['ok', 'сигнал хороший'], fair: ['warn', 'есть помехи'], poor: ['bad', 'сильные помехи'], flat: ['bad', 'нет сигнала'] };
  const srcKey = () => { const q = (E.state && E.state.source) || {}; return q.kind + '|' + q.device_id; };
  const loadHw = E.guard(async () => {
    if (!montages.length) {
      const g = await E.guides(), seen = new Set(); safety = g.safety; docs = g.docs; await E.findProtocol();  // вместе с протоколами приходят координаты точек
      Object.values(g.guides).forEach((x) => x.montages.forEach((m) => { if (!seen.has(m.id)) { seen.add(m.id); montages.push({ ...m, sig: x.signal_title }); } }));
    }
    const [p, dv] = await Promise.all([E.api('/api/prep'), E.api('/api/devices')]); DV.d = dv; DV.id = dv.current || DV.id || 'npg-lite-beast'; if (E.view !== 'hardware') return;
    const now = montages.find((m) => m.id === p.ready_montage) || E.montageOf(montages, E.positions); if (!ready || !now || ready.m !== now || ready.src !== srcKey()) ready = now ? { m: now, src: srcKey() } : null;  // схема последней подготовки; выбранная руками не сбивается
    mid = (own && own.at === ready ? own.id : now && now.id) || 'eeg1_c3'; if (!montages.some((m) => m.id === mid)) mid = montages[0].id;
    shown = ''; paintHw();
  });
  function paintHw() {
    if (E.view !== 'hardware' || !E.state || !montages.some((x) => x.id === mid)) return;  // схема ещё не загружена
    const s = E.state, st = E.boardState(s), sig = [st.id, B.busy, B.error, mid, !!(E.hw.d && E.hw.d.run), (s.source || {}).device_id, !!DV.d].join('|');
    if (sig !== shown) {
      shown = sig;
      $('#hwAct').innerHTML = st.id === 'board' || st.id === 'lost' || st.other ? `<button class="btn ghost" id="hwOff">${st.other ? 'Отключить устройство' : 'Отключить плату'}</button>` : st.id === 'replay' ? '<button class="btn ghost" id="hwOff">Закрыть запись</button>' : '';
      if (st.id !== 'board' && !st.other) $('#hwAct').insertAdjacentHTML('beforeend', `<button class="btn" id="hwOn" ${B.busy ? 'disabled' : ''}>${B.busy ? 'Ищу плату…' : st.id === 'lost' ? 'Подключить снова' : 'Подключить плату'}</button>`);
      if ($('#hwOn')) $('#hwOn').onclick = E.connectBoard; if ($('#hwOff')) $('#hwOff').onclick = E.useSimulator;
      const m = montages.find((x) => x.id === mid), chs = Object.keys(m.switches), minus = Object.values(m.switches)[0] === 'A', groups = [...new Set(montages.map((x) => x.sig))];
      $('#hwBody').innerHTML = `<div class="hw-col">
          ${st.id === 'board' || st.other ? '' : `<div class="rep-next"><span>${B.error ? `<b>Не получилось.</b> ${E.esc(B.error)}` : B.busy ? 'Ищу плату по Bluetooth. Обычно это занимает до 15 секунд.' : E.esc('Перед подключением: ' + safety.filter((x) => x.id !== 'skin').map((x) => x.text).join(' '))}</span>${B.many ? '<button class="btn ghost" id="bleScan">Показать найденные платы</button>' : ''}<div id="bleList" class="hw-ble"></div></div>`}
          <div class="kpis hw-kpi">${['Источник', 'Батарея', 'Отсчётов в секунду', 'Потеряно данных'].map((t, i) => `<div class="kpi"><b id="hwK${i}">—</b><span>${t}</span></div>`).join('')}</div>
          <div class="panel hw-live"><div class="panel-t"><span>Каналы сейчас</span><span class="mut" id="hwUse"></span></div><div class="hw-two"><canvas id="hwCv" role="img" aria-label="Живой сигнал всех каналов"></canvas><div class="wz-chk" id="hwCh"></div></div></div>
          <div class="rep-next"><span><b>Проверка платы.</b> ${E.hw.d && E.hw.d.run ? 'Сейчас идёт.' : 'Входы, связь и тест на 4 часа. Без электродов на теле.'}</span><button class="btn ghost" data-go="hwcheck">Открыть</button></div>
          <div class="panel auto" id="hwDev"></div></div>
        <div class="hw-col"><div class="panel auto"><div class="panel-t"><span>Куда вставлять провода</span></div>
            <div class="hw-wire"><label class="sel"><span>Схема</span><select id="hwM">${groups.map((g) => `<optgroup label="${E.esc(g)}">${montages.filter((x) => x.sig === g).map((x) => `<option value="${x.id}" ${x.id === mid ? 'selected' : ''}>${E.esc(x.title)}</option>`).join('')}</optgroup>`).join('')}</select></label>
            ${E.fig.board(m)}
            ${E.fig.body(m)}
            <div class="wz-el">${m.electrodes.map((e, i) => `<div class="el" data-e="${i}"><i style="background:${E.fig.color(e)}"></i><b>${e.pin}</b><div><span>${E.esc(e.label)}</span></div><em>${E.fig.ROLE[e.role]}</em></div>`).join('')}</div>
            <p class="mut">Переключатели ${chs.length > 1 ? `каналов 1–${chs.length}` : 'канала 1'} сдвиньте к надписи ${minus ? '«A0N»' : '«CN»'}. Остальные не трогайте.</p></div></div>
          <div class="panel auto"><div class="panel-t"><span>Что значат надписи на плате</span></div><dl class="st-spec">
            <dt>A0P … A5P</dt><dd>Вход канала: сюда идёт электрод с места, которое измеряем.</dd><dt>A0N … A5N</dt><dd>Отдельный минус этого же канала. Нужен, когда канал один.</dd>
            <dt>CN</dt><dd>Общий минус. Один электрод служит минусом сразу для нескольких каналов.</dd><dt>REF</dt><dd>Опорный электрод. Он один на всю плату и нужен в каждой схеме.</dd>
            <dt>Переключатель</dt><dd>Выбирает минус канала: свой (A0N) или общий (CN). Его положение студия не видит, сверяйте со схемой.</dd></dl>
            <p class="mut hw-doc"><a href="${E.esc(docs[0].url)}" target="_blank" rel="noreferrer">Документация производителя</a></p></div></div>`;
      paintDev(); E.fig.link($('#hwBody')); $('#hwM').onchange = (e) => { mid = e.target.value; own = { id: mid, at: ready }; paintHw(); $('#hwM').focus(); };
      const sc = $('#bleScan'); if (sc) sc.onclick = E.guard(scan);
    }
    const lost = s.lost || 0, all = Math.max(s.total || 0, E.total || 0) + lost, info = s.source || {};
    $('#hwK0').textContent = { board: st.other ? 'Устройство' : 'Плата', lost: 'Нет сигнала', sim: 'Симулятор', replay: 'Запись', none: '—' }[st.id];
    $('#hwK1').textContent = s.battery != null ? s.battery + ' %' : '—'; $('#hwK2').textContent = info.fs ? Math.round(info.fs) : '—';
    $('#hwK3').textContent = all ? (100 * lost / all).toLocaleString('ru-RU', { maximumFractionDigits: 2 }) + ' %' : '—';
    used = st.other ? [...Array(E.nch).keys()] : E.usedChannels(E.positions, E.nch, ready && ready.src === srcKey() ? ready.m : null);
    $('#hwUse').textContent = used.length < E.nch ? `последние 5 секунд; остальные входы без электродов: ${E.nch - used.length}` : 'последние 5 секунд';
    $('.hw-live').style.minHeight = used.length > 8 ? 3 + used.length * 5 + 'rem' : '';  // много каналов: экран прокручивается, подписи не срезаются
    $('#hwCh').innerHTML = used.map((c) => { const q = s.live && E.quality[c], l = q ? LEVEL[q.level] : ['', s.live ? 'проверяю' : 'нет сигнала']; return `<div class="ck ${l[0]}"><i></i><div><b>${E.esc(E.positions[c] || 'Канал ' + (c + 1))}</b><span>${E.esc(q && q.notes.length ? q.notes.join(', ') : l[1])}</span></div></div>`; }).join('');
  }
  // другое устройство: выбор, поля адаптера, поиск. Плата Beast подключается кнопкой наверху
  const DV = { d: null, id: '', val: {}, found: null, busy: false, err: '' };
  function paintDev() {
    const box = $('#hwDev'); if (!box || !DV.d) return;
    const s = DV.d.devices.find((x) => x.id === DV.id) || DV.d.devices[0], cur = (E.state.source || {}).device_id === s.id, beast = s.id === 'npg-lite-beast', v = DV.val;
    const show = s.options.filter((o) => !o.when || o.when.values.includes(v[o.when.option])), need = show.some((o) => (!o.optional || o.when) && !v[o.id] && !o.auto);
    box.innerHTML = `<div class="panel-t"><span>Устройство</span><span class="tag ${s.physical === 'confirmed' ? 'ok' : ''}">${s.physical === 'confirmed' ? 'Проверено с этой студией' : 'С этой студией не проверено'}</span></div>
      <div class="st-form"><select id="dvSel" aria-label="Устройство">${DV.d.devices.map((x) => `<option value="${x.id}" ${x.id === s.id ? 'selected' : ''}>${E.esc(x.name)}</option>`).join('')}</select>
      ${!s.available ? `<p class="mut">${E.esc(s.missing)}</p>` : cur || beast ? '' : `${show.map((o) => `<label class="sel"><span>${E.esc(o.title)}</span>${o.choices
        ? `<select data-o="${o.id}"><option value="">Выберите</option>${o.choices.map(([k, t]) => `<option value="${k}" ${String(k) === v[o.id] ? 'selected' : ''}>${E.esc(t)}</option>`).join('')}</select>`
        : `<input type="text" data-o="${o.id}" value="${E.esc(v[o.id] || '')}" maxlength="400">`}</label>`).join('')}
        <div class="row">${s.can_scan ? `<button class="btn ghost sm" id="dvScan" ${DV.busy ? 'disabled' : ''}>${DV.busy ? 'Ищу…' : 'Найти'}</button>` : ''}<button class="btn sm" id="dvOn" ${DV.busy || need ? 'disabled' : ''}>Подключить</button></div>
        <div class="hw-ble" id="dvList">${!DV.found ? '' : DV.found.map((f, i) => `<div class="row"><span translate="no">${E.esc(f.title)}</span>${f.why ? `<span class="mut">${E.esc(f.why)}</span>` : `<button class="btn ghost sm" data-f="${i}">Подключить</button>`}</div>`).join('') || '<div class="mut">Устройств не найдено</div>'}</div>`}
      ${DV.err ? `<p class="mut"><b>Не получилось.</b> ${E.esc(DV.err)}</p>` : ''}
      <label class="switch"><input type="checkbox" id="dvLsl" ${DV.d.lsl_out ? 'checked' : ''}><i></i><span>Передавать сигнал другим программам (LSL)</span></label>
      ${DV.d.lsl_out ? '<p class="mut">Сигнал виден всем программам в локальной сети.</p>' : ''}</div>`;
    const run = async (fn) => { Object.assign(DV, { busy: true, err: '' }); paintDev(); try { await fn(); } catch (e) { DV.err = e.message; } DV.busy = false; paintDev(); };
    const on = (options) => run(async () => { E.applyState(await E.api('/api/source', { kind: 'device', device: s.id, options })); DV.found = null; await E.refresh(); });
    $('#dvSel').onchange = (e) => { Object.assign(DV, { id: e.target.value, val: {}, found: null, err: '' }); paintDev(); $('#dvSel').focus(); };
    $$('[data-o]', box).forEach((i) => (i.onchange = () => { DV.val[i.dataset.o] = i.value.trim(); paintDev(); }));
    if ($('#dvScan')) $('#dvScan').onclick = () => run(async () => { DV.found = (await E.api('/api/devices/scan', { device: s.id })).found; });
    if ($('#dvOn')) $('#dvOn').onclick = () => on(Object.fromEntries(show.filter((o) => v[o.id]).map((o) => [o.id, v[o.id]])));
    $$('[data-f]', box).forEach((b) => (b.onclick = () => on(DV.found[+b.dataset.f].options)));
    $('#dvLsl').onchange = (e) => run(async () => { DV.d.lsl_out = (await E.api('/api/lsl/outlet', { on: e.target.checked })).on; });
  }
  async function scan() {  // рядом несколько плат: выбрать нужную по имени
    $('#bleList').textContent = 'Ищу…'; const r = await E.api('/api/ble/scan');
    $('#bleList').innerHTML = r.devices.map((d) => `<div class="row"><span>${E.esc(d.name)}</span><button class="btn ghost sm" data-a="${E.esc(d.address)}">Подключить</button></div>`).join('') || '<div class="mut">Устройств не найдено</div>';
    $$('[data-a]', $('#bleList')).forEach((b) => (b.onclick = E.guard(async () => { B.error = ''; B.many = false; E.applyState(await E.api('/api/source', { kind: 'npg', address: b.dataset.a })); })));
  }
  ['state', 'stream', 'spectrum', 'board'].forEach((t) => E.on(t, (m) => { if (t === 'spectrum' && E.state && m.lost != null) E.state.lost = m.lost; if (E.view === 'hardware') paintHw(); }));

  // ---------- настройки ----------
  const loadSet = E.guard(async () => {
    const [a] = await Promise.all([E.api('/api/about'), E.cue.load()]); if (E.view !== 'settings') return;
    const th = document.documentElement.dataset.theme, v = E.cue.info, n = Object.keys(v.ready).length;
    $('#setBody').innerHTML = `<div class="panel auto"><div class="panel-t"><span>Вид</span></div><div class="pp-pad">
        <div class="row"><span>Тема</span><div class="seg" id="setTheme"><button data-v="dark" class="${th === 'dark' ? 'on' : ''}">Тёмная</button><button data-v="light" class="${th === 'light' ? 'on' : ''}">Светлая</button></div></div>
        <div class="row"><span>Язык</span><div class="seg" id="setLang"></div></div>
        <label class="switch"><input type="checkbox" id="setAdv" ${E.adv ? 'checked' : ''}><i></i><span>Расширенный режим</span></label>
        <div class="mut">Добавляет в раздел «Эксперименты» исследовательские экраны. Обычным опытам и отчётам они не нужны.</div></div></div>
      <div class="panel auto"><div class="panel-t"><span>Голос</span></div><div class="pp-pad"><label class="switch"><input type="checkbox" id="setVoice" ${E.cue.on ? 'checked' : ''}><i></i><span>Голосовые инструкции во время опыта</span></label>
        <label class="voice-vol"><span>Громкость</span><input type="range" id="setVol" min="0" max="100" value="${Math.round(E.cue.volume * 100)}"></label>
        <div class="pp-acts row-acts"><button class="btn ghost" id="setTest">Послушать</button><span class="mut">${v.missing ? `Готово фраз: ${n}, не озвучено: ${v.missing}` : `Все фразы готовы (${n})`}</span></div></div></div>
      <div class="panel auto" id="setAbout"><div class="panel-t"><span>О студии</span></div><p class="ab-note">${E.NOTICE}</p><dl class="st-spec"><dt>Версия</dt><dd>${E.esc(a.version)}</dd><dt>Папка с данными</dt><dd class="path" translate="no">${E.esc(a.data_dir)}</dd>
        <dt>Где хранится</dt><dd>Только на этом компьютере. В интернет записи не отправляются.</dd><dt>Клавиши</dt><dd>Alt+1 … Alt+8 открывают разделы, Esc закрывает окно.</dd>${a.license ? `<dt>Лицензия</dt><dd>${E.esc(a.license)}</dd>` : ''}</dl>
        ${a.components.length ? `<details class="more ab-lic"><summary>Чужие компоненты и лицензии</summary>${a.components.map((c) => `<div><b>${E.esc(c.license)}</b><span translate="no">${E.esc(c.packages)}</span></div>`).join('')}</details>` : ''}</div>
      ${E.demo.on() ? '<div class="panel auto"><div class="panel-t"><span>Копии данных</span></div><div class="pp-pad"><div class="mut">Копии записей участников создаются в этих же настройках после выхода из демонстрации.</div><div class="pp-acts row-acts"><button class="btn ghost" id="setLeave">Выйти и открыть копии</button></div></div></div>' : `<div class="panel auto set-wide"><div class="panel-t"><span>Обслуживание</span></div><div id="setSv"></div></div>
      <div class="panel auto set-wide"><div class="panel-t"><span>Резервные копии всех участников</span></div><div id="setBk"></div></div>`}`;
    E.languagePick($('#setLang'));
    $$('#setTheme button').forEach((b) => (b.onclick = () => E.setTheme(b.dataset.v)));
    $('#setAdv').onchange = (e) => E.setAdv(e.target.checked);
    $('#setVoice').onchange = (e) => { E.cue.set(e.target.checked); E.paintVoice(); };
    const test = E.guard(async () => { if (!E.cue.on) return E.toast('Голос выключен: включите голосовые инструкции'); await E.cue.prepare(); E.cue.say('test'); });
    $('#setVol').oninput = (e) => E.cue.setVolume(e.target.value / 100); $('#setTest').onclick = test;
    if ($('#setLeave')) $('#setLeave').onclick = async () => { await E.demo.leave(false); E.show('settings'); const b = $('#setSv'); if (b) b.scrollIntoView(); };
    if (!E.demo.on()) { E.backupBox($('#setBk')); E.serviceBox($('#setSv')); }
  });
  E.on('theme', () => $$('#setTheme button').forEach((b) => b.classList.toggle('on', b.dataset.v === document.documentElement.dataset.theme)));
  E.on('view', (v) => { if (v === 'hardware') loadHw(); if (v === 'settings') loadSet(); });
  E.on('profile', () => { if (E.view === 'hardware') loadHw(); });
})();
