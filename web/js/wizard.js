// Мастер подготовки: участник -> эксперимент -> подключение -> безопасность -> сигнал -> запуск. Допуск проверяет сервер (hub.require_prep).
(function () {
  const E = EEG;
  const STEPS = ['Участник', 'Подключение', 'Безопасность', 'Сигнал'];
  let G = null, w = null, poll = null, raf = 0;

  E.guides = async () => G || (G = await E.api('/api/guides'));
  const me = () => (E.state && E.state.profile) || {};
  const card = () => $('#expModalCard');
  const stopLive = () => { clearInterval(poll); poll = null; cancelAnimationFrame(raf); };
  E.closeWizard = () => { stopLive(); E.cue.stop(); w = null; card().classList.remove('wiz'); $('#expModal').classList.add('hidden'); };

  // p: {id, title, protocol?} ; opt.overrides — параметры из карточки ; opt.start — свой запуск (исследование, печать) после подготовки
  E.openWizard = E.guard(async (p, opt = {}) => {
    const g = await E.guides(), st = await E.api('/api/prep?protocol=' + encodeURIComponent(p.id));
    if (!st.montages.length) throw new Error('Для этого протокола нет подтверждённой схемы подключения');
    stopLive();
    const keep = st.montages.findIndex((m) => m.id === (opt.montage || st.ready_montage));
    w = { p, opt, g, st, step: 0, mi: Math.max(0, keep), sim: opt.sim ?? false, ok: false, plan: opt.montage && keep >= 0 };
    card().classList.add('wiz'); $('#expModal').classList.remove('hidden');
    $('#expModal').onclick = null;  // случайный щелчок мимо окна не должен прерывать подготовку
    if (E.demo.on()) { w.sim = true; w.step = 3; }  // платы и человека в демонстрации нет: сразу сигнал симулятора
    else if (opt.repeat && st.ready_montage && st.consent) { w.mi = st.montages.findIndex((m) => m.id === st.ready_montage); if (w.mi >= 0) { w.sim = !st.on_board; w.step = 3; } else w.mi = 0; }
    draw();
  });
  const M = () => w.st.montages[w.mi];

  function shell(body, foot) {
    card().innerHTML = `<div class="wz-top"><div><h2>${E.esc(w.p.title)}</h2><div class="wz-steps">${STEPS.map((s, i) => `<span class="${i === w.step ? 'on' : i < w.step ? 'done' : ''}"><i>${i < w.step ? icon('check') : i + 1}</i>${s}</span>`).join('')}</div></div>
      <button class="icon-btn" id="wzX" title="Закрыть">${icon('x')}</button></div><div class="wz-body">${body}</div>
      <div class="wz-foot"><button class="btn ghost" id="wzBack">${w.step ? 'Назад' : 'Отмена'}</button>${foot}</div>`;
    $('#wzX').onclick = E.closeWizard;
    $('#wzBack').onclick = () => { if (!w.step) return E.closeWizard(); stopLive(); w.step -= 1; draw(); };
  }
  const go = (n) => { w.step = n; draw(); const say = { 1: 'wire', 2: 'safety' }[n]; if (say) { const tok = w; E.cue.prepare(w.p).then(() => { if (w === tok && w.step === n) E.cue.say(say); }); } };
  function draw() { stopLive(); [people, wiring, safety, signal][w.step](); }

  // ---------- 1. участник ----------
  function people() {
    const list = ((E.state && E.state.profiles) || []).filter((p) => !p.archived), cur = me(), ok = cur.consent && cur.consent.given;
    shell(`<div class="wz-two"><div><h3>Кто участвует</h3><div class="wz-people">${list.map((p) => `<button class="st-item ${p.active ? 'on' : ''}" data-p="${p.id}"><span class="t">${E.who(p.name)}${p.consent && p.consent.given ? '<span class="tag ok">согласие есть</span>' : ''}</span></button>`).join('')}
        <button class="st-item" id="wzNew"><span class="t">Новый участник</span></button></div></div>
      <div><h3>Согласие на запись</h3><div id="wzCons"></div></div></div>`, `<button class="btn" id="wzNext" ${ok ? '' : 'disabled'}>Дальше</button>`);
    $$('[data-p]', card()).forEach((b) => (b.onclick = E.guard(async () => { if (b.dataset.p !== me().id) { await E.switchProfile(b.dataset.p); w.st = await E.api('/api/prep?protocol=' + encodeURIComponent(w.p.id)); } draw(); })));
    $('#wzNew').onclick = E.guard(async () => { const p = await E.newProfile(); if (p) { await E.switchProfile(p.id); w.st = await E.api('/api/prep?protocol=' + encodeURIComponent(w.p.id)); } draw(); });
    if (ok) { $('#wzCons').innerHTML = `<div class="mut">Сохранено ${new Date(cur.consent.at * 1000).toLocaleDateString('ru-RU')}, повторно не требуется. Отозвать можно в разделе «Участники».</div>`; } else E.consentBox($('#wzCons'), cur, draw);
    $('#wzNext').onclick = () => go(1);
  }

  // ---------- 2. подключение ----------
  function wiring() {
    const m = M(), ms = w.st.montages, swA = Object.values(m.switches)[0] === 'A', chs = Object.keys(m.switches);
    shell(`${ms.length > 1 ? `<div class="seg wz-seg">${ms.map((x, i) => `<button class="${i === w.mi ? 'on' : ''}" data-m="${i}">${E.esc(x.title)}</button>`).join('')}</div>` : ''}
      <div class="wz-figs"><div class="panel">${E.fig.body(m)}</div><div class="panel">${E.fig.board(m)}</div></div>
      <div class="wz-two"><div><h3>Куда ставить</h3><div class="wz-el">${m.electrodes.map((e, i) => `<div class="el" data-e="${i}"><i style="background:${E.fig.color(e)}"></i><b>${e.pin}</b><div><span>${E.esc(e.label)}</span><small>${e.kind ? `<b class="el-kind">${E.esc(e.kind[0].toUpperCase() + e.kind.slice(1))}.</b> ` : ''}${E.esc(e.how)}</small></div><em>${E.fig.ROLE[e.role]}</em></div>`).join('')}</div>
          <p class="mut">Переключатели ${chs.length > 1 ? `каналов 1–${chs.length}` : 'канала 1'} сдвиньте в сторону надписи ${swA ? '«A0N»' : '«CN»'}. Остальные не трогайте.</p>
          ${m.status_note ? `<p class="mut">${E.esc(m.status_note)}</p>` : ''}</div>
        <div>${m.apply && m.apply.length ? `<h3>Как поставить C3 с пастой Ten20</h3><ol class="wz-ol">${m.apply.map((s) => `<li>${E.esc(s)}</li>`).join('')}</ol>` : ''}<h3>По порядку</h3><ol class="wz-ol">${w.g.prepare.map((s) => `<li>${E.esc(s)}</li>`).join('')}</ol>
          <p class="mut">${E.esc((w.g.guides[w.p.id] || {}).electrode_type || 'Золотые чашечки с пастой Ten20 на волосах; гелевые электроды только на коже без волос.')}</p>
          <p class="mut">${m.status === 'used' ? 'Это подключение уже применялось на проверенной плате.' : 'Подключение взято из документации производителя, на проверенной плате ещё не проверялось.'} <a href="${w.g.docs[0].url}" target="_blank" rel="noreferrer">Документация</a></p></div></div>`,
    `<button class="btn" id="wzNext">Всё подключено</button>`);
    E.fig.link(card());
    $$('[data-m]', card()).forEach((b) => (b.onclick = () => { w.mi = +b.dataset.m; draw(); }));
    $('#wzNext').onclick = () => go(2);
  }

  // ---------- 3. безопасность ----------
  function safety() {
    const paint = () => {
      const s = w.st, stat = { no_usb: s.usb ? ['bad', 'кабель подключён'] : s.usb === false ? ['ok', 'кабель не обнаружен'] : null };
      $('#wzSafe').innerHTML = w.g.safety.map((x) => { const t = stat[x.id]; return `<li class="${t ? t[0] : ''}"><span>${E.esc(x.text)}</span>${t ? `<em>${t[1]}</em>` : ''}</li>`; }).join('');
      $('#wzNext').disabled = !$('#wzOk').checked || !!s.problems.length;
      $('#wzPw').textContent = s.problems.length ? s.problems.join(' ') : s.power.on_ac && s.power.has_battery !== false ? 'Ноутбук заряжается: это можно. Если на графике будет сильная помеха от сети, выньте зарядку.' : '';
    };
    shell(`<h3>Перед включением записи</h3><ul class="wz-safe" id="wzSafe"></ul><div class="mut" id="wzPw"></div>
      <label class="switch"><input type="checkbox" id="wzOk"><i></i><span>Всё это выполнено, участник готов</span></label>
      <p class="mut">При боли, жжении или раздражении сразу остановите запись и снимите электроды.</p>`,
    `<button class="btn ghost" id="wzSim" title="Проверить порядок действий без платы">Без платы, на симуляторе</button><button class="btn" id="wzNext" disabled>Подключить плату</button>`);
    paint(); $('#wzOk').onchange = paint;
    poll = setInterval(async () => { try { const s = await E.api('/api/prep'); if (!w || w.step !== 2) return; Object.assign(w.st, { power: s.power, usb: s.usb, problems: s.problems }); paint(); } catch (e) { /* сервер перезапускается */ } }, 1500);
    $('#wzNext').onclick = () => { w.sim = false; w.ok = true; go(3); };
    $('#wzSim').onclick = () => { w.sim = true; go(3); };
  }

  // ---------- 4. сигнал ----------
  function signal() {
    const m = M();
    shell(`<div class="wz-two wide"><div class="panel wz-live"><canvas id="wzCv"></canvas></div><div><h3 id="wzH">Подключение</h3><div id="wzChk" class="wz-chk"></div><div id="wzStage"></div><p class="mut" id="wzNote"></p></div></div>`,
      `<button class="btn ghost hidden" id="wzRetry">Повторить</button><button class="btn" id="wzStart" disabled>${icon('play')}<span>Начать</span></button>`);
    const row = (lv, t, x) => `<div class="ck ${lv}"><i></i><div><b>${E.esc(t)}</b>${x ? `<span>${E.esc(x)}</span>` : ''}</div></div>`;
    const connect = async () => {
      const tok = w; $('#wzRetry').classList.add('hidden'); $('#wzH').textContent = 'Подключение';
      $('#wzChk').innerHTML = row('wait', w.sim ? 'Включаю симулятор' : 'Ищу плату по Bluetooth', w.sim ? '' : 'Обычно это занимает до 15 секунд.');
      try {
        const s = E.state && E.state.source;
        if (w.sim) { if (!s || s.kind !== 'simulator') E.applyState(await E.api('/api/source', { kind: 'simulator' })); }
        else E.applyState(await E.api('/api/board/connect', {}));
        if (w !== tok) return;
        const cur = await E.api('/api/prep');
        if (!w.sim && !w.ok && cur.ready_montage !== m.id) { E.toast('Плату подключали заново: проверьте безопасность ещё раз'); w.step = 2; draw(); return; }  // за человека не подтверждаем
        const safe = {}; if (w.ok) w.g.safety.forEach((x) => (safe[x.id] = true));
        if (!(w.opt.repeat && cur.ready_montage === m.id)) await E.api('/api/prep/confirm', { protocol: w.p.id, montage: m.id, safety: safe });
        await E.refresh();
      } catch (e) {
        if (w !== tok || w.step !== 3) return;
        $('#wzH').textContent = 'Не получилось'; $('#wzChk').innerHTML = row('bad', e.message); $('#wzRetry').classList.remove('hidden'); if (!w.sim) E.cue.say('nolink'); return;
      }
      if (w !== tok || w.step !== 3) return;
      $('#wzH').textContent = 'Проверка сигнала';
      let told = '', since = Date.now(); E.cue.prepare(w.p).then(() => { if (w === tok && w.step === 3 && !told) E.cue.say('signal'); });
      const tick = async () => {
        let c; try { c = await E.api('/api/prep/signal'); } catch (e) { c = { ready: false, items: [{ level: 'bad', title: e.message }], channels: [] }; }
        if (w !== tok || w.step !== 3) return;
        $('#wzChk').innerHTML = [...c.items.map((i) => row(i.level, i.title, i.level === 'bad' && c.action ? '' : i.text)), ...c.channels.map((x) => row(x.level, `${x.name} (${x.pin})`, x.level === 'ok' ? x.text : x.title))].join('')
          + (c.action ? `<div class="wz-act"><b>${E.esc(c.action.title)}</b><span>${E.esc(c.action.text)}</span></div>` : '');
        $('#wzStart').disabled = !c.ready;
        if (c.ready && told !== 'good' && Date.now() - since > 3500) { told = 'good'; E.cue.say('good'); } else if (!c.ready && !told && Date.now() - since > 15000) { told = 'bad'; E.cue.say('bad'); }
        $('#wzNote').textContent = w.sim ? E.demo.on() ? '' : 'Сигнал симулятора. Запись будет помечена как синтетика.' : c.ready && m.signal === 'eeg' && !c.items.some((i) => i.id === 'eyes') && m.names.some((n) => /^Fp/.test(n)) ? 'Моргните: на графике должен появиться большой всплеск.' : c.note || '';
      };
      await tick(); poll = setInterval(tick, 1000);
    };
    $('#wzRetry').onclick = connect;
    $('#wzStart').onclick = E.guard(async () => {
      $('#wzStart').disabled = true; if (w.p.continuous && !E.cue.on) { E.cue.set(true); E.paintVoice(); }  // без голоса такой опыт не проводится
      await E.cue.prepare(w.p); E.cue.stop();
      const cur = w, { p, opt } = w;
      try {
        if (opt.start) { E.closeWizard(); await opt.start(); return; }
        const flagged = E.cueable(p) && E.cue.on, ov = { ...(opt.overrides || {}), ...(flagged ? { voice_cues: true } : {}), ...(p.staged && $('#wzFresh') && $('#wzFresh').checked ? { fresh: true } : {}) };
        for (let k = 0; ; k++) {  // короткий сбой сигнала в момент нажатия: дождаться и повторить самим
          try { const s = await E.api('/api/experiments/start', { id: p.id, overrides: ov, record: true }); w.stage = s.mi_stage; break; } catch (e) {
            if (e.status !== 428 || k >= 2 || w !== cur) throw e;
            for (let j = 0; j < 10 && w === cur; j++) { await new Promise((r) => setTimeout(r, 800)); if ((await E.api('/api/prep/signal')).ready) break; }
          }
        }
        E.closeWizard(); E.openRun(p, flagged, { montage: m.id, overrides: opt.overrides, stage: cur.stage });
      } catch (e) { if (w === cur && $('#wzStart')) $('#wzStart').disabled = false; throw e; }
    });
    if (w.p.staged) E.lamp.stageInfo(w, m.id); else if (!w.opt.start && w.g.guides[w.p.id]) $('#wzStage').innerHTML = `<h3>Что будет дальше</h3>${E.pathList(w.g.guides[w.p.id].timing.path.slice(1))}`;
    const live = () => { drawLive(m); raf = requestAnimationFrame(live); }; live();
    connect();
  }
  function drawLive(m) {
    const cv = $('#wzCv'); if (!cv || !E.buf) return;
    const { g, w: W, h, dpr } = CH.fit(cv); g.clearRect(0, 0, W, h);
    const N = Math.round(E.fs * 5), ch = m.channels.filter((c) => c < E.nch), lh = h / (ch.length || 1);
    ch.forEach((c, k) => {
      const a = E.buf[c]; let sd = 0, n = 0;
      for (let q = 0; q < N; q += 8) { const v = a[((E.total - 1 - q) % E.bufLen + E.bufLen) % E.bufLen]; sd += v * v; n++; }
      sd = Math.sqrt(sd / n) || 1; const sc = (lh * .42) / (4 * sd), step = N / W;
      g.strokeStyle = E.chColor(c); g.lineWidth = 1.3 * dpr; g.beginPath();
      for (let x = 0; x < W; x++) { const s = E.total - N + Math.floor(x * step); if (s < 0) continue; const y = Math.max(k * lh, Math.min((k + 1) * lh, lh * (k + .5) - a[s % E.bufLen] * sc)); x ? g.lineTo(x, y) : g.moveTo(x, y); }
      g.stroke(); CH.axisText(g, dpr, 12); g.textBaseline = 'top'; g.textAlign = 'left'; g.fillText(m.names[k], 12 * dpr, k * lh + 8 * dpr);
    });
  }
  // Сервер не пустил запись с платы без подготовки: открываем мастер для того же задания и после проверки повторяем запуск
  E.onPrepRequired = (path, body, need) => {
    if (w || !/\/start$|\/run$/.test(path)) return;
    const free = path === '/api/record/start', study = /\/api\/studies\/([^/]+)\/run/.exec(path), id = need || (study && study[1]) || (free ? 'rest' : body && body.id);
    if (!id) return;
    const plain = path === '/api/experiments/start' && body && !body.custom && !body.realtime_check;  // остальное запускается со своего экрана
    setTimeout(E.guard(async () => {
      const p = await E.findProtocol(id);
      if (plain && p) return E.openWizard(p, { overrides: body.overrides });
      E.openWizard(free ? { ...p, title: 'Свободная запись' } : p || { id, title: 'Подготовка' }, { start: async () => {
        if (free) { await E.api(path, body); await E.refresh(); E.toast('Запись идёт'); } else E.toast('Подготовка завершена: нажмите «Начать» ещё раз'); } });
    }), 50);
  };
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && w) E.closeWizard(); });
})();
