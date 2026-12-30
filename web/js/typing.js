// Экран «Печать» (Neural Typing): десять независимых режимов; сбор с автоматической разметкой, обучение по отдельным задачам,
// проверка (модель получает только сигнал EEG), применение (только демо без валидации).
// Нажатия отправляются ТОЛЬКО из поля студии и только пока идёт исследование; глобального перехвата клавиатуры нет.
(function () {
  const E = EEG;
  const FIELD = 'typing_field';
  const WF = [['collect', 'Собрать'], ['train', 'Обучить'], ['check', 'Проверить'], ['apply', 'Применить']];
  let info = null, mode = null, tab = 'collect', st = null, seq = 0, ackedFor = null, poll = null, mic = null;
  let cfg = { lang: E.lang === 'ru' ? 'ru' : 'en', source: 'words', corpus: '', n_items: 16, vocab_size: 4, store_text: false, microphone: false };
  let trainRes = null, sessions = null;

  const uid = () => 'ty' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8) + (seq++).toString(36);
  const client = () => ({ perf_ms: performance.now(), epoch: E.clockEpoch, seq: seq++, time_origin_ms: performance.timeOrigin, visibility: document.visibilityState });
  const running = () => st && ['running', 'paused', 'starting'].includes(st.status);

  const PHN = { prep: 'Подготовка', show: 'Показ', delay: 'Пауза', imagine: 'Мысль', think: 'Мысль', inner: 'Про себя', type: 'Печать', typing: 'Печать', read: 'Чтение', speak: 'Речь', rest: 'Отдых', cue: 'Задание', recall: 'Вспомнить', confirm: 'Ответ', answer: 'Ответ', hide: 'Скрыто' };
  async function load() {
    info = await E.api('/api/typing');
    st = info.state;
    if (!mode) mode = (new URLSearchParams(location.search).get('mode')) || info.modes[0].id;
    $('#tyTabs').innerHTML = WF.map(([k, t]) => `<button class="tab ${k === tab ? 'on' : ''}" data-t="${k}">${t}</button>`).join('');
    $$('#tyTabs .tab').forEach((b) => (b.onclick = () => { tab = b.dataset.t; load(); }));
    $('#tyList').innerHTML = info.modes.map((m) => `<button class="st-item ${m.id === mode ? 'on' : ''}" data-id="${m.id}">
      <div class="t"><span>${E.esc(m.title)}</span><span class="tag">${m.typing ? 'клавиши' : m.mic ? 'речь' : 'мысль/чтение'}</span></div>
      <div class="s">${E.esc(m.summary)}</div></button>`).join('');
    $$('#tyList .st-item').forEach((b) => (b.onclick = () => { if (running()) return E.toast('Исследование идёт: завершите его', true); mode = b.dataset.id; load(); }));
    await render();
    startPoll();
  }

  const M = () => info.modes.find((m) => m.id === mode);
  const tag = (t, c) => `<span class="tag ${c || ''}">${E.esc(t)}</span>`;

  async function render() {
    const m = M();
    if (!m) return;
    if (running() && st.mode === mode && tab === 'collect') return renderRun();
    const d = $('#tyDetail');
    if (tab === 'collect') d.innerHTML = collectHTML(m), bindCollect(m);
    else if (tab === 'train') await trainPanel(m);
    else if (tab === 'check') await checkPanel(m);
    else await applyPanel(m);
  }

  // ---------------- сбор ----------------
  function collectHTML(m) {
    const langs = Object.entries(info.langs).map(([k, v]) => `<button data-l="${k}" class="${cfg.lang === k ? 'on' : ''}">${E.esc(v)}</button>`).join('');
    const srcs = m.unit === 'passage' ? Object.entries(info.sources) : [['words', info.sources.words], ['custom', info.sources.custom]];
    const corp = info.corpora.filter((c) => c.lang === cfg.lang);
    const runs = info.runs.filter((r) => r.mode === m.id && ['interrupted', 'aborted'].includes(r.status) && r.next_item < r.n_items);
    return `
      <div class="st-head"><h2>${E.esc(m.title)}</h2><p>${E.esc(m.task_human)}</p></div>
      <div class="warnbox">Метка: ${E.esc(m.label_what)}. Заданное слово — известная инструкция, а не доказанное содержимое мысли.${m.mic ? ' Микрофон выключен, пока вы его не включите.' : ''}</div>
      <div class="panel"><div class="panel-t"><span>Параметры</span><span class="mut">электроды: ${m.montage.map(E.esc).join(' ')}</span></div>
        <div class="st-form ty-cfg">
          <label>Язык</label><div class="seg" id="tyLang">${langs}</div>
          ${m.unit === 'char' ? '' : `<label>Источник текста</label><select id="tySrc">${srcs.map(([k, v]) => `<option value="${k}" ${cfg.source === k ? 'selected' : ''}>${E.esc(v)}</option>`).join('')}</select>`}
          ${cfg.source === 'custom' && m.unit !== 'char' ? `<label>Свой корпус</label><select id="tyCorp">${corp.map((c) => `<option value="${c.id}" ${cfg.corpus === c.id ? 'selected' : ''} translate="no">${E.esc(c.name)} (${c.n_words})</option>`).join('') || '<option value="">нет корпусов</option>'}</select>` : ''}
          <label>Заданий</label><input class="num" id="tyN" type="number" min="4" max="400" value="${cfg.n_items}">
          ${m.unit === 'passage' && m.id !== 'recall' ? '' : `<label>Размер словаря</label><input class="num" id="tyV" type="number" min="2" max="12" value="${cfg.vocab_size}">`}
        </div>
        <label class="switch" style="margin-top:.7rem"><input type="checkbox" id="tyStore" ${cfg.store_text ? 'checked' : ''}><i></i><span>Сохранять введённые символы (локально). Выключено: пишутся только код клавиши, время и «верно/неверно»</span></label>
        ${m.mic ? `<label class="switch" style="margin-top:.5rem"><input type="checkbox" id="tyMic" ${cfg.microphone ? 'checked' : ''}><i></i><span>Записывать речь с микрофона во время исследования (${info.audio.available ? 'распознавание: ' + E.esc(info.audio.engine) : 'модели распознавания нет: только запись звука'})</span></label>` : ''}
        <div class="mc-actions" style="margin-top:.9rem"><button class="btn" id="tyStart">${icon('play')}<span>Начать исследование</span></button></div>
      </div>
      ${m.phases.length > 1 ? `<div class="panel"><div class="panel-t"><span>Ход задания</span><span class="mut">секунды · яркие участки идут в обучение</span></div>
        <div class="tl">${m.phases.map((p) => `<div class="tl-s ${m.hidden.includes(p.phase) ? '' : 'win'}" style="flex:${Math.max(p.s, 0.6)}"><i></i><b>${p.s} с</b><span>${E.esc(E.PHN[p.phase] || p.phase)}</span></div>`).join('')}</div></div>` : ''}
      ${cfg.source === 'custom' || true ? corpusPanel() : ''}
      ${runs.length ? `<div class="panel"><div class="panel-t"><span>Прерванные исследования</span><span class="mut">продолжение начинает новую запись, связанную с прежней</span></div>${runs.map((r) => `<div class="row"><span style="flex:1">${E.esc(r.lang)} · задание ${r.next_item} из ${r.n_items}</span><button class="btn sm ghost" data-resume="${r.run_id}">${icon('replay')}<span>Продолжить</span></button></div>`).join('')}</div>` : ''}`;
  }

  function corpusPanel() {
    return `<details class="adv"><summary>Свои тексты (корпус)</summary>
      <div class="st-form"><label>Название</label><input type="text" id="tyCName" maxlength="40"><label>Текст</label><textarea id="tyCText" rows="4" style="width:100%;background:var(--s2);border:1px solid var(--line);border-radius:8px;padding:.5rem;color:var(--tx)"></textarea></div>
      <div class="mc-actions"><button class="btn sm ghost" id="tyCAdd">${icon('check')}<span>Сохранить корпус для выбранного языка</span></button></div>
      ${info.corpora.map((c) => `<div class="row"><span style="flex:1">${E.who(c.name)} · ${E.esc(c.lang)} · ${c.n_words} слов</span><button class="btn sm ghost" data-cdel="${c.id}">${icon('trash')}</button></div>`).join('')}</details>`;
  }

  function bindCollect(m) {
    $$('#tyLang button').forEach((b) => (b.onclick = () => { cfg.lang = b.dataset.l; cfg.corpus = ''; render(); }));
    const src = $('#tySrc'); if (src) src.onchange = () => { cfg.source = src.value; render(); };
    const cp = $('#tyCorp'); if (cp) cp.onchange = () => { cfg.corpus = cp.value; };
    $('#tyN').onchange = (e) => (cfg.n_items = +e.target.value);
    const v = $('#tyV'); if (v) v.onchange = (e) => (cfg.vocab_size = +e.target.value);
    $('#tyStore').onchange = (e) => (cfg.store_text = e.target.checked);
    const mi = $('#tyMic'); if (mi) mi.onchange = (e) => (cfg.microphone = e.target.checked);
    $('#tyStart').onclick = E.guard(() => start(m));
    $$('[data-resume]').forEach((b) => (b.onclick = E.guard(() => start(m, b.dataset.resume))));
    const add = $('#tyCAdd');
    if (add) add.onclick = E.guard(async () => {
      const r = await E.api('/api/typing/corpora', { name: $('#tyCName').value, lang: cfg.lang, text: $('#tyCText').value });
      cfg.source = 'custom'; cfg.corpus = r.id; E.toast('Корпус сохранён'); await load();
    });
    $$('[data-cdel]').forEach((b) => (b.onclick = E.guard(async () => { await E.api('/api/typing/corpora/' + b.dataset.cdel, undefined, 'DELETE'); await load(); })));
  }

  async function start(m, resume) {
    const body = { mode: m.id, lang: cfg.lang, source: m.unit === 'char' ? 'words' : cfg.source, corpus_id: cfg.corpus || null, n_items: cfg.n_items, vocab_size: cfg.vocab_size,
      store_text: cfg.store_text, microphone: cfg.microphone && m.mic };
    if (resume) Object.assign(body, { resume_run: resume });
    if (body.microphone) await startMic();  // разрешение запрашивается по явному действию пользователя
    try { st = await E.api('/api/typing/start', body); } catch (e) { stopMic(); throw e; }  // без исследования микрофон не остаётся включённым
    await E.refresh().catch(() => {});
    renderRun();
    startPoll();
  }

  // ---------------- экран исследования ----------------
  function renderRun() {
    const d = $('#tyDetail');
    if (!d.querySelector('#tyStage')) {
      d.innerHTML = `<div class="ty-run"><div class="ty-top"><div class="pbar"><span id="tyPh"></span><div class="track"><i id="tyBar" style="width:0"></i></div><span id="tyPct" class="mut"></span></div></div>
        <div id="tyStage" class="ty-stage"></div>
        <div class="ty-field"><input id="tyIn" type="text" autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Поле ввода студии" placeholder="Поле ввода студии">
        <span class="mut" id="tyHint"></span></div>
        <div class="mc-actions"><button class="btn sm ghost" id="tyPause">${icon('pause')}<span>Пауза</span></button><button class="btn sm ghost" id="tyFin">${icon('check')}<span>Завершить</span></button><button class="btn sm ghost" id="tyAbort">${icon('stop')}<span>Прервать</span></button></div></div>`;
      const f = $('#tyIn');
      f.onkeydown = (e) => sendKey('key_down', e);
      f.onkeyup = (e) => sendKey('key_up', e);
      f.onpaste = (e) => e.preventDefault();  // вставка не является набором
      f.oninput = () => paint();
      $('#tyPause').onclick = E.guard(async () => { await E.api('/api/typing/pause', { on: st.status !== 'paused' }); });
      $('#tyFin').onclick = E.guard(async () => { await E.api('/api/typing/finish', { abort: false }); });
      $('#tyAbort').onclick = E.guard(async () => { await E.api('/api/typing/finish', { abort: true }); });
    }
    paint();
  }

  let lastItem = -1, lastPhase = '';
  function paint() {
    if (!st || !$('#tyStage')) return;
    const f = $('#tyIn');
    if (st.item !== lastItem || st.phase !== lastPhase) { f.value = ''; lastItem = st.item; lastPhase = st.phase; }
    $('#tyPh').textContent = (st.status === 'paused' ? 'Пауза · ' : '') + st.phase_title + ' · ' + Math.min(st.item + 1, st.n_items) + '/' + st.n_items;
    $('#tyBar').style.width = (st.progress * 100).toFixed(1) + '%';
    $('#tyPct').textContent = (st.progress * 100).toFixed(0) + '%';
    $('#tyPause').querySelector('span').textContent = st.status === 'paused' ? 'Продолжить' : 'Пауза';
    const typing = st.phase === 'typing' && st.typing && st.status === 'running';
    f.readOnly = !typing;
    f.classList.toggle('off', !typing);
    $('#tyHint').textContent = typing ? 'печатайте текст выше' : (st.typing || st.mode === 'imagined_typing' ? 'не нажимайте клавиши' : '');
    const stage = $('#tyStage');
    if (st.phase === 'guess' || st.phase === 'confirm') return guessHTML(stage);
    if (st.text != null && st.phase !== 'prep') {
      const v = f.value, t = st.text;
      let wordStart = 0, wi = 0;
      for (let i = 0; i < Math.min(v.length, t.length); i++) if (t[i] === ' ') { wi++; }
      const words = t.split(' ');
      let pos = 0, html = '';
      words.forEach((w, k) => {
        let wh = '';
        for (let i = 0; i < w.length; i++, pos++) {
          const typed = pos < v.length;
          const cls = typed ? (v[pos] === t[pos] ? 'ok' : 'bad') : pos === v.length ? 'cur' : '';
          wh += `<span class="c ${cls}">${E.esc(w[i])}</span>`;
        }
        html += `<span class="w ${k === wi && typing ? 'cw' : ''}">${wh}</span>`;
        if (k < words.length - 1) { const typed = pos < v.length; html += `<span class="c sp ${typed ? (v[pos] === ' ' ? 'ok' : 'bad') : pos === v.length ? 'cur' : ''}">&nbsp;</span>`; pos++; }
      });
      stage.innerHTML = `<div translate="no" class="ty-text ${st.unit === 'char' ? 'big' : ''}">${html}</div>`;
    } else {
      const hint = { prep: 'Приготовьтесь', delay: 'Ждите', imagine: st.unit === 'free' ? 'Думайте о слове из списка' : 'Проговорите про себя', rest: 'Пауза', typing: 'Печатайте по памяти' }[st.phase] || '';
      stage.innerHTML = `<div class="ty-blank">${E.esc(hint)}</div>${st.unit === 'free' && st.vocab ? `<div class="ty-vocab">${st.vocab.map((w) => `<span class="gchip">${E.esc(w)}</span>`).join(' ')}</div>` : ''}`;
    }
    if (st.stimulus_event && st.stimulus_event !== ackedFor && st.text != null) ack(st);
  }

  function ack(s) {
    ackedFor = s.stimulus_event;
    const ref = s.stimulus_event, ph = s.phase, tr = s.item;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const perf = performance.now();
      if (!E.state || !E.state.recording) return;
      E.api('/api/events', { kind: 'render_ack', run_id: E.state.recording.run_id, ref_event_id: ref, label_source: 'system', provenance: 'system', source_role: 'studio_ui',
        phase: ph, trial: tr, client: { perf_ms: perf, epoch: E.clockEpoch, seq: seq++, time_origin_ms: performance.timeOrigin, visibility: document.visibilityState } }).catch(() => {});
    }));
  }

  function guessHTML(stage) {
    const g = st.guess;
    const vocab = st.vocab || [];
    if (st.phase === 'confirm' || !g) {
      stage.innerHTML = `<div class="ty-blank">Какое слово вы думали?</div><div class="ty-vocab">${vocab.map((w) => `<button class="btn sm ghost" translate="no" data-w="${E.esc(w)}">${E.esc(w)}</button>`).join(' ')}<button class="btn sm ghost" data-v="unsure">Не уверен</button></div>`;
    } else {
      const probs = Object.entries(g.probs || {});
      stage.innerHTML = `<div class="ty-guess"><div class="ty-blank">${g.abstain ? 'Отказ: низкая уверенность' : `<span translate="no">${E.esc(g.top)}</span>`}</div>
        <div class="mut">${g.source === 'demo' ? tag('ДЕМО · не EEG', 'sim') + ' ' + E.esc(g.note) : tag('только сигнал EEG') + ' порог ' + (g.threshold * 100).toFixed(0) + '%'}</div>
        ${probs.map(([w, p]) => `<div class="pbar im"><span translate="no">${E.esc(w)}</span><div class="track"><i style="width:${(p * 100).toFixed(0)}%"></i></div><span>${(p * 100).toFixed(0)}%</span></div>`).join('')}
        <div class="mc-actions"><button class="btn sm" data-v="yes">Верно</button><button class="btn sm ghost" data-v="no">Неверно</button><button class="btn sm ghost" data-v="unsure">Не уверен</button></div>
        <div class="ty-vocab mut">Исправить: ${vocab.map((w) => `<button class="btn sm ghost" translate="no" data-w="${E.esc(w)}">${E.esc(w)}</button>`).join(' ')}</div></div>`;
    }
    $$('#tyStage [data-v]').forEach((b) => (b.onclick = E.guard(() => E.api('/api/typing/answer', { value: b.dataset.v }))));
    $$('#tyStage [data-w]').forEach((b) => (b.onclick = E.guard(() => E.api('/api/typing/answer', { value: 'word', word: b.dataset.w }))));
  }

  function sendKey(kind, e) {
    if (!running() || !st || !E.state || !E.state.recording) return;
    if (e.isComposing || e.repeat && kind === 'key_down') return;
    const printable = e.key && e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey;
    if (st.phase === 'typing' && st.typing && (e.key === 'Enter' || e.key === 'Tab')) e.preventDefault();
    const payload = { code: e.code, field_id: FIELD };
    if (kind === 'key_down' && printable) payload.ch = e.key;  // символ нужен серверу для проверки; без согласия он НЕ сохраняется
    E.api('/api/events', { kind, run_id: E.state.recording.run_id, event_id: uid(), label_source: 'physical_action', provenance: 'observed',
      source_role: 'studio_text_field', focused: document.activeElement === e.target, payload, client: client() }).catch(() => {});
  }

  // ---------------- микрофон (только «Чтение вслух», только по явному включению) ----------------
  async function startMic() {
    if (!navigator.mediaDevices || !window.MediaRecorder) throw new Error('микрофон недоступен в этом браузере');
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const rec = new MediaRecorder(stream);
    rec.ondataavailable = async (ev) => {
      if (!ev.data || !ev.data.size) return;
      const buf = new Uint8Array(await ev.data.arrayBuffer());
      let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
      E.api('/api/typing/audio', { mime: ev.data.type || rec.mimeType, data: btoa(s) }).catch(() => {});
    };
    mic = { stream, rec };
    rec.start(1000);
  }
  function stopMic() { if (mic) { try { mic.rec.state !== 'inactive' && mic.rec.stop(); } catch (e) { /* уже остановлен */ } mic.stream.getTracks().forEach((t) => t.stop()); mic = null; } }

  // ---------------- состояние ----------------
  function onState(m) {
    st = m;
    if (m.final || !['running', 'paused', 'starting'].includes(m.status)) stopMic();
    if (E.view !== 'typing') return;
    if (m.final) { E.toast(m.status === 'finished' ? 'Исследование завершено и сохранено' : 'Исследование остановлено; прогресс сохранён'); lastItem = -1; return load(); }
    if (tab === 'collect' && mode === m.mode) renderRun();
  }
  E.on('typing_state', onState);
  function startPoll() { clearInterval(poll); poll = setInterval(async () => { if (E.view !== 'typing' || document.hidden) return; try { const d = await E.api('/api/typing'); if (d.state && JSON.stringify(d.state) !== JSON.stringify(st)) onState(d.state); else if (!d.state && running()) { st = null; load(); } } catch (e) { /* связь */ } }, 700); }

  // ---------------- обучение ----------------
  async function trainPanel(m) {
    const d = $('#tyDetail');
    sessions = await E.api('/api/typing/sessions');
    const mine = sessions.sessions.filter((s) => s.study_id === 'txt_' + m.id);
    const tasks = Object.entries(sessions.tasks).filter(([k, v]) => v.modes.includes(m.id));
    d.innerHTML = `<div class="st-head"><h2>${E.esc(m.title)}: обучение</h2><p>Классические модели — базовый уровень; оценка на независимых сеансах. Это не декодирование произвольного текста.</p></div>
      <div class="panel"><div class="panel-t"><span>Сеансы этого режима</span><span class="mut">${mine.length}</span></div>
        ${mine.map((s) => `<label class="check"><input type="checkbox" data-sid="${s.id}" checked><span style="flex:1">${E.esc(s.title || s.id)} · ${E.esc(s.language || '')} · ${(s.classes || []).length} классов</span>${tag(E.kindLabel(s.source_kind), s.source_kind === 'simulator' ? 'sim' : '')}</label>`).join('') || '<div class="mut">Сеансов нет: соберите их на вкладке «Собрать».</div>'}</div>
      <div class="panel"><div class="panel-t"><span>Задача</span></div><div class="st-form ty-cfg"><label>Классификация</label><select id="tyTask">${tasks.map(([k, v]) => `<option value="${k}">${E.esc(v.title)}</option>`).join('')}</select>
        <label>Окно, с</label><input class="num" id="tyWin" type="number" step="0.5" min="0.5" max="4" value="1"></div>
        <div class="mut" id="tyTaskDesc"></div>
        <div class="mc-actions"><button class="btn" id="tyTrain" ${mine.length ? '' : 'disabled'}>${icon('chip')}<span>Обучить и проверить честность</span></button><button class="btn ghost" id="tyDec" ${mine.length > 1 ? '' : 'disabled'}><span>Сравнить: EEG, текст, вместе</span></button></div>
        <div class="pbar" id="tyTProg" style="display:none"><span id="tyTMsg">Обучение</span><div class="track"><i id="tyTBar" style="width:0"></i></div><span id="tyTPct"></span></div></div>
      <div id="tyResult"></div>`;
    const sel = $('#tyTask'); const desc = () => { const t = sessions.tasks[sel.value]; $('#tyTaskDesc').textContent = t ? t.desc : ''; };
    sel.onchange = desc; desc();
    $('#tyTrain').onclick = E.guard(async () => {
      const ids = $$('#tyDetail [data-sid]').filter((x) => x.checked).map((x) => x.dataset.sid);
      const params = { win_s: +$('#tyWin').value, step_s: 0.5 };
      if (sel.value === 'word_groups') {
        const words = [...new Set(mine.flatMap((s) => s.classes || []))].sort();
        params.groups = { g1: words.slice(0, Math.ceil(words.length / 2)), g2: words.slice(Math.ceil(words.length / 2)) };
      }
      await E.api('/api/typing/train', { task: sel.value, sessions: ids, params });
      $('#tyTProg').style.display = '';
      const tick = async () => {
        const s = await E.api('/api/train/state');
        $('#tyTBar').style.width = (s.progress * 100) + '%'; $('#tyTMsg').textContent = s.message || '';
        if (s.running) return setTimeout(tick, 600);
        if (s.error) return E.toast(s.error, true);
        trainRes = await E.api('/api/train/result');
        resultHTML(trainRes);
      };
      tick();
    });
    $('#tyDec').onclick = E.guard(async () => {
      const ids = $$('#tyDetail [data-sid]').filter((x) => x.checked).map((x) => x.dataset.sid);
      $('#tyResult').innerHTML = '<div class="mut">Расчёт…</div>';
      let r; try { r = await E.api('/api/typing/decoders', { sessions: ids, win_s: +$('#tyWin').value }); } catch (e) { $('#tyResult').innerHTML = ''; throw e; }
      const nm = { eeg_only: 'Только EEG', text_only: 'Только текст', combined: 'EEG и текст вместе' }, a = r.eeg_adds_to_text, pc = (v) => (v * 100).toFixed(0) + '%';
      $('#tyResult').innerHTML = `<div class="panel"><div class="panel-t"><span>Одни и те же ${r.n_trials} испытаний последнего сеанса</span><span class="mut">шанс ${pc(r.chance)}</span></div>
        <div class="lab-scroll"><table class="lab-tbl"><tr><th>Подход</th><th>Точность</th><th>Ошибка слов (WER)</th><th>Ошибка букв (CER)</th></tr>${Object.entries(r.results).map(([k, v]) => `<tr><td>${nm[k]}</td><td>${pc(v.balanced_accuracy)}</td><td>${pc(v.wer)}</td><td>${pc(v.cer)}</td></tr>`).join('')}</table></div>
        <div class="mut">EEG помог в ${a.better} испытаниях, помешал в ${a.worse}; p = ${a.p_value.toFixed(3)}. ${a.supported ? 'Польза EEG сверх текста поддержана.' : 'Польза EEG сверх текста не показана.'}</div>
        ${r.warnings.map((w) => `<div class="warnbox">${E.esc(w)}</div>`).join('')}</div>`;
    });
    if (trainRes && trainRes.study_id === 'txt_' + m.id) resultHTML(trainRes);
  }

  function resultHTML(r) {
    const t = r.test, c = r.typing_checks || {};
    const row = (name, v) => `<div class="row"><span style="flex:1">${E.esc(name)}</span>${v}</div>`;
    const stat = (s) => tag(s || 'NOT_TESTED', s === 'PASS' ? '' : s === 'FAIL' ? 'warn' : 'sim');
    $('#tyResult').innerHTML = `
      <div class="panel"><div class="panel-t"><span>Независимая оценка</span><span class="mut">${E.esc(r.task || '')} · ${E.esc(r.study_id)}</span></div>
        <div class="viz-kpis">${row('Сбалансированная точность', `<b>${(t.balanced_accuracy * 100).toFixed(1)}%</b>`)}${row('Шанс', (t.chance * 100).toFixed(1) + '%')}
        ${row('Перестановочный тест p', t.permutation && t.permutation.p_value != null ? t.permutation.p_value.toFixed(3) : '—')}${row('Валидирована', r.validated ? 'да' : 'нет')}</div>
        ${(r.validation_notes || []).map((n) => `<div class="mut">• ${E.esc(n)}</div>`).join('')}
        ${r.source_kind === 'simulator' ? `<div class="warnbox ann-sim">Синтетика: данные симулятора, не ЭЭГ человека</div>` : ''}</div>
      <div class="panel"><div class="panel-t"><span>Проверки научной честности</span><span class="mut">${(c.flags || []).length ? 'флаги: ' + (c.flags || []).join(', ') : 'флагов нет'}</span></div>
        ${row('Утечка между train и test', stat((c.leakage || {}).status))}${row('Запоминание порядка слов', stat((c.order_memorization || {}).status))}
        ${row('Нажатия пальцев в окнах', `${(c.finger_activity || {}).windows_with_key ?? '—'} из ${(c.finger_activity || {}).windows ?? '—'}`)}
        ${row('Мышечная проба (EMG)', stat(((c.muscle_artifact_probe || {}).flagged) ? 'FAIL' : 'PASS'))}${row('Глазная проба (EOG)', stat(((c.eye_artifact_probe || {}).flagged) ? 'FAIL' : 'PASS'))}
        ${row('Реакция на стимул (первые 1.5 с)', stat(((c.stimulus_reaction || {}).flagged) ? 'FAIL' : 'PASS'))}${row('Перенос между днями', stat((c.cross_day || {}).status))}
        ${row('Неизвестные слова и отказ', stat((c.unknown_words || {}).status))}</div>`;
  }

  // ---------------- проверка и применение ----------------
  async function checkPanel(m) {
    const av = (await E.api('/api/typing/sessions')).decoders;
    $('#tyDetail').innerHTML = `<div class="st-head"><h2>${E.esc(m.title)}: проверка</h2><p>Модель получает только сигнал EEG. Ожидаемое слово, порядок стимулов и введённый текст ей не передаются; предположение показывается с вероятностью и отказом.</p></div>
      <div class="panel"><div class="panel-t"><span>Подходы</span></div>
        <div class="row"><span style="flex:1">Только EEG</span>${tag(av.eeg_only.available ? 'доступно' : 'нет')}</div>
        <div class="row"><span style="flex:1">Только текст (частоты слов)</span>${tag(av.text_prior.available ? 'доступно' : 'нет')}</div>
        <div class="row"><span style="flex:1">Только языковая модель</span>${tag(av.language_model_only.available ? 'доступно' : 'не подключена', 'sim')}</div>
        <div class="row"><span style="flex:1">EEG и языковая модель вместе</span>${tag(av.combined.available ? 'доступно' : 'не подключена', 'sim')}</div>
        <div class="mut">Красивый или грамматичный текст не считается успехом декодирования EEG.</div></div>
      ${m.decoder ? `<div class="warnbox">В режиме «${E.esc(m.title)}» предположение появляется в самом исследовании (вкладка «Собрать»). Без совместимой модели оно помечено «ДЕМО · не EEG».</div>`
        : `<div class="mut">Для проверки собранных данных обучите модель на вкладке «Обучить», затем загрузите её в разделе «Модели» и запустите режим «Замкнутый контур» или «Свободная нейропечать».</div>`}`;
  }

  async function applyPanel(m) {
    const a = await E.api('/api/typing/apply');
    $('#tyDetail').innerHTML = `<div class="st-head"><h2>${E.esc(m.title)}: применение</h2><p>${E.esc(a.note)}</p></div>
      <div class="panel"><div class="panel-t"><span>Состояние</span>${tag(a.available ? 'вывод разрешён' : 'только демо и безопасный тест', a.available ? '' : 'sim')}</div>
        ${a.reasons.map((r) => `<div class="mut">• ${E.esc(r)}</div>`).join('') || '<div class="mut">Проверки пройдены.</div>'}</div>`;
  }

  E.on('view', (v) => { if (v === 'typing') E.guard(load)(); else { clearInterval(poll); } });
  E.on('profile', () => { if (E.view === 'typing') { trainRes = null; E.guard(load)(); } });
})();
