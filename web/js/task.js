// Задания с ответами: показ стимула по кадрам экрана, нажатия, подсказки в тренировке и сверка времени. Ряд стимулов приходит с сервера (tasks.py).
// Начало стимула и время ответа известны по часам браузера: задержки экрана, клавиатуры и звуковой карты сюда не входят.
(function () {
  const E = EEG, T = {};
  const tr = (s) => (E.t ? E.t(s) : s);
  // ---------- чистые правила (tests/js/task.test.mjs) ----------
  T.keyFor = (keys, code) => { const k = (keys || []).find((x) => x.code.includes(code)); return k ? k.id : null; };
  T.correct = (ans, resp) => (ans == null ? resp == null : resp != null && (ans === 'any' || ans === resp));
  T.nextSsd = (ssd, rule, stopped) => Math.min(rule.hi, Math.max(rule.lo, ssd + (stopped ? rule.step : -rule.step)));  // то же правило в tasks.py
  T.frames = (gaps) => {  // интервалы между кадрами: обычный, 95 %, самый долгий, опоздавшие
    if (!gaps.length) return { frames: 0, frame_ms: 0 };
    const s = [...gaps].sort((a, b) => a - b), at = (q) => s[Math.min(s.length - 1, Math.floor(q * s.length))], med = at(0.5), r = (v) => Math.round(v * 10) / 10;
    return { frames: gaps.length, frame_ms: r(med), p95_ms: r(at(0.95)), max_ms: r(s[s.length - 1]), late_frames: gaps.filter((g) => g > 1.5 * med).length };
  };
  T.feedback = (item, resp) => (T.correct(item.ans, resp) ? 'Верно' : resp == null ? 'Нужно было ответить' : item.ans == null ? 'Нажимать было не нужно' : 'Ошибка');
  E.task = T;

  // ---------- показ ----------
  const $ = (q) => document.querySelector(q);
  let S = null;  // состояние идущего задания
  const active = () => S && E.run && E.run.p.task && !document.querySelector('#runOverlay').classList.contains('hidden');
  const say = (text, cls) => { const f = $('#rNote'); if (f) { f.textContent = text ? tr(text) : ''; f.className = 'task-note' + (cls ? ' ' + cls : ''); } };
  const wipe = () => { const b = $('#rStim'); if (b) b.innerHTML = ''; };

  function begin(p) {
    S = { p, t: p.task, cur: null, gaps: [], last: 0, stimuli: 0, late: 0, hidden: 0, ssd: p.task.ssd ? p.task.ssd.start : null, lastTrial: -1, sync: -1e9, raf: 0 };
    const main = $('.run-main'); main.classList.add('has-task'); $('#runOverlay').classList.add('task-on');
    const box = document.createElement('div'); box.className = 'task-box'; box.id = 'rTask';
    box.innerHTML = `<div class="task-stim" id="rStim"></div><i class="task-dot"></i><div class="task-note" id="rNote" role="status"></div>`;
    main.appendChild(box);
    const keys = document.createElement('div'); keys.className = 'task-keys'; keys.id = 'rKeys';
    keys.innerHTML = S.t.keys.map((k) => `<button class="btn ghost" data-r="${k.id}" tabindex="-1"><kbd>${E.esc(tr(k.key))}</kbd><span>${E.esc(tr(k.label))}</span></button>`).join('');
    keys.querySelectorAll('[data-r]').forEach((b) => b.addEventListener('pointerdown', (e) => { e.preventDefault(); answer(b.dataset.r, e.timeStamp, 'click'); }));
    main.appendChild(keys);
    if (document.activeElement && document.activeElement.blur) document.activeElement.blur();  // пробел не должен нажимать кнопку на экране
    if (S.t.sound !== false) E.warmAudio && E.warmAudio();
    const loop = (ts) => { if (!S) return; if (S.last && !document.hidden && !E.run?.paused) S.gaps.push(ts - S.last); S.last = document.hidden ? 0 : ts; if (S.gaps.length > 200000) S.gaps.splice(0, 100000); frame(ts); S.raf = requestAnimationFrame(loop); };
    S.raf = requestAnimationFrame(loop);
  }
  T.end = () => {
    if (!S) return; cancelAnimationFrame(S.raf); S = null;
    document.querySelectorAll('#rTask, #rKeys').forEach((x) => x.remove());
    const m = $('.run-main'); if (m) m.classList.remove('has-task', 'in-trial'); const o = $('#runOverlay'); if (o) o.classList.remove('task-on');
  };

  const post = (kind, ref, perf, payload) => {
    const rec = E.state && E.state.recording; if (!rec) return;
    E.api('/api/events', { kind, run_id: rec.run_id, ref_event_id: ref.event_id, label_source: kind === 'response' ? 'physical_action' : 'system', provenance: kind === 'response' ? 'observed' : 'system', source_role: 'studio_ui', phase: ref.phase, trial: ref.trial,
      client: { perf_ms: perf, epoch: E.clockEpoch, seq: E.nextSeq(), time_origin_ms: performance.timeOrigin, visibility: document.visibilityState }, payload }).catch(() => {});
  };
  const frameMs = () => { const g = S.gaps.slice(-60).sort((a, b) => a - b); return g.length ? Math.round(g[g.length >> 1] * 10) / 10 : 16.7; };

  // Каждый кадр: включить стимул, отметить его начало на следующем кадре, убрать в срок
  function frame(ts) {
    const c = S.cur; if (!c) return;
    if (c.state === 'new') {
      if (c.item.v) { $('#rStim').innerHTML = E.stim(c.item.v); c.state = 'drawn'; return; }
      const s = E.playStim(c.item.a) && E.lastSound; c.state = 'sound'; c.on = s ? s.at : ts + 50; c.basis = 'audio';
    } else if (c.state === 'drawn') { c.on = ts; c.basis = 'raf'; c.state = 'shown'; }
    if (c.on && !c.sent && (c.basis === 'raf' || ts >= c.on)) {  // отметка о звуке уходит, когда он уже начался
      c.sent = true; S.stimuli++; const late = c.on - c.at; if (late > 3 * frameMs() + (c.basis === 'audio' ? 100 : 0)) S.late++;
      const pl = { basis: c.basis, frame_ms: frameMs(), late_ms: Math.round(late * 10) / 10 };
      if (c.item.stop && c.basis === 'raf') { E.playStim(c.item.a, c.on + S.ssd); pl.ssd_ms = Math.max(0, Math.round((E.lastSound.at - c.on) * 10) / 10); }
      post('render_ack', c.m, c.on, pl);
    }
    if (c.state === 'shown' && ts >= c.on + 1000 * c.item.dur - frameMs() / 2) { wipe(); c.state = 'gone'; }
    if (c.item.practice && c.item.say_at && c.on && !c.said && ts >= c.on + 1000 * c.item.say_at) {
      c.said = true; const ok = T.correct(c.item.ans, c.resp); say(T.feedback(c.item, c.resp), ok ? 'ok' : 'bad'); c.off = ts + 700;
    }
    if (c.off && ts >= c.off) { say(''); c.off = 0; }
  }
  function answer(id, ts, by) {
    const c = S && S.cur; if (!c || !c.on || c.closed || !id || E.run.paused || ['set', 'ref', 'out'].includes(c.item.role)) return;
    const rt = ts - c.on; if (rt < 0 || rt > 1000 * c.item.win || c.n >= 9) return;
    c.n++; if (c.n === 1) c.resp = id;
    post('response', c.m, ts, { resp: id, rt_ms: Math.round(rt * 10) / 10, n: c.n, by });
    const b = document.querySelector(`#rKeys [data-r="${id}"]`); if (b && c.item.practice) { b.classList.add('hit'); setTimeout(() => b.classList.remove('hit'), 150); }  // в основной части экран на нажатие не отвечает
  }
  addEventListener('keydown', (e) => {
    if (!active() || e.ctrlKey || e.altKey || e.metaKey) return;
    const id = T.keyFor(S.t.keys, e.code); if (!id) return;
    e.preventDefault(); if (!e.repeat) answer(id, e.timeStamp, 'key');
  }, true);
  addEventListener('keyup', (e) => { if (active() && T.keyFor(S.t.keys, e.code)) e.preventDefault(); }, true);
  document.addEventListener('visibilitychange', () => {  // без экрана задание не идёт: пауза, продолжает человек
    if (!document.hidden || !active() || E.run.paused) return; S.hidden++;
    E.api('/api/experiments/pause', { paused: true }).catch(() => {});
  });

  function timing(m) {
    const z = { ...T.frames(S.gaps), stimuli: S.stimuli, late_stimuli: S.late, hidden: S.hidden, lang: (document.documentElement.lang || 'ru').slice(0, 8) }, a = E.audioInfo && E.audioInfo();
    if (a) Object.assign(z, a);
    post('display_timing', m, performance.now(), z);
  }
  function close() { const c = S.cur; if (!c || c.closed) return; c.closed = true; if (c.item.stop && S.ssd != null) S.ssd = T.nextSsd(S.ssd, S.t.ssd, c.resp == null); if (c.state !== 'gone' && c.item.v) { wipe(); c.state = 'gone'; } }

  // Событие опыта. true — экраном распоряжается задание
  T.event = (m) => {
    if (m.kind === 'finished' || m.kind === 'aborted') { T.end(); return false; }
    if (!E.run || !E.run.p.task) return false;
    if (!S) begin(E.run.p);
    if (m.kind === 'segment_end') { if (m.phase === 'cue') close(); return false; }
    if (m.kind !== 'segment_start') return false;
    const main = $('.run-main'), cue = $('#rCue'), sub = $('#rSub'), trial = m.phase === 'cue' || m.phase === 'rest';
    main.classList.toggle('in-trial', trial);
    if (m.phase === 'break') { say(''); wipe(); S.cur = null; cue.textContent = tr(m.cue); cue.className = 'run-cue small'; sub.textContent = ''; $('#rIco').style.visibility = 'hidden'; return true; }
    if (m.phase === 'cue' && m.item) { if (S.cur) { close(); if (S.cur.off) say(''); } S.cur = { m, item: m.item, at: performance.now(), state: 'new', n: 0, resp: null }; S.lastTrial = m.trial; return true; }
    if (m.phase === 'rest') { if (performance.now() - S.sync > 8000) { S.sync = performance.now(); E.syncClock(6); }  // частая сверка часов: без неё показ не привязать к отсчётам
      if (m.trial !== S.lastTrial && S.stimuli) timing(m); return true; }
    return false;
  };
})();
