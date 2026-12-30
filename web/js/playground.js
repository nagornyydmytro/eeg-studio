// «Виртуальный полигон»: лампа, кнопка, предмет и игра внутри студии. Решения принимает сервер (playground.py), действий Windows здесь нет.
(function () {
  const E = EEG, root = $('#pgBox');
  let opt = null, src = null, scene = 'lamp', st = { phase: 'off' }, said = '';
  const api = (p, b) => E.api('/api/playground' + p, b);
  const HOW = { muscle: 'Короткое усилие — нажатие, долгое — удержание.', eyes: 'Переведите взгляд к краю экрана и верните в центр.', blink: 'Моргните два раза подряд. Одиночное моргание командой не считается.', mind: 'Удерживайте мысленную задачу, чтобы включить, и прекратите, чтобы выключить.' };
  const SIM = { muscle: [['hold', 'Напрячь мышцу']], mind: [['hold', 'Мысленная задача']], eyes: [['left', 'Взгляд влево'], ['right', 'Взгляд вправо'], ['blink', 'Моргнуть']], blink: [['double', 'Моргнуть дважды'], ['blink', 'Моргнуть один раз']] };

  const load = E.guard(async () => {
    opt = await api(''); st = opt.now;
    src = src || (opt.sources.find((s) => s.ready) || opt.sources[0]).id;
    if (st.source) { src = st.source; scene = st.scene; }
    draw();
  });
  function draw() {
    const s = opt.sources.find((x) => x.id === src), on = st.phase !== 'off';
    root.innerHTML = `<div class="panel pg-side"><div class="panel-t"><span>Чем управлять</span></div>
        <div class="seg wz-seg">${opt.sources.map((x) => `<button data-src="${x.id}" class="${x.id === src ? 'on' : ''}" ${on ? 'disabled' : ''}>${x.locked ? icon('lock') + ' ' : ''}${E.esc(x.title)}</button>`).join('')}</div>
        <p>${E.esc(s.label)}.</p>${s.why && !on ? `<p class="mut">${E.esc(s.why)}</p>` : `<p class="mut">${HOW[src]}</p>`}
        <div class="mc-actions">${on ? `<button class="btn ghost" id="pgStop">${icon('stop')}<span>Остановить</span></button><button class="btn ghost" id="pgAgain">${icon('replay')}<span>Откалибровать заново</span></button>`
          : s.ready ? `<button class="btn" id="pgGo">${icon('play')}<span>Откалибровать и начать</span></button>` : `<button class="btn" id="pgOpen"><span>${s.locked ? 'Перейти к обучению' : 'Подключить электроды'}</span></button>`}</div>
        <div class="panel-t"><span>Сцена</span></div><div class="pg-scenes">${opt.scenes.map((x) => `<button class="st-item ${x.id === scene ? 'on' : ''}" data-scene="${x.id}">${E.esc(x.title)}</button>`).join('')}</div>
        ${on && st.simulated ? `<div class="panel-t"><span>Синтетический сигнал</span></div><div class="mc-actions" id="pgSim">${SIM[src].filter(([a]) => a !== 'blink' || st.blink || src === 'blink').map(([a, t]) => `<button class="btn ghost" data-sim="${a}">${t}</button>`).join('')}</div>` : ''}</div>
      <div class="panel pg-main"><div class="pg-src" id="pgSrc"></div><div class="pg-stage" id="pgStage"></div><div class="lamp-bar hidden" id="pgBar"><i></i></div>${src === 'muscle' ? '<label class="pg-mark hidden" id="pgMark"><span>Порог</span><input type="range" min="30" max="90" step="5"></label>' : ''}<div class="lamp-st" id="pgSt" role="status"></div></div>`;
    $$('[data-src]', root).forEach((b) => (b.onclick = () => { src = b.dataset.src; draw(); }));
    $$('[data-scene]', root).forEach((b) => (b.onclick = E.guard(async () => { if (st.phase !== 'off') st = await api('/scene', { scene: b.dataset.scene }); scene = b.dataset.scene; draw(); })));
    const start = E.guard(async () => { const p = await E.findProtocol(s.protocol); await E.cue.prepare(p); said = ''; st = await api('/start', { source: src, scene }); draw(); });
    if ($('#pgGo')) $('#pgGo').onclick = start; if ($('#pgAgain')) $('#pgAgain').onclick = start;
    if ($('#pgStop')) $('#pgStop').onclick = E.guard(async () => { E.cue.stop(); await api('/stop', {}); await load(); });
    if ($('#pgOpen')) $('#pgOpen').onclick = E.guard(async () => { const p = await E.findProtocol(s.protocol); if (s.locked) return E.openProtocol(p.id); E.openWizard(p, { start: async () => { E.show('control'); tab('play'); } }); });
    $$('[data-sim]', root).forEach((b) => {
      const send = (on) => E.guard(() => api('/sim', { act: b.dataset.sim, on }))();
      if (b.dataset.sim !== 'hold') return (b.onclick = () => send(true));
      let down = false; const up = () => { if (down) { down = false; send(false); } };
      b.onpointerdown = (e) => { down = true; b.setPointerCapture(e.pointerId); send(true); }; b.onpointerup = b.onpointercancel = up;
      b.onkeydown = (e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { down = true; send(true); } }; b.onkeyup = b.onblur = up;
    });
    const mk = $('#pgMark input'); if (mk) mk.onchange = E.guard(() => api('/mark', { value: +mk.value / 100 }));
    paint();
  }
  const art = (s) => {
    const w = s.world;
    if (s.scene === 'lamp') return E.lamp.bulb(w.on);
    if (s.scene === 'button') return `<div class="pg-btn ${s.flash ? 'on' : ''}">${w.count}</div><div class="mut">нажатий</div>`;
    if (s.scene === 'toggle') return `<div class="pg-tog ${w.on ? 'on' : ''}"><i></i></div><div>${w.on ? 'Включено' : 'Выключено'}</div>`;
    if (s.scene === 'move') return `<div class="pg-row">${Array.from({ length: s.cells }, (_, i) => `<i class="${i === w.x ? 'on' : ''}"></i>`).join('')}</div>`;
    if (s.options.length) return `<div class="pg-opts">${s.options.map((t, i) => `<div class="${i === w.at ? 'at' : ''} ${i === w.picked ? 'on' : ''}">${E.esc(t)}</div>`).join('')}</div><div class="mut">${w.picked == null ? 'Пока не выбрано' : 'Выбрано: ' + E.esc(s.options[w.picked])}</div>`;
    return `<div class="pg-game" style="--n:${s.lanes}">${Array.from({ length: s.rows * s.lanes }, (_, k) => { const r = Math.floor(k / s.lanes), l = k % s.lanes; return `<i class="${w.star[0] === l && w.star[1] === r ? 'star' : ''} ${r === s.rows - 1 && l === w.lane ? 'on' : ''}"></i>`; }).join('')}</div><div class="mut">Подставьте цветную клетку под падающую. Поймано ${w.score}, пропущено ${w.missed}</div>`;
  };
  function paint() {
    const el = $('#pgStage'); if (!el) return;
    $('#pgSrc').textContent = st.phase === 'off' ? '' : `${st.label}`;
    $('#pgBar').classList.toggle('hidden', st.phase !== 'play' || st.mark == null);
    $('#pgBar i').style.width = Math.round(100 * (st.level || 0)) + '%';
    const mk = $('#pgMark'); if (mk) { mk.classList.toggle('hidden', st.phase !== 'play'); const r = $('input', mk); if (st.mark != null && document.activeElement !== r) r.value = Math.round(100 * st.mark); }
    if (st.phase === 'calib') { el.innerHTML = `<div class="run-cue small">${E.esc(st.cue)}</div><div class="run-timer">${E.fmtTime(st.left)}</div>`; $('#pgSt').textContent = st.bad || 'Калибровка: выполняйте команды'; return; }
    if (st.phase === 'play') { el.innerHTML = art(st); $('#pgSt').textContent = st.bad || (st.wait ? (st.source === 'eyes' ? 'Верните взгляд в центр' : 'Расслабьтесь, чтобы начать') : st.hold ? 'Команда распознана' : 'Готово к команде'); return; }
    el.innerHTML = st.phase === 'fail' ? E.empty('flag', 'Калибровка не удалась', st.why) : E.empty('target', st.why ? 'Полигон остановлен' : 'Виртуальный полигон', st.why || 'Команды двигают только рисунки внутри студии. Действия Windows отсюда не выполняются.');
    $('#pgSt').textContent = '';
  }
  // кадр после отрисовки лампы: для измерения задержки контура. Скрытая страница не рисует, такой кадр не подтверждается
  // считается только кадр, на котором это обновление последнее: заменённое до показа зритель не видел
  let hides = 0, last = null; document.addEventListener('visibilitychange', () => hides++);
  const ping = (t) => (E.pings || []).map((o) => [o.t3 - o.t0 - (o.p2 - o.p1) + Math.abs(t - o.t3) / 1000, o]).sort((a, b) => a[0] - b[0]).map((x) => x[1])[0];  // самая точная сверка часов для этого кадра
  const seen = (k) => { const h = hides; last = k; if (!document.hidden) requestAnimationFrame(() => requestAnimationFrame((_, t = performance.now()) => { if (h === hides && last === k && st.phase === 'play' && E.view === 'control' && !root.classList.contains('hidden')) api('/seen', { k, perf_ms: t, sync: ping(t) }).catch(() => {}); })); };
  setInterval(() => { if (!document.hidden && st.phase === 'play' && st.scene === 'lamp') E.syncClock(4); }, 8000);  // часы страницы и студии сверяются чаще: иначе измерение задержки теряет точность
  E.on('playground', (m) => {
    const was = st; st = m; if (m.scene) scene = m.scene;
    if (E.view !== 'control' || !opt || root.classList.contains('hidden')) return;
    if (m.phase === 'calib' && !m.bad && said !== m.cue_id) { said = m.cue_id; E.cue.fire('cls', { text: m.cue }); }
    if (m.phase === 'off' && was.phase !== 'off') return load();
    if (was.phase !== m.phase || was.source !== m.source) { if (was.phase === 'calib') E.cue.stop(); return draw(); }
    paint(); if (m.seen != null) seen(m.seen);
  });

  function tab(t) {
    $$('#ctlTabs .tab').forEach((b) => b.classList.toggle('on', b.dataset.t === t));
    root.classList.toggle('hidden', t !== 'play'); $('#ctlWin').classList.toggle('hidden', t === 'play');
    if (t === 'play') load();
  }
  $$('#ctlTabs .tab').forEach((b) => (b.onclick = () => tab(b.dataset.t)));
  E.on('view', (v) => { if (v === 'control') { if (!root.classList.contains('hidden')) load(); } else if (st.phase !== 'off') { E.cue.stop(); api('/stop', {}).catch(() => {}); } });
})();
