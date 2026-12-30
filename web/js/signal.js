// Экран «Сигнал»: осциллограммы, голова 10–20, спектр, диапазоны, спектрограмма, настройки.
(function () {
  const E = EEG;
  const BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma'];
  const BAND_RU = { delta: 'дельта', theta: 'тета', alpha: 'альфа', beta: 'бета', gamma: 'гамма' };
  let lastT = performance.now(), headMode = 'contact', headBand = 'alpha';
  E.evMarks = []; // {sample,label,color}

  // ---------- верхняя панель ----------
  function buildToggles() {
    const box = $('#chToggles'); box.innerHTML = '';
    for (let i = 0; i < E.nch; i++) {
      const b = document.createElement('button');
      b.className = 'ch-t' + (E.enabled[i] ? '' : ' off'); b.style.setProperty('--cc', `var(--c${i % 6})`);
      b.innerHTML = `<i></i>${E.esc(E.positions[i] || 'K' + (i + 1))}`; b.title = `Канал ${i + 1}`;
      b.onclick = () => { E.enabled[i] = !E.enabled[i]; buildToggles(); drawBands(); };
      box.appendChild(b);
    }
  }
  $('#pauseBtn').onclick = E.guard(async () => {
    const r = await E.api('/api/pause', { paused: !E.state.paused });
    E.state.paused = r.paused; syncBar();
  });
  $('#markBtn').onclick = E.guard(async () => { await E.api('/api/marker', { label: 'метка' }); });
  $('#recBtn').onclick = E.guard(async () => {
    if (E.state.recording) { await E.api('/api/record/stop', {}); E.toast('Запись сохранена'); }
    else await E.api('/api/record/start', {});
    await E.refresh();
  });
  function syncBar() {
    const s = E.state; if (!s) return;
    $('#pauseBtn').innerHTML = `${icon(s.paused ? 'play' : 'pause')}<span>${s.paused ? 'Продолжить' : 'Пауза'}</span>`;
    const rb = $('#recBtn'); rb.classList.toggle('on', !!s.recording);
    $('#recLabel').textContent = s.recording ? 'Идёт запись ' + E.fmtTime(s.recording.n / s.source.fs) : 'Записать';
    $('#recBtn').title = s.recording ? `подтверждено на диске ${E.fmtTime((s.recording.committed || 0) / s.source.fs)}, в очереди ${E.fmtTime((s.recording.pending || 0) / s.source.fs)}; разрывов ${s.recording.gaps || 0}` : '';
    const info = s.source;
    $('#srcName').textContent = info.kind === 'replay' ? `Запись · ${info.simulated ? 'синтетика' : E.kindLabel((info.note || '').replace('Источник записи: ', ''))}` : info.simulated ? 'Симулятор · синтетика' : info.name;
    replayBar(s);
    $('#srcChip .chip-dot').className = 'chip-dot' + (info.simulated ? ' sim' : '');
    $('#srcChip').title = [info.note, s.malformed ? `Нераспознанных пакетов: ${s.malformed}` : '', s.source_error].filter(Boolean).join('\n');
    if (s.battery != null) $('#srcName').textContent += ` · ${s.battery}%`;
    $('#lossChip').classList.toggle('hidden', !(performance.now() - (E.lossAt || -1e9) < 4000));
  }
  // ---------- панель воспроизведения (replay) ----------
  function replayBar(s) {
    let bar = $('#replayBar');
    if (!s.replay) { if (bar) bar.hidden = true; return; }
    if (!bar) {
      bar = document.createElement('div'); bar.id = 'replayBar'; bar.className = 'replay-bar';
      bar.innerHTML = `<button class="icon-btn" id="rpPlay"></button><span id="rpTime" class="mut"></span><input type="range" id="rpSeek" min="0" max="1000" value="0"><div class="seg" id="rpSpeed">${[0.5, 1, 2, 4].map((v) => `<button data-v="${v}">${v}×</button>`).join('')}</div><button class="btn ghost" id="rpBack">К симулятору</button>`;
      $('.scope-panel').appendChild(bar);
      $('#rpPlay').onclick = E.guard(async () => { const r = await E.api('/api/replay', { paused: !E.state.replay.paused }); E.state.replay = { ...E.state.replay, ...r }; syncBar(); });
      $('#rpSeek').onchange = E.guard(async (e) => { E.spec = []; await E.api('/api/replay', { seek: +e.target.value / 1000 }); });
      $('#rpSpeed').onclick = E.guard(async (e) => { const v = e.target.dataset.v; if (v) await E.api('/api/replay', { speed: +v }); });
      $('#rpBack').onclick = E.guard(async () => { await E.api('/api/source', { kind: 'simulator' }); await E.refresh(); });
    }
    bar.hidden = false;
    const r = s.replay;
    $('#rpPlay').innerHTML = icon(r.paused ? 'play' : 'pause');
    $$('#rpSpeed button').forEach((b) => b.classList.toggle('on', +b.dataset.v === r.speed));
    if (document.activeElement !== $('#rpSeek')) $('#rpSeek').value = Math.round((r.pos / (r.duration || 1)) * 1000);
    $('#rpTime').textContent = `${E.fmtTime(r.pos)} / ${E.fmtTime(r.duration)}`;
  }
  E.on('replay_pos', (m) => { if (E.state && E.state.replay) { E.state.replay.pos = m.pos; E.state.replay.duration = m.duration; E.state.replay.paused = m.paused; replayBar(E.state); } });
  E.on('replay_end', () => { if (Date.now() - (E._replayEndAt || 0) > 10000) E.toast('Воспроизведение закончилось'); E._replayEndAt = Date.now(); });
  E.on('state', (s) => { buildToggles(); syncBar(); drawHead(); });
  E.on('source', (m) => { E.spec = []; E.evMarks = []; E.quality = []; E.refresh(); });
  setInterval(() => { if (E.state) { if (E.state.recording && E.view === 'signal') { E.state.recording.n += 0; } syncBar(); } }, 500);
  E.on('recording_saved', () => E.refresh());
  E.on('marker', (m) => E.evMarks.push({ sample: m.sample, label: m.label, color: '--tx2' }));
  E.on('exp_event', (m) => {
    if (m.kind === 'segment_start' && m.phase === 'cue') E.evMarks.push({ sample: m.sample, label: m.label, color: '--c0' });
    if (m.kind === 'segment_start' && m.phase === 'rest') E.evMarks.push({ sample: m.sample, label: '', color: '--tx3' });
    E.evMarks = E.evMarks.filter((e) => e.sample > E.total - E.bufLen);
  });

  // ---------- осциллограммы и спектрограмма: viz/live.js ----------
  E.pickCh = (c) => { if (c === E.selCh) return; E.selCh = c; E.spec = []; specTitle(); drawBands(); };
  const specTitle = () => ($('#specCh').textContent = `${E.positions[E.selCh] || ''} · окно 4 с · нажмите на название канала слева, чтобы выбрать`);

  // ---------- голова 10–20 ----------
  const headBox = $('#head');
  let h3 = null, h3k = '';
  // Объёмная голова: цвет электрода — контакт; перерисовывается, только когда он изменился
  function solid() {
    if (!h3 || !h3.el.isConnected) { headBox.innerHTML = ''; h3k = ''; h3 = new VZ.Head3(headBox, { onPick: (n) => { const c = E.positions.indexOf(n); if (c >= 0) { E.pickCh(c); drawHead(); } } }); if (!h3.ok) { h3 = null; headMode = 'contact'; $('#headMode').value = ''; E.toast('Объёмная голова на этом компьютере недоступна, показана схема'); return drawHead(); } }
    const lv = E.positions.map((_, i) => (E.quality[i] || {}).level), k = JSON.stringify([E.positions, lv, E.selCh, E.enabled]); if (k === h3k) return; h3k = k;
    h3.set({ names: E.positions.filter((_, i) => E.enabled[i]), sel: E.positions[E.selCh], colors: Object.fromEntries(E.positions.map((n, i) => [n, E.css(lv[i] ? '--' + (lv[i] === 'good' || lv[i] === 'fair' ? lv[i] : 'poor') : '--tx3')])), bar: false });
  }
  let allPos = null;
  function drawHead() {
    if (!E.state) return;
    allPos = allPos || E.state.positions_all;
    const P = E.posCoords || (E.posCoords = {});
    const R = 100, cx = 120, cy = 124;
    const xy = (name) => (E.posXY && E.posXY[name]) || null;
    if (!E.posXY) { E.api('/api/experiments').then((r) => { E.posXY = r.positions; E.protocols = r; drawHead(); }); return; }
    if (headMode === '3d') return solid();
    const used = new Map(E.positions.map((p, i) => [p, i]));
    let s = `<svg viewBox="0 0 240 250">
      <circle cx="${cx}" cy="${cy}" r="${R + 6}" fill="none" stroke="var(--line-2)" stroke-width="1.5"/>
      <path d="M${cx - 16} ${cy - R - 3} L${cx} ${cy - R - 20} L${cx + 16} ${cy - R - 3}" fill="none" stroke="var(--line-2)" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M${cx - R - 6} ${cy - 14} q-10 4 -8 20 q2 14 8 14 M${cx + R + 6} ${cy - 14} q10 4 8 20 q-2 14 -8 14" fill="none" stroke="var(--line-2)" stroke-width="1.5" stroke-linecap="round"/>
      <path d="M${cx - R} ${cy} H${cx + R} M${cx} ${cy - R} V${cy + R}" stroke="var(--grid)" stroke-width="1"/>
      <circle cx="${cx}" cy="${cy}" r="${R * .55}" fill="none" stroke="var(--grid)"/>`;
    for (const [name, [x, y]] of Object.entries(E.posXY)) {
      if (used.has(name)) continue;
      const px = cx + x * R * .96, py = cy - y * R * .96;
      // подпись свободного электрода скрываем, только если она пересекается с подписью занятого (напр. Oz под Pz)
      const near = E.positions.some((u) => { const c = E.posXY[u]; return c && Math.abs(cx + c[0] * R * .96 - px) < 16 && Math.abs((cy - c[1] * R * .96 + 25) - (py - 8)) < 10; });
      s += `<g class="elec" data-pos="${name}" style="cursor:pointer"><circle cx="${px}" cy="${py}" r="4" fill="var(--s3)" stroke="var(--line-2)"/>${near ? '' : `<text x="${px}" y="${py - 8}" font-size="7.5" text-anchor="middle" fill="var(--tx3)">${name}</text>`}</g>`;
    }
    const pw = headMode === 'power' && E.bands ? E.bands[headBand] : null, top = pw ? Math.max(...pw, .01) : 1, lut = pw ? VZ.theme().lut : null;
    E.positions.forEach((name, i) => {
      const c = E.posXY[name]; if (!c) return;
      const px = cx + c[0] * R * .96, py = cy - c[1] * R * .96, col = `var(--c${i % 6})`;
      const q = E.quality[i], qc = !q ? 'var(--tx3)' : q.level === 'good' ? 'var(--good)' : q.level === 'fair' ? 'var(--fair)' : 'var(--poor)';
      if (pw) {
        const u = .12 + .76 * (pw[i] || 0) / top;
        s += `<g class="ch" data-ch="${i}" style="cursor:pointer;opacity:${E.enabled[i] ? 1 : .35}"><circle cx="${px}" cy="${py}" r="13" fill="${VZ.color(lut, u)}" stroke="${i === E.selCh ? 'var(--tx)' : 'var(--line-2)'}" stroke-width="${i === E.selCh ? 2.4 : 1.2}"/>
          <text x="${px}" y="${py + 3.4}" font-size="9" font-weight="700" text-anchor="middle" fill="${VZ.ink(lut, u)}">${Math.round(100 * pw[i])}</text><text x="${px}" y="${py + 25}" font-size="9" text-anchor="middle" fill="var(--tx)">${name}</text></g>`;
        return;
      }
      s += `<g class="ch" data-ch="${i}" style="cursor:pointer;opacity:${E.enabled[i] ? 1 : .35}">
        <circle cx="${px}" cy="${py}" r="14" fill="none" stroke="${qc}" stroke-width="2.2" stroke-dasharray="${q ? (q.score * 88).toFixed(0) + ' 88' : '4 4'}" transform="rotate(-90 ${px} ${py})"/>
        <circle cx="${px}" cy="${py}" r="10.5" fill="${col}"/>
        <text x="${px}" y="${py + 3.4}" font-size="9" font-weight="700" text-anchor="middle" fill="#0b0c0e">${i + 1}</text>
        <text x="${px}" y="${py + 25}" font-size="9" text-anchor="middle" fill="var(--tx)">${name}</text></g>`;
    });
    s += '</svg>';
    headBox.innerHTML = s;
    $$('.ch', headBox).forEach((g) => (g.onclick = (ev) => (headMode === 'power' ? (E.pickCh(+g.dataset.ch), drawHead()) : openPicker(+g.dataset.ch, ev))));
  }
  $('#headMode').onchange = (e) => { const v = e.target.value; if (h3) { h3.close(); h3 = null; } if (v === '3d') { headMode = v; $('#headHint').textContent = 'цвет — контакт'; return drawHead(); } headMode = v ? 'power' : 'contact'; headBand = v || headBand; $('#headHint').textContent = v ? 'доля мощности, %' : 'нажмите, чтобы изменить'; drawHead(); };
  function openPicker(ch, ev) {
    $$('.pop').forEach((p) => p.remove());
    const pop = document.createElement('div'); pop.className = 'pop';
    const names = Object.keys(E.posXY);
    pop.innerHTML = names.map((n) => `<button data-n="${n}" class="${E.positions[ch] === n ? 'on' : ''}">${n}</button>`).join('');
    document.body.appendChild(pop);
    const r = ev.currentTarget.getBoundingClientRect();
    pop.style.left = Math.max(8, Math.min(innerWidth - pop.offsetWidth - 8, r.left - 80)) + 'px';
    pop.style.top = Math.min(innerHeight - pop.offsetHeight - 8, r.bottom + 8) + 'px';
    pop.onclick = E.guard(async (e) => {
      const n = e.target.dataset.n; if (!n) return;
      const next = [...E.positions]; const j = next.indexOf(n); if (j >= 0) next[j] = next[ch]; next[ch] = n;
      await E.api('/api/positions', { positions: next }); pop.remove(); await E.refresh();
    });
    setTimeout(() => document.addEventListener('click', function f(e) { if (!pop.contains(e.target)) { pop.remove(); document.removeEventListener('click', f); } }), 0);
  }

  // ---------- спектр ----------
  function drawPsd() {
    const cv = $('#psd'); if (!E.psd) { CH.fit(cv); return; }
    const series = [];
    E.psd.psd.forEach((row, c) => { if (E.enabled[c]) series.push({ x: E.psd.freqs, y: row, color: E.chColor(c), width: 1.5 }); });
    const bands = Object.entries(E.state.bands).map(([n, [lo, hi]]) => [n, lo, hi]);
    CH.lines(cv, series, { xmin: 0, xmax: 60, xticks: 6, yticks: 4, bands, margin: { l: CH.s(36) } });
  }
  // ---------- диапазоны ----------
  function drawBands() {
    const cv = $('#bands'); const { g, w, h, dpr } = CH.fit(cv); g.clearRect(0, 0, w, h);
    if (!E.bands) return;
    const idx = [...Array(E.nch).keys()].filter((i) => E.enabled[i]);
    const lw = 44 * dpr, th = 16 * dpr, cw = (w - lw - 8 * dpr) / 5, rh = (h - th - 6 * dpr) / Math.max(1, idx.length);
    g.font = `${10.5 * dpr}px ${getComputedStyle(document.body).fontFamily}`; g.textBaseline = 'middle';
    BANDS.forEach((b, j) => { g.fillStyle = E.bandColor(b); g.textAlign = 'center'; g.fillText(BAND_RU[b], lw + cw * (j + .5), th / 2); });
    idx.forEach((c, r) => {
      g.fillStyle = E.css('--tx2'); g.textAlign = 'left'; g.fillText(E.positions[c] || 'K' + (c + 1), 4 * dpr, th + rh * (r + .5));
      BANDS.forEach((b, j) => {
        const v = E.bands[b][c] || 0;
        g.fillStyle = E.bandColor(b); g.globalAlpha = 0.1 + Math.min(1, v * 2.2) * 0.8;
        const x = lw + cw * j + 2, y = th + rh * r + 2, ww = cw - 4, hh = rh - 4, rad = 6 * dpr;
        g.beginPath(); g.roundRect(x, y, ww, hh, rad); g.fill(); g.globalAlpha = 1;
        g.fillStyle = E.css('--tx'); g.textAlign = 'center'; g.fillText(Math.round(v * 100) + '%', x + ww / 2, y + hh / 2);
      });
    });
  }
  E.on('stream', () => syncBar());
  E.on('spectrum', (m) => {
    E.psd = m; E.bands = m.bands; E.quality = m.quality; E.specFreqs = m.freqs;
    const maxF = 45; const keep = m.freqs.findIndex((f) => f > maxF); const cut = keep < 0 ? m.freqs.length : keep;
    const row = m.psd[E.selCh] || m.psd[0];
    if (E.spec.length && E.spec[0].length !== cut) E.spec = [];  // сменилось разрешение — начинаем заново
    E.spec.push(row.slice(0, cut)); E.specFreqs = m.freqs.slice(0, cut);
    if (E.spec.length > 700) E.spec.shift();
    if (E.state) E.state.live = m.live;
    if (E.view === 'signal') { drawPsd(); drawBands(); specTitle(); }
    if (E.view === 'signal' && (E._headT = (E._headT || 0) + 1) % 8 === 0) drawHead();
  });

  // ---------- настройки (ящик) ----------
  $('#gearBtn').onclick = () => { const d = $('#drawer'); d.classList.toggle('hidden'); if (!d.classList.contains('hidden')) buildDrawer(); };
  $('#srcChip').onclick = () => E.show('hardware');  // подключение платы живёт в одном месте
  async function buildDrawer() {
    const s = E.state, d = $('#drawer'), sim = s.sim_params;
    d.innerHTML = `<h3>Источник</h3>
      <div class="seg" id="srcSeg"><button data-k="simulator" class="${s.source.kind === 'simulator' ? 'on' : ''}">Симулятор</button><button data-k="npg" class="${s.source.kind === 'npg' ? 'on' : ''}">Плата</button><button data-k="replay" class="${s.source.kind === 'replay' ? 'on' : ''}">Запись</button></div>
      <div class="mut" style="margin:.6rem 0">${E.esc(s.source.note || '')}</div>
      <div id="srcExtra"></div>
      <div class="grp">Фильтры отображения</div>
      <div class="row"><span>Сеть 50 Гц</span><label class="switch"><input type="checkbox" id="fNotch" ${s.filter.notch_hz ? 'checked' : ''}><i></i></label></div>
      <div class="row"><span>Полоса, Гц</span><span><input class="num" id="fLo" type="number" step="0.5" value="${s.filter.band_lo ?? ''}"> – <input class="num" id="fHi" type="number" step="1" value="${s.filter.band_hi ?? ''}"></span></div>
      <div class="mut">Запись всегда хранит необработанный сигнал.</div>
      ${sim ? `<div class="grp">Симулятор</div>
      ${[['alpha_gain', 'Альфа', 0, 3], ['beta_gain', 'Бета', 0, 3], ['noise', 'Шум', 0, 3], ['emg', 'Мышцы', 0, 2], ['blink_rate', 'Моргания / с', 0, 1], ['packet_loss', 'Потеря данных', 0, 0.5]].map(([k, l, a, b]) => `<div class="row"><span>${l}</span><input type="range" data-sim="${k}" min="${a}" max="${b}" step="0.01" value="${sim[k]}"></div>`).join('')}
      <div style="display:flex;gap:.5rem;margin-top:.7rem;flex-wrap:wrap"><button class="btn ghost" data-art="blink">Моргание</button><button class="btn ghost" data-art="eye">Движение глаз</button><button class="btn ghost" id="simDisc">Обрыв 3 с</button></div>` : ''}`;
    $$('[data-k]', d).forEach((b) => (b.onclick = E.guard(async () => {
      const k = b.dataset.k;
      if (k === 'replay') { E.show('records'); d.classList.add('hidden'); E.toast('Выберите запись и нажмите «Воспроизвести»'); return; }
      if (k === 'npg') { E.show('hardware'); return; }
      await E.api('/api/source', { kind: k }); await E.refresh(); buildDrawer();
    })));
    $('#fNotch').onchange = E.guard(async (e) => { await E.api('/api/filter', { notch_hz: e.target.checked ? 50 : null }); await E.refresh(); });
    const setBand = E.guard(async () => { await E.api('/api/filter', { band_lo: +$('#fLo').value || null, band_hi: +$('#fHi').value || null }); await E.refresh(); });
    $('#fLo').onchange = setBand; $('#fHi').onchange = setBand;
    $$('[data-sim]', d).forEach((r) => (r.oninput = E.guard(() => E.api('/api/sim/param', { key: r.dataset.sim, value: +r.value }))));
    $$('[data-art]', d).forEach((b) => (b.onclick = E.guard(() => E.api('/api/sim/artifact', { kind: b.dataset.art }))));
    const sd = $('#simDisc'); if (sd) sd.onclick = E.guard(() => E.api('/api/sim/disconnect', { seconds: 3 }));
  }

  // ---------- цикл отрисовки ----------
  function frame(now) {
    const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
    if (E.view === 'signal') E.drawScope(dt);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  window.addEventListener('resize', () => { if (E.view === 'signal') { drawPsd(); drawBands(); } });
  E.on('theme', () => { drawHead(); drawPsd(); drawBands(); });
  E.drawHead = drawHead;
})();
