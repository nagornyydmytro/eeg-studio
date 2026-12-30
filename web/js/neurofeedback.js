// «Нейрофидбэк»: живой экран, лампа на время проверки и отчёт. Показатель и решения считает сервер (nf_live.py); действий Windows здесь нет.
(function () {
  const E = EEG, root = $('#nfBox'), api = (p, b) => E.api('/api/nf' + p, b);
  const BULB = new Path2D('M60 10a42 42 0 0 0-24 76.5c6 4.6 8 9 8 15.5h32c0-6.5 2-10.9 8-15.5A42 42 0 0 0 60 10Z'), WIRE = new Path2D('M48 64l8 10 4-10 4 10 8-10M56 74v28M64 74v28'), CAP = new Path2D('M45 111h30M47 120h26M52 129h16');
  const BAND = ['Тета', 'Альфа н.', 'Альфа в.', '13–15 Гц', 'Бета'], HZ = ['4–8', '8–10,5', '10,5–13', '', '15–25'], KEEP = 60000;
  const nf = (v, d = 1) => (+v).toLocaleString('ru-RU', { maximumFractionDigits: d });
  let S = null, st = { mode: null }, hist = [], shown = 0, raf = 0, prev = 0, what = 'own', ch = 0;

  // ---------- рисунок: лампа, шкала с порогом и линия показателя. Один и тот же на живом экране и в проверке ----------
  function paint(cv, now) {
    const { g, w, h, dpr } = CH.fit(cv), css = E.css, on = st.lamp, dt = Math.min(200, now - prev); prev = now;
    shown += ((st.bright || 0) - shown) * (1 - Math.exp(-dt / 350));  // яркость меняется плавно: мерцания нет
    g.clearRect(0, 0, w, h);
    const lineH = Math.max(90 * dpr, h * .27), top = h - lineH, S0 = Math.min((top - 16 * dpr) / 150, w * .42 / 120), cx = w / 2, y0 = (top - 146 * S0) / 2;
    // свечение
    if (shown > .01) {
      const r = 105 * S0, gr = g.createRadialGradient(cx, y0 + 52 * S0, 8 * S0, cx, y0 + 52 * S0, r); gr.addColorStop(0, css('--c1')); gr.addColorStop(1, 'transparent');
      g.globalAlpha = .5 * shown; g.fillStyle = gr; g.fillRect(cx - r, Math.max(0, y0 + 52 * S0 - r), 2 * r, Math.min(top, 2 * r)); g.globalAlpha = 1;
    }
    g.save(); g.translate(cx - 60 * S0, y0); g.scale(S0, S0);
    g.fillStyle = css('--s2'); g.fill(BULB); g.globalAlpha = .08 + .92 * shown; g.fillStyle = css('--c1'); if (shown > .01) g.fill(BULB); g.globalAlpha = 1;
    g.lineWidth = 2.2; g.lineCap = g.lineJoin = 'round'; g.strokeStyle = css(on ? '--tx' : '--tx3'); g.stroke(BULB); g.stroke(CAP); g.globalAlpha = .7; g.stroke(WIRE); g.restore(); g.globalAlpha = 1;
    // шкала справа от лампы: порог посередине
    const has = st.lo != null, sx = cx + Math.min(92 * S0, w * .3), sh = 104 * S0, sy = y0 + 4 * S0, sw = 9 * dpr, at = (z) => sy + sh * (1 - Math.min(1, Math.max(0, (z - st.lo) / (st.hi - st.lo))));
    if (has) {
      g.fillStyle = css('--s3'); g.beginPath(); g.roundRect(sx, sy, sw, sh, sw / 2); g.fill();
      if (st.z != null) { const y = at(st.z); g.fillStyle = css(st.bad ? '--tx3' : '--c1'); g.beginPath(); g.roundRect(sx, y, sw, sy + sh - y, sw / 2); g.fill(); }
      const c = at(st.cut); g.strokeStyle = css('--tx'); g.lineWidth = 2 * dpr; g.beginPath(); g.moveTo(sx - 6 * dpr, c); g.lineTo(sx + sw + 6 * dpr, c); g.stroke();
      CH.axisText(g, dpr, 13); g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillStyle = css('--tx2'); g.fillText('порог', sx + sw + 11 * dpr, c);
    }
    // последняя минута
    const pad = 8 * dpr, a = hist.filter((p) => now - p.t < KEEP), X = (t) => w - pad - (now - t) / KEEP * (w - 2 * pad), lo = has ? st.lo - .4 * (st.hi - st.lo) : -1, hi = has ? st.hi + .4 * (st.hi - st.lo) : 1;
    const Y = (z) => top + pad + (lineH - 2 * pad) * (1 - Math.min(1, Math.max(0, (z - lo) / (hi - lo))));
    g.strokeStyle = css('--line'); g.lineWidth = dpr; g.beginPath(); g.moveTo(0, top); g.lineTo(w, top); g.stroke();
    g.fillStyle = css('--s3'); a.forEach((p, i) => { if (p.bad) { const x = X(p.t), x1 = i + 1 < a.length ? X(a[i + 1].t) : w - pad; g.fillRect(x, top + pad, Math.max(1, x1 - x + 1), lineH - 2 * pad); } });
    if (has) { g.strokeStyle = css('--tx3'); g.setLineDash([5 * dpr, 5 * dpr]); g.beginPath(); a.forEach((p, i) => (i ? g.lineTo(X(p.t), Y(p.cut)) : g.moveTo(X(p.t), Y(p.cut)))); g.stroke(); g.setLineDash([]); }
    g.strokeStyle = css('--c1'); g.lineWidth = 2.6 * dpr; g.lineJoin = 'round'; g.beginPath(); let pen = false;
    a.forEach((p) => { if (p.z == null || p.bad) { pen = false; return; } pen ? g.lineTo(X(p.t), Y(p.z)) : g.moveTo(X(p.t), Y(p.z)); pen = true; }); g.stroke();
  }
  function bars(cv) {
    const { g, w, h, dpr } = CH.fit(cv), b = (st.bands || [])[Math.min(ch, (st.bands || []).length - 1)]; g.clearRect(0, 0, w, h);
    const n = BAND.length, bw = w / n, mid = (h - 38 * dpr) / 2 + 4 * dpr, k = (mid - 8 * dpr) / 3;
    g.strokeStyle = E.css('--line-2'); g.lineWidth = dpr; g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();
    CH.axisText(g, dpr, 11.5); g.textAlign = 'center'; g.textBaseline = 'top';
    BAND.forEach((t, i) => {
      if (b) { const v = Math.max(-3, Math.min(3, b[i])); g.fillStyle = E.css(st.bad ? '--tx3' : '--c4'); g.beginPath(); g.roundRect(bw * (i + .24), Math.min(mid, mid - v * k), bw * .52, Math.max(2 * dpr, Math.abs(v) * k), 3 * dpr); g.fill(); }
      g.fillStyle = E.css('--tx2'); g.fillText(t, bw * (i + .5), h - 32 * dpr); g.fillStyle = E.css('--tx3'); g.fillText(HZ[i], bw * (i + .5), h - 16 * dpr);
    });
  }
  const GUARD = [['muscle', 'Мышцы'], ['move', 'Моргание и движение'], ['eyes', 'Веки']];
  const guards = () => `<div class="nf-guard">${GUARD.map(([k, t]) => `<div data-g="${k}"><span>${t}</span><i><b></b></i></div>`).join('')}</div>`;
  function meters(box) {
    GUARD.forEach(([k]) => { const el = $(`[data-g=${k}]`, box), v = st.guard ? st.guard[k] : null; if (!el) return; el.classList.toggle('none', v == null); el.classList.toggle('hot', v >= 1); $('b', el).style.width = 100 * (v || 0) + '%'; });
  }
  const text = () => (st.bad ? (st.state === 'lost' ? 'Пауза: ' : 'Помеха: ') + st.bad : st.left != null ? `Смотрите спокойно, запоминаю ваш уровень: ${Math.ceil(st.left)} с` : st.state === 'wait' ? 'Настраиваюсь' : st.lamp ? 'Лампа горит' : 'Лампа погашена');

  function loop(now) {
    raf = 0; const cv = [$('#nfRunCv'), $('#nfCv')].find((c) => c && c.offsetParent); if (document.hidden || !cv) return;  // в проверке рисуем в её окне, а не на экране под ним
    paint(cv, now); if ($('#nfBands')) bars($('#nfBands')); raf = requestAnimationFrame(loop);
  }
  const wake = () => { if (!raf && !document.hidden) { prev = performance.now(); raf = requestAnimationFrame(loop); } };
  document.addEventListener('visibilitychange', wake);

  // ---------- живой экран ----------
  const load = E.guard(async () => { S = await api('/state'); st = S.live; if (st.mode === 'demo') what = st.what || what; draw(); });
  function draw() {
    if (!S) return;
    const on = st.mode === 'demo', c = S.calib, m = c && c.model, ok = m && m.controllable, q = S.presets.find((x) => x.id === what);
    const step = (n, title, sub, btn, done) => `<li class="${done ? 'done' : ''}"><i>${done ? icon('check') : n}</i><div><b>${title}</b><span>${sub}</span>${btn || ''}</div></li>`;
    root.innerHTML = `<div class="panel pg-side nf-side"><div class="panel-t"><span>По шагам</span></div>
        <ol class="nf-steps">${step(1, 'Подбор ритма', m ? (ok ? `${E.esc(S.names[m.feat])} над ${E.esc(m.channel)}` : 'Управляемый ритм не найден') : 'Шесть минут, глаза открыты', `<button class="btn ${m ? 'ghost ' : ''}sm" id="nfCalib" ${on ? 'disabled' : ''}>${m ? 'Подобрать заново' : 'Начать подбор'}</button>`, ok)}
          ${step(2, 'Демонстрация', 'Лампа отвечает на ритм. Ничего не доказывает', '', false)}
          ${step(3, 'Проверка', ok ? `Случайные задания, 10 минут. Попытка ${S.attempt}${S.proof ? '' : '. Без электрода на лбу возможна только демонстрация'}` : 'Откроется, когда ритм найден', ok ? `<button class="btn ghost sm" id="nfCheck" ${on ? 'disabled' : ''}>Начать проверку</button>` : '', S.checks.some((x) => x.passed))}</ol>
        <div class="panel-t"><span>Демонстрация</span></div>
        <div class="seg wz-seg">${[['own', 'Мой ритм'], ...S.presets.map((x) => [x.id, x.title])].map(([k, t]) => `<button data-w="${k}" class="${k === what ? 'on' : ''}" ${on ? 'disabled' : ''}>${E.esc(t)}</button>`).join('')}</div>
        ${q ? `<p>${E.esc(q.about)}</p><p class="mut">${E.esc(S.warn)}</p><p class="mut">Идея: <a href="${E.esc(q.url)}" target="_blank" rel="noreferrer">${E.esc(q.author)}</a>. Код написан заново.</p>`
          : m ? `<p>Зажечь: ${E.esc(S.tasks[m.on])}. Погасить: ${E.esc(S.tasks[m.off])}.</p>` : `<p class="mut">${E.esc(S.why)}</p>`}
        <div class="mc-actions">${on ? `<button class="btn ghost" id="nfStop">${icon('stop')}<span>Остановить</span></button>` : `<button class="btn" id="nfGo" ${what === 'own' && !m ? 'disabled' : ''}>${icon('play')}<span>Включить лампу</span></button>`}
          ${on && st.simulated ? '<button class="btn ghost" id="nfSim">Синтетика: выполнять задание</button>' : ''}</div>
        <div class="panel-t"><span>Полосы относительно вашего уровня</span></div><canvas id="nfBands"></canvas>${(st.names || []).length > 1 ? `<div class="seg nf-ch">${st.names.map((n, i) => `<button data-ch="${i}" class="${i === ch ? 'on' : ''}">${E.esc(n)}</button>`).join('')}</div>` : ''}</div>
      <div class="panel nf-main"><div class="nf-head"><b id="nfName"></b><span id="nfSrc"></span></div><canvas id="nfCv" role="img" aria-label="Лампа, шкала с порогом и ход показателя за минуту"></canvas><div class="lamp-st" id="nfSt" role="status"></div>${guards()}</div>`;
    const wizard = (id, opt) => E.guard(async () => E.openWizard(await E.findProtocol(id), { montage: S.montage, ...opt }));
    $('#nfCalib').onclick = wizard(S.calib_protocol); if ($('#nfCheck')) $('#nfCheck').onclick = wizard(S.check_protocol, { repeat: true });
    const go = async () => { hist = []; shown = 0; st = await api('/demo', { what }); S.live = st; draw(); };
    if ($('#nfGo')) $('#nfGo').onclick = E.guard(async () => (S.ready ? go() : E.openWizard(await E.findProtocol(S.calib_protocol), { montage: S.montage, start: async () => { E.show('neuro'); S = await api('/state'); await go(); } })));
    if ($('#nfStop')) $('#nfStop').onclick = E.guard(async () => { await api('/stop', {}); await load(); });
    if ($('#nfSim')) $('#nfSim').onclick = E.guard(async () => { const b = $('#nfSim'), v = !b.classList.contains('on'); await api('/sim', { on: v }); b.classList.toggle('on', v); b.setAttribute('aria-pressed', v); });
    $$('[data-w]', root).forEach((b) => (b.onclick = () => { what = b.dataset.w; draw(); }));
    $$('[data-ch]', root).forEach((b) => (b.onclick = () => { ch = +b.dataset.ch; $$('[data-ch]', root).forEach((x) => x.classList.toggle('on', x === b)); }));
    live(); wake();
  }
  function live() {
    if (!$('#nfSt')) return;
    $('#nfName').textContent = st.name ? `${st.name}, ${st.channel}` : 'Лампа выключена';
    $('#nfSrc').textContent = st.mode ? (st.what === 'own' ? (st.simulated && !E.demo.on() ? 'Демонстрация. Сигнал синтетический' : 'Демонстрация') : `Демонстрация. ${(S.presets.find((x) => x.id === st.what) || {}).title || ''}: не концентрация`) + (st.what !== 'own' && st.simulated && !E.demo.on() ? '. Сигнал синтетический' : '') : '';
    $('#nfSt').textContent = st.mode ? text() : st.why || 'Выберите вариант и включите лампу';
    $('#nfSt').classList.toggle('bad', !!st.bad); meters(root);
  }

  E.on('nf', (m) => {
    const was = st; st = m;
    if (m.mode && m.z !== undefined && m.cut != null) { hist.push({ t: performance.now(), z: m.z, cut: m.cut, bad: !!m.bad }); if (hist.length > 400) hist = hist.slice(-200); }
    if (m.mode === 'check') return overlay(m);
    if (E.view !== 'neuro' || !S) return;
    if (was.mode !== m.mode || (was.names || []).length !== (m.names || []).length) return m.mode ? draw() : load();
    live(); wake();
  });

  // ---------- проверка: лампа в окне опыта ----------
  function overlay(m) {
    if (!E.run) return;
    let box = $('#rNf');
    if (!box) { hist = []; shown = 0; $('#rGlyph').insertAdjacentHTML('beforebegin', `<div id="rNf"><canvas id="nfRunCv"></canvas><p class="nf-way"></p><div class="lamp-st"></div>${guards()}</div>`); box = $('#rNf'); $('.run-main').classList.add('has-nf'); }
    const hide = m.hidden || !m.cut; box.classList.toggle('hide', hide); if (hide) hist = [];
    $('.lamp-st', box).textContent = m.bad ? text() : m.hidden ? 'Лампа скрыта. Продолжайте так же' : hide ? '' : text(); $('.lamp-st', box).classList.toggle('bad', !!m.bad);
    if (m.on) $('.nf-way', box).textContent = `Зажечь: ${m.on}. Погасить: ${m.off}.`;
    meters(box); wake();
  }

  // ---------- отчёт ----------
  E.nfReport = (r, { panel, table }, put) => {
    const q = r.nf, up = 'var(--c1)', dn = 'var(--tx3)';
    if (q.stage === 'calib') put('', () => {
      const b = $('#rpNext'); if (!b || $('#nfLive')) return;
      b.insertAdjacentHTML('beforebegin', '<button class="btn ghost" id="nfLive">Живой экран</button>'); $('#nfLive').onclick = () => E.show('neuro');
    });
    if (r.nf_levels) {
      const all = r.nf_levels.flatMap((x) => x.z), lo = Math.min(...all, q.cut) - .3, hi = Math.max(...all, q.cut) + .3, y = (v) => 100 * (1 - (v - lo) / (hi - lo));
      put(panel(`${E.esc(q.name)} над ${E.esc(q.channel)}`, 'личных разбросов от спокойного взгляда; точка — задание', `<div class="nf-dots"><em style="top:${y(q.cut)}%"></em>${r.nf_levels.map((x) => `<div>${x.z.map((v, i) => `<i style="top:${y(v)}%;left:${50 + 34 * ((i * .618) % 1 - .5)}%;background:${x.cls === q.on ? up : x.cls === q.off ? 'var(--c4)' : dn}"></i>`).join('')}<span>${E.esc(x.label)}</span></div>`).join('')}</div><div class="lgd"><span>черта — порог лампы</span></div>`));
    }
    if (q.ranking) put(panel('Лучшие варианты', 'p с поправкой на перебор', table(['Ритм', 'Электрод', 'Сравнение', 'p'], q.ranking.map((x) => ({ dim: x.p > .05, c: [E.esc(x.name), E.esc(x.ch), `${E.esc(S_T[x.on])} / ${E.esc(S_T[x.off])}: ${x.up ? 'растёт' : 'падает'}`, x.p < .001 ? '< 0,001' : nf(x.p, 3)] })))));
    if (r.nf_trials?.some((t) => t.score != null)) {
      const mx = Math.max(...r.nf_trials.map((t) => Math.abs((t.score ?? q.cut) - q.cut))) || 1, bar = (list) => `<div class="mi-dec">${list.map((t) => { const u = t.cls === 'nf_up', v = t.score == null ? 0 : (t.score - q.cut) / mx, good = t.on === u; return `<i class="${t.score != null && !good ? 'miss' : ''}" title="Задание ${t.trial + 1}: ${u ? 'зажечь' : 'погасить'}, ${t.score == null ? 'нет решения' : good ? 'верно' : 'неверно'}"><b style="height:${50 * Math.abs(v)}%;background:${u ? up : dn};${v > 0 ? 'bottom:50%' : 'top:50%'}"></b></i>`; }).join('')}</div>`;
      const lg = `<div class="lgd"><span><i style="background:${up}"></i>зажечь</span><span><i style="background:${dn}"></i>погасить</span><span>бледные — ошибки</span></div>`, a = r.nf_trials.filter((t) => !t.hidden), b = r.nf_trials.filter((t) => t.hidden);
      put(panel('Задания с лампой', 'вверх — выше порога', bar(a) + lg)); if (b.length) put(panel('Задания без лампы', 'более строгий признак', bar(b) + lg));
      const p = (v) => (v == null ? '—' : v < .001 ? '< 0,001' : nf(v, 3)), row = (t, v, need, ok) => ({ dim: v == null, c: [t, p(v), need, v == null ? 'не проверялось' : ok ? 'да' : 'нет'] });
      if (q.p != null) put(panel('Условия подтверждения', q.blinks == null ? '' : `морганий на лбу: ${q.blinks}`, table(['Условие', 'p', 'Нужно', 'Выполнено'], [
        row('Решения лучше угадывания', q.p, `не больше ${nf(q.alpha, 4)}`, q.p <= q.alpha), row('Помехи в заданиях не различаются', q.artifact_p, 'больше 0,1', q.artifact_p > .1),
        row('Альфа на лбу не различается', q.eyes_p, 'больше 0,1', q.eyes_p > .1), row('Моргания в обоих заданиях', q.blink_p, 'больше 0,01', q.blink_p > .01),
        row('Ритм менялся по отдельным заданиям', q.shift_p, 'не больше 0,05', q.shift_p <= .05), row('Различие остаётся после учёта помех', q.adjusted_p, 'не больше 0,05', q.adjusted_p <= .05),
        ...(q.transfer ? [row('Без лампы тоже получается (дополнительно)', q.transfer.p, 'не больше 0,05, без помех', q.transfer.passed)] : [])])));
    }
  };
  const S_T = { nf_look: 'смотреть', nf_count: 'считать', nf_calm: 'расслабиться' };

  E.on('view', (v) => { if (v === 'neuro') load(); else if (st.mode === 'demo') api('/stop', {}).catch(() => {}); });
})();
