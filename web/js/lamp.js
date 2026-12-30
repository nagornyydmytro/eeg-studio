// «Лампа воображения»: этапы, сама лампа и отчёт. Состояние лампы приходит с сервера (mi_switch.Live); действий Windows здесь нет.
(function () {
  const E = EEG;
  const L = (E.lamp = {});
  L.STAGE = { train: 'Обучение', test: 'Независимая проверка', control: 'Управление лампой' };
  const TEXT = { none: 'Нет команды', intent: 'Намерение распознано', artifact: 'Помеха: моргание, движение или мышцы', wait: 'Настраиваюсь на ваш сигнал', lost: 'Нет сигнала' };
  const bulb = (L.bulb = (on) => `<svg class="lamp ${on ? 'on' : ''}" viewBox="0 0 120 150" role="img" aria-label="Лампа"><path class="glass" d="M60 10a42 42 0 0 0-24 76.5c6 4.6 8 9 8 15.5h32c0-6.5 2-10.9 8-15.5A42 42 0 0 0 60 10Z"/><path d="M48 64l8 10 4-10 4 10 8-10M56 74v28M64 74v28"/><path d="M45 111h30M47 120h26M52 129h16"/></svg>`);

  // мастер: какой этап сейчас начнётся
  L.stageInfo = E.guard(async (w, montage) => {
    const s = await E.api(`/api/mi/state?protocol=${w.p.id}&montage=${montage}`), el = $('#wzStage'); if (!el) return;
    const about = { train: 'Лампы ещё нет. Следить за экраном не нужно: голос объявляет каждую смену.', test: 'Задания новые, модель уже готова и не меняется, подсказок о точности не будет. Прерванную проверку продолжить нельзя, а после 10 показанных заданий она считается попыткой.', control: 'После заданий можно управлять свободно.' }[s.next];
    el.innerHTML = `<h3>${E.esc(L.STAGE[s.next])}</h3><p class="mut">${s.why ? E.esc(s.why) + ' ' : ''}${about}</p>${s.resume ? '<label class="switch"><input type="checkbox" id="wzFresh"><i></i><span>Не продолжать, начать обучение заново</span></label>' : ''}${E.pathList(s.path)}<p class="mut">${w.p.pair.kind === 'motor' ? 'Не двигайтесь: помощник следит, чтобы руки и ноги были неподвижны.' : 'Считайте молча: помощник следит, чтобы губы не двигались.'}</p>`;
  });

  E.on('mi', (m) => {
    if (!E.run || E.run.stage !== 'control') return;
    // свой блок: значок задания перерисовывается на каждой команде, лампа — нет
    let box = $('#rLamp');
    if (!box) { $('#rGlyph').insertAdjacentHTML('beforebegin', `<div id="rLamp">${bulb()}<div class="lamp-bar"><i></i></div><div class="lamp-st"></div></div>`); box = $('#rLamp'); $('.run-main').classList.add('has-lamp'); }
    box.querySelector('.lamp').classList.toggle('on', !!m.lamp);
    $('.lamp-bar i').style.width = Math.round(100 * m.level) + '%';
    $('.lamp-st').textContent = m.state === 'off' ? 'Свободное управление закончено' : TEXT[m.state] || '';
    if (m.free && !E.run.free) { E.run.free = true; $('#rCue').textContent = 'Свободное управление'; $('#rCue').className = 'run-cue small'; $('#rSub').textContent = 'Задания закончились и записаны. ' + E.run.p.pair.free; }
  });

  // конец этапа: что получилось и что дальше
  L.finish = E.guard(async (m, add, close, saved) => {
    const { p, again: ag, stage } = E.run, run = E.run, ok = m.kind === 'finished';
    for (let i = 0; i < 40 && !saved(); i++) await new Promise((r) => setTimeout(r, 100));
    const s = await E.api(`/api/mi/state?protocol=${p.id}&montage=${ag.montage}`); if (E.run !== run) return;
    const last = s.history[s.history.length - 1];
    if (!run.free) $('#rSub').textContent = !ok ? (s.resume ? 'Обучение можно продолжить сейчас или в другой день: испытания складываются.' : stage === 'test' && last && last.used ? 'Проверка остановлена и засчитана как попытка. Продолжить её нельзя, следующая начнётся заново с более строгим порогом.' : stage === 'test' ? 'Прерванную проверку продолжить нельзя: её нужно пройти целиком заново.' : 'Этап не закончен, его можно начать заново.') : stage === 'test' && last ? last.title + '. Подробности в отчёте.' : stage === 'train' ? (s.next === 'test' ? 'Модель построена. Отдохните минуту, не снимая электродов.' : s.why || 'Нужен ещё один блок обучения.') : last ? last.title : '';
    add('ghost', 'check', 'Показать отчёт', () => { const id = saved(); close(); if (id) E.openResult(id); else E.show('results'); });
    const failed = stage === 'test' && s.next === 'test' && last && last.complete && !last.passed && !['few', 'blind'].includes(last.reason);
    const label = !ok ? (s.resume ? 'Продолжить обучение' : stage === s.next ? 'Начать этап заново' : `Дальше: ${L.STAGE[s.next].toLowerCase()}`) : failed ? 'Пройти новую проверку' : stage === s.next ? (stage === 'control' ? 'Повторить задания' : 'Повторить этап') : `Дальше: ${L.STAGE[s.next].toLowerCase()}`;
    add('', 'play', label, () => { close(); E.openWizard(p, { repeat: true, montage: ag.montage }); });
  });

  // отчёт
  L.report = (r, { panel, table, nf }, put) => {
    const c = r.course, q = r.pair, act = q ? E.esc(q.a) : r.method === 'hand' ? 'сжатие' : 'воображение', off = q ? E.esc(q.b) : 'покой', on = q ? q.on : 'mi_right', B = { theta: 'Тета 4–8 Гц', mu: q && q.kind === 'cognitive' ? 'Альфа 8–13 Гц' : 'Мю 8–13 Гц', beta: 'Бета 13–30 Гц' };
    if (c && c.t.length) for (const b of ['theta', 'mu', 'beta']) {
      const a = c.curves[b + ':move'], z = c.curves[b + ':rest']; if (!a || !z) continue;
      const id = 'rpMi' + b, all = [...a, ...z, 0], pad = (Math.max(...all) - Math.min(...all)) * .1 || 5;
      put(panel(`${B[b]} над ${E.esc(c.channel)}`, c.base === 'rest' ? `% от уровня «${off}»` : '% от уровня до команды', `<canvas id="${id}"></canvas><div class="lgd"><span><i style="background:var(--c2)"></i>${act}</span><span><i style="background:var(--tx3)"></i>${off}</span><span>${c.base === 'rest' ? 'начало действия' : 'команда'} в нуле</span></div>`),
        () => CH.lines($('#' + id), [{ x: c.t, y: z, color: E.css('--tx3'), width: 2 }, { x: c.t, y: a, color: E.css('--c2'), width: 2.4 }, { x: [0, 0], y: [Math.min(...all) - pad, Math.max(...all) + pad], color: E.css('--tx3'), dash: [4, 4] }],
          { xmin: c.t[0], xmax: c.t[c.t.length - 1], xticks: 8, xfmt: (v) => nf(v, 1) + ' с' }));
    }
    if (r.erd && r.erd.length) put(panel(r.method === 'hand' ? 'Изменение ритма при сжатии' : q ? 'Изменение ритма: ' + act : 'Изменение ритма при воображении', q ? 'против «' + off + '»' : 'против покоя', table(['Электрод', 'Ритм', 'Изменение', 'p'], r.erd.map((e) => ({ c: [E.esc(e.channel), B[e.band], `${e.change > 0 ? '+' : ''}${nf(e.change, 0)} % ${e.change < 0 ? '(ослаб, ERD)' : '(усилился, ERS)'}`, e.p < .001 ? '< 0,001' : nf(e.p, 3)] })))));
    if (r.scores) {
      const mx = Math.max(...r.scores.map((s) => Math.abs(s.score))) || 1;
      put(panel('Решения модели', `вверх — ${act}, вниз — ${off}`, `<div class="mi-dec">${r.scores.map((s) => { const mv = s.cls === on, ok = s.score > 0 === mv; return `<i class="${mv ? 'mv' : ''} ${ok ? '' : 'miss'}" title="Испытание ${s.trial + 1}: ${mv ? act : off}, ${ok ? 'верно' : 'неверно'}"><b style="height:${50 * Math.abs(s.score) / mx}%;${s.score > 0 ? 'bottom:50%' : 'top:50%'}"></b></i>`; }).join('')}</div>
        <div class="lgd"><span><i style="background:var(--c2)"></i>${act}</span><span><i style="background:var(--tx3)"></i>${off}</span><span>полупрозрачные — ошибки</span></div>`));
    }
    if (r.lamp) put(panel('Лампа по заданиям', '', table(['Задание', 'Команда', 'Лампа'], r.lamp.map((x) => ({ c: [x.trial + 1, x.cls === on ? act : off, x.lit ? 'зажглась' : 'не горела'] })))));
  };
})();
