// Качество каналов во время опыта: полоса под заданием, пауза при пропавшем контакте, предложение закончить раньше. Оценку считает сервер (sigdiag.py).
(function () {
  const E = EEG;
  const warn = (t) => { $('#rWarn').textContent = t; $('#rWarn').classList.remove('hidden'); };
  const say = (texts) => { if (E.run.cues) E.cue.read(texts); };
  function box() {
    if (!$('#rQual')) $('.run-strip').insertAdjacentHTML('beforebegin', '<div class="run-qual" id="rQual"></div>');
    return $('#rQual');
  }
  const paint = (html) => { box().innerHTML = html + (E.run.advice ? `<p>${E.esc(E.run.advice)}</p>` : ''); };
  const dot = (lv, name, text) => `<div class="ck ${lv}"><i></i><b>${E.esc(name)}</b>${text ? `<span>${E.esc(text)}</span>` : ''}</div>`;

  E.on('quality', (m) => {
    if (!E.run || E.run.over) return;
    paint(m.channels.map((c) => dot(c.level, c.name, c.level === 'ok' ? '' : c.title)).join('') + (m.lost_pct > 1 ? dot('warn', 'Связь', `потеряно ${String(m.lost_pct).replace('.', ',')} %`) : '')
      + (m.hidden_lost ? dot('warn', 'Связь', `по часам не хватает около ${m.hidden_lost} отсчётов`) : ''));
    if (m.restored && E.run.contact === 'lost') {
      E.run.contact = 'back';
      warn('Сигнал восстановлен. Устройтесь удобно и нажмите «Продолжить». Прерванный участок в расчёт не войдёт.'); if (E.run.cues) E.cue.say('contact_back');
    }
  });
  E.on('exp_autopause', (m) => {
    if (!E.run || m.kind !== 'contact') return;
    E.run.contact = 'lost'; warn(`${m.reason}. ${m.action}`); say(m.say);
  });
  E.on('exp_state', (m) => { if (E.run && E.run.contact && !m.paused) E.run.contact = null; });
  E.on('exp_advice', (m) => { if (E.run) E.run.advice = m.text; });
  E.on('stream', (m) => { if (E.run && !E.run.over && !m.live && $('#rQual')) paint(dot('bad', 'Связь', 'нет данных')); });
  E.on('exp_event', (m) => { if (E.run && (m.kind === 'finished' || m.kind === 'aborted')) { E.run.over = true; if ($('#rQual')) $('#rQual').remove(); $('#rWarn').classList.add('hidden'); } });
})();
