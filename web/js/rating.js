// Оценка ощущения после задания: протокол объявляет вопрос полем ask, ответ уходит событием user_confirm и привязан к отдыху, следующему за заданием.
(() => {
  const ANSWERS = [['yes', 'Приятно'], ['unsure', 'Нейтрально'], ['no', 'Неприятно']];
  const close = () => { const b = document.getElementById('rAsk'); if (b) b.remove(); };
  E.on('exp_event', (m) => {
    if (m.kind !== 'segment_start') return;
    close();
    const p = E.run && E.run.p, box = document.querySelector('#runOverlay .run-main');
    if (!p || !p.ask || !box || m.phase !== 'rest' || !(m.trial > 0) || !m.event_id) return;  // отдых с номером i идёт после задания i − 1
    const d = document.createElement('div'); d.id = 'rAsk'; d.className = 'run-ask';
    d.innerHTML = `<div class="run-sub">${E.esc(p.ask)}</div><div class="run-ctl">${ANSWERS.map(([v, t]) => `<button class="btn ghost" data-v="${v}">${t}</button>`).join('')}</div>`;
    d.querySelectorAll('button').forEach((b) => (b.onclick = E.guard(async () => {
      d.querySelectorAll('button').forEach((x) => (x.disabled = true));
      await E.api('/api/events', { kind: 'user_confirm', run_id: E.state.recording.run_id, ref_event_id: m.event_id, label_source: 'user_confirmation', provenance: 'self_reported',
        source_role: 'studio_ui', phase: m.phase, trial: m.trial, payload: { value: b.dataset.v } });
      close();
    })));
    box.appendChild(d);
  });
})();
