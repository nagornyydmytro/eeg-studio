// Синхронизация часов браузер<->сервер (ping-pong) и подтверждение отрисовки подсказок эксперимента.
// rAF-подтверждение — программный прокси момента показа, а не физический кадр экрана.
(() => {
  const epoch = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()).replace(/-/g, '');
  E.clockEpoch = epoch;  // новая загрузка страницы = новая эпоха
  let seq = 0, syncing = false;

  async function sync(rounds = 8) {
    if (syncing) return; syncing = true;
    try {
      const obs = [];
      for (let i = 0; i < rounds; i++) {
        const t0 = performance.now();
        const r = await E.api('/api/time/ping');
        const t3 = performance.now();
        obs.push({ t0, t3, s1: r.s1, s2: r.s2 }); E.pings = [...(E.pings || []), { t0, t3, p1: r.p1, p2: r.p2 }].slice(-40);
      }
      E.clockEst = await E.api('/api/time/sync', { client_epoch: epoch, time_origin_ms: performance.timeOrigin, observations: obs });
    } catch (e) { E.clockEst = { status: 'none', reason: String(e.message || e) }; } finally { syncing = false; }
  }
  E.syncClock = sync; E.nextSeq = () => seq++;
  E.on('hello', () => sync());
  E.on('exp_state', () => { if (!E.clockEst || E.clockEst.status !== 'ok') sync(4); });
  setInterval(() => { if (!document.hidden) sync(4); }, 30000);
  setInterval(() => { if (E.state && E.state.recording) E.refresh(); }, 2000);

  E.on('exp_event', (m) => {
    if (!m.event_id || m.kind !== 'segment_start' || m.item) return;  // показ стимулов задания отмечает task.js
    requestAnimationFrame(() => requestAnimationFrame(async () => {
      const perf = performance.now();
      if (!E.state || !E.state.recording) { try { await E.refresh(); } catch (e) { return; } }
      if (!E.state || !E.state.recording) return;
      const overlay = document.getElementById('runOverlay');
      if (!E.run || !overlay || overlay.classList.contains('hidden')) return;  // подтверждение только если экран задания действительно отрисован
      E.api('/api/events', {
        kind: 'render_ack', run_id: E.state.recording.run_id, ref_event_id: m.event_id, label_source: 'system', provenance: 'system',
        source_role: 'studio_ui', phase: m.phase, trial: m.trial,
        client: { perf_ms: perf, epoch, seq: seq++, time_origin_ms: performance.timeOrigin, visibility: document.visibilityState },
      }).catch(() => {});
    }));
  });
  E.on('recording_failed', (m) => E.toast('Запись остановлена: ' + m.message, true));
})();
