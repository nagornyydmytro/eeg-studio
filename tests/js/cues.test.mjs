// node --test tests/js/cues.test.mjs — локальные подсказки: голос, запасные сигналы, выключение, отсутствие наложения.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

function env({ voices = [], store = {}, info = null } = {}) {
  const log = { spoken: [], cancel: 0, osc: [], stopped: 0, played: [], events: [], fetched: [] };
  class Osc { constructor() { this.frequency = {}; log.osc.push(this); } connect() {} start() {} stop() { log.stopped++; if (this.onended) this.onended(); } }
  class Ctx { constructor() { this.currentTime = 0; this.state = 'running'; this.destination = {}; }
    createOscillator() { return new Osc(); }
    createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {}, cancelScheduledValues() {}, value: 1 }, connect() {} }; }
    createBufferSource() { const c = this; return { connect() {}, start(t) { log.played.push({ key: this.buffer.key, at: t }); }, stop() {} }; }
    decodeAudioData(b) { return Promise.resolve(b); }
    resume() {} }
  const timers = []; let now = 0;
  const win = {
    EEG: { token: 't', on() {}, state: { recording: { run_id: 'r' } }, clockEpoch: 'e', guard: (f) => f,
      api: async (p, b) => { if (p === '/api/voice') return info; log.events.push(b); return {}; } },
    document: { addEventListener() {}, visibilityState: 'visible' }, performance: { now: () => now, timeOrigin: 0 },
    fetch: async (u) => { log.fetched.push(u); const key = u.split('/').pop(); return { ok: true, arrayBuffer: async () => ({ key, duration: 1 }) }; }, AudioContext: Ctx,
    speechSynthesis: { getVoices: () => voices, cancel() { log.cancel++; }, speak(u) { log.spoken.push(u.text); }, onvoiceschanged: null },
    SpeechSynthesisUtterance: class { constructor(t) { this.text = t; } },
    localStorage: { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } },
    setTimeout: (fn, ms) => { timers.push({ fn, at: now + ms, id: timers.length }); return timers.length - 1; },
    clearTimeout: (id) => { if (timers[id]) timers[id].dead = true; },
  };
  win.window = win;
  const tick = (ms) => { now += ms; timers.filter((t) => !t.dead && !t.done && t.at <= now).forEach((t) => { t.done = true; t.fn(); }); };
  const ctx = vm.createContext(win); Object.assign(ctx, { SpeechSynthesisUtterance: win.SpeechSynthesisUtterance });
  vm.runInContext(fs.readFileSync(new URL('../../web/js/cues.js', import.meta.url), 'utf8'), ctx);
  return { E: win.EEG, log, tick, store };
}
const RU = [{ lang: 'ru-RU', localService: true }];

test('русский локальный голос озвучивает команду', () => {
  const { E, log, tick } = env({ voices: RU });
  assert.equal(E.cue.hasVoice(), true);
  E.cue.fire('cls', { text: 'Закройте глаза', idx: 0 }); tick(300);
  assert.deepEqual(log.spoken, ['Закройте глаза']);
});
test('облачный (не локальный) голос не используется: запасные сигналы', () => {
  const { E, log, tick } = env({ voices: [{ lang: 'ru-RU', localService: false }] });
  assert.equal(E.cue.hasVoice(), false);
  E.cue.fire('cls', { text: 'Закройте глаза', idx: 2 }); tick(2000);
  assert.deepEqual(log.spoken, []); assert.equal(log.osc.length, 3);   // класс 2 -> 3 сигнала
});
test('без голоса: число сигналов растёт с классом, они различимы', () => {
  const a = env(), b = env();
  a.E.cue.fire('cls', { text: 'x', idx: 0 }); b.E.cue.fire('cls', { text: 'x', idx: 1 });
  assert.equal(a.log.osc.length, 1); assert.equal(b.log.osc.length, 2);
});
test('выключенные подсказки молчат и сохраняются', () => {
  const { E, log, tick, store } = env({ voices: RU });
  E.cue.set(false); E.cue.fire('prep', { dur: 5 }); E.cue.fire('cls', { text: 'a', idx: 0 }); tick(3000);
  assert.equal(log.osc.length, 0); assert.deepEqual(log.spoken, []); assert.equal(store['eeg.cues'], 'off');
  assert.equal(env({ store }).E.cue.on, false);
});
test('новая подсказка прерывает предыдущую: нет наложения', () => {
  const { E, log, tick } = env({ voices: RU });
  E.cue.fire('prep', { dur: 5 }); tick(100);
  const stoppedBefore = log.stopped; E.cue.fire('cls', { text: 'Откройте глаза', idx: 1 }); tick(5000);
  assert.ok(log.stopped > stoppedBefore);              // сигналы предыдущей остановлены
  assert.deepEqual(log.spoken, ['Откройте глаза']);     // отложенная «Приготовьтесь» отменена
});
test('stop() и выключение во время ожидания озвучки не дают поздней речи', () => {
  const { E, log, tick } = env({ voices: RU });
  E.cue.fire('end'); E.cue.stop(); tick(3000); assert.deepEqual(log.spoken, []);
  E.cue.fire('end'); E.cue.set(false); tick(3000); assert.deepEqual(log.spoken, []);
});

const INFO = { ready: { 'Закройте глаза': { key: 'k1', dur: 1 }, 'Приготовьтесь.': { key: 'k2', dur: 1 }, 'Длинная': { key: 'k3', dur: 1 }, 'Начинаем.': { key: 'k4', dur: 1 } }, system: { ready: 'Приготовьтесь.', begin: 'Начинаем.' } };
const P = { instruction: 'Длинная', classes: [{ cue: 'Закройте глаза' }] };
const REF = { event_id: 'ev1', phase: 'cue', trial: 0 };
test('готовый файл звучит вместо голоса Windows; повтор не загружает его снова, всё локально', async () => {
  const { E, log, tick } = env({ voices: RU, info: INFO });
  await E.cue.prepare(P); const n = log.fetched.length;
  E.cue.fire('cls', { text: 'Закройте глаза', ref: REF }); tick(300); await E.cue.prepare(P); E.cue.fire('cls', { text: 'Закройте глаза', ref: REF });
  assert.deepEqual(log.played.map((p) => p.key), ['k1', 'k1']); assert.deepEqual(log.spoken, []);
  assert.equal(log.fetched.length, n); assert.ok(log.fetched.every((u) => u.startsWith('/api/voice/file/')));
});
test('инструкция подготовки не начинается, если не успеет закончиться; фразы не накладываются', async () => {
  const a = env({ info: INFO }), b = env({ info: INFO });
  await a.E.cue.prepare(P); await b.E.cue.prepare(P);
  a.E.cue.fire('prep', { text: 'Длинная', dur: 3 }); b.E.cue.fire('prep', { text: 'Длинная', dur: 12 });
  assert.deepEqual(a.log.played.map((p) => p.key), ['k2']);
  assert.deepEqual(b.log.played.map((p) => p.key), ['k2', 'k3', 'k4']);
  b.log.played.reduce((x, y) => { assert.ok(y.at >= x.at + 1); return y; });
});
test('прерванная до начала фраза попадает в журнал как пропущенная, а не как прозвучавшая', async () => {
  const { E, log } = env({ info: INFO });
  await E.cue.prepare(P); E.cue.fire('cls', { text: 'Закройте глаза', ref: REF }); E.cue.stop();
  assert.equal(log.events.length, 1); assert.equal(log.events[0].kind, 'voice_ack'); assert.equal(log.events[0].payload.status, 'skipped'); assert.equal(log.events[0].ref_event_id, 'ev1');
});
