// node --test tests/js/task.test.mjs — правила экрана заданий: клавиши, верность, подстройка стоп-сигнала, сводка по кадрам.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const ctx = vm.createContext({ EEG: {}, document: { querySelector: () => null, addEventListener() {} }, addEventListener() {} });
vm.runInContext(fs.readFileSync(new URL('../../web/js/task.js', import.meta.url), 'utf8'), ctx);
const T = ctx.EEG.task, keys = [{ id: 'left', code: ['KeyF', 'ArrowLeft'] }, { id: 'right', code: ['KeyJ'] }];

test('клавиша определяется по месту на клавиатуре, а не по раскладке', () => {
  assert.equal(T.keyFor(keys, 'ArrowLeft'), 'left'); assert.equal(T.keyFor(keys, 'KeyJ'), 'right'); assert.equal(T.keyFor(keys, 'KeyA'), null);
});
test('верность совпадает с правилом сервера', () => {
  assert.equal(T.correct(null, null), true); assert.equal(T.correct(null, 'go'), false); assert.equal(T.correct('left', 'left'), true);
  assert.equal(T.correct('left', null), false); assert.equal(T.correct('any', 'right'), true); assert.equal(T.correct('any', null), false);
  assert.equal(T.feedback({ ans: null }, 'go'), 'Нажимать было не нужно'); assert.equal(T.feedback({ ans: 'left' }, null), 'Нужно было ответить');
});
test('задержка стоп-сигнала растёт после удачной остановки и не выходит за пределы', () => {
  const r = { step: 50, lo: 100, hi: 800 };
  assert.equal(T.nextSsd(250, r, true), 300); assert.equal(T.nextSsd(250, r, false), 200); assert.equal(T.nextSsd(100, r, false), 100); assert.equal(T.nextSsd(800, r, true), 800);
});
test('сводка по кадрам считает опоздания', () => {
  const g = [...Array(98).fill(16.7), 33.4, 50];
  assert.deepEqual({ ...T.frames(g) }, { frames: 100, frame_ms: 16.7, p95_ms: 16.7, max_ms: 50, late_frames: 2 });
  assert.equal(T.frames([]).frames, 0);
});
test('устаревшая отметка звукового вывода не сдвигает звук', () => {
  let stamp; const starts = [], node = () => ({ connect() {}, frequency: {}, gain: { setValueAtTime() {}, linearRampToValueAtTime() {} }, start(t) { starts.push(t); }, stop() {} });
  class AudioContext { constructor() { this.currentTime = 10; this.baseLatency = 0.01; this.sampleRate = 48000; } getOutputTimestamp() { return stamp; } createOscillator() { return node(); } createGain() { return node(); } }
  const c = vm.createContext({ EEG: { esc: String }, window: { AudioContext }, performance: { now: () => 5000 }, document: { createElement: () => ({}) }, MutationObserver: class { observe() {} } });
  vm.runInContext(fs.readFileSync(new URL('../../web/js/stimuli.js', import.meta.url), 'utf8'), c);
  const play = (s) => { stamp = s; c.EEG.playStim('tone:f=1000;ms=50', 5100); return [starts.at(-1), c.EEG.lastSound.at]; };
  assert.deepEqual(play({ contextTime: 9.98, performanceTime: 5000 }).map((v) => Math.round(v * 1000) / 1000), [10.08, 5100]);  // вывод отстаёт на 20 мс
  const [t, at] = play({ contextTime: 9.98, performanceTime: 2 });  // отметка пятисекундной давности
  assert.ok(Math.abs(t - 10.09) < 1e-6 && Math.abs(at - 5100) < 1e-6);
});
