// node --test tests/js/body.test.mjs — живые пульс, мышца и глаза: точки графика и слова.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const EEG = { on() {} }, CH = { num: (v, d) => v.toFixed(d) };
const win = { EEG, CH, setInterval() {}, addEventListener() {} }; win.window = win;
vm.runInContext(fs.readFileSync(new URL('../../web/js/viz/body.js', import.meta.url), 'utf8'), vm.createContext(win));
const B = EEG.body;

test('один удар — одна точка, хотя сообщения идут четыре раза в секунду', () => {
  const h = []; let last = 0;
  for (let t = 100; t < 110; t += 0.25) last = B.push(h, { kind: 'ecg', rr_ms: 800, ago_s: (t - 100) % 0.8 }, t, last);
  assert.ok(h.length >= 12 && h.length <= 13, String(h.length));
});
test('старые точки уходят', () => {
  const h = []; for (let t = 0; t <= 60; t++) B.push(h, { kind: 'eog', now: t }, t, 0);
  assert.equal(h[0][0], 40); assert.equal(h.length, 21);
});
test('слова: число, единица источника, без оценок', () => {
  assert.equal(B.text({ kind: 'ecg', bpm: 71.6, rr_ms: 838, good: 0.96 }, 'АЦП').n, '72');
  const e = B.text({ kind: 'emg', level: 4.26, low: 2, top: 38, mdf: 81 }, 'АЦП'); assert.deepEqual([e.n, e.u], ['4.3', 'АЦП']);
  assert.equal(B.text({ kind: 'eog', moves: 3, span_s: 8, top: 210 }, '').n, '3');
});
