// node --test tests/js/ticks.test.mjs — деления осей: круглые, внутри диапазона, без «-0».
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const win = { EEG: { on() {} }, addEventListener() {}, document: { addEventListener() {} } }; win.window = win;
vm.runInContext(fs.readFileSync(new URL('../../web/js/charts.js', import.meta.url), 'utf8') + ';globalThis.T = (window.CH || CH).ticks;', vm.createContext(win));
const ticks = (...a) => [...win.T(...a)].map((v) => +v.toFixed(9));

test('деления круглые и не выходят за края', () => {
  assert.deepEqual(ticks(0, 40, 8), [0, 5, 10, 15, 20, 25, 30, 35, 40]);
  assert.deepEqual(ticks(0, 1, 5), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(ticks(-85.1, 48.3, 5), [-75, -50, -25, 0, 25]);
  assert.deepEqual(ticks(1, 7, 6), [1, 2, 3, 4, 5, 6, 7]);
});
test('ноль без минуса, цифр после запятой столько, сколько нужно шагу', () => {
  const t = win.T(-1.5, 8, 5); assert.ok(t.every((v) => !Object.is(v, -0)));
  assert.equal(win.T(0, 1, 4).digits, 1); assert.equal(win.T(0, 1, 5).digits, 1); assert.equal(win.T(0, 100, 4).digits, 0);
});
