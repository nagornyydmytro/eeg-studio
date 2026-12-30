// node --test tests/js/viz.test.mjs — расчёты графиков без рисования: ось времени, карта головы, норма, раскладка, разбор ответа.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const win = { TextDecoder, DataView, Uint8Array, Float32Array }; win.window = win;
vm.runInContext(fs.readFileSync(new URL('../../web/js/viz/math.js', import.meta.url), 'utf8'), vm.createContext(win));
const V = win.VZ, eq = (a, b, m) => assert.equal(JSON.stringify(a), JSON.stringify(b), m), near = (a, b, d = 1e-6) => assert.ok(Math.abs(a - b) < d, `${a} ≠ ${b}`);

test('масштаб держит точку под курсором, окно не выходит за запись', () => {
  const v = V.zoom([10, 20], 12, .5, 100); near((12 - v[0]) / (v[1] - v[0]), .2); near(v[1] - v[0], 5);
  eq(V.zoom([0, 90], 45, 10, 100), [0, 100]); eq(V.pan([90, 100], 50, 100), [90, 100]); eq(V.pan([0, 10], -5, 100), [0, 10]);
  near(V.zoom([5, 5.2], 5.1, .01, 100)[1] - V.zoom([5, 5.2], 5.1, .01, 100)[0], V.MIN_SPAN);
});
test('метки осей круглые и внутри окна', () => {
  eq(V.ticks(0, 45, 9), [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]); assert.ok(V.ticks(-1.7, 1.7, 5).includes(0));
  const t = V.timeTicks(61, 119, 6); assert.ok(t.at.length <= 6 && t.at.every((x) => x >= 61 && x <= 119 && x % t.step === 0));
  assert.equal(V.fmtT(59.96, .1), '1:00,0'); assert.equal(V.fmtT(3725), '1:02:05'); assert.equal(V.fmtT(8.35, .05), '0:08,35');
  eq([.8, 3, 7, 40, 99].map(V.round), [.5, 2, 5, 20, 50]);
});
test('карта между электродами: только от восьми и с охватом', () => {
  const six = [[-.4, 0], [0, 0], [.4, 0], [0, -.4], [-.3, -.9], [.3, -.9]], ring = [...Array(8)].map((_, i) => [.8 * Math.cos(i * Math.PI / 4), .8 * Math.sin(i * Math.PI / 4)]);
  assert.equal(V.topo(six).ok, false); assert.match(V.topo(six).why, /электродов 6/); assert.equal(V.topo(ring.map(([x, y]) => [x / 4, y / 4])).ok, false);
  const t = V.topo(ring); assert.ok(t.ok && V.inHull(t.hull, 0, 0) && !V.inHull(t.hull, .95, 0));
  const f = V.interp(ring, ring.map((_, i) => i)); assert.equal(f(...ring[3]), 3); const c = f(0, 0); near(c, 3.5, 1e-9);
});
test('норма считается только по прежним записям, плохие не входят', () => {
  const n = V.norm([1, 2, null, 3, 10]); eq([n[0], n[1], n[2], n[3]], [null, null, null, null]); eq(n[4], { mid: 2, lo: 1, hi: 3, n: 3 });
});
test('интервал Стьюдента и среднее мощности', () => {
  const c = V.ci([1, 2, 3, 4, 5]); near(c.m, 3); near(c.hi - 3, 2.776 * Math.sqrt(2.5) / Math.sqrt(5), 1e-3); assert.equal(V.ci([1, 2]).lo, undefined);
  near(V.meanDb([0, 1, 2], [0, 10, 99], 0, 1), 10 * Math.log10(5.5)); near(V.meanDb([0, 1, 2], [0, 10, 99], 0, 2, (t) => t > 0), 0);
});
test('точки не прячутся друг под другом', () => { const y = [5, 5, 5, 6, 20], x = V.spread(y, 4); for (let i = 0; i < 5; i++) for (let j = 0; j < i; j++) assert.ok((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 >= 16 - 1e-9); });
test('раскладка: чужое убирается, порядок и размеры остаются, пустая остаётся пустой', () => {
  const av = ['a', 'b', 'c'], def = [{ id: 'a', size: 'l' }, { id: 'z', size: 's' }];
  eq(V.layout([{ id: 'c', size: 's' }, { id: 'x' }, { id: 'c' }, { id: 'a', size: 'huge' }, null], av, def), [{ id: 'c', size: 's' }, { id: 'a', size: 'm' }]);
  eq(V.layout(null, av, def), [def[0]]); eq(V.layout([], av, def), []); eq(V.layout('сломано', av, def), [def[0]]);
  eq(V.move([{ id: 'a' }, { id: 'b' }], 'b', -1), [{ id: 'b' }, { id: 'a' }]); eq(V.move([{ id: 'a' }], 'a', -1), [{ id: 'a' }]);
});
test('ответ сервера: массивы на своих местах', () => {
  let j = JSON.stringify({ d: { t: 1, p: { $: 0 }, r: [{ q: { $: 1 } }] }, a: [[2, 3], [2]] }); j += ' '.repeat((4 - (Buffer.byteLength(j) % 4)) % 4);
  const h = Buffer.from(j), b = Buffer.concat([Buffer.alloc(4), h, Buffer.from(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer)]); b.writeUInt32LE(h.length);
  const d = V.unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); eq(Array.from(V.row(d.p, 1)), [4, 5, 6]); eq(Array.from(d.r[0].q), [7, 8]);
});
test('ближайший отсчёт и участок', () => { assert.equal(V.near([0, 1, 2, 4], 2.9), 2); assert.equal(V.near([0, 1, 2, 4], 9), 3); const s = [{ a: 0, b: 2, state: 'ok' }, { a: 2, b: 5, state: 'flat' }]; assert.equal(V.inSpans(s, 2).state, 'flat'); assert.equal(V.inSpans(s, 7), null); });
