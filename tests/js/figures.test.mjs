// Рисунки методов и объёмная голова: чистые функции web/js/viz/{figmath,head3d}.js
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const win = { TextDecoder, DataView, Uint8Array, Float32Array, Int32Array, Uint16Array }; win.window = win; vm.createContext(win);
for (const f of ['math', 'figmath', 'head3d']) vm.runInContext(fs.readFileSync(new URL(`../../web/js/viz/${f}.js`, import.meta.url), 'utf8'), win);
const V = win.VZ, fx = JSON.parse(fs.readFileSync(new URL('../fixtures/figures.json', import.meta.url))), plain = (v) => JSON.parse(JSON.stringify(v));

test('все рисунки образца приводятся к одному виду', () => {
  const F = fx.figures.map(V.fig); assert.ok(F.every((f) => f.ok)); assert.deepEqual(F.map((f) => f.kind), ['line', 'heatmap', 'bars', 'points', 'matrix', 'topo', 'line', 'points']);
  assert.ok(F[0].grouped); assert.deepEqual(plain(F[0].channels), ['Pz', 'Cz', 'O1']); assert.ok(F[1].div && F[1].lim[0] === -F[1].lim[1]); assert.ok(!F[4].div); assert.equal(F[4].lim[0], 0);
});
test('пустое, неровное и незнакомое объясняется, а не роняет экран', () => {
  for (const f of [null, {}, { kind: 'pie' }, { kind: 'line', series: [] }, { kind: 'heatmap', z: [[1, 2], [3]] }, { kind: 'matrix', z: [[null]] }, { kind: 'topo', values: {} }]) { const q = V.fig(f); assert.equal(q.ok, false); assert.ok(q.why.length > 5); }
});
test('пропуски остаются пропусками, а не нулями', () => { const F = V.fig({ kind: 'line', x: [0, 1, 2], series: [{ label: 'а', y: [1, null, 3] }] }); assert.ok(Number.isNaN(F.series[0].y[1])); assert.deepEqual(plain(V.figRange(F).y), [.84, 3.16]); });
test('столбики всегда считаются от нуля', () => { const r = V.figRange(V.fig({ kind: 'bars', x: ['а', 'б'], series: [{ label: 'q', y: [40, 50] }] })); assert.equal(r.y[0], 0); });
test('интервал точек считается по самим точкам', () => { const s = V.fig({ kind: 'points', x: ['а'], series: [{ label: 'q', y: [[1, 2, 3]] }] }).series[0]; assert.equal(s.y[0], 2); assert.ok(Math.abs(s.hi[0] - 4.484) < .01); });
test('масштаб не выходит за данные', () => { assert.deepEqual(plain(V.axZoom([0, 10], 5, .5, [0, 10])), [2.5, 7.5]); assert.deepEqual(plain(V.axZoom([0, 5], 0, 4, [0, 10])), [0, 10]); assert.deepEqual(plain(V.axPan([8, 10], 5, [0, 10])), [8, 10]); });
test('таблица повторяет числа рисунка', () => { const t = V.figTable(V.fig(fx.figures[2])); assert.equal(t.head.length, 7); assert.deepEqual(plain(t.rows[0].slice(0, 4)), ['0-back', 4.1, 3.5, 4.7]); assert.equal(V.pText(.0004), '< 0,001'); });

test('сетка головы замкнута вокруг черепа и симметрична', () => {
  const m = V.headMesh(.09); assert.ok(m.nv > 1500 && m.i.length > 9000); assert.ok(m.i.every((i) => i < m.nv));
  assert.equal(V.headSdf(.3, .5, .2), V.headSdf(-.3, .5, .2));
});
test('электроды лежат на поверхности; лево слева, лоб спереди', () => {
  const at = (x, y) => V.headAt([x, y]), l = at(-.46, 0), r = at(.46, 0), f = at(0, .5), o = at(-.3, -.86);
  for (const q of [l, r, f, o]) assert.ok(Math.abs(V.headSdf(...q.p)) < .003);
  assert.ok(l.p[0] < -.3 && Math.abs(l.p[0] + r.p[0]) < 1e-6); assert.ok(f.p[1] > .3); assert.ok(o.p[1] < -.6);
});
test('заливка есть только рядом с электродами и равна измеренному под ними', () => {
  const a = V.headAt([-.46, 0]).p, b = V.headAt([.46, 0]).p, els = [{ p: a, v: 10 }, { p: b, v: -4 }], at = V.headField(els, a);
  assert.ok(Math.abs(at.v - 10) < .05 && at.a === 1); assert.equal(V.headField(els, V.headAt([0, -.9]).p).a, 0);
});
test('камера: сверху нос вверх и левое полушарие слева, сзади левое слева', () => {
  const l = V.headAt([-.46, 0]).p, f = V.headAt([0, .5]).p, o = V.headAt([0, -.5]).p, top = V.headCam(Math.PI, 1.5, 8, 1), back = V.headCam(Math.PI, .1, 8, 1), front = V.headCam(0, .1, 8, 1);
  assert.ok(V.headProject(top, l, 100, 100)[0] < 50); assert.ok(V.headProject(top, f, 100, 100)[1] < V.headProject(top, o, 100, 100)[1]); assert.ok(V.headProject(back, l, 100, 100)[0] < 50); assert.ok(V.headProject(front, l, 100, 100)[0] > 50);
});
test('дуга начинается и кончается на электродах и проходит над головой', () => { const a = V.headAt([-.46, 0]).p, b = V.headAt([.46, 0]).p, q = V.headArc(a, b); assert.deepEqual(plain(q[0]), plain(a)); q.slice(4, -4).forEach((p) => assert.ok(V.headSdf(...p) > .02)); });
