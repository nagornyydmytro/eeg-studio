// node --test tests/js/home.test.mjs — «следующее действие» на главной вычисляется из состояния студии.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const E = { on() {}, guard: (f) => f }; const win = { EEG: E }; win.window = win;
vm.runInContext(fs.readFileSync(new URL('../../web/js/home.js', import.meta.url), 'utf8'), vm.createContext(win));
const ok = { running: false, recording: false, person: { named: true, consent: true }, others: 1, board: 'board', boardError: '', lamp: null, advice: null };
const next = (o) => E.home.next({ ...ok, ...o });
const lamp = (...h) => ({ title: 'Независимая проверка', why: '', history: h });

test('порядок: идущий опыт, участник, согласие, плата, опыт', () => {
  assert.equal(next({ running: true, person: { named: false } }).id, 'resume');
  assert.equal(next({ recording: true }).id, 'recording');
  assert.equal(next({ person: { named: false }, others: 0 }).id, 'create');
  assert.equal(next({ person: { named: false }, others: 2 }).id, 'choose');
  assert.equal(next({ person: { named: true, consent: false } }).id, 'consent');
  assert.equal(next({ board: 'sim' }).id, 'connect');
  assert.equal(next({}).id, 'first');
});
test('причина неудачного подключения показывается, потерянная плата называется потерянной', () => {
  const n = next({ board: 'sim', boardError: 'Плата не найдена.' });
  assert.deepEqual([n.text, n.error], ['Плата не найдена.', true]);
  assert.equal(next({ board: 'lost' }).title, 'Плата не отвечает');
});
test('начатая лампа важнее совета, пройденная до конца уступает ему', () => {
  const advice = { title: 'Альфа-ритм', text: 'Повторите в другой день', button: 'Повторить' };
  assert.equal(next({ advice }).id, 'advice');
  assert.match(next({ advice, lamp: lamp({ stage: 'train', complete: true }) }).title, /независимая проверка/);
  assert.equal(next({ advice, lamp: lamp({ stage: 'control', complete: true }) }).id, 'advice');
  assert.equal(next({ advice, lamp: lamp() }).id, 'advice');
});
test('на главной названа та лампа, которую начали', () => {
  const l = { ...lamp({ stage: 'train', complete: true }), name: 'Лампа счётом в уме' };
  assert.equal(next({ lamp: l }).title, 'Лампа счётом в уме: независимая проверка');
});
