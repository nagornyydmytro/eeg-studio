// node --test tests/js/audit_fixes.test.mjs — занятые входы платы, готовые записи демонстрации, название методики в сравнении.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const E = { on() {}, guard: (f) => f }, win = { EEG: E, $: () => null, $$: () => [] }; win.window = win; vm.createContext(win);
for (const f of ['hardware', 'demo', 'compare']) vm.runInContext(fs.readFileSync(new URL(`../../web/js/${f}.js`, import.meta.url), 'utf8'), win);
const plain = (x) => JSON.parse(JSON.stringify(x));
const M = (id, signal, channels, names) => ({ id, signal, channels, names }), C3 = M('eeg1_c3', 'eeg', [0], ['C3']), FP = M('eeg1_fpz', 'eeg', [0], ['Fpz']), ECG = M('ecg', 'ecg', [0], ['Сердце']);
const one = ['Fpz', 'Ch2', 'Ch3', 'Ch4', 'Ch5', 'Ch6'], all = ['C3', 'Cz', 'C4', 'Pz', 'O1', 'O2'], none = ['Ch1', 'Ch2', 'Ch3'];

test('входы без электродов на экране платы не показываются', () => {
  assert.deepEqual(plain(E.usedChannels(one, 6, FP)), [0]);
  assert.deepEqual(plain(E.usedChannels(one, 6, null)), [0]);
  assert.deepEqual(plain(E.usedChannels(all, 6, FP)), [0, 1, 2, 3, 4, 5]);  // схема уже не та: верим именам
  assert.deepEqual(plain(E.usedChannels(none, 3, ECG)), [0]);
  assert.deepEqual(plain(E.usedChannels(none, 3, null)), [0, 1, 2]);
});
test('схема на экране платы соответствует электродам', () => {
  assert.equal(E.montageOf([C3, FP, ECG], one).id, 'eeg1_fpz');
  assert.equal(E.montageOf([C3, FP, ECG], all), undefined);
});
test('плитка демонстрации открывает подготовленную запись, а не прерванный опыт', () => {
  const rs = [{ protocol: 'alpha_eyes', session: 'mine', started: 200 }, { protocol: 'alpha_eyes', session: 'show', started: 90 }];
  assert.equal(E.demo.showcase(rs, 'alpha_eyes', 100).session, 'show');
  assert.deepEqual(plain(E.demo.showcase(rs, 'aep', 100)), {});
});
test('методика названа словами', () => {
  assert.equal(E.methodName([{ title: 'Альфа-ритм', version: 2 }]), 'Альфа-ритм, версия 2');
  assert.equal(E.methodName([{ title: 'А', version: 4 }, { title: 'Б', version: 4 }]), 'А и похожие, версия 4');
});
