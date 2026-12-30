// node --test tests/js/i18n.test.mjs — перевод в браузере совпадает с переводом на сервере (общие примеры — tests/i18n_vectors.json).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const read = (p) => fs.readFileSync(new URL(p, import.meta.url), 'utf8');
const ctx = vm.createContext({}); vm.runInContext(read('../../web/js/i18n.js'), ctx);
const { Catalogue } = ctx.EEG_I18N;

test('общие примеры', () => {
  const v = JSON.parse(read('../i18n_vectors.json')), c = new Catalogue(v.entries); c.protect(...v.protect);
  for (const [a, b] of v.cases) assert.equal(c.tr(a), b);
  assert.deepEqual([...c.missing.keys()].sort(), [...v.missing].sort());
});

// tests/test_i18n.py передаёт сюда весь каталог и тысячи строк и сверяет ответы с Python
if (process.env.I18N_PARITY) test('весь каталог', () => {
  const d = JSON.parse(fs.readFileSync(process.env.I18N_PARITY, 'utf8')), c = new Catalogue(d.entries); c.protect(...d.protect);
  fs.writeFileSync(process.env.I18N_PARITY + '.out', JSON.stringify(d.texts.map((t) => c.tr(t))));
});
