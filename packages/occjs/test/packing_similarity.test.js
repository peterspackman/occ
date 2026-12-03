import { describe, test, expect, beforeAll } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadOCC } from '../dist/index.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.join(here, '../../../tests/data/compack');
const cif = (name) => fs.readFileSync(path.join(DATA, `${name}.cif`), 'utf8');

describe('packing similarity bindings', () => {
  let occ;

  beforeAll(async () => {
    occ = await loadOCC();
  });

  test.each(['Compack', 'Rigid', 'Overlay'])(
    '%s: inversion-related minima are the same packing',
    (method) => {
      const a = occ.Crystal.fromCifString(cif('acetic-a'));
      const b = occ.Crystal.fromCifString(cif('acetic-b'));
      expect(occ.hasImproperSymmetry(a)).toBe(true);
      const opts = new occ.PackingSimilarityOptions();
      opts.method = occ.PackingMethod[method];
      opts.allowInversion = true;
      const r = occ.comparePacking(a, b, opts);
      expect(r.samePacking).toBe(true);
      expect([r.nMatched, r.nNeighbours]).toEqual([15, 15]);
      expect(r.inverted).toBe(true);
      expect(r.matches().length).toBe(15);
      [a, b, opts, r].forEach((x) => x.delete());
    },
  );

  test('a comparer prepares each structure once', () => {
    const a = occ.Crystal.fromCifString(cif('acetic-a'));
    const b = occ.Crystal.fromCifString(cif('acetic-b'));
    const opts = new occ.PackingSimilarityOptions();
    opts.method = occ.PackingMethod.Rigid;
    opts.allowInversion = true;
    const comparer = new occ.PackingComparer(a, opts);
    const pa = comparer.prepare(a);
    const pb = comparer.prepare(b);
    expect([pa.valid(), pa.improperSymmetry(), pa.size()]).toEqual([true, true, 4]);
    const r = comparer.compare(pa, pb, undefined);
    expect(r.samePacking).toBe(true);
    expect(r.inverted).toBe(true);
    const proper = comparer.compare(pa, pb, false);
    expect(proper.samePacking).toBe(true);
    expect(proper.inverted).toBe(false);
    expect(r.referenceCentral().molecule).toBeGreaterThanOrEqual(0);
    for (const m of r.matches()) {
      expect(m.candidateImage.molecule).toBeGreaterThanOrEqual(0);
      expect(m.candidateImage.shift.length).toBe(3);
    }
    [a, b, opts, comparer, pa, pb, r, proper].forEach((x) => x.delete());
  });
});
