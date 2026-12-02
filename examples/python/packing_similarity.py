#!/usr/bin/env python3
"""Packing similarity (COMPACK): do two crystals pack the same way?

Two acetic acid lattice energy minima from a crystal structure prediction run,
related by an inversion, compared by each of occ's three methods.

The command line equivalent:
    occ compack tests/data/compack/acetic-a.cif tests/data/compack/acetic-b.cif

Run from the occ source tree:
    python examples/python/packing_similarity.py
"""

from pathlib import Path

import occpy

data = Path(__file__).resolve().parents[2] / "tests" / "data" / "compack"
a = occpy.Crystal.from_cif_file(str(data / "acetic-a.cif"))
b = occpy.Crystal.from_cif_file(str(data / "acetic-b.cif"))

for method in (occpy.PackingMethod.Compack, occpy.PackingMethod.Rigid,
               occpy.PackingMethod.Overlay):
    opts = occpy.PackingSimilarityOptions()
    opts.method = method
    # safe here: P2_1/c holds both mirror images of every environment
    opts.allow_inversion = occpy.has_improper_symmetry(a)
    result = occpy.compare_packing(a, b, opts)
    print(f"{method.name:8s} {result.n_matched}/{result.n_neighbours} "
          f"rmsd {result.rmsd:.4f} A, inverted: {result.inverted}")
