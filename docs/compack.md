# Comparing crystal packings: `occ compack`

`occ compack` tells you whether two crystal structures of the same compound
pack the same way. It builds a cluster of molecules around one central
molecule in each structure, overlays the two clusters, and counts how many
molecules match. This is the method of Chisholm & Motherwell (J. Appl. Cryst.
2005, 38, 228), as in Mercury's packing similarity.

```bash
occ compack reference.cif candidate.cif         # candidate against reference
occ compack landscape.cif                       # every block against the first
occ compack landscape.cif --matrix --threads 8  # every pair
occ compack a.cif b.cif --view                  # look at the overlays
```

Each data block of a CIF counts as a separate structure. The first structure
given is the reference. Without `--matrix`, every other structure is compared
against it. With `--matrix`, every pair is compared, and the structures are
grouped into distinct packings.

Output is one line per comparison:

```
  acetic-b                 15/15  rmsd  0.1291  inverted  same packing
  acetic-carboxyl-a         5/15  rmsd  0.9318  inverted
```

`15/15` means all 15 neighbours matched. `rmsd` is over the atoms of every
matched molecule, in Å. `inverted` means the best overlay needed an inversion.
"same packing" means every neighbour matched.

## Methods

There are three, chosen with `--method`. They mostly agree. Where they differ,
it's usually a borderline molecule.

- `compack` (the default): the published method. A molecule matches when the
  distances between it and every other molecule already matched in the
  cluster agree with the other structure's, to within `--distance-tolerance`
  (relative, default 0.2 as in Mercury; the paper used 0.15). Molecules are
  matched atom by atom through their bond graphs, with atoms typed by
  element and number of attached hydrogens, so symmetry-equivalent atoms
  are handled properly. A full match is then overlaid to give the RMSD.
- `rigid`: every molecule is treated as a copy of one rigid body, and a
  neighbour matches when its RMSD after the cluster overlay is within
  `--tolerance` (Å, default 1). Fast, and works best for rigid molecules.
  This is the method from klasp.
- `overlay`: like `rigid`, but each pair of molecules gets its own atom
  correspondence, so flexible molecules are fine. This is the method from
  cebuns.

## Options worth knowing

- `-n`: neighbours in the cluster (default 15, as in COMPACK and Mercury).
- `--inversion auto|on|off`: whether an overlay may go through an
  inversion. With `auto` it's allowed when either crystal has an improper
  operation (inversion, mirror or glide), because then the mirror image of
  each environment is in that crystal as well. Turn it on to treat
  enantiomorphic packings as the same.
- `--max-rmsd`: also require the full-cluster RMSD to be under this before
  calling two structures the same packing.
- `--all-atoms`: include hydrogens. By default only heavy atoms are used,
  unless that leaves a molecule's orientation undetermined.
- `--json file`: one record per comparison, with fields `a`, `b`,
  `n_matched`, `n_neighbours`, `rmsd`, `inverted` and `same_packing`.

Each structure is prepared once, which is most of the work. After that,
comparisons are cheap: all 411,778 pairs of a 908-structure landscape take
about 9 s on 11 threads, in under 100 MB.

## `--view`

Opens the comparisons in the terminal viewer (see below). Each frame shows the
reference cluster overlaid on the candidate's:

- blue: the central molecule
- green: matched
- amber: matched, but more than 1 Å off
- red: unmatched
- grey: the candidate structure

## From scripts

The same thing is available from Python, Lua and JS. For more than a couple of
comparisons, prepare each structure once:

```python
from occpy import Crystal, PackingComparer, PackingMethod, PackingSimilarityOptions

crystals = [Crystal.from_cif_file(f) for f in files]
opts = PackingSimilarityOptions()
opts.method = PackingMethod.Compack
comparer = PackingComparer(crystals[0], opts)
prepared = [comparer.prepare(c) for c in crystals]
r = comparer.compare(prepared[0], prepared[1])
print(r.n_matched, r.rmsd, r.same_packing)
```

`compare_packing(a, b, opts)` does a one-off comparison. See
`examples/python/packing_similarity.py` and `examples/lua/packing_similarity.lua`.

# Looking at structures: `occ view`

```bash
occ view structure.cif          # interactive
occ view mol.xyz --once         # print it and exit
occ view a.cif -d "(001)" --once --cols 100
```

The viewer opens xyz, CIF and SHELX files. Every block and file becomes a frame
you can step through. In terminals that support the Kitty graphics protocol
(Kitty, Ghostty, WezTerm) it draws real images. Elsewhere it uses coloured
half blocks; force that with `--blocks`.

Keys (`?` lists them all):

| key | |
|---|---|
| drag, arrows, `hjkl` | turn |
| `+` `-`, wheel | zoom |
| `n` `p`, `g` `G` | next/previous frame, first/last |
| `d` | look along a direction: `a`, `c*`, `[110]`, `(1-11)` |
| `1` `2` `3` | look along a, b, c |
| `s` | ball and stick, space filling, wireframe |
| `f` | toon, lit, flat shading |
| `[` `]` | thinner/thicker wireframe lines |
| `c` | 1, 2 or 3 unit cells along each axis |
| `tab` | switch to the powder pattern (crystals) |
| `r` | reset the view |
| `L` | frame list |
| `q` | quit |

`--once` prints the picture to stdout and exits, which is handy in scripts
and notebooks.
