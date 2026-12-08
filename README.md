# Open Computational Chemistry (OCC)
<img src="https://github.com/peterspackman/occ/raw/main/docs/static/occ.png" width=640/>

[![Build & Test](https://github.com/peterspackman/occ/actions/workflows/build_test.yml/badge.svg)](https://github.com/peterspackman/occ/actions/workflows/build_test.yml)
[![PyPI version](https://badge.fury.io/py/occpy.svg)](https://badge.fury.io/py/occpy)
[![PyPI Downloads](https://img.shields.io/pypi/dm/occpy)](https://pypi.org/project/occpy/)
[![Zenodo DOI](https://zenodo.org/badge/292276139.svg)](https://zenodo.org/doi/10.5281/zenodo.10703204)
[![Paper DOI](https://joss.theoj.org/papers/10.21105/joss.09609/status.svg)](https://doi.org/10.21105/joss.09609)

A next-generation quantum chemistry and crystallography program and library, designed for modern computational workflows.

> **Note**: OCC is in active development and undergoes frequent changes. The API and features are not yet stable.

## Installation

### From PyPI

The easiest way to install OCC is via pip:

```bash
pip install occpy
```

Supported Python versions:
- Python 3.10, 3.11, 3.12, 3.13

Pre-built wheels are available for:
- Linux (x86_64)
- macOS (x86_64 and ARM64/Apple Silicon via universal2 wheels)

## Features

### Quantum Chemistry

OCC provides comprehensive functionality for ground-state single-point calculations:

- **Electronic Structure Methods**
  - Hartree-Fock (Restricted, Unrestricted, and General Spinorbitals)
  - Density-Functional Theory (Restricted & Unrestricted)
    - Supported approximations: LDA, GGA, meta-GGA
    - Global hybrid functionals (range-separated support planned)
  - Density fitting (RI-JK) with auxiliary basis sets
  - GFN2-xTB semi-empirical tight-binding (molecular + periodic; see below)
  - Implicit solvation: SMD, and openCOSMO-RS 24a (`occ cosmo-rs`,
    or `occ cg --solvation-model cosmo-rs`); CPCM-X for xTB.
    No solvent segment ensembles are shipped: compute them with
    `occ cosmo-rs <solvent>.xyz --write-segments <solvent>.json`, or give a
    solvent geometry directly with `--solvent-geometry`
  - XDM dispersion model
  - D4 (DFT-D4) dispersion correction

- **Property Calculations**
  - Molecular and atomic multipole moments (up to hexadecapole)
  - Electron density, Electrostatic potential
  - CHELPG charges
  - Isosurfaces, generation of volumetric data and more...

### Crystal Structure Analysis

- CIF file processing (via gemmi)
- Advanced periodic analysis:
  - Fast periodic bond detection
  - Symmetry-unique molecule generation
  - Dimer identification
- Energy calculations:
  - CrystalExplorer model energies
  - Automatic direct space lattice energy summation
  - Wolf summation for neutral molecular crystals
- Surface analysis:
  - Hirshfeld surfaces
  - Promolecule surfaces

### GFN2-xTB

OCC ships a native C++ implementation of the GFN2-xTB semi-empirical
tight-binding method (Bannwarth, Ehlert, Grimme, *J. Chem. Theory Comput.*
**15**, 1652 (2019), [doi:10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176)).
The implementation was developed with reference to Grimme's xTB and the
[tblite](https://github.com/tblite/tblite) reference implementation
(Apache-2.0 / LGPL-3.0+), and uses the published GFN2-xTB parameter set
(bundled in `share/xtb/gfn2.json`).

**Available now**

- Molecular SCC: full GFN2 with CAMM multipole AES, on-site polarisation,
  third-order, and native D4 dispersion -- agrees with xTB to single uHa
  on small molecules.
- Periodic SCC (Gamma-only and Monkhorst-Pack k-point sampling) on real
  molecular crystals, with multipole AES, Ewald-summed gamma, and
  lattice-summed D4.
- Analytical molecular gradient, with or without multipoles, validated
  to 1e-5 Ha/Bohr against finite differences of the energy; numerical
  Hessian for frequencies.
- Implicit solvation via CPCM-X and SMD-xTB.
- Bindings via the `XtbCalculator` class in Python (nanobind) and
  JS/WASM (emscripten/embind).

**Current limitations**

- Periodic gradient and crystal-cell optimisation are not yet wired up.
- Open-shell GFN2 (and GFN1/GFN0) are out of scope for v1.
- Periodic energies on dense molecular crystals are ~0.4-0.6 mHa/atom too
  bound versus tblite (missing WSC-image averaging in the gamma build is
  the leading suspect).

### Additional Features

- Spherical harmonic transforms (FFT-based)
- Molecular point group detection
- File format support:
  - Gaussian fchk files (read/write)
  - Molden files
  - NumPy `.npy` arrays (write)
  - QCSchema JSON
  - Basic Gaussian input files
- Geometric algorithms:
  - Marching cubes
  - Morton codes for linear-hashed octrees
- Electronegativity equilibration method for charges
- Python bindings via nanobind

## Python API Examples

```python
import occpy
from occpy import Crystal, Molecule, AOBasis, HartreeFock, DFT
from occpy import SpinorbitalKind

# Set up basic configuration
occpy.set_log_level(occpy.LogLevel.WARN)  # Configure logging level
# occpy.set_data_directory("/path/to/basis/sets")  # Optional: Set basis set path

# Load molecule from XYZ file
mol = Molecule.from_xyz_file("h2o.xyz")

# Basic Restricted Hartree-Fock calculation
basis = AOBasis.load(mol.atoms(), "6-31G")
hf = HartreeFock(basis)
scf = hf.scf()
energy = scf.run()
wfn = scf.wavefunction()

# DFT calculation
dft = DFT("B3LYP", basis)
ks = dft.scf(SpinorbitalKind.Unrestricted)
ks.set_charge_multiplicity(0, 1)
energy = ks.run()

# Crystal structure analysis
crystal = Crystal.from_cif_file("structure.cif")
dimers = crystal.symmetry_unique_dimers(10.0)  # Get unique dimers within 10 A
```

For more examples and detailed API documentation, please refer to the [documentation](docs_url_here).

## Build from Source

### Prerequisites

- C++17 compliant compiler (GCC 10+ recommended)
- CMake 3.15+
- Ninja (recommended) or Make

### Dependencies

OCC uses modern C++ libraries to provide its functionality:

| Library | Version | Description |
|---------|---------|-------------|
| [CLI11](https://github.com/CLIUtils/CLI11) | 2.4.2 | Command line parser |
| [Eigen3](https://eigen.tuxfamily.org/) | 3.4.0+ | Linear algebra |
| [fmt](https://github.com/fmtlib/fmt) | 11.0.2 | String formatting |
| [gemmi](https://gemmi.readthedocs.io/) | 0.6.5 | Crystallographic file handling |
| [LBFGS++](https://lbfgspp.statr.me/) | master | Optimization algorithms |
| [libcint](https://github.com/sunqm/libcint) | 6.1.2 | Gaussian integrals |
| [libxc](http://www.tddft.org/programs/libxc/) | 6.2.2 | Exchange-correlation functionals |
| [nlohmann/json](https://github.com/nlohmann/json) | 3.11.3 | JSON handling |
| [scnlib](https://github.com/eliaskosunen/scnlib) | 4.0.1 | String parsing |
| [spdlog](https://github.com/gabime/spdlog) | 1.15.0 | Logging |
| [unordered_dense](https://github.com/martinus/unordered_dense) | 4.5.0 | Hash containers |

Optional dependencies:
- [nanobind](https://github.com/wjakob/nanobind) (2.4.0) - For Python bindings

Most dependencies are automatically handled through [CPM](https://github.com/cpm-cmake/CPM.cmake). System-installed versions of Eigen3 and libxc can be used if available.

OCC's molecular geometry optimizer follows the translation-rotation internal coordinates (TRIC) and step control of [geomeTRIC](https://github.com/leeping/geomeTRIC) (L.-P. Wang and C. Song, *J. Chem. Phys.* **144**, 214108 (2016)), and starts from Lindh's model Hessian (R. Lindh *et al.*, *Chem. Phys. Lett.* **241**, 423 (1995)).

### Build Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/peterspackman/occ.git
   cd occ
   ```

2. Configure dependency caching (recommended):
   ```bash
   export CPM_SOURCE_CACHE="$HOME/.cache/cpm"
   ```

3. Build with CMake:
   ```bash
   mkdir build && cd build
   
   # Using system dependencies (if available)
   cmake .. -GNinja

   # OR download all dependencies
   cmake .. -GNinja -DUSE_SYSTEM_LIBXC=OFF -DUSE_SYSTEM_EIGEN=OFF

   # Build the executable
   ninja occ
   ```

### CMake Options

- `USE_SYSTEM_LIBXC`: Use system-installed libxc (default: ON)
- `USE_SYSTEM_EIGEN`: Use system-installed Eigen3 (default: ON)
- `WITH_PYTHON_BINDINGS`: Build Python bindings (default: OFF)
- `USE_MLX`: Enable MLX integration (default: OFF)
- `USE_QCINT`: Use QCInt instead of libcint (default: OFF)
- `ENABLE_HOST_OPT`: Enable host-specific optimizations (default: OFF)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## Citation

If you use OCC in your research, please cite the appropriate papers for all
functionals, methods etc. you use, along with the citations for the core
dependencies here.

If you use the GFN2-xTB implementation, cite:

- C. Bannwarth, S. Ehlert, S. Grimme,
  *GFN2-xTB -- An Accurate and Broadly Parametrized Self-Consistent
  Tight-Binding Quantum Chemical Method with Multipole Electrostatics and
  Density-Dependent Dispersion Contributions*,
  J. Chem. Theory Comput. **15**, 1652-1671 (2019).
  [doi:10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176)
- E. Caldeweyher, S. Ehlert, S. Grimme et al.,
  *A generally applicable atomic-charge dependent London dispersion
  correction*, J. Chem. Phys. **150**, 154122 (2019).
  [doi:10.1063/1.5090222](https://doi.org/10.1063/1.5090222)

The OCC implementation of GFN2-xTB is independent of, but was developed
with reference to, the [tblite](https://github.com/tblite/tblite) project.

If you use the DFT-D4 dispersion correction (a `-d4` method), cite:

- E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher,
  C. Bannwarth, S. Grimme,
  *A generally applicable atomic-charge dependent London dispersion
  correction*, J. Chem. Phys. **150**, 154122 (2019).
  [doi:10.1063/1.5090222](https://doi.org/10.1063/1.5090222)

and, for the functional's damping parameters, the paper the `doi` beside it
in `share/dftd4/functionals.json` names (the 2019 paper above for most;
for r2SCAN-D4, S. Ehlert et al., J. Chem. Phys. **154**, 061101 (2021), [doi:10.1063/5.0041008](https://doi.org/10.1063/5.0041008)).
The parameters added since 2019 are those of the
[dftd4](https://github.com/dftd4/dftd4) project.

If you use the DFT-D3 dispersion correction (a `-d3` method, with
Becke-Johnson damping), cite:

- S. Grimme, J. Antony, S. Ehrlich, H. Krieg,
  *A consistent and accurate ab initio parametrization of density functional
  dispersion correction (DFT-D) for the 94 elements H-Pu*,
  J. Chem. Phys. **132**, 154104 (2010).
  [doi:10.1063/1.3382344](https://doi.org/10.1063/1.3382344)
- S. Grimme, S. Ehrlich, L. Goerigk,
  *Effect of the damping function in dispersion corrected density functional
  theory*, J. Comput. Chem. **32**, 1456-1465 (2011).
  [doi:10.1002/jcc.21759](https://doi.org/10.1002/jcc.21759)

The damping parameters are those of the
[s-dftd3](https://github.com/dftd3/simple-dftd3) project.

If you use the openCOSMO-RS solvation model (`occ cosmo-rs`, or
`occ cg --solvation-model cosmo-rs`), cite:

- S. Müller, T. Nevolianis, M. Garcia-Ratés, C. Riplinger, K. Leonhard,
  I. Smirnova, *Predicting solvation free energies for neutral molecules in
  any solvent with openCOSMO-RS*, Fluid Phase Equilibria **589**, 114250
  (2025). [doi:10.1016/j.fluid.2024.114250](https://doi.org/10.1016/j.fluid.2024.114250)
- A. Grigorash, S. Müller, P. Paricaud, E. H. Stenby, I. Smirnova, W. Yan,
  *A comprehensive approach to incorporating intermolecular dispersion into
  the openCOSMO-RS*, Chemical Engineering Science **309**, 121425 (2025).
  [doi:10.1016/j.ces.2025.121425](https://doi.org/10.1016/j.ces.2025.121425)

The OCC implementation uses the published 24a parameter set and is
independent of, but was developed with reference to, the
[openCOSMO-RS_py](https://github.com/TUHH-TVT/openCOSMO-RS_py) project.

If you use the RINSE crystal descriptor (`occ describe` on a crystal
structure, or `Rinse` in the Python and Lua bindings), cite the X-ray
scattering factors it is built on:

- D. Waasmaier, A. Kirfel,
  *New analytical scattering-factor functions for free atoms and ions*,
  Acta Cryst. A **51**, 416-431 (1995).
  [doi:10.1107/S0108767394013292](https://doi.org/10.1107/S0108767394013292)
- R. F. Stewart, E. R. Davidson, W. T. Simpson,
  *Coherent X-Ray Scattering for the Hydrogen Atom in the Hydrogen Molecule*,
  J. Chem. Phys. **42**, 3175-3187 (1965).
  [doi:10.1063/1.1696397](https://doi.org/10.1063/1.1696397)
- R. W. Grosse-Kunstleve, N. K. Sauter, N. W. Moriarty, P. D. Adams,
  *The Computational Crystallography Toolbox: crystallographic algorithms in a
  reusable software framework*, J. Appl. Cryst. **35**, 126-136 (2002).
  [doi:10.1107/S0021889801017824](https://doi.org/10.1107/S0021889801017824)
  -- the source of the five-Gaussian fit to the Stewart-Davidson-Simpson
  bonded hydrogen used for H.

The OCC implementation is a port of, and reproduces the descriptors and hashes
of, the [rinse-descriptor](https://github.com/DuMOCC-Group/rinse-descriptor)
reference implementation by T. Fellowes, including its bundled PCA hash model.
