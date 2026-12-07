#pragma once
#include <array>
#include <istream>
#include <optional>
#include <occ/core/element.h>
#include <occ/core/molecule.h>
#include <occ/core/point_charge.h>
#include <occ/core/spinorbital.h>
#include <occ/crystal/crystal.h>
#include <occ/numint/grid_settings.h>
#include <occ/opt/optimization_state.h>
#include <occ/qm/guess_kind.h>

namespace occ::io {
using occ::core::Element;
using occ::core::SpinorbitalKind;

using Position = std::array<double, 3>;
using PointChargeList = std::vector<occ::core::PointCharge>;

struct ElectronInput {
  int multiplicity{1};
  double charge{0.0};
  SpinorbitalKind spinorbital_kind{SpinorbitalKind::Restricted};
  // GFN2-xTB only: scale on the on-site spin-polarization constants, and the
  // electronic temperature (K) used to smear the orbital occupations.
  double spin_polarization{1.0};
  double electronic_temperature{300.0};
};

struct GeometryInput {
  std::vector<Position> positions;
  std::vector<Element> elements;
  occ::core::Molecule molecule() const;
  void set_molecule(const occ::core::Molecule &);
  PointChargeList point_charges;
  std::string point_charge_filename{""};
};

struct OutputInput {
  std::vector<std::string> formats{"json"};
};

struct DriverInput {
  std::string driver{"energy"};
};

struct COSXSettings {
  double screen_threshold{1e-4};      // Shell extent screening threshold (looser = smaller extents = more screening)
  double margin{1.0};                 // Geometric margin (Bohr)
  double f_threshold{1e-7};           // COSX shell-pair screening cutoff
};

// Acceleration policy for SCF two-electron integrals (density fitting / COSX).
//   Auto - choose automatically (ORCA-style): density-fit the Coulomb term, and
//          for exact exchange (HF / hybrid DFT) use DF-K below a basis-function
//          crossover and seminumerical COSX above it.
//   None - conventional 4-center integrals (no DF, no COSX).
//   JK   - force density fitting for both J and K.
//   COSX - force DF for J and seminumerical COSX for K (exact exchange only).
enum class RIPolicy { Auto, None, JK, COSX };

struct MethodInput {
  std::string name{"rhf"};
  occ::numint::GridSettings dft_grid;
  double integral_precision{1e-12};
  int scf_maxiter{100}; // Maximum number of SCF iterations
  // SCF convergence (Hartree; commutator ||FDS - SDF||); unset keeps the
  // SCF's own defaults
  std::optional<double> scf_energy_threshold;
  std::optional<double> scf_commutator_threshold;
  // DFT XC integration: per-grid-batch shell screening tolerance (the |phi|
  // decay cutoff used to drop negligible basis functions over a spatial
  // batch). Larger = more aggressive screening / faster, less accurate. <=0
  // disables screening (dense XC build).
  double dft_xc_screening_threshold{1e-10};
  double orbital_smearing_sigma{0.0};
  // Where the SCF starts from. Auto picks per system; see `select_guess` in
  // <occ/qm/initial_guess.h>.
  occ::qm::GuessKind guess{occ::qm::GuessKind::Auto};
  RIPolicy ri_policy{RIPolicy::Auto}; // Automatic DF/COSX selection (see RIPolicy)
  bool use_direct_df_kernels{false}; // Store no 3-centre integrals (J by Split-RI-J)
  // Cap on the stored 3-centre integrals in GiB; 0 keeps the engine default
  // (512 MiB, 128 MiB in the browser)
  double df_max_memory_gb{0.0};
  bool use_split_ri_j{false}; // Use Split-RI-J for Coulomb matrix (Neese 2003)
  bool use_cosx{false}; // Use COSX seminumerical exchange
  // COSX follows ORCA's grid schedule (GRIDX1 -> GRIDX2, final energy on
  // GRIDX3) unless cosx_fixed_grid, set by an explicit --cosx-grid, fixes
  // cosx_grid_level for the whole calculation.
  occ::numint::COSXGridLevel cosx_grid_level{occ::numint::COSXGridLevel::Grid1};
  bool cosx_fixed_grid{false};
  COSXSettings cosx; // COSX settings
  double mp2_max_memory_gb{1.0}; // MP2 B-tensor / half-transform memory budget
  std::string mp2_spin_scaling{"none"}; // MP2 spin scaling: none | scs | sos
  // MP2 integral backend: "auto" keeps the current behaviour (RI-MP2 when an
  // ri_basis is given, else conventional); "thc" uses LS-THC-MP2 (Laplace
  // denominator + THC factors), reusing the THC options below.
  std::string mp2_backend{"auto"};
  double mp2_thc_c_isdf{6.0};               // THC rank = c * nbf
  std::string mp2_thc_method{"cholesky"};   // THC ISDF selector: cholesky | qr
  int mp2_laplace_points{14};               // Laplace quadrature points
  std::string ccsd_backend{"exact"};    // CCSD integral backend: exact | df | thc
  double ccsd_max_memory_gb{1.0};       // CCSD integral-build memory budget
  int ccsd_frozen_core{-1};             // -1 auto (chemical core), 0 none, N freeze N
  // THC rank = c * nbf. c~6 gives sub-mHa CCSD(T) vs DF across systems and is
  // the accuracy/cost sweet spot; the error floors there (higher c is slower,
  // ~c^2, and no more accurate -- the LS-THC metric is ill-conditioned).
  double ccsd_thc_c_isdf{6.0};
  std::string ccsd_thc_method{"cholesky"}; // THC ISDF selector: cholesky | qr
  int ccsd_thc_grid_angular{110};          // THC candidate-grid max angular pts
  double ccsd_thc_grid_radial{1e-7};       // THC candidate-grid radial precision
  // MP2 / CCSD / CCSD(T): return the correlated density's natural orbitals
  // (relaxed for MP2, unrelaxed for CC) instead of the SCF orbitals, so written
  // wavefunctions and properties use it; local = cluster-in-molecule CC
  bool correlated_density{false};
  bool correlated_density_local{false};
};

struct BasisSetInput {
  std::string name{"3-21G"};
  std::string df_name{""};
  std::string ri_basis{""};
  std::string basis_set_directory{""};
  double df_auto_threshold{1e-4};  ///< Cholesky threshold for auto aux basis
  bool spherical{false};
};

struct SolventInput {
  std::string solvent_name{""};
  std::string output_surface_filename{""};
  bool radii_scaling{false};
};

struct RuntimeInput {
  int threads{1};
  std::string output_filename{""};
};

struct OptimizationInput {
  // Convergence criteria, defaulting to the optimizer's own (ORCA's
  // NormalOpt values, applied per atom in Cartesians)
  using Defaults = occ::opt::ConvergenceCriteria;
  double gradient_max{Defaults{}.gradient_max};   // Hartree/Bohr
  double gradient_rms{Defaults{}.gradient_rms};   // Hartree/Bohr
  double step_max{Defaults{}.step_max};           // Bohr
  double step_rms{Defaults{}.step_rms};           // Bohr
  double energy_change{Defaults{}.energy_change}; // Hartree, if enabled
  bool use_energy_criterion{Defaults{}.use_energy_criterion};
  int max_iterations{Defaults{}.max_iterations};

  // "tric" (trust-region Newton in TRIC coordinates), "cartesian" (the same
  // in Cartesians) or "lbfgs"
  std::string optimizer{"tric"};
  int lbfgs_memory{20};
  double lbfgs_max_step{0.3}; // Bohr, largest atomic displacement per step
  bool lbfgs_precondition{true}; // model Hessian as H0

  // Search for a first-order saddle point (driver "ts"): from a computed
  // Hessian, maximising along internal mode ts_mode counted from the lowest
  bool transition_state{false};
  int ts_mode{0};

  // Nudged elastic band (driver "neb") from the input geometry to the
  // product (an xyz file, same atoms in the same order)
  std::string neb_product{""};
  int neb_images{8};
  double neb_spring{0.01};   // Hartree/Bohr^2
  // Hartree/Bohr: convergence on the climbing image and the rest; with
  // neb_ts at least 2e-3 and 2e-2 (ORCA's NEB-TS)
  double neb_climbing_force_max{1e-3};
  double neb_force_max{5e-3};
  int neb_max_iterations{300};
  bool neb_climbing_image{true};
  bool neb_ts{false}; // refine the climbing image to the saddle point

  // Integral accuracy control
  double gradient_integral_precision{1e-10}; // Final gradient integral cutoff
  double early_gradient_integral_precision{1e-8}; // Looser cutoff for early steps
  double tight_gradient_threshold{1e-3}; // Switch to tight precision when |ΔE| < this (Hartree)

  // Output options
  bool write_wavefunction_steps{false}; // Write wavefunction at each optimization step
  bool write_step_log{false};           // Write per-step detail to occ_step_log.txt

  // Frequency analysis
  bool compute_frequencies{false};  // Compute vibrational frequencies after optimization
  // Hessian for frequencies: "auto" (analytic where supported, else finite
  // differences), "analytic" or "fd".
  std::string hessian_method{"auto"};
  bool project_tr_rot{false}; // Project translations/rotations out of the Hessian
};

struct DispersionCorrectionInput {
  bool evaluate_correction{false};
  double xdm_a1{1.0};
  double xdm_a2{1.0};
};

struct CrystalInput {
  occ::crystal::AsymmetricUnit asymmetric_unit;
  occ::crystal::SpaceGroup space_group;
  occ::crystal::UnitCell unit_cell;
};

struct PairInput {
  std::string source_a{"none"};
  Mat3 rotation_a{Mat3::Identity()};
  Vec3 translation_a{Vec3::Zero()};
  int ecp_electrons_a{0};
  std::string source_b{"none"};
  Mat3 rotation_b{Mat3::Identity()};
  Vec3 translation_b{Vec3::Zero()};
  int ecp_electrons_b{0};
  std::string model_name{"ce-b3lyp"};
};

struct IsosurfaceInput {
  GeometryInput interior_geometry;
  GeometryInput exterior_geometry;
};

struct OccInput {
  std::string verbosity{"normal"};
  DriverInput driver;
  RuntimeInput runtime;
  ElectronInput electronic;
  GeometryInput geometry;
  PairInput pair;
  MethodInput method;
  BasisSetInput basis;
  SolventInput solvent;
  DispersionCorrectionInput dispersion;
  CrystalInput crystal;
  IsosurfaceInput isosurface;
  OutputInput output;
  OptimizationInput optimization;
  std::string name{""};
  std::string filename{""};
  std::string chelpg_filename{""};
};

template <typename T> OccInput build(const std::string &filename) {
  return T(filename).as_occ_input();
}

template <typename T> OccInput build(std::istream &file) {
  return T(file).as_occ_input();
}
OccInput read_occ_input_file(const std::string path);

} // namespace occ::io
