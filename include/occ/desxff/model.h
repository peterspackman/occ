#pragma once
/// A rigid DES-XFF model: per-atom parameters of each molecule template, and
/// the model-wide constants, read from and written to klasp's model-file
/// format:
///
///   {"a6", "a8", "cutoffs": {"es", "ex", "ds", "es_diffuse"},
///    "datm_cutoff", "taper", "dispersion_tail", "core": false | {...},
///    "molecules": [{"name", "elements", "bonds", "frame", "reference",
///       "es", "es_cloud", "es_width", "ex", "ex_width", "ds", "ds_width",
///       "induction": {...}, "datm": {...}, "core_distance"}]}
///
/// Units: Bohr and atomic units. Sets are Cartesian to rank 3 in SI Eq. 5's
/// normalisation (see kernels.h). Internally every set is held in the atom's
/// local frame (frames.h), as klasp does.
///
/// Only rigid models in klasp's "local" frame rule are supported: geometry
/// factors, couplings, propensities, the valence block, "ds_aniso" and the
/// "local2" frames are refused on reading rather than silently ignored.
#include <occ/core/linear_algebra.h>
#include <occ/desxff/frames.h>
#include <optional>
#include <string>
#include <vector>

namespace occ::desxff {

/// klasp's default cutoffs and taper width (Bohr, its rounded conversions):
inline constexpr double kDefaultCutoff = 18.8973; ///< 10 Angstrom: es, ds
inline constexpr double kDefaultExchangeCutoff = 13.2281; ///< 7 Angstrom
inline constexpr double kDefaultDatmCutoff = 15.1178;     ///< 8 Angstrom
inline constexpr double kDefaultTaper = 3.7794522;        ///< 2 Angstrom

struct Induction {
  /// Polarisability per atom in its local frame, Voigt xx yy zz xy xz yz.
  std::vector<std::array<double, 6>> alpha;
  /// True when every alpha was given isotropic (written back as alpha_iso).
  bool isotropic{false};
  /// Static set per atom, local frame: [0] is the cloud's monopole.
  std::vector<Set> static_set; ///< components 10..19 are zero
  std::vector<double> static_width;
  std::vector<double> bond_charges; ///< one per bond, SI Eq. 8
  /// Per-atom static charge added to the bond increments (occ's extension,
  /// "atom_charges" in the file; empty: none, as klasp). Bond increments
  /// carry no net charge, so an ion or a template of several fragments puts
  /// each fragment's charge here.
  std::vector<double> atom_charges;
  std::vector<double> dipole_width;
  std::vector<double> dipole_exchange_width; ///< empty: no exchange term
};

struct Datm {
  std::vector<double> alpha, omega, width; ///< per atom; alpha 0 leaves it out
};

struct MoleculeTemplate {
  std::string name{"molecule"};
  std::vector<std::string> elements;
  std::vector<int> atomic_numbers;
  std::vector<std::array<int, 2>> bonds;
  Mat3N reference; ///< Bohr: the geometry the frames were assigned at
  std::vector<int> classes;
  std::vector<LocalFrame> frames;
  // every set in the local frames
  std::vector<Set> es, ex, ds;
  std::vector<double> es_cloud, es_width, ex_width, ds_width;
  std::optional<Induction> induction;
  std::optional<Datm> datm;
  std::vector<double> core_distance; ///< empty: 2 Bohr for H, 3 otherwise

  inline int size() const { return static_cast<int>(elements.size()); }

  /// Fill atomic_numbers, classes and frames from elements, bonds and the
  /// reference geometry.
  void assign_frames();
  /// Each atom's frame axes at `positions` (3 x n, Bohr).
  std::vector<Mat3> axes(const Mat3N &positions) const;
};

struct Model {
  std::vector<MoleculeTemplate> molecules;
  double a6{1.0}, a8{1.0};
  // cutoffs, Bohr
  double es_cutoff{kDefaultCutoff}, ex_cutoff{kDefaultExchangeCutoff},
      ds_cutoff{kDefaultCutoff};
  /// where the clouds' penetration stops; 0: min(es, 28 w_max + taper)
  double es_diffuse_cutoff{0.0};
  double datm_cutoff{kDefaultDatmCutoff};
  /// every cutoff closes with a cubic taper over this width (Bohr); 0 cuts
  /// hard, as the paper does
  double taper{kDefaultTaper};
  bool dispersion_tail{true};
  // core repulsion, SI Eq. 14: eps (Hartree), k and w (Bohr), klasp's
  // defaults; with no core distances given, 2 Bohr for H and 3 otherwise
  bool core{true};
  double core_epsilon{0.001}, core_k{2.0}, core_w{0.2};

  /// Index of the first template with these elements in this order, or -1.
  int find_template(const std::vector<std::string> &elements) const;
};

/// A Diatomic frame fixes only its z axis and an Atom frame nothing: the
/// rest of such an atom's sets would turn with the lab, not the molecule, so
/// the energy would depend on the lab orientation. Average those atoms' sets
/// and polarisabilities over the rotations their frames leave free (about z;
/// every rotation). Returns the largest change to any component. Applied
/// to every model read (unlike klasp) and derived.
double symmetrise_free_frames(MoleculeTemplate &t);

Model read_model(const std::string &path);
Model read_model_json(const std::string &contents);

/// The model as klasp model-file JSON, each set in the axes of its
/// template's reference geometry ("frame": "reference").
std::string write_model_json(const Model &model);
void write_model(const Model &model, const std::string &path);

} // namespace occ::desxff
