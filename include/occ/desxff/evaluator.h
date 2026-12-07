#pragma once
/// Energies of a DES-XFF model for rigid molecules, term by term (SI section
/// IV), for an isolated cluster or a periodic crystal (energies per cell).
///
/// As klasp evaluates them:
///  - point electrostatics (every multipole rank, static-induced and
///    induced-induced) between atoms of different molecules: bare 1/r
///    tensors in a cluster, an exact Ewald sum in a crystal (tin-foil; the
///    cell must be neutral);
///  - the clouds' penetration, exchange and dispersion with their cutoffs and
///    klasp's cubic taper over the last `taper` Bohr of each (taper 0 cuts
///    hard, as the paper does); in a crystal, dispersion beyond its cutoff
///    as a continuum tail;
///  - the diffuse parts of induction to 30 times the widest induction width
///    (a hard cut: the kernels have decayed to nothing there);
///  - three-body dispersion over triplets in three different molecules,
///    tapered on each side;
///  - core repulsion between atoms of different molecules.
/// Intramolecular pairs never contribute, but an image of a molecule is a
/// different molecule. Energies are in Hartree.
#include <memory>
#include <occ/desxff/model.h>
#include <optional>

namespace occ::desxff {

class Ewald;

/// One molecule of a structure: its template and its atoms' positions (Bohr,
/// 3 x n, in the template's atom order). In a crystal the molecules are
/// those of one cell, each whole.
struct PlacedMolecule {
  int template_index{0};
  Mat3N positions;
  /// The template's mirror image, its atoms carrying the template's labels
  /// through a mirror, glide or inversion (as a crystal's symmetry places it).
  bool mirrored{false};
};

struct Terms {
  double es{0}, ex{0}, ds{0}, ind{0}, datm{0}, core{0};
  inline double total() const { return es + ex + ds + ind + datm + core; }
};

struct EvaluatorSettings {
  /// SI Eq. 16's restraint mu (Hartree^1/2), always applied.
  double restraint_mu{0.3};
  /// induction is converged when max |dE/dd| <= this (a.u.)
  double gradient_tolerance{1e-10};
  int max_iterations{500};
  /// the Ewald sums are cut where their kernels fall to this
  double ewald_precision{1e-12};
};

struct InductionResult {
  double energy{0};
  Mat3N dipoles; ///< lab frame, per atom of the structure in order
  int iterations{0};
  bool converged{false};
};

/// Every term and the gradient of their sum: dE/dr of every atom of the
/// structure (Hartree/Bohr), molecules in the order given, atoms in their
/// templates' order. Molecules are rigid in their sets, not their geometry:
/// moving a frame's atoms turns the atom's sets with it.
struct Gradient {
  Terms energy;
  Mat3N atoms;
  /// Crystals: dE/dF for the cell L -> F L with every molecule translated
  /// rigidly with its centre (the mean of its atoms) c -> F c.
  Mat3 strain{Mat3::Zero()};
};

struct TermDerivatives;

class Evaluator {
public:
  /// `lattice`: the cell vectors as columns (Bohr); none for a cluster. The
  /// model is copied.
  Evaluator(const Model &model, std::vector<PlacedMolecule> molecules,
            std::optional<Mat3> lattice = {}, EvaluatorSettings settings = {});
  ~Evaluator();

  /// Every term (warns if the induction does not converge).
  Terms terms() const;
  /// Every term and the gradient (exact at converged induced dipoles, which
  /// minimise the energy).
  Gradient gradient() const;

  double electrostatics() const;
  double exchange() const;
  /// including the tail in a crystal
  double dispersion() const;
  InductionResult induction() const;
  double three_body_dispersion() const;
  double core_repulsion() const;

  inline int num_atoms() const { return static_cast<int>(m_atoms.size()); }
  inline bool periodic() const { return m_lattice.has_value(); }
  /// The Ewald sums' kappa (crystals); any other must give the same
  /// energies, which is what set_ewald_kappa is for (tests).
  double ewald_kappa() const;
  void set_ewald_kappa(double kappa);

private:
  /// One atom of the structure with its lab-frame parameters.
  struct Atom {
    int molecule;
    int index; ///< in the molecule (and its template)
    int atomic_number;
    Vec3 position;
    Set es, ex, ds;   ///< lab frame
    Set static_point; ///< lab frame: whole static charge + ranks 1-2
    double static_nucleus{0};
    double es_cloud{0}, es_width{0}, ex_width{0}, ds_width{0};
    double static_width{0}, dipole_width{0}, dipole_exchange_width{0};
    bool polarizable{false};
    Mat3 alpha_inverse{Mat3::Zero()}; ///< lab frame
    double core_distance{0};
    double datm_alpha{0}, datm_omega{0}, datm_width{0};
  };

  /// A pair of atoms of different molecules, i <= j, j's image in cell
  /// `image` (an index into m_images; 0 is j itself). Each pair appears once
  /// (an atom and its own image once of the two translations +-t), sorted by
  /// i.
  struct Pair {
    int i, j, image;
    Vec3 R; ///< r_j + t - r_i
    double r;
  };
  /// Sum body(pair, partial) over m_pairs in fixed blocks of whole atoms i
  /// (so no two blocks write the same pair of atoms), in parallel, and the
  /// blocks' partials in order: the result does not depend on the threads.
  template <typename Partial, typename Body>
  Partial sum_pairs(const Partial &zero, Body body) const;

  /// The point-multipole interaction tensor of atoms i and j of the cell:
  /// bare 1/r between different molecules of a cluster; in a crystal the
  /// real-space Ewald sum over j's images (i == j: the atom's own), less the
  /// erf interaction where the reciprocal sum counts an intramolecular pair.
  std::array<double, kPairTensorSize> point_tensor(int i, int j) const;
  /// The point-multipole energy of the sets; with d, scale times its
  /// derivatives added to d's positions and to v (dE/dq).
  double point_energy(const std::vector<Set> &sets,
                      TermDerivatives *d = nullptr,
                      std::vector<Set> TermDerivatives::*v = nullptr,
                      double scale = 1.0) const;
  /// The diffuse dipole-dipole kernel's tensor of a pair (SI Eqs. 12-13).
  PairTensor dipole_pair_tensor(const Pair &p) const;
  double electrostatics(TermDerivatives *d) const;
  double exchange(TermDerivatives *d) const;
  double dispersion(TermDerivatives *d) const;
  double induction_derivatives(const InductionResult &induction,
                               TermDerivatives &d) const;
  double three_body_dispersion(TermDerivatives *d) const;
  double core_repulsion(TermDerivatives *d) const;
  std::vector<Vec3> positions() const;
  double dispersion_tail() const;
  double short_range_cutoff() const;
  double spread() const;
  double diffuse_es_cutoff() const;
  double induction_cutoff() const;

  Model m_model;
  std::vector<PlacedMolecule> m_molecules;
  EvaluatorSettings m_settings;
  std::optional<Mat3> m_lattice;
  std::unique_ptr<Ewald> m_ewald;
  std::vector<Vec3> m_ewald_translations; ///< the real-space Ewald images
  std::vector<Atom> m_atoms;
  std::vector<int> m_first_atom; ///< of each molecule
  std::vector<Pair> m_pairs;     ///< every pair within short_range_cutoff()
  std::vector<Vec3> m_images;    ///< the cell translations of m_pairs
  /// m_pairs[m_blocks[b], m_blocks[b + 1]) is block b; each starts an atom
  std::vector<size_t> m_blocks;
  bool m_has_induction{false}, m_has_datm{false};
};

} // namespace occ::desxff
