#pragma once
#include <memory>
#include <occ/core/linear_algebra.h>
#include <occ/crystal/crystal.h>
#include <optional>
#include <string>
#include <vector>

namespace occ::descriptors {

using occ::crystal::Crystal;

/// How two coordination clusters are compared.
enum class PackingMethod {
  /// As published (Chisholm and Motherwell, J. Appl. Cryst. 38, 228 (2005)):
  /// molecules matched by elements and bonds, the packing by short
  /// intermolecular distances within a relative tolerance, searched
  /// exhaustively; RMSD afterwards from an overlay of the matched atoms.
  Compack,
  /// Every molecule fitted to one reference rigid body; neighbours matched by
  /// a closed-form per-molecule RMSD in the overlaid frame (as klasp and
  /// chmpy). Fast; one compound whose molecules fit the body.
  Rigid,
  /// Neighbours matched by per-molecule RMSD over their own atoms, with the
  /// atom correspondence solved for each pair (as cebuns).
  Overlay,
};

struct PackingSimilarityOptions {
  PackingMethod method{PackingMethod::Compack}; /// as occ compack
  /// Reference cluster size: the central molecule's nearest neighbours by
  /// centroid distance. COMPACK and Mercury use 15.
  int n_neighbours{15};
  /// Centroid search radius (Angstrom); widened when it holds too few.
  double radius{14.0};
  /// Compare heavy atoms only, unless they cannot fix a molecule's
  /// orientation (fewer than two, or all on one line with hydrogens off it).
  bool heavy_only{true};
  /// Also try overlays through an inversion. Right for a centrosymmetric
  /// crystal, whose mirrored cluster is one of its own; wrong for a chiral
  /// one, whose mirror image is a different crystal.
  bool allow_inversion{false};
  /// Rigid and Overlay: per-molecule RMSD (Angstrom) within which a
  /// neighbour matches.
  double match_tolerance{1.0};
  /// Compack: relative tolerance on the intermolecular distances (Mercury's
  /// default; the paper's was 0.15).
  double distance_tolerance{0.2};
  /// A full match counts as the same packing only at a cluster RMSD up to
  /// this (Angstrom; 0: any).
  double max_rmsd{0.0};
  int max_iterations{8};
  /// Rigid: how close (Angstrom) an atom must land on one of its element for
  /// an operation to be the molecule's own symmetry, and the worst fit of a
  /// molecule to the reference body still accepted as the same molecule.
  double self_symmetry_tolerance{0.05};
  double max_fit_rmsd{1.0};
};

/// A molecule of a crystal: one of its unit cell molecules, moved by a
/// lattice translation.
struct MoleculeImage {
  int molecule{-1}; ///< index into the crystal's unit cell molecules
  IVec3 shift{IVec3::Zero()};
};

struct PackingMatch {
  int reference{-1}; ///< reference neighbour (of A's cluster)
  /// candidate (of B's pool): the counterpart when matched, else the nearest
  int candidate{-1};
  double rmsd{0.0}; ///< per-molecule RMSD in the overlaid frame, Angstrom
  bool matched{false};
  /// Which molecules of A and B these are (no candidate image: molecule -1).
  MoleculeImage reference_image, candidate_image;
};

struct PackingSimilarity {
  int n_matched{0};
  int n_neighbours{0};
  /// RMSD over the central molecule and the matched neighbours, Angstrom.
  /// Only meaningful at a full match.
  double rmsd{0.0};
  bool same_packing{false};
  /// The overlay went through an inversion.
  bool inverted{false};
  /// Overlay taking A's cluster onto B's: x_b = rotation * x_a + translation.
  Mat3 rotation{Mat3::Identity()};
  Vec3 translation{Vec3::Zero()};
  std::vector<PackingMatch> matches;
  /// The central molecules the clusters were built around.
  MoleculeImage reference_central, candidate_central;
  bool valid{false};
};

/// One molecule of a coordination cluster.
struct ClusterMolecule {
  int unit_cell_molecule{-1}; ///< index into the crystal's unit cell molecules
  IVec3 shift{IVec3::Zero()}; ///< lattice translation of this image
  IVec atomic_numbers;
  Mat3N positions; ///< Cartesian, Angstrom
  /// Indices of the atoms a comparison counts (all, or the heavy atoms).
  std::vector<int> counted;
  Vec3 centroid{Vec3::Zero()}; ///< of the counted atoms
};

/// A central molecule and the molecules around it, nearest first.
struct PackingCluster {
  ClusterMolecule central;
  std::vector<ClusterMolecule> neighbours;
  /// When the neighbour at the last place is tied in centroid distance with
  /// further ones, the whole tied shell is kept: neighbours[0, untied) must
  /// each be matched and the shell fills the places up to `scored`. -1 when
  /// there is no such shell.
  int untied{-1};
  int scored{0};
};

/// Whether a molecule's heavy atoms alone fix its orientation: not when there
/// are fewer than two, or when they lie on one line and a hydrogen does not.
bool heavy_atoms_suffice(const IVec &atomic_numbers, const Mat3N &positions);

/// The coordination cluster around unit cell molecule `central`: its `n`
/// nearest neighbours by centroid of the counted atoms (heavy atoms with
/// `heavy_only`, else all) within `radius`, widened up to 40 Angstrom when it
/// holds fewer than `n`, and every further one tied with the nth within 1e-4
/// Angstrom.
PackingCluster packing_cluster(const Crystal &crystal, int central, int n,
                               double radius, bool heavy_only);

/// How many neighbours the compared cluster offers when the reference has n,
/// so a counterpart just beyond its own nth-nearest can still match.
inline int candidate_pool_size(int n) { return n + std::max(n / 2, 8); }

/// Whether the crystal's space group has an improper operation (inversion,
/// mirror, glide): then the mirror image of any coordination cluster is a
/// cluster of the same crystal, and an overlay through an inversion is safe.
bool has_improper_symmetry(const Crystal &crystal);

namespace detail {
struct PreparedData;
}

/// A crystal ready to compare: its coordination clusters and everything
/// else a comparison needs that does not depend on the other crystal. Small
/// (kilobytes), so one per structure can be kept and the crystal dropped; a
/// handle, cheap to copy.
class PreparedPacking {
public:
  PreparedPacking() = default;
  /// Whether it holds anything (a default one does not).
  bool valid() const { return bool(m_data); }
  /// Whether the crystal's space group has an improper operation.
  bool improper_symmetry() const { return m_improper; }
  /// The unit cell molecules of the crystal.
  int size() const { return m_size; }

private:
  friend class PackingComparer;
  std::shared_ptr<const detail::PreparedData> m_data;
  bool m_improper{false};
  int m_size{0};
};

/// Compares crystals of one compound, each prepared once: preparing is most
/// of the work, so comparing many pairs costs little more than preparing
/// each structure.
class PackingComparer {
public:
  /// `reference` supplies the molecule the Rigid method fits every molecule
  /// to, and decides for every method whether heavy atoms alone suffice.
  explicit PackingComparer(const Crystal &reference,
                           const PackingSimilarityOptions &options = {});

  PreparedPacking prepare(const Crystal &crystal) const;

  /// A's reference clusters overlaid on B's pool. `allow_inversion`, when
  /// given, overrides the options' (e.g. per pair, from
  /// has_improper_symmetry).
  PackingSimilarity compare(const PreparedPacking &a, const PreparedPacking &b,
                            std::optional<bool> allow_inversion = {}) const;
  PackingSimilarity compare(const Crystal &a, const Crystal &b) const;

  const PackingSimilarityOptions &options() const { return m_options; }

private:
  PackingSimilarityOptions m_options;
  bool m_heavy_only{true};
  std::shared_ptr<const void> m_reference; // method-specific
};

/// Compare crystal `a`'s packing with crystal `b`'s: overlay coordination
/// clusters and count the reference neighbours that find a counterpart.
PackingSimilarity compare_packing(const Crystal &a, const Crystal &b,
                                  const PackingSimilarityOptions &options = {});

} // namespace occ::descriptors
