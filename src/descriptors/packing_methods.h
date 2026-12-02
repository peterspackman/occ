#pragma once
#include <algorithm>
#include <memory>
#include <occ/descriptors/packing_rigid_body.h>
#include <occ/descriptors/packing_similarity.h>
#include <variant>

namespace occ::descriptors {

// --- clusters -------------------------------------------------------------

/// A crystal's unit cell molecules, each in the comparison's view (centroid
/// of its counted atoms), with the lattice to place their images.
struct CellMolecules {
  Mat3 lattice{Mat3::Identity()}; ///< lattice vectors as columns
  std::vector<ClusterMolecule> molecules;
};

CellMolecules cell_molecules(const Crystal &crystal, bool heavy_only);

/// The images around one molecule, nearest first, by centroid alone: the n
/// nearest within `radius` (widened as needed) and any tied with the nth;
/// with n = 0, every image within `radius`.
struct ClusterOrder {
  struct Image {
    int molecule; ///< index into the unit cell molecules
    IVec3 shift;
    double d2;
  };
  std::vector<Image> neighbours;
  int untied{-1};
  int scored{0};
};

ClusterOrder cluster_order(const Mat3 &lattice,
                           const std::vector<Vec3> &centroids, int central,
                           int n, double radius);

PackingCluster packing_cluster(const CellMolecules &cell, int central, int n,
                               double radius);

namespace detail {

/// Of a tied shell at the edge of the reference cluster (references from
/// `required` on), keep only the molecules taking the `places` left, matched
/// ones first, so a result lists the molecules it was scored on.
inline std::vector<PackingMatch>
scored_matches(std::vector<PackingMatch> matches, int required, int places) {
  std::vector<PackingMatch> scored, shell;
  for (auto &m : matches)
    (m.reference < required ? scored : shell).push_back(m);
  std::stable_sort(shell.begin(), shell.end(),
                   [](const PackingMatch &x, const PackingMatch &y) {
                     return x.matched > y.matched;
                   });
  for (int k = 0; k < places - required && k < static_cast<int>(shell.size());
       k++)
    scored.push_back(shell[k]);
  std::sort(scored.begin(), scored.end(),
            [](const PackingMatch &x, const PackingMatch &y) {
              return x.reference < y.reference;
            });
  return scored;
}

/// One molecule per symmetry-unique type: a cluster around any other is a
/// symmetry copy of one of these.
std::vector<int> distinct_centres(const Crystal &crystal);

// --- Rigid ----------------------------------------------------------------

struct RigidPlacement {
  Vec3 c{Vec3::Zero()};
  Mat3 m{Mat3::Identity()};
};

struct PlacedCluster {
  RigidPlacement central;
  std::vector<RigidPlacement> neighbours;
  MoleculeImage central_image;
  std::vector<MoleculeImage> images; ///< of the neighbours
  int untied{-1};
  int scored{0};
};

/// What every comparison shares: the body all molecules are fitted to.
struct RigidReference {
  rigid::RigidBody body;
};

struct RigidPrepared {
  /// One reference cluster per distinct environment, and the larger pool
  /// around the first molecule.
  std::vector<PlacedCluster> references;
  /// Whether each reference is the mirror image of an earlier one: redundant
  /// when overlays may go through an inversion.
  std::vector<char> mirror;
  PlacedCluster pool;
};

RigidReference rigid_reference(const Crystal &reference,
                               const PackingSimilarityOptions &options);
RigidPrepared prepare_rigid(const Crystal &crystal, const RigidReference &ref,
                            const PackingSimilarityOptions &options);
PackingSimilarity compare_rigid(const RigidPrepared &a, const RigidPrepared &b,
                                const RigidReference &ref,
                                const PackingSimilarityOptions &options);

// --- Overlay --------------------------------------------------------------

struct OverlayPrepared; // defined in packing_overlay.cpp
std::shared_ptr<const OverlayPrepared>
prepare_overlay(const Crystal &crystal,
                const PackingSimilarityOptions &options);
PackingSimilarity compare_overlay(const OverlayPrepared &a,
                                  const OverlayPrepared &b,
                                  const PackingSimilarityOptions &options);

// --- Compack --------------------------------------------------------------

struct CompackPrepared; // defined in packing_compack.cpp
std::shared_ptr<const CompackPrepared>
prepare_compack(const Crystal &crystal, bool heavy_only,
                const PackingSimilarityOptions &options);
PackingSimilarity compare_compack(const CompackPrepared &a,
                                  const CompackPrepared &b,
                                  const PackingSimilarityOptions &options);

/// What a PreparedPacking holds, one form per method.
struct PreparedData {
  std::variant<RigidPrepared, std::shared_ptr<const OverlayPrepared>,
               std::shared_ptr<const CompackPrepared>>
      data;
};

} // namespace detail

} // namespace occ::descriptors
