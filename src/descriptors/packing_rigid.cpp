#include "packing_methods.h"
#include <algorithm>
#include <cmath>
#include <fmt/core.h>
#include <occ/core/linear_assignment.h>
#include <occ/core/log.h>
#include <occ/descriptors/packing_rigid_body.h>
#include <stdexcept>

// The `Rigid` packing comparison, after klasp's compack: clusters of
// placements of one rigid body, overlaid from each of the body's own
// operations, neighbours assigned by least total per-molecule RMSD, those
// within tolerance refitted from centroids and orientations alone.
namespace occ::descriptors::detail {

using rigid::BodyPlacement;
using rigid::Handedness;
using rigid::RigidBody;

namespace {

// Must stay finite: the assignment does arithmetic with it.
constexpr double forbidden = 1e6;
// Most reference neighbours and candidates one comparison takes, as klasp's
// kernel does.
constexpr int max_references = 24;
constexpr int max_pool = 40;

// Overlay a's references on b's candidates (b's central excluded).
PackingSimilarity compare_clusters(const RigidBody &body,
                                   const PlacedCluster &a,
                                   const PlacedCluster &b,
                                   const PackingSimilarityOptions &opts) {
  PackingSimilarity out;
  const int kept = static_cast<int>(a.neighbours.size());
  const int n_ref = a.untied >= 0
                        ? std::min(kept, max_references)
                        : std::min({opts.n_neighbours, kept, max_references});
  const int n_pool = std::min(static_cast<int>(b.neighbours.size()), max_pool);
  if (n_ref <= 0 || n_pool <= 0 || body.size() == 0)
    return out;
  out.valid = true;
  // the nearer neighbours must each match; a tied shell fills the rest
  const int places = a.untied >= 0 ? std::min(a.scored, n_ref) : n_ref;
  const int required = a.untied >= 0 ? a.untied : n_ref;
  out.n_neighbours = places;

  const auto &ref = a.neighbours;
  const auto &pool = b.neighbours;
  const auto &ops = body.operations;
  const int n_ops = static_cast<int>(ops.size());
  const double m = body.size();

  Mat cost(n_ref, n_pool);
  int best_score = -1;
  double best_rmsd = 0.0;
  Mat3 best_r = Mat3::Identity();
  Vec3 best_t = Vec3::Zero();
  std::vector<PackingMatch> best_matches;

  // Seeds lay central A on central B through each body operation Q: the
  // centrals overlay exactly for any Q, so only the neighbours can choose.
  // With inversion allowed, each is also refitted improper, and negated.
  //
  // A seed can leave every neighbour just outside the tolerance, so nothing
  // matches and nothing drives the refit. Failing a full match from every
  // seed, each is regrown at 1.5x, then 2x, the tolerance; one that then
  // matches every place is refitted and judged again at the real tolerance.
  for (int grow = 0; grow < 3 && best_score != places; grow++) {
    for (int seed = 0; seed < 3 * n_ops; seed++) {
      const int variant = seed / n_ops;
      const int q_seed = seed % n_ops;
      if (variant > 0 && !opts.allow_inversion)
        continue;
      Mat3 r = b.central.m * ops[q_seed] * a.central.m.transpose();
      if (variant == 1 && r.determinant() > 0.0)
        continue; // already the proper seed
      if (variant == 2)
        r = -r;
      const Handedness handedness =
          variant > 0 ? Handedness::Improper : Handedness::Proper;
      Vec3 t = b.central.c - r * a.central.c;

      std::vector<std::pair<int, int>> matched; // (reference, candidate)
      std::vector<int> matched_op;
      double fit_rmsd = 0.0;
      bool judged = true;
      for (int pass = 0; pass < (grow > 0 ? 2 : 1); pass++) {
        const double scale =
            (pass > 0 || grow == 0) ? 1.0 : (grow == 1 ? 1.5 : 2.0);
        const double tol = scale * opts.match_tolerance;
        std::vector<std::pair<int, int>> previous;
        bool first = true;
        for (int iter = 0; iter < opts.max_iterations; iter++) {
          for (int i = 0; i < n_ref; i++) {
            const Vec3 c = r * ref[i].c + t;
            const Mat3 mi = r * ref[i].m;
            for (int j = 0; j < n_pool; j++)
              cost(i, j) = std::sqrt(
                  rigid::placement_rmsd2(body, c, mi, pool[j].c, pool[j].m));
          }
          std::vector<int> assign;
          occ::core::min_cost_assignment(cost, assign);
          matched.clear();
          matched_op.clear();
          for (int i = 0; i < n_ref; i++) {
            const int j = assign[i];
            if (j < 0 || cost(i, j) > tol)
              continue;
            int q = 0;
            rigid::placement_rmsd2(body, r * ref[i].c + t, r * ref[i].m,
                                   pool[j].c, pool[j].m, &q);
            matched.push_back({i, j});
            matched_op.push_back(q);
          }

          // refit over the centrals and every matched neighbour, from
          // centroids and orientations:
          //   H = sum m (c_a - abar)(c_b - bbar)^T + M_a G (M_b Q)^T
          const int ns = static_cast<int>(matched.size()) + 1;
          Vec3 abar = a.central.c, bbar = b.central.c;
          for (auto [i, j] : matched) {
            abar += ref[i].c;
            bbar += pool[j].c;
          }
          abar /= ns;
          bbar /= ns;
          Mat3 h = Mat3::Zero();
          auto accumulate = [&](const RigidPlacement &pa,
                                const RigidPlacement &pb, int q) {
            h += m * (pa.c - abar) * (pb.c - bbar).transpose();
            h += pa.m * body.gyration * (pb.m * ops[q]).transpose();
          };
          accumulate(a.central, b.central, 0);
          for (size_t s = 0; s < matched.size(); s++)
            accumulate(ref[matched[s].first], pool[matched[s].second],
                       matched_op[s]);
          r = rigid::rotation_from_covariance(h, handedness);
          t = bbar - r * abar;

          double sum2 = 0.0;
          auto residual = [&](const RigidPlacement &pa,
                              const RigidPlacement &pb, int q) {
            const Vec3 c = r * pa.c + t;
            const Mat3 mi = r * pa.m;
            const double orient =
                2.0 *
                (body.trace_gyration -
                 (mi.cwiseProduct(pb.m * ops[q] * body.gyration)).sum()) /
                m;
            return (c - pb.c).squaredNorm() + std::max(orient, 0.0);
          };
          sum2 += residual(a.central, b.central, 0);
          for (size_t s = 0; s < matched.size(); s++)
            sum2 += residual(ref[matched[s].first], pool[matched[s].second],
                             matched_op[s]);
          fit_rmsd = std::sqrt(sum2 / ns);

          if (!first && matched == previous)
            break;
          previous = matched;
          first = false;
        }
        if (grow > 0 && pass == 0 &&
            static_cast<int>(matched.size()) < places) {
          judged = false;
          break;
        }
      }
      if (!judged)
        continue;

      int nearer = 0, shell = 0;
      for (auto [i, j] : matched)
        (i < required ? nearer : shell)++;
      const int score = nearer + std::min(shell, places - required);
      if (score > best_score) {
        best_score = score;
        best_rmsd = fit_rmsd;
        best_r = r;
        best_t = t;
        // each reference: its counterpart, or else its nearest candidate,
        // under the transform that chose them
        best_matches.clear();
        std::vector<int> counterpart(n_ref, -1);
        for (auto [i, j] : matched)
          counterpart[i] = j;
        for (int i = 0; i < n_ref; i++) {
          PackingMatch pm;
          pm.reference = i;
          if (counterpart[i] >= 0) {
            pm.candidate = counterpart[i];
            pm.matched = true;
          } else {
            cost.row(i).minCoeff(&pm.candidate);
          }
          pm.rmsd = cost(i, pm.candidate);
          pm.reference_image = a.images[i];
          pm.candidate_image = b.images[pm.candidate];
          best_matches.push_back(pm);
        }
      }
      if (best_score == places)
        break; // nothing can do better
    }
  }

  out.n_matched = std::max(best_score, 0);
  out.rmsd = best_rmsd;
  out.rotation = best_r;
  out.translation = best_t;
  out.inverted = best_r.determinant() < 0.0;
  out.matches = scored_matches(std::move(best_matches), required, places);
  out.reference_central = a.central_image;
  out.candidate_central = b.central_image;
  out.same_packing = out.n_matched == places &&
                     (opts.max_rmsd <= 0.0 || out.rmsd <= opts.max_rmsd);
  return out;
}

// Every molecule of the unit cell placed as the body, and the cluster
// around any one of them.
struct RigidCell {
  Mat3 lattice;
  std::vector<Vec3> centroids;
  std::vector<Mat3> orientations;

  PlacedCluster cluster(int central, int n, double radius) const {
    const auto order = cluster_order(lattice, centroids, central, n, radius);
    PlacedCluster out;
    out.central = {centroids[central], orientations[central]};
    out.central_image = {central, IVec3::Zero()};
    out.neighbours.reserve(order.neighbours.size());
    for (const auto &image : order.neighbours) {
      out.neighbours.push_back(
          {centroids[image.molecule] + lattice * image.shift.cast<double>(),
           orientations[image.molecule]});
      out.images.push_back({image.molecule, image.shift});
    }
    out.untied = order.untied;
    out.scored = order.scored;
    return out;
  }
};

RigidCell place(const Crystal &crystal, const RigidBody &body,
                const PackingSimilarityOptions &opts) {
  RigidCell cell;
  cell.lattice = crystal.unit_cell().direct();
  const auto &molecules = crystal.unit_cell_molecules();
  for (size_t k = 0; k < molecules.size(); k++) {
    const auto fit =
        rigid::fit_to_body(body, molecules[k].atomic_numbers(),
                           molecules[k].positions(), opts.max_iterations);
    if (!fit.ok)
      throw std::runtime_error(fmt::format(
          "packing similarity: molecule {} is not the reference molecule", k));
    if (fit.rmsd > opts.max_fit_rmsd)
      throw std::runtime_error(fmt::format(
          "packing similarity: molecule {} fits the reference only to {:.3f} "
          "Angstrom",
          k, fit.rmsd));
    // the body is centred on its counted atoms: the fitted translation is
    // their centroid, which orders the cluster
    cell.centroids.push_back(fit.centroid);
    cell.orientations.push_back(fit.orientation);
  }
  return cell;
}

} // namespace

RigidReference rigid_reference(const Crystal &reference,
                               const PackingSimilarityOptions &opts) {
  // every molecule is fitted to the reference crystal's first
  const auto &mol = reference.unit_cell_molecules().at(0);
  const bool heavy_only =
      opts.heavy_only &&
      heavy_atoms_suffice(mol.atomic_numbers(), mol.positions());
  RigidReference ref{rigid::make_rigid_body(mol.atomic_numbers(),
                                            mol.positions(), heavy_only,
                                            opts.self_symmetry_tolerance)};
  occ::log::debug("packing similarity: rigid body of {} atoms ({}), {} "
                  "self-symmetry operations",
                  ref.body.size(), heavy_only ? "heavy only" : "all",
                  ref.body.operations.size());
  return ref;
}

RigidPrepared prepare_rigid(const Crystal &crystal, const RigidReference &ref,
                            const PackingSimilarityOptions &opts) {
  const RigidCell cell = place(crystal, ref.body, opts);
  RigidPrepared out;
  // One molecule per distinct environment: a crystal (e.g. in P1) need not
  // record the symmetry relating its molecules.
  std::vector<PlacedCluster> pools;
  PackingSimilarityOptions proper = opts, either = opts;
  proper.allow_inversion = false;
  either.allow_inversion = true;
  for (int i = 0; i < static_cast<int>(cell.centroids.size()); i++) {
    auto ci = cell.cluster(i, opts.n_neighbours, opts.radius);
    bool duplicate = false, mirror = false;
    for (const auto &pool : pools) {
      const auto r = compare_clusters(ref.body, ci, pool, either);
      if (!r.same_packing)
        continue;
      if (!r.inverted) {
        duplicate = true;
        break;
      }
      // a mirror image, unless a proper overlay also matches
      if (compare_clusters(ref.body, ci, pool, proper).same_packing) {
        duplicate = true;
        break;
      }
      mirror = true;
    }
    if (duplicate)
      continue;
    out.mirror.push_back(mirror);
    out.references.push_back(std::move(ci));
    pools.push_back(
        cell.cluster(i, candidate_pool_size(opts.n_neighbours), opts.radius));
  }
  // B offers the larger pool, around its first molecule
  out.pool = std::move(pools.front());
  return out;
}

PackingSimilarity compare_rigid(const RigidPrepared &a, const RigidPrepared &b,
                                const RigidReference &ref,
                                const PackingSimilarityOptions &opts) {
  PackingSimilarity best;
  for (size_t k = 0; k < a.references.size(); k++) {
    // the inversion seeds already cover a mirror-image environment
    if (opts.allow_inversion && a.mirror[k])
      continue;
    const auto &ca = a.references[k];
    const auto r = compare_clusters(ref.body, ca, b.pool, opts);
    if (!r.valid)
      continue;
    if (!best.valid || r.n_matched > best.n_matched ||
        (r.n_matched == best.n_matched && r.rmsd < best.rmsd))
      best = r;
    if (best.same_packing)
      break;
  }
  return best;
}

} // namespace occ::descriptors::detail
