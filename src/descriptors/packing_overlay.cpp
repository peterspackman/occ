#include "packing_methods.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <occ/core/linear_assignment.h>
#include <occ/descriptors/packing_rigid_body.h>
#include <optional>
#include <set>
#include <stdexcept>

// The `Overlay` packing comparison, after cebuns: neighbours matched by
// per-molecule RMSD over their own atoms in the overlaid frame, the atom
// correspondence solved for each pair by proximity among atoms that can stand
// in for each other; proper fits only (an inversion is a proper overlay of A's
// mirror image); a linear central molecule pinned by neighbours.
namespace occ::descriptors::detail {

using rigid::Handedness;

namespace {

// Must stay finite: the assignment does arithmetic with it.
constexpr double forbidden = 1e6;
// How far (Angstrom) an intramolecular distance may differ for atoms to
// stand in for each other when anchoring a fit. Loose on purpose: a stand-in
// rejected here is an orientation never tried; a spurious one costs a seed.
constexpr double anchor_tolerance = 0.5;
// The same for distances between neighbour centroids, pinning a linear
// molecule.
constexpr double centroid_tolerance = 0.5;
// Most distinct central correspondences, and anchor pairings, to grow.
constexpr size_t max_correspondences = 8;
constexpr size_t max_anchor_seeds = 64;
// How far (Angstrom) an atom's nearest intramolecular distances may differ
// from another's for the two to be swapped: tight, so a carboxyl's carbonyl
// and hydroxyl oxygens (0.1 Angstrom apart in C-O) never are.
constexpr double equivalent_tolerance = 0.06;
// How many of an atom's nearest intramolecular distances say what it is.
constexpr int environment = 3;
// How much looser a seed is grown before it is judged, so neighbours just
// outside can pull the overlay into place.
constexpr double loose_growth[] = {1.5, 2.0};
// Centroid distances closer than this (Angstrom) are the same shell.
constexpr double shell_tie = 1e-4;

using Perm = std::vector<int>;

// Whether atoms i and k of one molecule could be told apart by their nearest
// intramolecular distances.
bool same_environment_of(const IVec &numbers, const Mat &descriptor, int i,
                         int k) {
  if (numbers(i) != numbers(k))
    return false;
  const auto n = std::min<Eigen::Index>(environment, descriptor.rows());
  for (Eigen::Index s = 0; s < n; s++)
    if (std::abs(descriptor(s, i) - descriptor(s, k)) > equivalent_tolerance)
      return false;
  return true;
}

// What every image of one molecule shares: its sorted intramolecular
// distances (one column per atom), and which of its atoms cannot be told
// apart from each other.
struct Shape {
  Mat descriptor;
  Eigen::Matrix<char, Eigen::Dynamic, Eigen::Dynamic> environment;
};

std::shared_ptr<const Shape> make_shape(const IVec &numbers,
                                        const Mat3N &positions) {
  auto shape = std::make_shared<Shape>();
  const int n = static_cast<int>(numbers.size());
  Mat &d = shape->descriptor;
  d.resize(std::max(n - 1, 0), n);
  for (int i = 0; i < n; i++) {
    int w = 0;
    for (int j = 0; j < n; j++)
      if (j != i)
        d(w++, i) = (positions.col(i) - positions.col(j)).norm();
    std::sort(d.col(i).data(), d.col(i).data() + d.rows());
  }
  shape->environment.resize(n, n);
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++)
      shape->environment(i, k) = same_environment_of(numbers, d, i, k);
  return shape;
}

struct Atoms {
  IVec numbers;
  Mat3N positions;
  std::shared_ptr<const Shape> shape;
  // the unit cell molecule this is an image of: its shape and counterparts
  // are those of every image
  int molecule{-1};

  Atoms() = default;
  Atoms(IVec z, Mat3N p, int molecule_index = -1,
        std::shared_ptr<const Shape> s = nullptr)
      : numbers(std::move(z)), positions(std::move(p)), shape(std::move(s)),
        molecule(molecule_index) {
    if (!shape)
      shape = make_shape(numbers, positions);
  }
  const Mat &descriptor() const { return shape->descriptor; }
  bool environment(int i, int k) const { return shape->environment(i, k); }
  /// The mirror image through the origin: the same shape.
  Atoms mirrored() const {
    Atoms m;
    m.numbers = numbers;
    m.positions = -positions;
    m.shape = shape;
    m.molecule = molecule;
    return m;
  }
  int size() const { return static_cast<int>(numbers.size()); }
  Vec3 centroid() const {
    return size() ? Vec3(positions.rowwise().mean()) : Vec3::Zero();
  }
};

struct Transform {
  Mat3 r{Mat3::Identity()};
  Vec3 t{Vec3::Zero()};
  Mat3N operator()(const Mat3N &p) const { return (r * p).colwise() + t; }
};

// A proper fit taking `mobile` onto `target` (paired columns).
Transform proper_fit(const Mat3N &target, const Mat3N &mobile,
                     double *rmsd = nullptr) {
  Transform f;
  const double e =
      rigid::kabsch_fit(mobile, target, Handedness::Proper, f.r, f.t);
  if (rmsd)
    *rmsd = e;
  return f;
}

Mat3N columns(const Mat3N &p, const Perm &perm) {
  Mat3N out(3, perm.size());
  for (size_t k = 0; k < perm.size(); k++)
    out.col(k) = p.col(perm[k] >= 0 ? perm[k] : 0);
  return out;
}

Mat3N concat(const std::vector<Mat3N> &blocks) {
  Eigen::Index n = 0;
  for (const auto &b : blocks)
    n += b.cols();
  Mat3N out(3, n);
  n = 0;
  for (const auto &b : blocks) {
    out.middleCols(n, b.cols()) = b;
    n += b.cols();
  }
  return out;
}

std::vector<int> sorted(const IVec &z) {
  std::vector<int> s(z.data(), z.data() + z.size());
  std::sort(s.begin(), s.end());
  return s;
}

bool same_species(const Atoms &a, const Atoms &b) {
  return a.size() == b.size() && sorted(a.numbers) == sorted(b.numbers);
}

double descriptor_distance(const Mat &da, int i, const Mat &db, int j) {
  const auto n = std::min(da.rows(), db.rows());
  return (da.col(i).head(n) - db.col(j).head(n)).norm();
}

// per distance, so the tolerance does not tighten as molecules grow
double descriptor_rms(const Mat &da, int i, const Mat &db, int j) {
  const auto n = std::min(da.rows(), db.rows());
  return n == 0 ? 0.0 : descriptor_distance(da, i, db, j) / std::sqrt(n);
}

class Comparer {
public:
  // Each atom of a paired with its counterpart in b by whole descriptors,
  // and the inverse pairing.
  struct Counterpart {
    Perm perm, inverse;
  };
  const Counterpart &counterpart(const Atoms &a, const Atoms &b) {
    // images of the same unit cell molecules share their counterparts
    const auto key = a.molecule >= 0 && b.molecule >= 0
                         ? std::make_pair<std::intptr_t, std::intptr_t>(
                               a.molecule, b.molecule)
                         : std::make_pair(-reinterpret_cast<std::intptr_t>(&a),
                                          -reinterpret_cast<std::intptr_t>(&b));
    auto it = m_counterparts.find(key);
    if (it != m_counterparts.end())
      return it->second;
    Mat cost(a.size(), b.size());
    for (int i = 0; i < a.size(); i++)
      for (int j = 0; j < b.size(); j++)
        cost(i, j) =
            a.numbers(i) == b.numbers(j)
                ? descriptor_distance(a.descriptor(), i, b.descriptor(), j)
                : forbidden;
    Counterpart c;
    occ::core::min_cost_assignment(cost, c.perm);
    c.inverse.assign(b.size(), -1);
    for (size_t k = 0; k < c.perm.size(); k++)
      if (c.perm[k] >= 0)
        c.inverse[c.perm[k]] = static_cast<int>(k);
    return m_counterparts.emplace(key, std::move(c)).first->second;
  }

  // Each atom of `reference` (at `moved`) paired with the nearest atom of
  // `mol` that can stand in for it: atom j of mol can play atom i when it is
  // the counterpart of i, or of an atom of reference indistinguishable from
  // i within reference itself. Returns the pairing and its RMSD.
  std::pair<Perm, double> assign_by_proximity(const Atoms &reference,
                                              const Mat3N &moved,
                                              const Atoms &mol) {
    const Perm &inverse = counterpart(reference, mol).inverse;
    m_cost.resize(reference.size(), mol.size());
    for (int j = 0; j < mol.size(); j++) {
      const int k = inverse[j];
      for (int i = 0; i < reference.size(); i++)
        m_cost(i, j) = k >= 0 && reference.numbers(i) == mol.numbers(j) &&
                               reference.environment(i, k)
                           ? (moved.col(i) - mol.positions.col(j)).squaredNorm()
                           : forbidden;
    }
    // Usually every atom has one stand-in, which forces the pairing; only
    // look-alike atoms (a carboxylate's oxygens) need the assignment.
    Perm perm(reference.size(), -1);
    bool forced = reference.size() == mol.size();
    std::vector<char> taken(mol.size(), 0);
    for (int i = 0; i < reference.size() && forced; i++) {
      for (int j = 0; j < mol.size(); j++) {
        if (m_cost(i, j) >= forbidden)
          continue;
        if (perm[i] >= 0) {
          forced = false;
          break;
        }
        perm[i] = j;
      }
      if (perm[i] < 0 || taken[perm[i]])
        forced = false;
      else
        taken[perm[i]] = 1;
    }
    if (!forced)
      occ::core::min_cost_assignment(m_cost, perm);
    double sum = 0.0;
    for (size_t i = 0; i < perm.size(); i++)
      sum += perm[i] < 0 ? forbidden : m_cost(i, perm[i]);
    return {perm, std::sqrt(sum / std::max<size_t>(perm.size(), 1))};
  }

  // Refit under perm and re-pair by proximity until the pairing settles;
  // proper fits only.
  Perm refine(const Atoms &reference, const Atoms &mol, Perm perm, int passes) {
    for (int pass = 0; pass < passes; pass++) {
      const auto fit =
          proper_fit(columns(mol.positions, perm), reference.positions);
      Perm next =
          assign_by_proximity(reference, fit(reference.positions), mol).first;
      if (next == perm)
        break;
      perm = std::move(next);
    }
    return perm;
  }

  // Which atom of mol plays each atom of reference: by intramolecular
  // environment within elements, then refined geometrically.
  Perm atom_correspondence(const Atoms &reference, const Atoms &mol,
                           int refinements = 3) {
    Mat cost(reference.size(), mol.size());
    for (int i = 0; i < reference.size(); i++)
      for (int j = 0; j < mol.size(); j++)
        cost(i, j) = reference.numbers(i) == mol.numbers(j)
                         ? descriptor_distance(reference.descriptor(), i,
                                               mol.descriptor(), j)
                         : forbidden;
    Perm perm;
    occ::core::min_cost_assignment(cost, perm);
    return refine(reference, mol, perm, refinements);
  }

  // Every distinct way of laying a onto b with a proper fit, best first, as
  // permutations putting b in a's atom order.
  std::vector<Perm> molecule_correspondences(const Atoms &a, const Atoms &b) {
    std::map<Perm, double> found;
    auto keep = [&](const Perm &perm) {
      if (std::any_of(perm.begin(), perm.end(), [](int j) { return j < 0; }))
        return;
      double rmsd;
      proper_fit(columns(b.positions, perm), a.positions, &rmsd);
      auto it = found.find(perm);
      if (it == found.end() || rmsd < it->second)
        found[perm] = rmsd;
    };
    keep(atom_correspondence(a, b, 3));

    const auto frame = frame_atoms(a);
    if (!frame) {
      for (const auto &perm : collinear_correspondences(a, b))
        keep(perm);
    } else {
      const auto &f = *frame;
      std::vector<int> stand_ins[3];
      for (int k = 0; k < 3; k++)
        for (int j = 0; j < b.size(); j++)
          if (b.numbers(j) == a.numbers(f[k]) &&
              descriptor_rms(b.descriptor(), j, a.descriptor(), f[k]) <=
                  anchor_tolerance)
            stand_ins[k].push_back(j);
      auto span = [](const Mat3N &p, int i, int j) {
        return (p.col(i) - p.col(j)).norm();
      };
      const double target[3] = {span(a.positions, f[0], f[1]),
                                span(a.positions, f[0], f[2]),
                                span(a.positions, f[1], f[2])};
      Mat3N anchors_a(3, 3);
      anchors_a << a.positions.col(f[0]), a.positions.col(f[1]),
          a.positions.col(f[2]);
      for (int first : stand_ins[0])
        for (int second : stand_ins[1]) {
          if (second == first || std::abs(span(b.positions, first, second) -
                                          target[0]) > anchor_tolerance)
            continue;
          for (int third : stand_ins[2]) {
            if (third == first || third == second)
              continue;
            if (std::abs(span(b.positions, first, third) - target[1]) >
                    anchor_tolerance ||
                std::abs(span(b.positions, second, third) - target[2]) >
                    anchor_tolerance)
              continue;
            const auto fit = proper_fit(
                columns(b.positions, {first, second, third}), anchors_a);
            Perm perm = assign_by_proximity(a, fit(a.positions), b).first;
            keep(refine(a, b, perm, 3));
          }
        }
    }
    std::vector<std::pair<double, Perm>> ranked;
    for (auto &[perm, rmsd] : found)
      ranked.push_back({rmsd, perm});
    std::stable_sort(
        ranked.begin(), ranked.end(),
        [](const auto &x, const auto &y) { return x.first < y.first; });
    std::vector<Perm> out;
    for (size_t k = 0; k < ranked.size() && k < max_correspondences; k++)
      out.push_back(ranked[k].second);
    return out;
  }

private:
  // Three atoms whose images fix the orientation: as distinctive as the
  // molecule allows and spread out, the third off the line of the first two.
  static std::optional<std::array<int, 3>> frame_atoms(const Atoms &m,
                                                       double tol = 0.1) {
    const int n = m.size();
    if (n < 3)
      return std::nullopt;
    std::vector<int> rarity(n, 0);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        if (m.numbers(j) == m.numbers(i) &&
            descriptor_distance(m.descriptor(), i, m.descriptor(), j) <= tol)
          rarity[i]++;
    auto rarest = [&](const std::vector<double> &spread,
                      const std::vector<char> &usable) {
      int best = -1;
      for (int i = 0; i < n; i++) {
        if (!usable[i])
          continue;
        if (best < 0 || rarity[i] < rarity[best] ||
            (rarity[i] == rarity[best] && spread[i] > spread[best]))
          best = i;
      }
      return best;
    };
    const Vec3 c = m.centroid();
    std::vector<double> spread(n);
    for (int i = 0; i < n; i++)
      spread[i] = (m.positions.col(i) - c).norm();
    const int first = rarest(spread, std::vector<char>(n, 1));
    std::vector<char> usable(n);
    for (int i = 0; i < n; i++) {
      spread[i] = (m.positions.col(i) - m.positions.col(first)).norm();
      usable[i] = spread[i] > tol;
    }
    const int second = rarest(spread, usable);
    if (second < 0)
      return std::nullopt;
    const Vec3 a = m.positions.col(first);
    const Vec3 axis = (m.positions.col(second) - a).normalized();
    for (int i = 0; i < n; i++) {
      const Vec3 o = m.positions.col(i) - a;
      spread[i] = (o - o.dot(axis) * axis).norm();
      usable[i] = spread[i] > tol;
    }
    const int third = rarest(spread, usable);
    if (third < 0)
      return std::nullopt;
    return std::array<int, 3>{first, second, third};
  }

  // A molecule on a line pairs with its counterpart along it or against it.
  static std::vector<Perm> collinear_correspondences(const Atoms &a,
                                                     const Atoms &b) {
    if (a.size() == 1)
      return {{0}};
    auto along_axis = [](const Atoms &m) {
      const Vec3 axis = m.positions.col(m.size() - 1) - m.positions.col(0);
      const Vec3 c = m.centroid();
      std::vector<std::pair<double, int>> t;
      for (int i = 0; i < m.size(); i++)
        t.push_back({(m.positions.col(i) - c).dot(axis), i});
      std::stable_sort(t.begin(), t.end(), [](const auto &x, const auto &y) {
        return x.first < y.first;
      });
      std::vector<int> order;
      for (auto &e : t)
        order.push_back(e.second);
      return order;
    };
    const auto order_a = along_axis(a);
    auto order_b = along_axis(b);
    std::vector<Perm> out;
    for (int pass = 0; pass < 2; pass++) {
      Perm perm(order_a.size());
      for (size_t k = 0; k < order_a.size(); k++)
        perm[order_a[k]] = order_b[k];
      bool ok = true;
      for (size_t i = 0; i < perm.size(); i++)
        ok = ok && a.numbers(i) == b.numbers(perm[i]);
      if (ok)
        out.push_back(perm);
      std::reverse(order_b.begin(), order_b.end());
    }
    return out;
  }

  std::map<std::pair<std::intptr_t, std::intptr_t>, Counterpart> m_counterparts;
  Mat m_cost;
};

// Whether a point set fixes the rotation of a fit: it must spread off its
// leading axis by more than `tol` Angstrom (RMS).
bool pins_rotation(const Mat3N &points, double tol = 0.1) {
  if (points.cols() < 3)
    return false;
  const Mat3N d = points.colwise() - points.rowwise().mean();
  const Mat3 cov = d * d.transpose() / static_cast<double>(points.cols());
  Eigen::SelfAdjointEigenSolver<Mat3> eig(cov);
  return std::sqrt(std::max(0.0, eig.eigenvalues()(1))) > tol;
}

struct Cluster {
  Atoms central;
  std::vector<Atoms> neighbours;
  MoleculeImage central_image;
  std::vector<MoleculeImage> images; // of the neighbours

  Cluster mirrored() const {
    Cluster m;
    m.central_image = central_image;
    m.images = images;
    m.central = central.mirrored();
    for (const auto &a : neighbours)
      m.neighbours.push_back(a.mirrored());
    return m;
  }
};

struct Seed {
  Transform fit;
  Mat3N central_b; // B's central atoms in A's atom order
};

struct Match {
  int reference, candidate;
  double rmsd;
  Perm perm;
};

struct Grown {
  std::vector<Match> matches;
  Transform fit;
  double rmsd{0.0};
};

class Overlay {
public:
  // `mirrored_a`: a's mirror image, for overlays through an inversion
  Overlay(const Cluster &a, const Cluster &mirrored_a, const Cluster &b,
          const PackingSimilarityOptions &opts)
      : m_a(a), m_mirrored_a(mirrored_a), m_b(b), m_opts(opts) {}

  PackingSimilarity run();

private:
  // The fewest reference neighbours that, with the central molecule, fix a
  // rotation: one for a collinear molecule, two for a point.
  std::vector<int> pinning_anchors(const Atoms &central,
                                   const std::vector<Atoms> &reference,
                                   const std::vector<int> &usable,
                                   size_t scan = 8) const {
    const std::vector<int> first(
        usable.begin(), usable.begin() + std::min(scan, usable.size()));
    for (int i : first)
      if (pins_rotation(concat({central.positions, reference[i].positions})))
        return {i};
    for (size_t x = 0; x < first.size(); x++)
      for (size_t y = x + 1; y < usable.size(); y++)
        if (pins_rotation(
                concat({central.positions, reference[first[x]].positions,
                        reference[usable[y]].positions})))
          return {first[x], usable[y]};
    return {};
  }

  // Every way the anchor neighbours of A could be answered by neighbours of
  // B: the same species, at the same centroid distances from the central
  // molecule and from each other.
  std::vector<std::vector<int>>
  anchor_matches(const std::vector<int> &anchors,
                 const std::vector<Atoms> &reference, const Vec3 &centre_a,
                 const Vec3 &centre_b) const {
    std::vector<Vec3> ca;
    for (int i : anchors)
      ca.push_back(reference[i].centroid());
    std::vector<std::vector<int>> found;
    std::vector<int> picked;
    auto extend = [&](auto &&self) -> void {
      if (found.size() >= max_anchor_seeds)
        return;
      const size_t step = picked.size();
      if (step == anchors.size()) {
        found.push_back(picked);
        return;
      }
      const Atoms &ref = reference[anchors[step]];
      for (int j : m_pool_usable) {
        if (std::find(picked.begin(), picked.end(), j) != picked.end() ||
            !same_species(ref, m_b.neighbours[j]))
          continue;
        const Vec3 cj = m_b.neighbours[j].centroid();
        if (std::abs((cj - centre_b).norm() - (ca[step] - centre_a).norm()) >
            centroid_tolerance)
          continue;
        bool ok = true;
        for (size_t k = 0; k < picked.size() && ok; k++)
          ok = std::abs((cj - m_b.neighbours[picked[k]].centroid()).norm() -
                        (ca[step] - ca[k]).norm()) <= centroid_tolerance;
        if (!ok)
          continue;
        picked.push_back(j);
        self(self);
        picked.pop_back();
      }
    };
    extend(extend);
    return found;
  }

  // Overlays of the two centrals worth growing a match from: one per way the
  // central lies on its counterpart, and for a linear one, each way its
  // pinning neighbours could be answered.
  std::vector<Seed> seed_transforms(const Atoms &central,
                                    const std::vector<Atoms> &reference) {
    const Atoms &central_b = m_b.central;
    std::vector<Mat3N> orderings;
    for (const auto &perm :
         m_comparer.molecule_correspondences(central, central_b))
      orderings.push_back(columns(central_b.positions, perm));
    std::vector<Seed> plain;
    for (const auto &ordered : orderings)
      plain.push_back({proper_fit(ordered, central.positions), ordered});
    if (pins_rotation(central.positions))
      return plain;
    const auto anchors = pinning_anchors(central, reference, m_ref_usable);
    if (anchors.empty())
      return plain;

    std::vector<Seed> seeds;
    std::vector<Mat3N> fit_a{central.positions};
    for (int i : anchors)
      fit_a.push_back(reference[i].positions);
    const Mat3N from = concat(fit_a);
    for (const auto &ordered : orderings) {
      const Vec3 centre_b = ordered.rowwise().mean();
      for (const auto &picked :
           anchor_matches(anchors, reference, central.centroid(), centre_b)) {
        // an anchor can lie on its counterpart more than one way too
        std::vector<std::vector<Perm>> ways;
        for (size_t k = 0; k < anchors.size(); k++)
          ways.push_back(m_comparer.molecule_correspondences(
              reference[anchors[k]], m_b.neighbours[picked[k]]));
        std::vector<std::vector<Perm>> combos{{}};
        for (const auto &options : ways) {
          std::vector<std::vector<Perm>> next;
          for (const auto &c : combos)
            for (const auto &perm : options) {
              auto e = c;
              e.push_back(perm);
              next.push_back(std::move(e));
            }
          combos = std::move(next);
        }
        for (const auto &combo : combos) {
          std::vector<Mat3N> fit_b{ordered};
          for (size_t k = 0; k < combo.size(); k++)
            fit_b.push_back(
                columns(m_b.neighbours[picked[k]].positions, combo[k]));
          seeds.push_back({proper_fit(concat(fit_b), from), ordered});
        }
      }
    }
    return seeds.empty() ? plain : seeds;
  }

  std::optional<std::pair<Perm, double>>
  pair_rmsd(const Mat3N &moved_ref, const Atoms &ref, const Atoms &cand) {
    if (!same_species(ref, cand))
      return std::nullopt;
    return m_comparer.assign_by_proximity(ref, moved_ref, cand);
  }

  // Grow a matched set out of one seed: match by per-molecule RMSD in the
  // overlaid frame, refit over the central and everything matched, until the
  // matched set stops changing.
  Grown match_from(const Seed &seed, const Atoms &central,
                   const std::vector<Atoms> &reference, double tol) {
    Grown g;
    g.fit = seed.fit;
    const Mat3N moved_central = g.fit(central.positions);
    g.rmsd = std::sqrt(
        (moved_central - seed.central_b).colwise().squaredNorm().mean());
    const auto &pool = m_b.neighbours;
    for (int iteration = 0; iteration < m_opts.max_iterations; iteration++) {
      std::map<std::pair<int, int>, Perm> perms;
      Mat cost(m_ref_usable.size(), m_pool_usable.size());
      for (size_t row = 0; row < m_ref_usable.size(); row++) {
        const int i = m_ref_usable[row];
        const Mat3N moved = g.fit(reference[i].positions);
        const Vec3 c = moved.rowwise().mean();
        for (size_t col = 0; col < m_pool_usable.size(); col++) {
          const int j = m_pool_usable[col];
          // an RMSD is never below the centroid separation
          if ((c - m_pool_centroids[j]).norm() > tol) {
            cost(row, col) = forbidden;
            continue;
          }
          const auto pair = pair_rmsd(moved, reference[i], pool[j]);
          if (!pair) {
            cost(row, col) = forbidden;
            continue;
          }
          perms[{i, j}] = pair->first;
          cost(row, col) = pair->second;
        }
      }
      std::vector<int> assignment;
      occ::core::min_cost_assignment(cost, assignment);
      std::vector<Match> found;
      for (size_t row = 0; row < assignment.size(); row++) {
        const int col = assignment[row];
        if (col < 0 || cost(row, col) > tol)
          continue;
        const int i = m_ref_usable[row], j = m_pool_usable[col];
        found.push_back({i, j, cost(row, col), perms[{i, j}]});
      }
      if (found.empty()) {
        g.matches.clear();
        return g;
      }
      std::vector<Mat3N> from{central.positions}, onto{seed.central_b};
      for (const auto &m : found) {
        from.push_back(reference[m.reference].positions);
        onto.push_back(columns(pool[m.candidate].positions, m.perm));
      }
      g.fit = proper_fit(concat(onto), concat(from), &g.rmsd);
      bool settled = found.size() == g.matches.size();
      for (size_t k = 0; k < found.size() && settled; k++)
        settled = std::any_of(g.matches.begin(), g.matches.end(),
                              [&](const Match &o) {
                                return o.reference == found[k].reference &&
                                       o.candidate == found[k].candidate;
                              });
      g.matches = std::move(found);
      if (settled)
        break;
    }
    // matched when it fits under the overlay reported: the final refit can
    // push one back over the tolerance
    std::vector<Match> final;
    for (const auto &m : g.matches) {
      const auto pair = pair_rmsd(g.fit(reference[m.reference].positions),
                                  reference[m.reference], pool[m.candidate]);
      if (pair && pair->second <= tol)
        final.push_back({m.reference, m.candidate, pair->second, pair->first});
    }
    g.matches = std::move(final);
    return g;
  }

  int score(const std::vector<Match> &matches) const {
    int near = 0;
    for (const auto &m : matches)
      near += m_untied_set.count(m.reference);
    return near +
           std::min(m_size - m_untied, static_cast<int>(matches.size()) - near);
  }

  const Cluster &m_a, &m_mirrored_a, &m_b;
  const PackingSimilarityOptions &m_opts;
  Comparer m_comparer;
  std::vector<int> m_ref_usable, m_pool_usable;
  std::vector<Vec3> m_pool_centroids;
  std::set<int> m_untied_set;
  int m_untied{0}, m_size{0};
};

PackingSimilarity Overlay::run() {
  const Atoms &central_a = m_a.central, &central_b = m_b.central;
  if (central_a.size() == 0)
    throw std::runtime_error("packing similarity: central molecule has no "
                             "atoms to compare");
  if (!same_species(central_a, central_b))
    throw std::runtime_error("packing similarity: the central molecules "
                             "differ, not the same compound?");

  std::vector<int> usable;
  for (size_t i = 0; i < m_a.neighbours.size(); i++)
    if (m_a.neighbours[i].size() > 0)
      usable.push_back(static_cast<int>(i));
  for (size_t j = 0; j < m_b.neighbours.size(); j++)
    if (m_b.neighbours[j].size() > 0)
      m_pool_usable.push_back(static_cast<int>(j));
  for (const auto &m : m_b.neighbours)
    m_pool_centroids.push_back(m.centroid());

  // The reference neighbours: the n nearest, and when the nth shares its
  // distance with the next, every molecule at that distance; the ones nearer
  // than that shell come first.
  const int n = m_opts.n_neighbours;
  m_size = std::min<int>(n, usable.size());
  if (static_cast<int>(usable.size()) <= n) {
    m_ref_usable = usable;
    m_untied = static_cast<int>(usable.size());
  } else {
    const Vec3 c = central_a.centroid();
    auto d = [&](int k) {
      return (m_a.neighbours[usable[k]].centroid() - c).norm();
    };
    const double edge = d(n - 1);
    auto tied = [&](int k) { return std::abs(d(k) - edge) <= shell_tie; };
    int first = n - 1, last = n - 1;
    while (first > 0 && tied(first - 1))
      first--;
    while (last + 1 < static_cast<int>(usable.size()) && tied(last + 1))
      last++;
    if (last == n - 1) {
      m_ref_usable.assign(usable.begin(), usable.begin() + n);
      m_untied = n;
    } else {
      m_ref_usable.assign(usable.begin(), usable.begin() + last + 1);
      m_untied = first;
    }
  }
  m_untied_set.insert(m_ref_usable.begin(), m_ref_usable.begin() + m_untied);

  struct Best {
    Grown grown;
    bool inverted{false};
    int score{-1};
  };
  std::optional<Best> best;
  auto better = [&](const Grown &x) {
    if (!best)
      return true;
    const int sx = score(x.matches);
    return sx > best->score ||
           (sx == best->score && x.rmsd < best->grown.rmsd - 1e-6);
  };
  auto exact = [&]() {
    return best && best->score == m_size && best->grown.rmsd < 1e-3;
  };
  auto take = [&](Grown g, bool inverted) {
    if (better(g)) {
      const int s = score(g.matches);
      best = Best{std::move(g), inverted, s};
    }
  };

  const Atoms &mirrored_central = m_mirrored_a.central;
  const auto &mirrored_neighbours = m_mirrored_a.neighbours;

  for (int pass = 0; pass < (m_opts.allow_inversion ? 2 : 1); pass++) {
    const bool inverted = pass == 1;
    const Atoms &central = inverted ? mirrored_central : central_a;
    const auto &reference = inverted ? mirrored_neighbours : m_a.neighbours;
    for (const auto &seed : seed_transforms(central, reference)) {
      Grown grown =
          match_from(seed, central, reference, m_opts.match_tolerance);
      const bool partial = static_cast<int>(grown.matches.size()) < m_size;
      // the proper overlay wins ties: an inversion is the stronger claim
      take(grown, inverted);
      if (exact())
        break;
      // The best overlay can be a compromise leaving the centrals well
      // apart, which a seed laying them on each other cannot reach while it
      // follows only neighbours already within tolerance: grow it again more
      // loosely and judge at the tolerance from there.
      if (partial)
        for (double factor : loose_growth) {
          const Grown loose = match_from(seed, central, reference,
                                         m_opts.match_tolerance * factor);
          if (loose.matches.empty())
            continue;
          take(match_from({loose.fit, seed.central_b}, central, reference,
                          m_opts.match_tolerance),
               inverted);
          if (exact())
            break;
        }
      if (exact())
        break;
    }
    if (exact())
      break;
  }

  PackingSimilarity out;
  out.valid = true;
  out.n_neighbours = m_size;
  const Grown none;
  const Grown &g = best ? best->grown : none;
  const bool inverted = best && best->inverted;
  const auto &reference = inverted ? mirrored_neighbours : m_a.neighbours;

  // every reference reports something: its counterpart, or the nearest thing
  // to it in B, which shows how the packings part
  std::vector<PackingMatch> matches;
  std::set<int> claimed;
  for (const auto &m : g.matches) {
    matches.push_back({m.reference, m.candidate, m.rmsd, true});
    claimed.insert(m.reference);
  }
  for (int i : m_ref_usable) {
    if (claimed.count(i))
      continue;
    const Mat3N moved = g.fit(reference[i].positions);
    PackingMatch nearest{i, -1, 0.0, false};
    double best_rmsd = std::numeric_limits<double>::infinity();
    for (int j : m_pool_usable) {
      const auto pair = pair_rmsd(moved, reference[i], m_b.neighbours[j]);
      if (pair && pair->second < best_rmsd) {
        best_rmsd = pair->second;
        nearest.candidate = j;
        nearest.rmsd = pair->second;
      }
    }
    if (nearest.candidate >= 0)
      matches.push_back(nearest);
  }
  // of a tied shell, only the molecules taking the places left, matched first
  const int places = m_size - m_untied;
  std::vector<PackingMatch> shell, scored;
  for (const auto &m : matches)
    (m_untied_set.count(m.reference) ? scored : shell).push_back(m);
  std::stable_sort(
      shell.begin(), shell.end(),
      [](const auto &x, const auto &y) { return x.matched > y.matched; });
  for (int k = 0; k < places && k < static_cast<int>(shell.size()); k++)
    scored.push_back(shell[k]);
  std::sort(scored.begin(), scored.end(), [](const auto &x, const auto &y) {
    return x.reference < y.reference;
  });

  for (auto &m : scored) {
    out.n_matched += m.matched;
    m.reference_image = m_a.images[m.reference];
    if (m.candidate >= 0)
      m.candidate_image = m_b.images[m.candidate];
  }
  out.reference_central = m_a.central_image;
  out.candidate_central = m_b.central_image;
  out.matches = std::move(scored);
  // the mirrored fit took -A onto B; on A itself that is R(-I)
  out.rotation = inverted ? Mat3(-g.fit.r) : g.fit.r;
  out.translation = g.fit.t;
  out.rmsd = g.rmsd;
  out.inverted = inverted;
  out.same_packing = m_size > 0 && out.n_matched == m_size &&
                     (m_opts.max_rmsd <= 0.0 || out.rmsd <= m_opts.max_rmsd);
  return out;
}

// The comparison's view of a molecule: heavy atoms only where they fix the
// orientation (ethylene's C=C is a line its hydrogens leave; CO2 gains
// nothing from hydrogens it does not have).
bool heavy_view(const ClusterMolecule &central, bool heavy_only) {
  if (!heavy_only)
    return false;
  std::vector<int> heavy;
  for (int i = 0; i < central.atomic_numbers.size(); i++)
    if (central.atomic_numbers(i) > 1)
      heavy.push_back(i);
  Mat3N hp(3, heavy.size());
  for (size_t k = 0; k < heavy.size(); k++)
    hp.col(k) = central.positions.col(heavy[k]);
  return pins_rotation(hp) || !pins_rotation(central.positions);
}

Atoms view(const ClusterMolecule &m, bool heavy,
           std::map<int, std::shared_ptr<const Shape>> *shapes = nullptr) {
  std::vector<int> keep;
  for (int i = 0; i < m.atomic_numbers.size(); i++)
    if (!heavy || m.atomic_numbers(i) > 1)
      keep.push_back(i);
  IVec z(keep.size());
  Mat3N p(3, keep.size());
  for (size_t k = 0; k < keep.size(); k++) {
    z(k) = m.atomic_numbers(keep[k]);
    p.col(k) = m.positions.col(keep[k]);
  }
  std::shared_ptr<const Shape> shape;
  if (shapes) {
    auto &cached = (*shapes)[m.unit_cell_molecule];
    if (!cached)
      cached = make_shape(z, p);
    shape = cached;
  }
  return Atoms(z, p, m.unit_cell_molecule, shape);
}

// The central molecule and its `size` nearest neighbours by centroid of the
// counted atoms; neighbours with no heavy atoms are no molecules in a heavy
// comparison.
Cluster overlay_cluster(const CellMolecules &cell, int central, int size,
                        const PackingSimilarityOptions &opts) {
  auto pc = packing_cluster(cell, central, size + 64, opts.radius);
  std::vector<ClusterMolecule> real;
  for (auto &m : pc.neighbours) {
    const bool any_heavy = (m.atomic_numbers.array() > 1).any();
    if (!opts.heavy_only || any_heavy)
      real.push_back(std::move(m));
    if (static_cast<int>(real.size()) == size)
      break;
  }
  const bool heavy = heavy_view(pc.central, opts.heavy_only);
  Cluster out;
  std::map<int, std::shared_ptr<const Shape>> shapes;
  out.central = view(pc.central, heavy, &shapes);
  out.central_image = {pc.central.unit_cell_molecule, pc.central.shift};
  for (const auto &m : real) {
    out.neighbours.push_back(view(m, heavy, &shapes));
    out.images.push_back({m.unit_cell_molecule, m.shift});
  }
  return out;
}

// The molecule to centre B's cluster on: one of the largest by heavy atoms,
// the commonest formula on a tie.
int central_molecule(const Crystal &crystal) {
  const auto &molecules = crystal.unit_cell_molecules();
  std::map<std::vector<int>, int> count;
  std::vector<std::vector<int>> formulae;
  for (const auto &m : molecules) {
    std::vector<int> f;
    for (int z : m.atomic_numbers())
      if (z > 1)
        f.push_back(z);
    std::sort(f.begin(), f.end());
    count[f]++;
    formulae.push_back(f);
  }
  int best = -1;
  for (size_t k = 0; k < molecules.size(); k++) {
    if (formulae[k].empty())
      continue;
    if (best < 0 || formulae[k].size() > formulae[best].size() ||
        (formulae[k].size() == formulae[best].size() &&
         count[formulae[k]] > count[formulae[best]]))
      best = static_cast<int>(k);
  }
  return std::max(best, 0);
}

} // namespace

struct OverlayPrepared {
  struct Centre {
    std::vector<int> formula; // sorted, as the comparison counts atoms
    Cluster cluster, mirrored;
  };
  std::vector<Centre> centres; // one per symmetry-unique molecule, at most 16
  Centre central;              // B's centre: one of the largest molecules
};

namespace {

std::vector<int> formula_of(const IVec &numbers, bool heavy_only) {
  std::vector<int> f;
  for (int z : numbers)
    if (!heavy_only || z > 1)
      f.push_back(z);
  std::sort(f.begin(), f.end());
  return f;
}

} // namespace

std::shared_ptr<const OverlayPrepared>
prepare_overlay(const Crystal &crystal, const PackingSimilarityOptions &opts) {
  const int size = candidate_pool_size(opts.n_neighbours);
  const CellMolecules cell = cell_molecules(crystal, opts.heavy_only);
  const auto &molecules = crystal.unit_cell_molecules();
  auto centre = [&](int k) {
    OverlayPrepared::Centre c;
    c.formula = formula_of(molecules[k].atomic_numbers(), opts.heavy_only);
    c.cluster = overlay_cluster(cell, k, size, opts);
    c.mirrored = c.cluster.mirrored();
    return c;
  };
  auto out = std::make_shared<OverlayPrepared>();
  for (int k : distinct_centres(crystal)) {
    if (out->centres.size() >= 16)
      break;
    out->centres.push_back(centre(k));
  }
  out->central = centre(central_molecule(crystal));
  return out;
}

PackingSimilarity compare_overlay(const OverlayPrepared &a,
                                  const OverlayPrepared &b,
                                  const PackingSimilarityOptions &opts) {
  // A's centres that could stand in for B's: the same species
  std::vector<const OverlayPrepared::Centre *> centres;
  for (const auto &c : a.centres)
    if (c.formula == b.central.formula)
      centres.push_back(&c);
  if (centres.empty())
    centres.push_back(&a.central);

  std::optional<PackingSimilarity> best;
  std::exception_ptr last_error;
  for (const auto *centre : centres) {
    try {
      auto r =
          Overlay(centre->cluster, centre->mirrored, b.central.cluster, opts)
              .run();
      if (!best || r.n_matched > best->n_matched ||
          (r.n_matched == best->n_matched && r.rmsd < best->rmsd))
        best = std::move(r);
      if (best->same_packing)
        break;
    } catch (...) {
      last_error = std::current_exception();
    }
  }
  if (!best && last_error)
    std::rethrow_exception(last_error);
  return best ? *best : PackingSimilarity{};
}

} // namespace occ::descriptors::detail
