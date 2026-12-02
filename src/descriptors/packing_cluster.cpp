#include "packing_methods.h"
#include <algorithm>
#include <cmath>

namespace occ::descriptors {

namespace {

// Centroid distances closer than this (Angstrom) are the same shell.
constexpr double shell_tie = 1e-4;
// Furthest a cluster search widens to before settling for fewer neighbours.
constexpr double max_radius = 40.0;

ClusterMolecule cluster_molecule(const core::Molecule &m, int index,
                                 bool heavy_only) {
  ClusterMolecule c;
  c.unit_cell_molecule = index;
  c.atomic_numbers = m.atomic_numbers();
  c.positions = m.positions();
  for (int i = 0; i < c.atomic_numbers.size(); i++)
    if (!heavy_only || c.atomic_numbers(i) > 1)
      c.counted.push_back(i);
  if (c.counted.empty())
    for (int i = 0; i < c.atomic_numbers.size(); i++)
      c.counted.push_back(i);
  for (int i : c.counted)
    c.centroid += c.positions.col(i);
  c.centroid /= static_cast<double>(c.counted.size());
  return c;
}

} // namespace

bool heavy_atoms_suffice(const IVec &atomic_numbers, const Mat3N &positions) {
  constexpr double off_line = 0.05; // Angstrom
  std::vector<int> heavy;
  for (int i = 0; i < atomic_numbers.size(); i++)
    if (atomic_numbers(i) > 1)
      heavy.push_back(i);
  if (heavy.size() < 2)
    return false;
  const Vec3 a = positions.col(heavy[0]);
  const Vec3 axis = (positions.col(heavy[1]) - a).normalized();
  bool any_off = false;
  for (int i = 0; i < atomic_numbers.size(); i++) {
    const Vec3 v = positions.col(i) - a;
    if ((v - v.dot(axis) * axis).norm() <= off_line)
      continue;
    if (atomic_numbers(i) > 1)
      return true; // the heavy atoms span a plane
    any_off = true;
  }
  // all on one line: fine when the whole molecule is (CO2), not otherwise
  return !any_off;
}

CellMolecules cell_molecules(const Crystal &crystal, bool heavy_only) {
  CellMolecules cell;
  cell.lattice = crystal.unit_cell().direct();
  const auto &molecules = crystal.unit_cell_molecules();
  cell.molecules.reserve(molecules.size());
  for (size_t k = 0; k < molecules.size(); k++)
    cell.molecules.push_back(
        cluster_molecule(molecules[k], static_cast<int>(k), heavy_only));
  return cell;
}

ClusterOrder cluster_order(const Mat3 &lattice,
                           const std::vector<Vec3> &centroids, int central,
                           int n, double radius) {
  ClusterOrder out;
  if (central < 0 || central >= static_cast<int>(centroids.size()))
    return out;
  // cart = lattice * frac, so the rows of the inverse are the reciprocal
  // vectors and |row i| * radius bounds the shifts along axis i.
  const Mat3 inverse = lattice.inverse();
  const Vec3 &origin = centroids[central];
  std::vector<ClusterOrder::Image> images;
  for (double r = radius;; r = std::min(1.5 * r, max_radius)) {
    images.clear();
    const double r2 = r * r;
    IVec3 reach;
    for (int i = 0; i < 3; i++)
      reach(i) = static_cast<int>(std::ceil(r * inverse.row(i).norm()));
    for (int k = 0; k < static_cast<int>(centroids.size()); k++) {
      // shifts counted from the image of k nearest the central molecule
      const Vec3 f = inverse * (origin - centroids[k]);
      const IVec3 base(std::lround(f(0)), std::lround(f(1)), std::lround(f(2)));
      for (int a = -reach(0); a <= reach(0); a++)
        for (int b = -reach(1); b <= reach(1); b++)
          for (int c = -reach(2); c <= reach(2); c++) {
            const IVec3 shift = base + IVec3(a, b, c);
            if (k == central && shift.isZero())
              continue; // the central molecule is not its own neighbour
            const double d2 =
                (centroids[k] + lattice * shift.cast<double>() - origin)
                    .squaredNorm();
            if (d2 <= r2)
              images.push_back({k, shift, d2});
          }
    }
    if (n <= 0 || static_cast<int>(images.size()) >= n || r >= max_radius)
      break;
  }

  // nearest first; stable, so exact ties keep enumeration order
  std::stable_sort(images.begin(), images.end(),
                   [](const auto &x, const auto &y) { return x.d2 < y.d2; });
  const int count = n <= 0 ? static_cast<int>(images.size())
                           : std::min<int>(n, static_cast<int>(images.size()));
  int keep = count, untied = count;
  if (count > 0) {
    const double edge = std::sqrt(images[count - 1].d2);
    auto tied = [&](int i) {
      return std::abs(std::sqrt(images[i].d2) - edge) <= shell_tie;
    };
    while (keep < static_cast<int>(images.size()) && tied(keep))
      keep++;
    if (keep > count)
      while (untied > 0 && tied(untied - 1))
        untied--;
  }
  images.resize(keep);
  out.neighbours = std::move(images);
  out.untied = keep > count ? untied : -1;
  out.scored = count;
  return out;
}

PackingCluster packing_cluster(const CellMolecules &cell, int central, int n,
                               double radius) {
  PackingCluster out;
  std::vector<Vec3> centroids;
  for (const auto &m : cell.molecules)
    centroids.push_back(m.centroid);
  const auto order = cluster_order(cell.lattice, centroids, central, n, radius);
  if (central < 0 || central >= static_cast<int>(cell.molecules.size()))
    return out;
  out.central = cell.molecules[central];
  out.neighbours.reserve(order.neighbours.size());
  for (const auto &image : order.neighbours) {
    ClusterMolecule m = cell.molecules[image.molecule];
    const Vec3 t = cell.lattice * image.shift.cast<double>();
    m.shift = image.shift;
    m.positions.colwise() += t;
    m.centroid += t;
    out.neighbours.push_back(std::move(m));
  }
  out.untied = order.untied;
  out.scored = order.scored;
  return out;
}

PackingCluster packing_cluster(const Crystal &crystal, int central, int n,
                               double radius, bool heavy_only) {
  return packing_cluster(cell_molecules(crystal, heavy_only), central, n,
                         radius);
}

} // namespace occ::descriptors
