#include <Eigen/LU>
#include <occ/core/element.h>
#include <occ/core/kdtree.h>
#include <occ/core/log.h>
#include <occ/core/molecular_symmetry.h>
#include <occ/core/units.h>
#include <occ/crystal/dimer_labeller.h>
#include <occ/crystal/standard_bonds.h>
#include <ankerl/unordered_dense.h>

namespace occ::crystal {

IVec3 Crystal::compute_cell_shift(const Vec3 &dest, const Vec3 &source,
                                  const SymmetryOperation &source_symop) {
  Vec3 diff = dest - source_symop.apply(source);
  return (diff.array() > 0)
      .select((diff + Vec3(0.5, 0.5, 0.5)).cast<int>(),
              (diff - Vec3(0.5, 0.5, 0.5)).cast<int>());
}

// Atom Slab
const CrystalAtomRegion &Crystal::unit_cell_atoms() const {
  if (m_unit_cell_atoms_needs_update)
    update_unit_cell_atoms();
  return m_unit_cell_atoms;
}

void Crystal::update_unit_cell_atoms() const {
  // A real distance, not a fractional one. The tolerance used to be 1e-2 in
  // fractional coordinates, so its physical size scaled with the cell -- fine at
  // 10 A, but 0.5 A across a supercell, where it merrily merged distinct atoms.
  // What this needs to absorb is coordinate rounding on an atom that sits on a
  // special position, which is a matter of thousandths of an Angstrom.
  constexpr double merge_tolerance_angstrom = 0.05;
  const auto &pos = m_asymmetric_unit.positions;
  const auto &atoms = m_asymmetric_unit.atomic_numbers;
  const int natom = num_sites();
  const int nsymops = symmetry_operations().size();
  // the constructor guarantees the asymmetric unit is internally consistent
  Eigen::VectorXd occupation =
      m_asymmetric_unit.occupations.replicate(nsymops, 1);
  Eigen::VectorXi uc_nums = atoms.replicate(nsymops, 1);
  Eigen::VectorXi asym_idx =
      Eigen::VectorXi::LinSpaced(natom, 0, natom - 1).replicate(nsymops, 1);
  Eigen::VectorXi sym;
  Eigen::Matrix3Xd uc_pos;
  std::tie(sym, uc_pos) = m_space_group.apply_all_symmetry_operations(pos);
  uc_pos = uc_pos.unaryExpr([](const double x) { return fmod(x + 7.0, 1.0); });

  occ::MaskArray mask(uc_pos.cols());
  mask.setConstant(false);

  // Merge symmetry images that land on the same position -- an atom on a
  // special position is mapped onto itself by part of the group. These are the
  // same atom, so the occupancy is kept, not summed.
  //
  // Two atoms from *different* asymmetric unit sites landing on the same
  // position is a different thing entirely: that is a disordered site, and
  // merging discards one of them along with its element. We do not model
  // disorder yet, so at least say so rather than silently dropping scatterers.
  // A grid over the cell, so this is a linear scan rather than all-pairs. The
  // cells are at least as large as the tolerance, so a coincident atom can only
  // be in the same cell or one of the 26 neighbours, and the index wraps to
  // respect periodicity. All-pairs took 20 s on a 16k-atom supercell.
  Eigen::Vector3i ncells;
  for (int i = 0; i < 3; i++) {
    ncells(i) = std::max(
        1, std::min(512, static_cast<int>(m_unit_cell.lengths()(i) /
                                          merge_tolerance_angstrom)));
  }
  auto bucket_of = [&](const occ::Vec3 &f, int di, int dj, int dk) {
    auto w = [](int v, int n) { return ((v % n) + n) % n; };
    const int i =
        w(static_cast<int>(std::floor(f(0) * ncells(0))) + di, ncells(0));
    const int j =
        w(static_cast<int>(std::floor(f(1) * ncells(1))) + dj, ncells(1));
    const int k =
        w(static_cast<int>(std::floor(f(2) * ncells(2))) + dk, ncells(2));
    return (static_cast<int64_t>(i) * ncells(1) + j) * ncells(2) + k;
  };

  ankerl::unordered_dense::map<int64_t, std::vector<int>> buckets;
  int disordered_sites = 0;
  for (int i = 0; i < uc_pos.cols(); i++) {
    const occ::Vec3 p = uc_pos.col(i);
    int match = -1;
    for (int di = -1; di <= 1 && match < 0; di++) {
      for (int dj = -1; dj <= 1 && match < 0; dj++) {
        for (int dk = -1; dk <= 1 && match < 0; dk++) {
          auto it = buckets.find(bucket_of(p, di, dj, dk));
          if (it == buckets.end())
            continue;
          for (int j : it->second) {
            // shortest image: positions are wrapped into [0, 1), so 0.9999 and
            // 0.0001 are neighbours, not a whole cell apart
            occ::Vec3 df = uc_pos.col(j) - p;
            for (int k = 0; k < 3; k++)
              df(k) -= std::round(df(k));
            if (m_unit_cell.to_cartesian(df).norm() <
                merge_tolerance_angstrom) {
              match = j;
              break;
            }
          }
        }
      }
    }
    if (match >= 0) {
      mask(i) = true;
      if (asym_idx(match) != asym_idx(i))
        disordered_sites++;
    } else {
      buckets[bucket_of(p, 0, 0, 0)].push_back(i);
    }
  }
  if (disordered_sites > 0) {
    occ::log::warn("{} atom(s) share a site with an atom from a different "
                   "asymmetric unit site and have been discarded: this "
                   "structure looks disordered, and disorder is not modelled. "
                   "Anything summing over the unit cell (structure factors, "
                   "powder patterns, densities) is missing those scatterers.",
                   disordered_sites);
  }
  Eigen::VectorXi idxs(uc_pos.cols() - mask.count());
  Eigen::VectorXi uc_idxs(uc_pos.cols() - mask.count());
  size_t n = 0;
  occ::Mat3N uc_pos_masked(3, idxs.rows());
  for (size_t i = 0; i < uc_pos.cols(); i++) {
    if (!mask(i)) {
      idxs(n) = i;
      uc_idxs(n) = n;
      uc_pos_masked.col(n) = uc_pos.col(i);
      n++;
    }
  }
  m_unit_cell_atoms = CrystalAtomRegion{uc_pos_masked,
                                        m_unit_cell.to_cartesian(uc_pos_masked),
                                        idxs.unaryExpr(asym_idx),
                                        uc_idxs,
                                        IMat3N::Zero(3, uc_pos_masked.cols()),
                                        idxs.unaryExpr(uc_nums),
                                        idxs.unaryExpr(sym),
                                        idxs.unaryExpr(occupation),
                                        IVec::Zero(idxs.rows())};
  m_unit_cell_atoms_needs_update = false;
}

CrystalAtomRegion Crystal::slab(const HKL &lower, const HKL &upper) const {
  int ncells = (upper.h - lower.h + 1) * (upper.k - lower.k + 1) *
               (upper.l - lower.l + 1);
  const CrystalAtomRegion &uc_atoms = unit_cell_atoms();
  const size_t n_uc = uc_atoms.size();
  CrystalAtomRegion result;
  const int rows = uc_atoms.frac_pos.rows();
  const int cols = uc_atoms.frac_pos.cols();
  result.frac_pos.resize(3, ncells * n_uc);
  result.frac_pos.block(0, 0, rows, cols) = uc_atoms.frac_pos;
  result.hkl = IMat3N::Zero(3, ncells * n_uc);
  result.hkl.block(0, 0, 3, cols) = uc_atoms.hkl;
  result.asym_idx = uc_atoms.asym_idx.replicate(ncells, 1);
  result.uc_idx = uc_atoms.uc_idx.replicate(ncells, 1);
  result.symop = uc_atoms.symop.replicate(ncells, 1);
  result.atomic_numbers = uc_atoms.atomic_numbers.replicate(ncells, 1);
  result.occupation = uc_atoms.occupation.replicate(ncells, 1);
  result.disorder_group = uc_atoms.disorder_group.replicate(ncells, 1);
  int offset = n_uc;
  for (int h = lower.h; h <= upper.h; h++) {
    for (int k = lower.k; k <= upper.k; k++) {
      for (int l = lower.l; l <= upper.l; l++) {
        if (h == 0 && k == 0 && l == 0)
          continue;
        auto tmp = uc_atoms.frac_pos;
        tmp.colwise() +=
            Eigen::Vector3d{static_cast<double>(h), static_cast<double>(k),
                            static_cast<double>(l)};
        auto tmphkl = uc_atoms.hkl;
        tmphkl.colwise() += IVec3{h, k, l};
        result.frac_pos.block(0, offset, rows, cols) = tmp;
        result.hkl.block(0, offset, 3, cols) = tmphkl;
        offset += n_uc;
      }
    }
  }
  result.cart_pos = to_cartesian(result.frac_pos);
  return result;
}

CrystalAtomRegion Crystal::atom_surroundings(int asym_idx,
                                             double radius) const {
  // TODO streamline this code with the full asymmetric unit equivalent
  HKL upper = HKL::minimum();
  HKL lower = HKL::maximum();
  occ::Vec3 frac_radius = (radius + 1.0) / m_unit_cell.lengths().array();

  for (size_t i = 0; i < m_asymmetric_unit.positions.cols(); i++) {
    const auto &pos = m_asymmetric_unit.positions.col(i);
    upper.h =
        std::max(upper.h, static_cast<int>(ceil(pos(0) + frac_radius(0))));
    upper.k =
        std::max(upper.k, static_cast<int>(ceil(pos(1) + frac_radius(1))));
    upper.l =
        std::max(upper.l, static_cast<int>(ceil(pos(2) + frac_radius(2))));

    lower.h =
        std::min(lower.h, static_cast<int>(floor(pos(0) - frac_radius(0))));
    lower.k =
        std::min(lower.k, static_cast<int>(floor(pos(1) - frac_radius(1))));
    lower.l =
        std::min(lower.l, static_cast<int>(floor(pos(2) - frac_radius(2))));
  }

  occ::log::debug("Slab size: ({} {} {}), ({} {} {})", lower.h, lower.k,
                  lower.l, upper.h, upper.k, upper.l);
  auto atom_slab = slab(lower, upper);
  occ::core::KDTree<double> tree(atom_slab.cart_pos.rows(), atom_slab.cart_pos,
                                 occ::core::max_leaf);
  tree.index->buildIndex();
  occ::log::trace("Index built");

  std::vector<std::pair<Eigen::Index, double>> idxs_dists;
  nanoflann::RadiusResultSet results(radius * radius, idxs_dists);

  Mat3N asym_cart_pos = to_cartesian(m_asymmetric_unit.positions);

  double *q = asym_cart_pos.col(asym_idx).data();
  tree.index->findNeighbors(results, q, nanoflann::SearchParams());

  CrystalAtomRegion result;
  if (idxs_dists.size() < 1)
    return result;
  result.resize(idxs_dists.size()); // -1 for the self
  occ::log::debug("Found {} neighbours out of {}", idxs_dists.size(),
                  atom_slab.cart_pos.cols());

  int result_idx = 0;
  for (const auto &[idx, d] : idxs_dists) {
    if (d < 1e-3) {
      continue;
    }
    result.frac_pos.col(result_idx) = atom_slab.frac_pos.col(idx);
    result.atomic_numbers(result_idx) = atom_slab.atomic_numbers(idx);
    result.asym_idx(result_idx) = atom_slab.asym_idx(idx);
    result.uc_idx(result_idx) = atom_slab.uc_idx(idx);
    result.cart_pos.col(result_idx) = atom_slab.cart_pos.col(idx);
    result.symop(result_idx) = atom_slab.symop(idx);
    result.occupation(result_idx) = atom_slab.occupation(idx);
    result.disorder_group(result_idx) = atom_slab.disorder_group(idx);
    result_idx++;
  }
  occ::log::debug("Stored {} neighbours", result_idx);
  result.resize(result_idx);
  return result;
}

std::vector<CrystalAtomRegion>
Crystal::asymmetric_unit_atom_surroundings(double radius) const {

  HKL upper = HKL::minimum();
  HKL lower = HKL::maximum();
  occ::Vec3 frac_radius = radius * 2 / m_unit_cell.lengths().array();

  for (size_t i = 0; i < m_asymmetric_unit.positions.cols(); i++) {
    const auto &pos = m_asymmetric_unit.positions.col(i);
    upper.h =
        std::max(upper.h, static_cast<int>(ceil(pos(0) + frac_radius(0))));
    upper.k =
        std::max(upper.k, static_cast<int>(ceil(pos(1) + frac_radius(1))));
    upper.l =
        std::max(upper.l, static_cast<int>(ceil(pos(2) + frac_radius(2))));

    lower.h =
        std::min(lower.h, static_cast<int>(floor(pos(0) - frac_radius(0))));
    lower.k =
        std::min(lower.k, static_cast<int>(floor(pos(1) - frac_radius(1))));
    lower.l =
        std::min(lower.l, static_cast<int>(floor(pos(2) - frac_radius(2))));
  }
  auto atom_slab = slab(lower, upper);
  occ::core::KDTree<double> tree(atom_slab.cart_pos.rows(), atom_slab.cart_pos,
                                 occ::core::max_leaf);
  tree.index->buildIndex();

  std::vector<std::pair<Eigen::Index, double>> idxs_dists;
  nanoflann::RadiusResultSet results(radius * radius, idxs_dists);

  Mat3N asym_cart_pos = to_cartesian(m_asymmetric_unit.positions);

  std::vector<CrystalAtomRegion> regions;
  for (int asym_idx = 0; asym_idx < num_sites(); asym_idx++) {

    double *q = asym_cart_pos.col(asym_idx).data();
    tree.index->findNeighbors(results, q, nanoflann::SearchParams());
    regions.push_back(CrystalAtomRegion{});
    auto &reg = regions.back();
    reg.resize(idxs_dists.size() - 1); // -1 for the self

    int result_idx = 0;
    for (const auto &[idx, d] : idxs_dists) {
      if (d < 1e-3)
        continue;
      reg.frac_pos.col(result_idx) = atom_slab.frac_pos.col(idx);
      reg.atomic_numbers(result_idx) = atom_slab.atomic_numbers(idx);
      reg.asym_idx(result_idx) = atom_slab.asym_idx(idx);
      reg.uc_idx(result_idx) = atom_slab.uc_idx(idx);
      reg.cart_pos.col(result_idx) = atom_slab.cart_pos.col(idx);
      reg.symop(result_idx) = atom_slab.symop(idx);
      reg.occupation(result_idx) = atom_slab.occupation(idx);
      reg.disorder_group(result_idx) = atom_slab.disorder_group(idx);
      result_idx++;
    }
    reg.resize(result_idx);
    results.clear();
  }
  return regions;
}

Crystal::Crystal(const AsymmetricUnit &asym, const SpaceGroup &sg,
                 const UnitCell &uc)
    : m_asymmetric_unit(asym), m_space_group(sg), m_unit_cell(uc) {
  // AsymmetricUnit's members are public, and code that default-constructs one
  // and resizes only the members it cares about (both structure readers used
  // to) leaves the rest empty. Restore the invariant here, so every Crystal has
  // a consistent asymmetric unit no matter how it was built.
  m_asymmetric_unit.ensure_consistent();
}

const PeriodicBondGraph &Crystal::unit_cell_connectivity() const {
  if (m_unit_cell_connectivity_needs_update)
    update_unit_cell_connectivity();
  return m_bond_graph;
}

void Crystal::set_connectivity_criteria(bool guess) {
  m_guess_connectivity = guess;
}

int Crystal::normalize_hydrogen_bondlengths(
    const ankerl::unordered_dense::map<int, double>& custom_lengths) {
  
  int normalized_count = 0;
  
  // Get unit cell connectivity to find bonds
  const auto& bond_graph = unit_cell_connectivity();
  const auto& uc_atoms = unit_cell_atoms();
  
  // Work with asymmetric unit positions
  Mat3N cart_pos = to_cartesian(m_asymmetric_unit.positions);
  
  // Track which hydrogens we've already normalized
  ankerl::unordered_dense::set<int> normalized_h;
  
  // Iterate through all vertices and their neighbors in the bond graph
  const auto& adjacency_list = bond_graph.adjacency_list();
  const auto& vertices = bond_graph.vertices();
  
  for (const auto& [v1, neighbors] : adjacency_list) {
    // Get the first vertex's unit cell atom index
    auto v1_it = vertices.find(v1);
    if (v1_it == vertices.end()) continue;
    int uc_idx1 = v1_it->second.uc_idx;
    
    for (const auto& [v2, edge_desc] : neighbors) {
      // Get the second vertex's unit cell atom index
      auto v2_it = vertices.find(v2);
      if (v2_it == vertices.end()) continue;
      int uc_idx2 = v2_it->second.uc_idx;
      
      // Map back to asymmetric unit indices
      if (uc_idx1 >= uc_atoms.asym_idx.size() || uc_idx2 >= uc_atoms.asym_idx.size()) {
        continue;
      }
      
      int asym_idx1 = uc_atoms.asym_idx(uc_idx1);
      int asym_idx2 = uc_atoms.asym_idx(uc_idx2);
      
      // Skip if both are in different asymmetric units (periodic images)
      // We only want to normalize the asymmetric unit positions
      if (asym_idx1 < 0 || asym_idx2 < 0 || 
          asym_idx1 >= m_asymmetric_unit.atomic_numbers.size() ||
          asym_idx2 >= m_asymmetric_unit.atomic_numbers.size()) {
        continue;
      }
      
      int h_idx = -1;
      int heavy_idx = -1;
      
      // Check if one is hydrogen and the other is not
      if (m_asymmetric_unit.atomic_numbers(asym_idx1) == 1 && 
          m_asymmetric_unit.atomic_numbers(asym_idx2) != 1) {
        h_idx = asym_idx1;
        heavy_idx = asym_idx2;
      } else if (m_asymmetric_unit.atomic_numbers(asym_idx2) == 1 && 
                 m_asymmetric_unit.atomic_numbers(asym_idx1) != 1) {
        h_idx = asym_idx2;
        heavy_idx = asym_idx1;
      } else {
        continue; // Not an H-X bond
      }
      
      // Skip if we've already normalized this hydrogen
      if (normalized_h.contains(h_idx)) {
        continue;
      }
      
      int heavy_atom_z = m_asymmetric_unit.atomic_numbers(heavy_idx);
      
      // Get target bond length
      double target_length = -1.0;
      if (custom_lengths.contains(heavy_atom_z)) {
        target_length = custom_lengths.at(heavy_atom_z);
      } else {
        target_length = StandardBondLengths::get_hydrogen_bond_length(heavy_atom_z);
      }
      
      // Skip if no standard length available
      if (target_length < 0) {
        continue;
      }
      
      // Calculate normalized position
      Vec3 bond_vector = cart_pos.col(h_idx) - cart_pos.col(heavy_idx);
      double current_length = bond_vector.norm();
      
      // Only normalize if the difference is significant (> 0.001 Å)
      if (std::abs(current_length - target_length) > 0.001) {
        bond_vector = (target_length / current_length) * bond_vector;
        cart_pos.col(h_idx) = cart_pos.col(heavy_idx) + bond_vector;
        normalized_h.insert(h_idx);
        normalized_count++;
      }
    }
  }
  
  // Convert back to fractional coordinates
  m_asymmetric_unit.positions = to_fractional(cart_pos);
  
  // After changing positions, the entire bond graph is invalid - reset it completely
  m_bond_graph = {};
  m_bond_graph_vertices.clear();
  
  // Mark that ALL cached data needs complete rebuilding
  m_unit_cell_atoms_needs_update = true;
  m_unit_cell_molecules_needs_update = true;
  m_unit_cell_connectivity_needs_update = true;
  m_symmetry_unique_molecules_needs_update = true;
  
  return normalized_count;
}

void Crystal::update_unit_cell_connectivity() const {
  auto s = slab({-1, -1, -1}, {1, 1, 1});
  size_t n_uc = m_unit_cell_atoms.size();
  m_bond_graph_vertices.clear();

  for (size_t i = 0; i < n_uc; i++) {
    m_bond_graph_vertices.push_back(
        m_bond_graph.add_vertex(occ::core::graph::PeriodicVertex{i}));
  }

  if (!m_guess_connectivity) {
    m_unit_cell_connectivity_needs_update = false;
    return;
  }

  occ::Mat3N cart_uc_pos = s.cart_pos.block(0, 0, 3, n_uc);
  occ::Mat3N cart_neighbor_pos =
      s.cart_pos.block(0, n_uc, 3, s.cart_pos.cols() - n_uc);
  occ::core::KDTree<double> tree(cart_neighbor_pos.rows(), cart_neighbor_pos,
                                 occ::core::max_leaf);
  tree.index->buildIndex();
  auto covalent_radii = m_asymmetric_unit.covalent_radii();
  double max_cov = covalent_radii.maxCoeff();
  std::vector<std::pair<size_t, double>> idxs_dists;
  double bond_tolerance = occ::core::get_bond_tolerance();
  double max_dist =
      (max_cov * 2 + bond_tolerance) * (max_cov * 2 + bond_tolerance);
  occ::log::debug(
      "Automatic bond detection via covalent radius + tolerance ({})",
      bond_tolerance);
  nanoflann::RadiusResultSet results(max_dist, idxs_dists);

  size_t num_connections = 0;
  auto add_edge = [&](double d, size_t uc_l, size_t uc_r, size_t asym_l,
                      size_t asym_r, const occ::Vec3 &pos) {
    int h = static_cast<int>(floor(pos(0) + 1e-8));
    int k = static_cast<int>(floor(pos(1) + 1e-8));
    int l = static_cast<int>(floor(pos(2) + 1e-8));
    occ::core::graph::PeriodicEdge left_right{sqrt(d), uc_l, uc_r, asym_l,
                                              asym_r,  h,    k,    l};
    m_bond_graph.add_edge(m_bond_graph_vertices[uc_l],
                          m_bond_graph_vertices[uc_r], left_right);
    occ::core::graph::PeriodicEdge right_left{sqrt(d), uc_r, uc_l, asym_r,
                                              asym_l,  -h,   -k,   -l};
    m_bond_graph.add_edge(m_bond_graph_vertices[uc_r],
                          m_bond_graph_vertices[uc_l], right_left);
    num_connections++;
  };

  const auto &numbers = m_asymmetric_unit.atomic_numbers;
  for (size_t uc_idx_l = 0; uc_idx_l < n_uc; uc_idx_l++) {
    size_t asym_idx_l = m_unit_cell_atoms.asym_idx(uc_idx_l);
    if (!occ::core::forms_bonds(numbers(asym_idx_l)))
      continue;
    double cov_a = covalent_radii(asym_idx_l);
    for (size_t uc_idx_r = uc_idx_l + 1; uc_idx_r < n_uc; uc_idx_r++) {
      size_t asym_idx_r = m_unit_cell_atoms.asym_idx(uc_idx_r);
      if (!occ::core::forms_bonds(numbers(asym_idx_r)))
        continue;
      double cov_b = covalent_radii(asym_idx_r);
      double d =
          (cart_uc_pos.col(uc_idx_l) - cart_uc_pos.col(uc_idx_r)).squaredNorm();
      double threshold =
          (cov_a + cov_b + bond_tolerance) * (cov_a + cov_b + bond_tolerance);
      if (d < threshold) {
        add_edge(d, uc_idx_l, uc_idx_r, asym_idx_l, asym_idx_r,
                 m_unit_cell_atoms.frac_pos.col(uc_idx_r));
      }
    }
    double *q = cart_uc_pos.col(uc_idx_l).data();
    tree.index->findNeighbors(results, q, nanoflann::SearchParams());
    for (const auto &r : idxs_dists) {
      size_t idx;
      double d;
      std::tie(idx, d) = r;
      if (idx == uc_idx_l)
        continue;
      size_t uc_idx_r = idx % n_uc;
      if (uc_idx_r < uc_idx_l)
        continue;
      size_t asym_idx_r = m_unit_cell_atoms.asym_idx(uc_idx_r);
      if (!occ::core::forms_bonds(numbers(asym_idx_r)))
        continue;
      double cov_b = covalent_radii(asym_idx_r);
      if (d < ((cov_a + cov_b + bond_tolerance) *
               (cov_a + cov_b + bond_tolerance))) {
        auto pos = s.frac_pos.col(idx + n_uc);
        add_edge(d, uc_idx_l, uc_idx_r, asym_idx_l, asym_idx_r, pos);
      }
    }
    results.clear();
  }
  m_unit_cell_connectivity_needs_update = false;
}

const std::vector<occ::core::Molecule> &Crystal::unit_cell_molecules() const {
  if (m_unit_cell_molecules_needs_update) {
    update_unit_cell_molecules();
    update_symmetry_unique_molecules();
  }
  return m_unit_cell_molecules;
}

void Crystal::update_unit_cell_molecules() const {
  using vertex_desc =
      typename occ::core::graph::PeriodicBondGraph::VertexDescriptor;
  using edge_desc =
      typename occ::core::graph::PeriodicBondGraph::EdgeDescriptor;
  m_unit_cell_molecules.clear();
  auto g = unit_cell_connectivity();
  const auto &edges = g.edges();
  auto atoms = unit_cell_atoms();
  std::vector<HKL> shifts_vec(atoms.size());
  std::vector<std::vector<int>> groups;

  size_t uc_mol_idx{0};
  // reuse these
  IVec molecule_index(atoms.size());
  std::vector<std::vector<int>> atom_indices;
  std::vector<std::vector<std::pair<size_t, size_t>>> mol_bonds;
  IMat3N shifts = IMat3N::Zero(3, atoms.size());
  ankerl::unordered_dense::set<vertex_desc> visited;
  auto visitor = [&](const vertex_desc &v, const vertex_desc &prev,
                     const edge_desc &e) {
    auto &idxs = atom_indices[uc_mol_idx];
    visited.insert(v);
    molecule_index(v) = uc_mol_idx;
    idxs.push_back(v);
    if (v != prev) {
      const auto &edge = edges.at(e);
      IVec3 uc_shift(edge.h, edge.k, edge.l);
      shifts.col(v) = shifts.col(prev) + uc_shift;
      mol_bonds[uc_mol_idx].push_back({prev, v});
    }
  };

  for (const auto &v : g.vertices()) {
    atom_indices.push_back({});
    mol_bonds.push_back({});
    if (visited.contains(v.first))
      continue;
    g.breadth_first_traversal_with_edge(v.first, visitor);
    uc_mol_idx++;
  }

  Mat3N cart_pos = to_cartesian(atoms.frac_pos + shifts.cast<double>());
  auto clean_small_values = [](const Vec3 &v, double epsilon = 1e-14) {
    return v.unaryExpr(
        [epsilon](double x) { return (std::abs(x) < epsilon) ? 0.0 : x; });
  };

  for (size_t i = 0; i < uc_mol_idx; i++) {
    auto idx = atom_indices[i];

    // sort by asymmetric atom index, then symop,
    // but retain ordering otherwise
    // if they have the same asym atom and symop using stable sort
    std::stable_sort(idx.begin(), idx.end(), [&atoms](int a, int b) {
      if (atoms.asym_idx(a) == atoms.asym_idx(b)) {
        return atoms.symop(a) < atoms.symop(b);
      }
      return atoms.asym_idx(a) < atoms.asym_idx(b);
    });

    IMat3N shift_hkl = shifts(Eigen::all, idx);

    occ::core::Molecule m(atoms.atomic_numbers(idx), cart_pos({0, 1, 2}, idx));

    if (m_enforce_gamma_point) {
      Vec3 frac_centroid = clean_small_values(to_fractional(m.centroid()));
      IVec3 centroid_shift;
      centroid_shift[0] = -std::floor(frac_centroid[0]);
      centroid_shift[1] = -std::floor(frac_centroid[1]);
      centroid_shift[2] = -std::floor(frac_centroid[2]);

      if (centroid_shift.squaredNorm() > 0) {
        occ::log::debug("Frac centroid before shift to gamma point: [{:.5f}, "
                        "{:.5f}, {:.5f}], shift = ({}, {}, {})",
                        frac_centroid.x(), frac_centroid.y(), frac_centroid.z(),
                        centroid_shift(0), centroid_shift(1),
                        centroid_shift(2));

        // Apply shift to atomic positions
        Mat3N shifted_cart_pos = cart_pos({0, 1, 2}, idx);
        Vec3 centroid_shift_cart = to_cartesian(centroid_shift.cast<double>());
        shifted_cart_pos.colwise() += centroid_shift_cart;
        m = occ::core::Molecule(atoms.atomic_numbers(idx), shifted_cart_pos);

        // Update unit cell shifts
        shift_hkl.colwise() += centroid_shift;

        Vec3 tmp = clean_small_values(to_fractional(m.centroid()));
        occ::log::debug("Frac centroid after shift to gamma point : [{:.5f}, "
                        "{:.5f}, {:.5f}]",
                        tmp.x(), tmp.y(), tmp.z());
      }
    }

    m.set_unit_cell_idx(Eigen::Map<const IVec>(idx.data(), idx.size()));
    m.set_unit_cell_shift(shift_hkl);
    m.set_asymmetric_unit_idx(atoms.asym_idx(idx));
    m.set_asymmetric_unit_symop(atoms.symop(idx));
    m.set_unit_cell_molecule_idx(i);
    m_unit_cell_molecules.push_back(m);
    // TODO set bonding information
  }

  m_unit_cell_molecules_needs_update = false;
}

const std::vector<occ::core::Molecule> &
Crystal::symmetry_unique_molecules() const {
  if (m_symmetry_unique_molecules_needs_update)
    update_symmetry_unique_molecules();
  return m_symmetry_unique_molecules;
}

void Crystal::update_symmetry_unique_molecules() const {
  const auto &uc_molecules = unit_cell_molecules();
  auto asym_atoms_found = std::vector<bool>(m_asymmetric_unit.size());
  m_symmetry_unique_molecules.clear();

  // sort by proportion of identity symop
  std::vector<size_t> indexes(uc_molecules.size());
  std::iota(indexes.begin(), indexes.end(), 0);
  auto sort_func = [&uc_molecules](size_t a, size_t b) {
    const auto &symops_a = uc_molecules[a].asymmetric_unit_symop();
    size_t n_a = symops_a.rows();
    const auto &symops_b = uc_molecules[b].asymmetric_unit_symop();
    size_t n_b = symops_b.rows();
    double pct_a =
        std::count(symops_a.data(), symops_a.data() + n_a, 16484) * 1.0 / n_a;
    double pct_b =
        std::count(symops_b.data(), symops_b.data() + n_b, 16484) * 1.0 / n_b;
    return pct_a > pct_b;
  };
  std::stable_sort(indexes.begin(), indexes.end(), sort_func);

  int num_found = 0;

  for (const auto &idx : indexes) {
    const auto &mol = uc_molecules[idx];
    const auto &asym_atoms_in_group = mol.asymmetric_unit_idx();
    bool all_found = true;
    for (size_t i = 0; i < asym_atoms_in_group.rows(); i++) {
      if (!asym_atoms_found[asym_atoms_in_group(i)]) {
        all_found = false;
        break;
      }
    }
    if (all_found)
      continue;
    else {
      for (size_t i = 0; i < asym_atoms_in_group.rows(); i++)
        asym_atoms_found[asym_atoms_in_group(i)] = true;
    }
    m_symmetry_unique_molecules.push_back(mol);
    m_symmetry_unique_molecules[num_found].set_asymmetric_molecule_idx(
        num_found);
    num_found++;
    if (std::all_of(asym_atoms_found.begin(), asym_atoms_found.end(),
                    [](bool v) { return v; }))
      break;
  }

  // now populate unit_cell_molecules
  for (auto &uc_mol : m_unit_cell_molecules) {
    if (uc_mol.asymmetric_molecule_idx() >= 0)
      continue;
    const auto uc_mol_asym = uc_mol.asymmetric_unit_idx();
    const auto uc_mol_size = uc_mol.size();
    Vec3 uc_center = to_fractional(uc_mol.centroid());
    auto uc_symop = SymmetryOperation(uc_mol.asymmetric_unit_symop()(0));
    for (const auto &asym_mol : m_symmetry_unique_molecules) {
      Vec3 asym_center = to_fractional(asym_mol.centroid());
      const auto asym_mol_size = asym_mol.size();
      if (asym_mol_size != uc_mol_size)
        continue;
      const auto asym_mol_asym = asym_mol.asymmetric_unit_idx();
      if ((uc_mol_asym.array() == asym_mol_asym.array()).all()) {
        uc_mol.set_asymmetric_molecule_idx(asym_mol.asymmetric_molecule_idx());
        Vec3 diff = uc_center - uc_symop.apply(asym_center);
        uc_mol.set_cell_shift(
            compute_cell_shift(uc_center, asym_center, uc_symop), false);
        break;
      }
    }
  }

  occ::core::label_molecules_by_chemical_formula(m_symmetry_unique_molecules);
  for (auto &mol : m_unit_cell_molecules) {
    int idx = mol.asymmetric_molecule_idx();
    if (idx >= 0 && idx < static_cast<int>(m_symmetry_unique_molecules.size())) {
      mol.set_name(m_symmetry_unique_molecules[idx].name());
    } else {
      occ::log::warn("Unit-cell molecule {} has no valid symmetry mapping; assigning fallback name",
                     mol.unit_cell_molecule_idx());
      mol.set_name("UNMAPPED");
    }
  }
  m_symmetry_unique_molecules_needs_update = false;

  // Ensure all UC molecules can be mapped to symmetry unique molecules
  ensure_uc_asym_molecule_mapping();
}

void Crystal::ensure_uc_asym_molecule_mapping() const {
  const auto &uc_molecules = unit_cell_molecules();
  const auto &asym_molecules = m_symmetry_unique_molecules;
  const auto &symops = symmetry_operations();

  // Check each UC molecule can be mapped to an asymmetric molecule
  for (size_t uc_idx = 0; uc_idx < uc_molecules.size(); uc_idx++) {
    const auto &uc_mol = m_unit_cell_molecules[uc_idx];
    int asym_mol_idx = uc_mol.asymmetric_molecule_idx();

    if (asym_mol_idx < 0 || asym_mol_idx >= asym_molecules.size()) {
      occ::log::warn("UC molecule {} has invalid asymmetric molecule index {}",
                     uc_idx, asym_mol_idx);
      continue;
    }

    const auto &asym_mol = asym_molecules[asym_mol_idx];

    // Try each symmetry operation to map asym -> uc
    bool found_mapping = false;
    for (const auto &symop : symops) {
      // Calculate transformation matrix
      Mat3 rotation =
          m_unit_cell.direct() * symop.rotation() * m_unit_cell.inverse();

      // Try transformation with grouped permutations
      auto result = occ::core::try_transformation_with_grouped_permutations(
          uc_mol.asymmetric_unit_idx(), uc_mol.positions(),
          asym_mol.asymmetric_unit_idx(), asym_mol.positions(), rotation);

      if (result.success) {
        // Check if we need to reorder the UC molecule
        bool needs_reordering = false;
        for (size_t i = 0; i < result.permutation.size(); i++) {
          if (result.permutation[i] != static_cast<int>(i)) {
            needs_reordering = true;
            break;
          }
        }

        if (needs_reordering) {
          occ::log::debug(
              "UC molecule {} requires permutation for symmetry mapping",
              uc_idx);
          occ::log::debug("Permutation: {}",
                          occ::util::join(result.permutation, ", "));

          // Apply the permutation to reorder the UC molecule
          m_unit_cell_molecules[uc_idx] = uc_mol.permute(result.permutation);
          occ::log::debug(
              "Applied permutation to UC molecule {}: RMSD = {:.6e}", uc_idx,
              result.rmsd);
        }

        // Store the crystallographic transformation: uc_pos = R * asym_pos + t
        const auto &current_uc_mol = m_unit_cell_molecules[uc_idx];
        Vec3 translation =
            current_uc_mol.centroid() - rotation * asym_mol.centroid();
        m_unit_cell_molecules[uc_idx].set_asymmetric_unit_transformation(
            rotation, translation);

        found_mapping = true;
        break;
      }
    }

    if (!found_mapping) {
      occ::log::warn("UC molecule {} (asym mol {}) could not be mapped to its "
                     "asymmetric counterpart with any symmetry operation. "
                     "This may indicate an issue with the crystal structure.",
                     uc_idx, asym_mol_idx);
    }
  }
}

CrystalDimers Crystal::symmetry_unique_dimers(double radius) const {
  using occ::core::Dimer;
  CrystalDimers result;
  result.radius = radius;
  auto &dimers = result.unique_dimers;
  auto &mol_nbs = result.molecule_neighbors;

  HKL upper = HKL::minimum();
  HKL lower = HKL::maximum();
  occ::Vec3 frac_radius = radius * 2 / m_unit_cell.lengths().array();

  for (size_t i = 0; i < m_asymmetric_unit.size(); i++) {
    const auto &pos = m_asymmetric_unit.positions.col(i);
    upper.h =
        std::max(upper.h, static_cast<int>(ceil(pos(0) + frac_radius(0))) + 1);
    upper.k =
        std::max(upper.k, static_cast<int>(ceil(pos(1) + frac_radius(1))) + 1);
    upper.l =
        std::max(upper.l, static_cast<int>(ceil(pos(2) + frac_radius(2))) + 1);

    lower.h =
        std::min(lower.h, static_cast<int>(floor(pos(0) - frac_radius(0))) - 1);
    lower.k =
        std::min(lower.k, static_cast<int>(floor(pos(1) - frac_radius(1))) - 1);
    lower.l =
        std::min(lower.l, static_cast<int>(floor(pos(2) - frac_radius(2))) - 1);
  }

  const auto &uc_mols = unit_cell_molecules();
  const auto &asym_mols = symmetry_unique_molecules();
  mol_nbs.resize(asym_mols.size());

  for (int h = lower.h; h <= upper.h; h++) {
    for (int k = lower.k; k <= upper.k; k++) {
      for (int l = lower.l; l <= upper.l; l++) {
        occ::Vec3 cart_shift = to_cartesian(occ::Vec3{static_cast<double>(h),
                                                      static_cast<double>(k),
                                                      static_cast<double>(l)});
        for (const auto &asym_mol : asym_mols) {
          int asym_idx_a = asym_mol.asymmetric_molecule_idx();
          for (const auto &uc_mol : uc_mols) {
            auto mol_translated = uc_mol.translated(cart_shift);
            mol_translated.set_cell_shift(IVec3{h, k, l} + uc_mol.cell_shift());
            double distance =
                std::get<2>(asym_mol.nearest_atom(mol_translated));
            if ((distance < radius) && (distance > 1e-1)) {
              Dimer d(asym_mol, mol_translated);
              mol_nbs[asym_idx_a].push_back({d, -1});
              if (std::any_of(dimers.begin(), dimers.end(),
                              [&d](const Dimer &d2) { return d == d2; }))
                continue;
              dimers.push_back(d);
            }
          }
        }
      }
    }
  }

  auto dimer_sort_func = [](const Dimer &a, const Dimer &b) {
    return a.nearest_distance() < b.nearest_distance();
  };

  auto sort_func = [](const CrystalDimers::SymmetryRelatedDimer &a,
                      const CrystalDimers::SymmetryRelatedDimer &b) {
    return a.dimer.nearest_distance() < b.dimer.nearest_distance();
  };

  std::stable_sort(dimers.begin(), dimers.end(), dimer_sort_func);

  // Label the unique dimers after sorting
  auto labeller = SymmetryDimerLabeller(*this);
  for (auto &dimer : dimers) {
    dimer.set_name(labeller(dimer));
  }

  for (auto &vec : mol_nbs) {
    std::stable_sort(vec.begin(), vec.end(), sort_func);
    for (auto &d : vec) {
      size_t idx = std::distance(
          dimers.begin(), std::find(dimers.begin(), dimers.end(), d.dimer));
      d.unique_index = idx;
      d.dimer.set_name(labeller(d.dimer));
    }
  }
  return result;
}

CrystalDimers Crystal::unit_cell_dimers(double radius) const {
  using occ::core::Dimer;
  CrystalDimers result;
  result.radius = radius;
  auto &dimers = result.unique_dimers;
  auto &mol_nbs = result.molecule_neighbors;

  HKL upper = HKL::minimum();
  HKL lower = HKL::maximum();
  occ::Vec3 frac_radius = radius * 2 / m_unit_cell.lengths().array();

  const auto &uc_mols = unit_cell_molecules();

  for (const auto &mol : uc_mols) {
    Mat3N pos_frac = to_fractional(mol.positions());
    for (size_t i = 0; i < pos_frac.cols(); i++) {
      const auto &pos = pos_frac.col(i);
      upper.h = std::max(upper.h,
                         static_cast<int>(ceil(pos(0) + frac_radius(0))) + 1);
      upper.k = std::max(upper.k,
                         static_cast<int>(ceil(pos(1) + frac_radius(1))) + 1);
      upper.l = std::max(upper.l,
                         static_cast<int>(ceil(pos(2) + frac_radius(2))) + 1);

      lower.h = std::min(lower.h,
                         static_cast<int>(floor(pos(0) - frac_radius(0))) - 1);
      lower.k = std::min(lower.k,
                         static_cast<int>(floor(pos(1) - frac_radius(1))) - 1);
      lower.l = std::min(lower.l,
                         static_cast<int>(floor(pos(2) - frac_radius(2))) - 1);
    }
  }

  mol_nbs.resize(uc_mols.size());

  for (int h = lower.h; h <= upper.h; h++) {
    for (int k = lower.k; k <= upper.k; k++) {
      for (int l = lower.l; l <= upper.l; l++) {
        occ::Vec3 cart_shift = to_cartesian(occ::Vec3{static_cast<double>(h),
                                                      static_cast<double>(k),
                                                      static_cast<double>(l)});
        int uc_idx_a = 0;
        for (const auto &uc_mol1 : uc_mols) {
          for (const auto &uc_mol2 : uc_mols) {
            auto mol_translated = uc_mol2.translated(cart_shift);
            mol_translated.set_cell_shift(IVec3{h, k, l} +
                                          uc_mol2.cell_shift());
            double distance = std::get<2>(uc_mol1.nearest_atom(mol_translated));
            if ((distance < radius) && (distance > 1e-1)) {
              Dimer d(uc_mol1, mol_translated);
              mol_nbs[uc_idx_a].push_back({d, -1});
              if (std::any_of(dimers.begin(), dimers.end(),
                              [&d](const Dimer &d2) { return d == d2; }))
                continue;
              dimers.push_back(d);
            }
          }
          uc_idx_a++;
        }
      }
    }
  }

  auto dimer_sort_func = [](const Dimer &a, const Dimer &b) {
    return a.nearest_distance() < b.nearest_distance();
  };

  auto sort_func = [](const CrystalDimers::SymmetryRelatedDimer &a,
                      const CrystalDimers::SymmetryRelatedDimer &b) {
    return a.dimer.nearest_distance() < b.dimer.nearest_distance();
  };

  std::stable_sort(dimers.begin(), dimers.end(), dimer_sort_func);

  auto labeller = SymmetryDimerLabeller(*this);
  for (auto &dimer : dimers) {
    dimer.set_name(labeller(dimer));
  }

  for (auto &vec : mol_nbs) {
    std::stable_sort(vec.begin(), vec.end(), sort_func);
    for (auto &d : vec) {
      size_t idx = std::distance(
          dimers.begin(), std::find(dimers.begin(), dimers.end(), d.dimer));
      d.unique_index = idx;
      d.dimer.set_name(labeller(d.dimer));
    }
  }
  return result;
}

Crystal Crystal::create_primitive_supercell(const Crystal &c, HKL hkl) {
  if (hkl.h < 1 || hkl.k < 1 || hkl.l < 1)
    throw std::invalid_argument(
        fmt::format("A supercell needs at least one cell along each axis, got "
                    "({}, {}, {})",
                    hkl.h, hkl.k, hkl.l));

  const auto &uc = c.unit_cell();
  auto supercell = UnitCell(uc.a() * hkl.h, uc.b() * hkl.k, uc.c() * hkl.l,
                            uc.alpha(), uc.beta(), uc.gamma());
  const auto &uc_mols = c.unit_cell_molecules();
  const size_t natoms =
      std::accumulate(
          uc_mols.begin(), uc_mols.end(), size_t{0},
          [](size_t a, const auto &mol) { return a + mol.size(); }) *
      hkl.h * hkl.k * hkl.l;
  Mat3N positions(3, natoms);
  IVec numbers(natoms);
  // Fractional coordinates are relative to whichever cell they are quoted in,
  // so shifting a molecule by whole cells of the original lattice is only half
  // the job: the result has to be divided down into the supercell's own
  // fractional coordinates, or every image lands back on the first cell.
  const Array multiples = Vec3(hkl.h, hkl.k, hkl.l).array().cast<double>();
  size_t offset{0};
  for (int h = 0; h < hkl.h; h++) {
    for (int k = 0; k < hkl.k; k++) {
      for (int l = 0; l < hkl.l; l++) {
        const Vec3 t(h, k, l);
        for (const auto &uc_mol : uc_mols) {
          const size_t n = uc_mol.size();
          positions.block(0, offset, 3, n) =
              ((c.to_fractional(uc_mol.positions()).colwise() + t)
                   .array()
                   .colwise() /
               multiples)
                  .matrix();
          numbers.block(offset, 0, n, 1) = uc_mol.atomic_numbers();
          offset += n;
        }
      }
    }
  }
  return Crystal(AsymmetricUnit(positions, numbers), SpaceGroup(1), supercell);
}

std::string
Crystal::dimer_symmetry_string(const occ::core::Dimer &dimer) const {
  const auto &a = dimer.a();
  const auto &b = dimer.b();
  if (a.asymmetric_molecule_idx() != b.asymmetric_molecule_idx())
    return "-";

  int sa_int = a.asymmetric_unit_symop()(0);
  int sb_int = b.asymmetric_unit_symop()(0);

  SymmetryOperation symop_a(sa_int);
  SymmetryOperation symop_b(sb_int);

  auto symop_ab = symop_b * symop_a.inverted();
  occ::Vec3 c_a = symop_ab(to_fractional(a.positions())).rowwise().mean();
  occ::Vec3 v_ab = to_fractional(b.centroid()) - c_a;

  symop_ab = symop_ab.translated(v_ab);
  return symop_ab.to_string();
}

double Crystal::volume() const { return m_unit_cell.volume(); }

double Crystal::density() const {
  const auto &uc_atoms = unit_cell_atoms();
  double total_mass = occ::core::total_atomic_mass(uc_atoms.atomic_numbers);
  double volume_angstrom3 = volume();

  // Convert from amu/Angstrom^3 to g/cm^3
  // Use constants from units header
  constexpr double amu_to_g = occ::units::AMU_TO_KG * 1000.0;  // kg to g
  constexpr double angstrom3_to_cm3 = 1e-24;  // 1 Angstrom^3 = 1e-24 cm^3

  return (total_mass * amu_to_g) / (volume_angstrom3 * angstrom3_to_cm3);
}

SiteMappingTable Crystal::atom_site_mapping_table() const {
  return SiteMappingTable::build_atom_table(*this);
}

SiteMappingTable Crystal::molecule_site_mapping_table() const {
  return SiteMappingTable::build_molecule_table(*this);
}

} // namespace occ::crystal
