#pragma once
#include <algorithm>
#include <occ/core/element.h>
#include <occ/core/graph.h>
#include <vector>

namespace occ::core {
inline double covalent_bond_tolerance = 0.4;
inline void set_bond_tolerance(float t) { covalent_bond_tolerance = t; }
inline double get_bond_tolerance() { return covalent_bond_tolerance; }

// Atomic numbers excluded from automatic bond detection (e.g. Ca so that
// calcite splits into Ca2+ and CO3^2- rather than one framework).
inline std::vector<int> elements_without_bonds{};
inline bool forms_bonds(int atomic_number) {
  return std::find(elements_without_bonds.begin(), elements_without_bonds.end(),
                   atomic_number) == elements_without_bonds.end();
}

/// occ's automatic bond criterion: closer than the sum of the covalent radii
/// plus covalent_bond_tolerance, between elements that form bonds.
inline bool covalently_bonded(int atomic_number_a, int atomic_number_b,
                              double distance) {
  if (!forms_bonds(atomic_number_a) || !forms_bonds(atomic_number_b))
    return false;
  return distance < Element(atomic_number_a).covalent_radius() +
                        Element(atomic_number_b).covalent_radius() +
                        covalent_bond_tolerance;
}

} // namespace occ::core

namespace occ::core::graph {

/**
 * Class representing and holding data for a graph edge in 3D periodic boundary
 * conditions.
 */
struct PeriodicEdge {
  double dist{0.0};
  size_t source{0}, target{0};
  size_t source_asym_idx{0}, target_asym_idx{0};
  int h{0}, k{0}, l{0};
};

/**
 * Class representing and holding data for a graph vertex in 3D periodic
 * boundary conditions.
 */
struct PeriodicVertex {
  size_t uc_idx{0};
};

using PeriodicBondGraph = Graph<PeriodicVertex, PeriodicEdge>;
} // namespace occ::core::graph
