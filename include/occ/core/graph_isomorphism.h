#pragma once
#include <cstddef>
#include <utility>
#include <vector>

namespace occ::core {

/// A simple undirected graph with integer vertex labels (e.g. atomic numbers
/// and bonds).
struct LabelledGraph {
  std::vector<int> labels;
  std::vector<std::vector<int>> neighbours;

  static LabelledGraph
  from_edges(const std::vector<int> &labels,
             const std::vector<std::pair<size_t, size_t>> &edges);

  /// The subgraph induced by `keep` (vertex indices into this graph), its
  /// vertices renumbered in the order given.
  LabelledGraph induced_subgraph(const std::vector<int> &keep) const;

  size_t size() const { return labels.size(); }
};

/// Every label- and adjacency-preserving bijection from `a` onto `b`:
/// mapping[i] is the vertex of `b` playing vertex i of `a`. Stops after
/// `max_mappings` (0: all of them). Empty when the graphs are not isomorphic.
///
/// Candidates are pruned by Weisfeiler-Lehman colour refinement, then
/// extended by backtracking along a breadth-first order of `a`.
std::vector<std::vector<int>> graph_isomorphisms(const LabelledGraph &a,
                                                 const LabelledGraph &b,
                                                 size_t max_mappings = 0);

} // namespace occ::core
