#pragma once
#include <occ/core/linear_algebra.h>
#include <vector>

namespace occ::core {

/// Minimum-cost assignment of rows to columns by shortest augmenting paths
/// (Jonker and Volgenant), O(n^2 m) for n <= m rows; a rectangular `cost` is
/// fine either way. Costs must be finite: use a large sentinel for forbidden
/// pairs. Fills `assignment` (one per row) with each row's column, or -1 for a
/// row left over when there are more rows than columns. Returns the total
/// cost.
double min_cost_assignment(const Mat &cost, std::vector<int> &assignment);

} // namespace occ::core
