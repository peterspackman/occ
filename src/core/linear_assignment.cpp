#include <limits>
#include <occ/core/linear_assignment.h>

namespace occ::core {

double min_cost_assignment(const Mat &cost, std::vector<int> &assignment) {
  const int n_rows = static_cast<int>(cost.rows());
  const int n_cols = static_cast<int>(cost.cols());
  assignment.assign(n_rows, -1);
  if (n_rows == 0 || n_cols == 0)
    return 0.0;

  if (n_rows > n_cols) {
    std::vector<int> col_to_row;
    const double total = min_cost_assignment(cost.transpose(), col_to_row);
    for (int j = 0; j < n_cols; j++)
      if (col_to_row[j] >= 0)
        assignment[col_to_row[j]] = j;
    return total;
  }

  // Potentials u (rows) and v (columns); p[j] is the row on column j, 1-based
  // with column 0 the virtual start of each augmenting path.
  constexpr double inf = std::numeric_limits<double>::max();
  const int n = n_rows, m = n_cols;
  // reused between calls: packing comparisons make millions of small ones
  thread_local std::vector<double> u, v, minv;
  thread_local std::vector<int> p, way;
  thread_local std::vector<char> used;
  u.assign(n + 1, 0.0);
  v.assign(m + 1, 0.0);
  minv.resize(m + 1);
  p.assign(m + 1, 0);
  way.assign(m + 1, 0);
  used.resize(m + 1);
  for (int i = 1; i <= n; i++) {
    p[0] = i;
    int j0 = 0;
    std::fill(minv.begin(), minv.end(), inf);
    std::fill(used.begin(), used.end(), 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = inf;
      int j1 = 0;
      for (int j = 1; j <= m; j++) {
        if (used[j])
          continue;
        const double reduced = cost(i0 - 1, j - 1) - u[i0] - v[j];
        if (reduced < minv[j]) {
          minv[j] = reduced;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  double total = 0.0;
  for (int j = 1; j <= m; j++) {
    if (p[j] == 0)
      continue;
    total += cost(p[j] - 1, j - 1);
    assignment[p[j] - 1] = j - 1;
  }
  return total;
}

} // namespace occ::core
