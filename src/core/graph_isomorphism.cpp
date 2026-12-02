#include <algorithm>
#include <map>
#include <occ/core/graph_isomorphism.h>
#include <queue>

namespace occ::core {

LabelledGraph
LabelledGraph::from_edges(const std::vector<int> &labels,
                          const std::vector<std::pair<size_t, size_t>> &edges) {
  LabelledGraph g;
  g.labels = labels;
  g.neighbours.resize(labels.size());
  for (const auto &[i, j] : edges) {
    if (i == j || i >= labels.size() || j >= labels.size())
      continue;
    g.neighbours[i].push_back(static_cast<int>(j));
    g.neighbours[j].push_back(static_cast<int>(i));
  }
  for (auto &n : g.neighbours) {
    std::sort(n.begin(), n.end());
    n.erase(std::unique(n.begin(), n.end()), n.end());
  }
  return g;
}

LabelledGraph
LabelledGraph::induced_subgraph(const std::vector<int> &keep) const {
  std::vector<int> index(size(), -1);
  for (size_t k = 0; k < keep.size(); k++)
    index[keep[k]] = static_cast<int>(k);
  LabelledGraph g;
  g.labels.reserve(keep.size());
  g.neighbours.resize(keep.size());
  for (size_t k = 0; k < keep.size(); k++) {
    g.labels.push_back(labels[keep[k]]);
    for (int n : neighbours[keep[k]])
      if (index[n] >= 0)
        g.neighbours[k].push_back(index[n]);
    std::sort(g.neighbours[k].begin(), g.neighbours[k].end());
  }
  return g;
}

namespace {

// Weisfeiler-Lehman colours of both graphs, refined together so a colour means
// the same in each.
std::pair<std::vector<int>, std::vector<int>>
refined_colours(const LabelledGraph &a, const LabelledGraph &b) {
  std::vector<int> ca(a.labels), cb(b.labels);
  size_t classes = 0;
  for (size_t round = 0; round <= a.size(); round++) {
    std::map<std::vector<int>, int> palette;
    auto signature = [](const LabelledGraph &g, const std::vector<int> &c,
                        size_t v) {
      std::vector<int> s{c[v]};
      for (int n : g.neighbours[v])
        s.push_back(c[n]);
      std::sort(s.begin() + 1, s.end());
      return s;
    };
    std::vector<std::vector<int>> sa(a.size()), sb(b.size());
    for (size_t v = 0; v < a.size(); v++)
      palette.emplace(sa[v] = signature(a, ca, v), 0);
    for (size_t v = 0; v < b.size(); v++)
      palette.emplace(sb[v] = signature(b, cb, v), 0);
    int next = 0;
    for (auto &[_, colour] : palette)
      colour = next++;
    for (size_t v = 0; v < a.size(); v++)
      ca[v] = palette[sa[v]];
    for (size_t v = 0; v < b.size(); v++)
      cb[v] = palette[sb[v]];
    if (palette.size() == classes)
      break;
    classes = palette.size();
  }
  return {ca, cb};
}

bool adjacent(const LabelledGraph &g, int u, int v) {
  return std::binary_search(g.neighbours[u].begin(), g.neighbours[u].end(), v);
}

} // namespace

std::vector<std::vector<int>> graph_isomorphisms(const LabelledGraph &a,
                                                 const LabelledGraph &b,
                                                 size_t max_mappings) {
  std::vector<std::vector<int>> result;
  const size_t n = a.size();
  if (n != b.size())
    return result;
  if (n == 0) {
    result.emplace_back();
    return result;
  }
  const auto [ca, cb] = refined_colours(a, b);
  {
    auto sa = ca, sb = cb;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    if (sa != sb)
      return result;
  }

  // Breadth-first order over a, each component started from its rarest
  // colour, so every vertex after the first of a component has a mapped
  // neighbour to constrain it.
  std::vector<int> count(*std::max_element(ca.begin(), ca.end()) + 1, 0);
  for (int c : ca)
    count[c]++;
  std::vector<int> order;
  std::vector<char> seen(n, 0);
  while (order.size() < n) {
    int start = -1;
    for (size_t v = 0; v < n; v++)
      if (!seen[v] && (start < 0 || count[ca[v]] < count[ca[start]]))
        start = static_cast<int>(v);
    std::queue<int> queue;
    queue.push(start);
    seen[start] = 1;
    while (!queue.empty()) {
      const int v = queue.front();
      queue.pop();
      order.push_back(v);
      for (int w : a.neighbours[v])
        if (!seen[w]) {
          seen[w] = 1;
          queue.push(w);
        }
    }
  }

  std::vector<int> mapping(n, -1);
  std::vector<char> used(n, 0);
  auto consistent = [&](int v, int w) {
    if (cb[w] != ca[v] || used[w])
      return false;
    for (size_t k = 0; k < n; k++) {
      const int u = static_cast<int>(k);
      if (mapping[u] < 0)
        continue;
      if (adjacent(a, v, u) != adjacent(b, w, mapping[u]))
        return false;
    }
    return true;
  };
  auto extend = [&](auto &&self, size_t depth) -> bool {
    if (depth == n) {
      result.push_back(mapping);
      return max_mappings > 0 && result.size() >= max_mappings;
    }
    const int v = order[depth];
    // Candidates next to the image of an already mapped neighbour, when
    // there is one; otherwise every vertex of the right colour.
    int anchor = -1;
    for (int u : a.neighbours[v])
      if (mapping[u] >= 0) {
        anchor = mapping[u];
        break;
      }
    std::vector<int> candidates;
    if (anchor >= 0)
      candidates = b.neighbours[anchor];
    else
      for (size_t w = 0; w < n; w++)
        candidates.push_back(static_cast<int>(w));
    for (int w : candidates) {
      if (!consistent(v, w))
        continue;
      mapping[v] = w;
      used[w] = 1;
      const bool stop = self(self, depth + 1);
      mapping[v] = -1;
      used[w] = 0;
      if (stop)
        return true;
    }
    return false;
  };
  extend(extend, 0);
  return result;
}

} // namespace occ::core
