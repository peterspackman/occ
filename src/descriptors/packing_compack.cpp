#include "packing_methods.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <occ/core/bondgraph.h>
#include <occ/core/element.h>
#include <occ/core/graph_isomorphism.h>
#include <occ/core/log.h>
#include <occ/descriptors/packing_rigid_body.h>
#include <set>
#include <stdexcept>

// The `Compack` packing comparison, as published (Chisholm and Motherwell,
// J. Appl. Cryst. 38, 228 (2005)): the reference cluster is a search query of
// molecules, matched by elements and bonds, held together by short
// intermolecular distances; a target cluster matches where every distance
// between matched molecules agrees within a relative tolerance. The search is
// exhaustive (branch and bound over which molecules match), so a partial count
// is the most query molecules any consistent assignment reaches. The RMSD
// comes afterwards, from a Kabsch overlay of the matched atoms.
namespace occ::descriptors::detail {

using occ::core::LabelledGraph;

namespace {

// Slack (Angstrom) on how far around B's central molecule to look for
// molecules that could answer a query.
constexpr double contact_margin = 2.0;
// Most atom mappings kept between two molecules (all-atom comparisons of
// molecules with several methyl groups have many).
constexpr size_t max_mappings = 4096;
// Search nodes before the search settles for the best found so far.
constexpr long max_nodes = 2'000'000;

// atom mappings from one molecule onto another: mapping[i] is the atom
// playing atom i
using Mappings = std::vector<std::vector<int>>;

struct QueryMolecule {
  int unit_cell_molecule{-1};
  IVec3 shift{IVec3::Zero()};
  IVec numbers;    // counted atoms
  Mat3N positions; // counted atoms
  Vec3 centroid{Vec3::Zero()};
};

struct Constraint {
  int other; // the other query molecule
  int atom, other_atom;
  double distance;
};

// The molecule's bonded graph by occ's covalent criterion, over the counted
// atoms. Atom types are elements plus attached hydrogens: with hydrogens left
// out of the comparison they still tell a carboxyl's hydroxyl oxygen from its
// carbonyl oxygen, as COMPACK's atom types do.
LabelledGraph molecular_graph(const IVec &numbers, const Mat3N &positions,
                              bool heavy_only) {
  const int n = static_cast<int>(numbers.size());
  std::vector<std::pair<size_t, size_t>> bonds;
  const double tolerance = occ::core::covalent_bond_tolerance;
  for (int i = 0; i < n; i++) {
    const double ri = occ::core::Element(numbers(i)).covalent_radius();
    for (int j = i + 1; j < n; j++) {
      const double rj = occ::core::Element(numbers(j)).covalent_radius();
      if ((positions.col(i) - positions.col(j)).norm() < ri + rj + tolerance)
        bonds.push_back({static_cast<size_t>(i), static_cast<size_t>(j)});
    }
  }
  std::vector<int> hydrogens(n, 0);
  for (auto [i, j] : bonds) {
    hydrogens[i] += numbers(j) == 1;
    hydrogens[j] += numbers(i) == 1;
  }
  std::vector<int> labels(n);
  for (int i = 0; i < n; i++)
    labels[i] = 1000 * numbers(i) + hydrogens[i];
  const auto full = LabelledGraph::from_edges(labels, bonds);
  if (!heavy_only)
    return full;
  std::vector<int> heavy;
  for (int i = 0; i < n; i++)
    if (numbers(i) > 1)
      heavy.push_back(i);
  return full.induced_subgraph(heavy);
}

QueryMolecule counted_view(const ClusterMolecule &m, bool heavy_only) {
  QueryMolecule q;
  q.unit_cell_molecule = m.unit_cell_molecule;
  q.shift = m.shift;
  std::vector<int> keep;
  for (int i = 0; i < m.atomic_numbers.size(); i++)
    if (!heavy_only || m.atomic_numbers(i) > 1)
      keep.push_back(i);
  q.numbers.resize(keep.size());
  q.positions.resize(3, keep.size());
  for (size_t k = 0; k < keep.size(); k++) {
    q.numbers(k) = m.atomic_numbers(keep[k]);
    q.positions.col(k) = m.positions.col(keep[k]);
  }
  q.centroid = q.positions.rowwise().mean();
  return q;
}

// The query's distances between two molecules in contact: as many as there
// are atoms in the larger, shortest first, each bringing in an atom not yet
// used, so every atom is used at least once.
std::vector<std::array<int, 2>> chosen_contacts(const QueryMolecule &a,
                                                const QueryMolecule &b) {
  struct Pair {
    double d;
    int i, j;
  };
  std::vector<Pair> pairs;
  for (int i = 0; i < a.numbers.size(); i++)
    for (int j = 0; j < b.numbers.size(); j++)
      pairs.push_back({(a.positions.col(i) - b.positions.col(j)).norm(), i, j});
  std::stable_sort(pairs.begin(), pairs.end(),
                   [](const Pair &x, const Pair &y) { return x.d < y.d; });
  const size_t wanted = std::max(a.numbers.size(), b.numbers.size());
  std::vector<char> used_a(a.numbers.size(), 0), used_b(b.numbers.size(), 0);
  std::vector<std::array<int, 2>> out;
  for (const auto &p : pairs) {
    if (out.size() >= wanted)
      break;
    if (used_a[p.i] && used_b[p.j])
      continue;
    used_a[p.i] = used_b[p.j] = 1;
    out.push_back({p.i, p.j});
  }
  return out;
}

struct SearchResult {
  int score{-1};
  // per query molecule (0 central): target pool index and atom mapping, or
  // -1 when unmatched
  std::vector<int> target;
  std::vector<const std::vector<int> *> mapping;
};

class Search {
public:
  Search(const std::vector<QueryMolecule> &query,
         const std::vector<std::vector<Constraint>> &constraints, int required,
         int places, const std::vector<QueryMolecule> &pool,
         const std::vector<std::vector<const Mappings *>> &mappings,
         double tolerance)
      : m_query(query), m_constraints(constraints), m_required(required),
        m_places(places), m_pool(pool), m_mappings(mappings),
        m_tolerance(tolerance) {}

  SearchResult run() {
    const int n = static_cast<int>(m_query.size());
    m_target.assign(n, -1);
    m_mapping.assign(n, nullptr);
    m_state.assign(n, Unprocessed);
    m_used.assign(m_pool.size(), 0);
    m_best = SearchResult{};
    // the central query molecule goes on the target central, pool[0]
    m_state[0] = Matched;
    m_target[0] = 0;
    m_used[0] = 1;
    for (const auto &map : *m_mappings[0][0]) {
      m_mapping[0] = &map;
      extend();
      if (m_best.score == m_places || m_nodes > max_nodes)
        break;
    }
    if (m_nodes > max_nodes)
      occ::log::warn("packing similarity: search stopped after {} nodes, "
                     "the count may be short",
                     m_nodes);
    return m_best;
  }

private:
  enum State { Unprocessed, Matched, Skipped };

  int score() const {
    int nearer = 0, shell = 0;
    for (size_t k = 1; k < m_query.size(); k++)
      if (m_state[k] == Matched)
        (static_cast<int>(k) - 1 < m_required ? nearer : shell)++;
    return nearer + std::min(shell, m_places - m_required);
  }

  int bound() const {
    int nearer = 0, shell = 0;
    for (size_t k = 1; k < m_query.size(); k++)
      if (m_state[k] != Skipped)
        (static_cast<int>(k) - 1 < m_required ? nearer : shell)++;
    return nearer + std::min(shell, m_places - m_required);
  }

  bool consistent(int k, int j, const std::vector<int> &map) const {
    for (const auto &c : m_constraints[k]) {
      if (m_state[c.other] != Matched)
        continue;
      const auto &other = m_pool[m_target[c.other]];
      const double d =
          (m_pool[j].positions.col(map[c.atom]) -
           other.positions.col((*m_mapping[c.other])[c.other_atom]))
              .norm();
      if (std::abs(d - c.distance) > m_tolerance * c.distance)
        return false;
    }
    return true;
  }

  void extend() {
    if (++m_nodes > max_nodes)
      return;
    if (bound() <= m_best.score)
      return;
    // next: the unprocessed molecule with the most constraints to the
    // matched ones; none connected means the match cannot grow
    int next = -1, links = 0;
    for (size_t k = 1; k < m_query.size(); k++) {
      if (m_state[k] != Unprocessed)
        continue;
      int l = 0;
      for (const auto &c : m_constraints[k])
        l += m_state[c.other] == Matched;
      if (l > links) {
        links = l;
        next = static_cast<int>(k);
      }
    }
    if (next < 0) {
      const int s = score();
      if (s > m_best.score) {
        m_best.score = s;
        m_best.target = m_target;
        m_best.mapping = m_mapping;
      }
      return;
    }
    for (size_t j = 1; j < m_pool.size(); j++) {
      if (m_used[j])
        continue;
      for (const auto &map : *m_mappings[next][j]) {
        if (!consistent(next, static_cast<int>(j), map))
          continue;
        m_state[next] = Matched;
        m_target[next] = static_cast<int>(j);
        m_mapping[next] = &map;
        m_used[j] = 1;
        extend();
        m_used[j] = 0;
        m_mapping[next] = nullptr;
        m_target[next] = -1;
        m_state[next] = Unprocessed;
        if (m_best.score == m_places || m_nodes > max_nodes)
          return;
      }
    }
    m_state[next] = Skipped;
    extend();
    m_state[next] = Unprocessed;
  }

  const std::vector<QueryMolecule> &m_query;
  const std::vector<std::vector<Constraint>> &m_constraints;
  int m_required, m_places;
  const std::vector<QueryMolecule> &m_pool;
  // m_mappings[k][j]: from query molecule k onto pool molecule j
  const std::vector<std::vector<const Mappings *>> &m_mappings;
  double m_tolerance;
  std::vector<int> m_target;
  std::vector<const std::vector<int> *> m_mapping;
  std::vector<State> m_state;
  std::vector<char> m_used;
  SearchResult m_best;
  long m_nodes{0};
};

// The query of one cluster: its molecules (the central first) and distances
// between every pair of them. The paper draws distances only between
// molecules in contact, but then two neighbours that never touch can each
// match while no single overlay fits both (one may match the mirror image of
// where it should be); Mercury adds an angle tolerance against this, which
// the paper does not describe. Distances between every pair make a partial
// match one consistent arrangement.
struct Query {
  std::vector<QueryMolecule> molecules;
  std::vector<std::vector<Constraint>> constraints;
  int required{0}, places{0};
  double reach{0.0}; // furthest neighbour centroid from the central's
};

Query make_query(const CellMolecules &cell, int centre, bool heavy_only,
                 const PackingSimilarityOptions &opts) {
  Query q;
  const auto c = packing_cluster(cell, centre, opts.n_neighbours, opts.radius);
  const int kept = static_cast<int>(c.neighbours.size());
  q.places = c.untied >= 0 ? c.scored : kept;
  q.required = c.untied >= 0 ? c.untied : kept;
  q.molecules.push_back(counted_view(c.central, heavy_only));
  for (const auto &m : c.neighbours) {
    q.molecules.push_back(counted_view(m, heavy_only));
    q.reach = std::max(q.reach, (m.centroid - c.central.centroid).norm());
  }
  const int n = static_cast<int>(q.molecules.size());
  q.constraints.resize(n);
  for (int a = 0; a < n; a++)
    for (int b = a + 1; b < n; b++) {
      const auto &ma = q.molecules[a], &mb = q.molecules[b];
      for (const auto &[i, j] : chosen_contacts(ma, mb)) {
        const double d = (ma.positions.col(i) - mb.positions.col(j)).norm();
        q.constraints[a].push_back({b, i, j, d});
        q.constraints[b].push_back({a, j, i, d});
      }
    }
  return q;
}

// Molecules around one molecule to answer a query with, its own first,
// nearest first.
struct Pool {
  std::vector<QueryMolecule> molecules;
  std::vector<double> distance;
};

Pool make_pool(const CellMolecules &cell, int centre, double radius,
               bool heavy_only) {
  Pool p;
  std::vector<Vec3> centroids;
  for (const auto &m : cell.molecules)
    centroids.push_back(m.centroid);
  // every image within the radius, not the n nearest
  const auto order = cluster_order(cell.lattice, centroids, centre, 0, radius);
  p.molecules.push_back(counted_view(cell.molecules[centre], heavy_only));
  p.distance.push_back(0.0);
  for (const auto &image : order.neighbours) {
    ClusterMolecule m = cell.molecules[image.molecule];
    const Vec3 t = cell.lattice * image.shift.cast<double>();
    m.positions.colwise() += t;
    m.centroid += t;
    m.shift = image.shift;
    p.molecules.push_back(counted_view(m, heavy_only));
    p.distance.push_back(std::sqrt(image.d2));
  }
  return p;
}

} // namespace

struct CompackPrepared {
  std::vector<Query> queries;        // one per symmetry-unique molecule
  std::vector<Pool> pools;           // around the same molecules
  std::vector<LabelledGraph> graphs; // per unit cell molecule
};

std::shared_ptr<const CompackPrepared>
prepare_compack(const Crystal &crystal, bool heavy_only,
                const PackingSimilarityOptions &opts) {
  auto out = std::make_shared<CompackPrepared>();
  const CellMolecules cell = cell_molecules(crystal, heavy_only);
  for (const auto &m : crystal.unit_cell_molecules())
    out->graphs.push_back(
        molecular_graph(m.atomic_numbers(), m.positions(), heavy_only));
  for (int centre : distinct_centres(crystal)) {
    out->queries.push_back(make_query(cell, centre, heavy_only, opts));
    // enough to answer a query reaching a little further than its own
    const double radius =
        out->queries.back().reach * (1.0 + opts.distance_tolerance) +
        2 * contact_margin;
    out->pools.push_back(make_pool(cell, centre, radius, heavy_only));
  }
  return out;
}

namespace {

// A's query around one molecule searched for around one of B's.
PackingSimilarity search(const Query &query, const CompackPrepared &a,
                         const Pool &full_pool, const CompackPrepared &b,
                         std::map<std::pair<int, int>, Mappings> &maps,
                         const PackingSimilarityOptions &opts) {
  PackingSimilarity out;
  const auto &molecules = query.molecules;
  if (molecules.size() < 2)
    return out;
  // B's molecules near enough to answer: the pool is nearest first
  const double reach =
      query.reach * (1.0 + opts.distance_tolerance) + contact_margin;
  const auto end = std::upper_bound(full_pool.distance.begin(),
                                    full_pool.distance.end(), reach);
  const std::vector<QueryMolecule> pool(full_pool.molecules.begin(),
                                        full_pool.molecules.begin() +
                                            (end - full_pool.distance.begin()));

  auto mappings_for = [&](int u, int v) -> const Mappings & {
    const auto key = std::make_pair(u, v);
    auto it = maps.find(key);
    if (it == maps.end())
      it = maps.emplace(key, occ::core::graph_isomorphisms(
                                 a.graphs[u], b.graphs[v], max_mappings))
               .first;
    return it->second;
  };
  std::vector<std::vector<const Mappings *>> mappings(molecules.size());
  for (size_t k = 0; k < molecules.size(); k++)
    for (size_t j = 0; j < pool.size(); j++)
      mappings[k].push_back(&mappings_for(molecules[k].unit_cell_molecule,
                                          pool[j].unit_cell_molecule));
  if (mappings[0][0]->empty())
    throw std::runtime_error("packing similarity: the central molecules "
                             "differ, not the same compound?");

  const auto found =
      Search(molecules, query.constraints, query.required, query.places, pool,
             mappings, opts.distance_tolerance)
          .run();
  out.valid = true;
  out.n_neighbours = query.places;
  out.n_matched = std::max(found.score, 0);
  if (found.score < 0)
    return out;

  // overlay of the matched atoms, A onto B
  Eigen::Index n_atoms = 0;
  for (size_t k = 0; k < molecules.size(); k++)
    if (found.target[k] >= 0)
      n_atoms += molecules[k].numbers.size();
  Mat3N from(3, n_atoms), onto(3, n_atoms);
  Eigen::Index col = 0;
  for (size_t k = 0; k < molecules.size(); k++) {
    if (found.target[k] < 0)
      continue;
    const auto &map = *found.mapping[k];
    const auto &target = pool[found.target[k]];
    for (int i = 0; i < molecules[k].numbers.size(); i++, col++) {
      from.col(col) = molecules[k].positions.col(i);
      onto.col(col) = target.positions.col(map[i]);
    }
  }
  // distances cannot tell a cluster from its mirror image: the overlay says
  // which it was
  Mat3 rp, ri;
  Vec3 tp, ti;
  const double proper =
      rigid::kabsch_fit(from, onto, rigid::Handedness::Proper, rp, tp);
  const double improper =
      rigid::kabsch_fit(from, onto, rigid::Handedness::Improper, ri, ti);
  out.inverted = improper < proper - 1e-6;
  out.rotation = out.inverted ? ri : rp;
  out.translation = out.inverted ? ti : tp;
  out.rmsd = out.inverted ? improper : proper;

  auto image = [](const QueryMolecule &q) {
    return MoleculeImage{q.unit_cell_molecule, q.shift};
  };
  out.reference_central = image(molecules[0]);
  out.candidate_central = image(pool[0]);
  for (size_t k = 1; k < molecules.size(); k++) {
    PackingMatch pm;
    pm.reference = static_cast<int>(k) - 1;
    pm.reference_image = image(molecules[k]);
    if (found.target[k] >= 0) {
      pm.matched = true;
      pm.candidate = found.target[k] - 1;
      pm.candidate_image = image(pool[found.target[k]]);
      const auto &map = *found.mapping[k];
      const auto &target = pool[found.target[k]];
      const Mat3N moved =
          (out.rotation * molecules[k].positions).colwise() + out.translation;
      double sum = 0.0;
      for (int i = 0; i < molecules[k].numbers.size(); i++)
        sum += (moved.col(i) - target.positions.col(map[i])).squaredNorm();
      pm.rmsd = std::sqrt(sum / molecules[k].numbers.size());
    }
    out.matches.push_back(pm);
  }
  out.matches =
      scored_matches(std::move(out.matches), query.required, query.places);
  out.same_packing = out.n_matched == query.places &&
                     (opts.allow_inversion || !out.inverted) &&
                     (opts.max_rmsd <= 0.0 || out.rmsd <= opts.max_rmsd);
  return out;
}

} // namespace

PackingSimilarity compare_compack(const CompackPrepared &a,
                                  const CompackPrepared &b,
                                  const PackingSimilarityOptions &opts) {
  // every environment of A as the query, searched around each of B's
  std::map<std::pair<int, int>, Mappings> maps;
  PackingSimilarity best;
  for (const auto &query : a.queries)
    for (const auto &pool : b.pools) {
      auto r = search(query, a, pool, b, maps, opts);
      if (!r.valid)
        continue;
      if (!best.valid || r.n_matched > best.n_matched ||
          (r.n_matched == best.n_matched && r.rmsd < best.rmsd))
        best = std::move(r);
      if (best.same_packing)
        return best;
    }
  return best;
}

} // namespace occ::descriptors::detail
