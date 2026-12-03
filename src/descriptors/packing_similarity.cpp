#include "packing_methods.h"
#include <set>
#include <stdexcept>

namespace occ::descriptors {

bool has_improper_symmetry(const Crystal &crystal) {
  for (const auto &op : crystal.space_group().symmetry_operations())
    if (op.rotation().determinant() < 0)
      return true;
  return false;
}

namespace detail {

std::vector<int> distinct_centres(const Crystal &crystal) {
  std::set<int> types;
  std::vector<int> out;
  const auto &molecules = crystal.unit_cell_molecules();
  for (size_t k = 0; k < molecules.size(); k++)
    if (types.insert(molecules[k].asymmetric_molecule_idx()).second)
      out.push_back(static_cast<int>(k));
  return out;
}

} // namespace detail

PackingComparer::PackingComparer(const Crystal &reference,
                                 const PackingSimilarityOptions &options)
    : m_options(options) {
  const auto &molecules = reference.unit_cell_molecules();
  if (molecules.empty())
    throw std::runtime_error("packing similarity: no molecules in the crystal");
  m_heavy_only =
      options.heavy_only && heavy_atoms_suffice(molecules[0].atomic_numbers(),
                                                molecules[0].positions());
  if (options.method == PackingMethod::Rigid)
    m_reference = std::make_shared<const detail::RigidReference>(
        detail::rigid_reference(reference, options));
}

PreparedPacking PackingComparer::prepare(const Crystal &crystal) const {
  if (crystal.unit_cell_molecules().empty())
    throw std::runtime_error("packing similarity: no molecules in the crystal");
  auto prepared = std::make_shared<detail::PreparedData>();
  switch (m_options.method) {
  case PackingMethod::Rigid:
    prepared->data = detail::prepare_rigid(
        crystal,
        *std::static_pointer_cast<const detail::RigidReference>(m_reference),
        m_options);
    break;
  case PackingMethod::Overlay:
    prepared->data = detail::prepare_overlay(crystal, m_options);
    break;
  case PackingMethod::Compack:
    prepared->data = detail::prepare_compack(crystal, m_heavy_only, m_options);
    break;
  }
  PreparedPacking out;
  out.m_data = std::move(prepared);
  out.m_improper = descriptors::has_improper_symmetry(crystal);
  out.m_size = static_cast<int>(crystal.unit_cell_molecules().size());
  return out;
}

PackingSimilarity
PackingComparer::compare(const PreparedPacking &a, const PreparedPacking &b,
                         std::optional<bool> allow_inversion) const {
  if (!a.valid() || !b.valid())
    throw std::invalid_argument("packing similarity: compare needs two "
                                "prepared crystals");
  PackingSimilarityOptions opts = m_options;
  if (allow_inversion)
    opts.allow_inversion = *allow_inversion;
  switch (m_options.method) {
  case PackingMethod::Rigid:
    return detail::compare_rigid(
        std::get<detail::RigidPrepared>(a.m_data->data),
        std::get<detail::RigidPrepared>(b.m_data->data),
        *std::static_pointer_cast<const detail::RigidReference>(m_reference),
        opts);
  case PackingMethod::Overlay: {
    using P = std::shared_ptr<const detail::OverlayPrepared>;
    return detail::compare_overlay(*std::get<P>(a.m_data->data),
                                   *std::get<P>(b.m_data->data), opts);
  }
  case PackingMethod::Compack: {
    using P = std::shared_ptr<const detail::CompackPrepared>;
    auto r = detail::compare_compack(*std::get<P>(a.m_data->data),
                                     *std::get<P>(b.m_data->data), opts);
    // Distances cannot tell a cluster from its mirror image. A match found
    // through one is still a proper match when either crystal holds both
    // mirror images of its environments (has an improper operation).
    if (r.n_matched == r.n_neighbours && r.inverted && !opts.allow_inversion &&
        (a.improper_symmetry() || b.improper_symmetry()))
      r.same_packing = opts.max_rmsd <= 0.0 || r.rmsd <= opts.max_rmsd;
    return r;
  }
  }
  throw std::runtime_error("packing similarity: unknown method");
}

PackingSimilarity PackingComparer::compare(const Crystal &a,
                                           const Crystal &b) const {
  return compare(prepare(a), prepare(b));
}

PackingSimilarity compare_packing(const Crystal &a, const Crystal &b,
                                  const PackingSimilarityOptions &options) {
  return PackingComparer(a, options).compare(a, b);
}

} // namespace occ::descriptors
