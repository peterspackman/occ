#include "detail.h"
#include <fmt/core.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <occ/core/element.h>
#include <occ/core/log.h>
#include <occ/desxff/model.h>
#include <sstream>
#include <stdexcept>

namespace occ::desxff {

using json = nlohmann::json;

namespace {

[[noreturn]] void fail(const std::string &msg) {
  throw std::invalid_argument("DES-XFF model: " + msg);
}

std::vector<Set> sets_of(const json &j, int ncomp, size_t n, const char *key) {
  std::vector<Set> out;
  for (const auto &m : j) {
    Set c{};
    if (static_cast<int>(m.size()) < ncomp)
      fail(fmt::format("a '{}' set has fewer than {} components", key, ncomp));
    for (int k = 0; k < ncomp; ++k)
      c[k] = m.at(k).get<double>();
    out.push_back(c);
  }
  if (out.size() != n)
    fail(fmt::format("'{}' needs one set per atom", key));
  return out;
}

std::vector<double> per_atom(const json &j, const char *key, size_t n) {
  auto v = j.at(key).get<std::vector<double>>();
  if (v.size() != n)
    fail(fmt::format("'{}' needs one value per atom", key));
  return v;
}

std::array<double, 6> voigt(const Mat3 &T) {
  return {T(0, 0), T(1, 1), T(2, 2), T(0, 1), T(0, 2), T(1, 2)};
}

json set_json(const Set &s, int ncomp) {
  json a = json::array();
  for (int k = 0; k < ncomp; ++k)
    a.push_back(s[k]);
  return a;
}

} // namespace

Mat3 voigt_matrix(const std::array<double, 6> &v) {
  Mat3 T;
  T << v[0], v[3], v[4], v[3], v[1], v[5], v[4], v[5], v[2];
  return T;
}

void MoleculeTemplate::assign_frames() {
  const int n = size();
  atomic_numbers.resize(n);
  for (int a = 0; a < n; ++a)
    atomic_numbers[a] = occ::core::Element(elements[a]).atomic_number();
  const auto nb = neighbours_from_bonds(n, bonds);
  classes = topological_classes(atomic_numbers, nb);
  frames = assign_local_frames(nb, reference, atomic_numbers, classes);
}

std::vector<Mat3> MoleculeTemplate::axes(const Mat3N &positions) const {
  std::vector<Mat3> R(size());
  for (int a = 0; a < size(); ++a)
    R[a] = frame_axes(frames[a], a, positions);
  return R;
}

int Model::find_template(const std::vector<std::string> &elements) const {
  for (size_t i = 0; i < molecules.size(); ++i)
    if (molecules[i].elements == elements)
      return static_cast<int>(i);
  return -1;
}

double symmetrise_free_frames(MoleculeTemplate &t) {
  double change = 0.0;
  for (int a = 0; a < t.size(); ++a) {
    const FrameKind kind = t.frames[a].kind;
    if (kind != FrameKind::Diatomic && kind != FrameKind::Atom)
      continue;
    auto average = [&](Set &q) {
      const Set s =
          kind == FrameKind::Atom ? spherical_average(q) : axial_average(q);
      for (int k = 0; k < kSetSize; ++k)
        change = std::max(change, std::abs(s[k] - q[k]));
      q = s;
    };
    average(t.es[a]);
    average(t.ex[a]);
    average(t.ds[a]);
    if (t.induction) {
      auto &ind = *t.induction;
      average(ind.static_set[a]);
      auto &v = ind.alpha[a]; // xx yy zz xy xz yz
      std::array<double, 6> s{};
      if (kind == FrameKind::Atom) {
        s[0] = s[1] = s[2] = (v[0] + v[1] + v[2]) / 3.0;
      } else {
        s[0] = s[1] = 0.5 * (v[0] + v[1]);
        s[2] = v[2];
      }
      for (int k = 0; k < 6; ++k)
        change = std::max(change, std::abs(s[k] - v[k]));
      v = s;
    }
  }
  return change;
}

Model read_model_json(const std::string &contents) {
  const json doc = json::parse(contents);
  Model model;
  model.a6 = doc.value("a6", 1.0);
  model.a8 = doc.value("a8", 1.0);
  if (doc.contains("cutoffs")) {
    const auto &c = doc.at("cutoffs");
    model.es_cutoff = c.value("es", model.es_cutoff);
    model.ex_cutoff = c.value("ex", model.ex_cutoff);
    model.ds_cutoff = c.value("ds", model.ds_cutoff);
    model.es_diffuse_cutoff = c.value("es_diffuse", model.es_diffuse_cutoff);
    const double ds_aniso = c.value("ds_aniso", 0.0);
    if (ds_aniso > 0.0 && ds_aniso < model.ds_cutoff)
      fail("'ds_aniso' is not supported");
  }
  model.datm_cutoff = doc.value("datm_cutoff", model.datm_cutoff);
  if (doc.contains("core")) {
    const auto &cj = doc.at("core");
    if (cj.is_boolean()) {
      model.core = cj.get<bool>();
    } else {
      model.core_epsilon = cj.value("epsilon", model.core_epsilon);
      model.core_k = cj.value("k", model.core_k);
      model.core_w = cj.value("w", model.core_w);
    }
  }
  model.taper = doc.value("taper", model.taper);
  model.dispersion_tail = doc.value("dispersion_tail", model.dispersion_tail);

  for (const auto &mj : doc.at("molecules")) {
    for (const char *key : {"factors", "couplings", "propensities", "valence"})
      if (mj.contains(key) && !mj.at(key).empty())
        fail(fmt::format("'{}' is not supported: occ evaluates rigid models "
                         "only",
                         key));
    MoleculeTemplate m;
    m.name = mj.value("name", std::string("molecule"));
    m.elements = mj.at("elements").get<std::vector<std::string>>();
    const size_t n = m.elements.size();
    for (const auto &b : mj.at("bonds"))
      m.bonds.push_back({b.at(0).get<int>(), b.at(1).get<int>()});
    const auto &ref = mj.at("reference");
    if (ref.size() != n)
      fail("'reference' needs one position per atom");
    m.reference.resize(3, n);
    for (size_t a = 0; a < n; ++a)
      for (int k = 0; k < 3; ++k)
        m.reference(k, a) = ref.at(a).at(k).get<double>();
    const std::string frame = mj.value("frame", std::string("reference"));
    if (frame != "reference" && frame != "local")
      fail(fmt::format("frame '{}' is not supported", frame));
    const bool reference_axes = frame == "reference";
    m.assign_frames();
    const auto R = m.axes(m.reference);
    auto local = [&](std::vector<Set> s) {
      if (reference_axes)
        for (size_t a = 0; a < n; ++a)
          s[a] = rotate_set(s[a], R[a].transpose());
      return s;
    };
    m.es = local(sets_of(mj.at("es"), kSetSize, n, "es"));
    m.ex = local(sets_of(mj.at("ex"), kSetSize, n, "ex"));
    m.ds = local(sets_of(mj.at("ds"), kSetSize, n, "ds"));
    m.es_cloud = per_atom(mj, "es_cloud", n);
    m.es_width = per_atom(mj, "es_width", n);
    m.ex_width = per_atom(mj, "ex_width", n);
    m.ds_width = per_atom(mj, "ds_width", n);
    if (mj.contains("induction")) {
      const auto &ij = mj.at("induction");
      Induction ind;
      ind.isotropic = !ij.contains("alpha");
      for (size_t a = 0; a < n; ++a) {
        std::array<double, 6> v{};
        if (!ind.isotropic) {
          for (int k = 0; k < 6; ++k)
            v[k] = ij.at("alpha").at(a).at(k).get<double>();
          if (reference_axes)
            v = voigt(R[a].transpose() * voigt_matrix(v) * R[a]);
        } else {
          const double s = ij.at("alpha_iso").at(a).get<double>();
          v = {s, s, s, 0, 0, 0};
        }
        ind.alpha.push_back(v);
      }
      ind.static_set =
          local(sets_of(ij.at("static"), kStaticSize, n, "static"));
      ind.static_width = per_atom(ij, "static_width", n);
      ind.dipole_width = per_atom(ij, "dipole_width", n);
      if (ij.contains("dipole_exchange_width"))
        ind.dipole_exchange_width = per_atom(ij, "dipole_exchange_width", n);
      ind.bond_charges = ij.at("bond_charges").get<std::vector<double>>();
      if (ind.bond_charges.size() != m.bonds.size())
        fail("one static bond charge per bond");
      if (ij.contains("atom_charges"))
        ind.atom_charges = per_atom(ij, "atom_charges", n);
      m.induction = std::move(ind);
    }
    if (mj.contains("core_distance"))
      m.core_distance = per_atom(mj, "core_distance", n);
    if (mj.contains("datm")) {
      const auto &dj = mj.at("datm");
      m.datm = Datm{per_atom(dj, "alpha", n), per_atom(dj, "omega", n),
                    per_atom(dj, "width", n)};
    }
    // a Diatomic or Atom frame cannot carry non-axial (non-spherical)
    // moments without the energy following the lab orientation: average
    // them away, as derive does (klasp keeps them)
    if (const double d = symmetrise_free_frames(m); d > 0.0)
      occ::log::debug("DES-XFF template '{}': removed non-axial moments up to "
                      "{:.1e} from atoms with Diatomic or Atom frames",
                      m.name, d);
    model.molecules.push_back(std::move(m));
  }
  return model;
}

Model read_model(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot read DES-XFF model " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return read_model_json(ss.str());
}

std::string write_model_json(const Model &model) {
  json doc;
  doc["a6"] = model.a6;
  doc["a8"] = model.a8;
  doc["cutoffs"] = {{"es", model.es_cutoff},
                    {"ex", model.ex_cutoff},
                    {"ds", model.ds_cutoff},
                    {"es_diffuse", model.es_diffuse_cutoff}};
  doc["datm_cutoff"] = model.datm_cutoff;
  doc["taper"] = model.taper;
  doc["dispersion_tail"] = model.dispersion_tail;
  if (model.core)
    doc["core"] = {{"epsilon", model.core_epsilon},
                   {"k", model.core_k},
                   {"w", model.core_w}};
  else
    doc["core"] = false;
  doc["molecules"] = json::array();
  for (const auto &m : model.molecules) {
    const int n = m.size();
    const auto R = m.axes(m.reference);
    auto out = [&](const Set &s, int a) { return rotate_set(s, R[a]); };
    json mj;
    mj["name"] = m.name;
    mj["elements"] = m.elements;
    mj["bonds"] = json::array();
    for (const auto &b : m.bonds)
      mj["bonds"].push_back({b[0], b[1]});
    mj["frame"] = "reference";
    mj["reference"] = json::array();
    for (int a = 0; a < n; ++a)
      mj["reference"].push_back(
          {m.reference(0, a), m.reference(1, a), m.reference(2, a)});
    for (const auto &[key, sets] :
         {std::pair{"es", &m.es}, {"ex", &m.ex}, {"ds", &m.ds}}) {
      json a = json::array();
      for (int i = 0; i < n; ++i)
        a.push_back(set_json(out((*sets)[i], i), kSetSize));
      mj[key] = a;
    }
    mj["es_cloud"] = m.es_cloud;
    mj["es_width"] = m.es_width;
    mj["ex_width"] = m.ex_width;
    mj["ds_width"] = m.ds_width;
    if (m.induction) {
      const auto &ind = *m.induction;
      json ij;
      if (ind.isotropic) {
        std::vector<double> iso;
        for (const auto &v : ind.alpha)
          iso.push_back(v[0]);
        ij["alpha_iso"] = iso;
      } else {
        json a = json::array();
        for (int i = 0; i < n; ++i) {
          a.push_back(
              voigt(R[i] * voigt_matrix(ind.alpha[i]) * R[i].transpose()));
        }
        ij["alpha"] = a;
      }
      json st = json::array();
      for (int i = 0; i < n; ++i)
        st.push_back(set_json(out(ind.static_set[i], i), kStaticSize));
      ij["static"] = st;
      ij["static_width"] = ind.static_width;
      ij["bond_charges"] = ind.bond_charges;
      if (!ind.atom_charges.empty())
        ij["atom_charges"] = ind.atom_charges;
      ij["dipole_width"] = ind.dipole_width;
      if (!ind.dipole_exchange_width.empty())
        ij["dipole_exchange_width"] = ind.dipole_exchange_width;
      mj["induction"] = ij;
    }
    if (m.datm)
      mj["datm"] = {{"alpha", m.datm->alpha},
                    {"omega", m.datm->omega},
                    {"width", m.datm->width}};
    if (!m.core_distance.empty())
      mj["core_distance"] = m.core_distance;
    doc["molecules"].push_back(mj);
  }
  return doc.dump(1);
}

void write_model(const Model &model, const std::string &path) {
  std::ofstream f(path);
  if (!f)
    throw std::runtime_error("cannot write DES-XFF model " + path);
  f << write_model_json(model) << '\n';
}

} // namespace occ::desxff
