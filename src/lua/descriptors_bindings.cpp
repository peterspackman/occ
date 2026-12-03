#include "descriptors_bindings.h"
#include "eigen_conv.h"
#include <occ/crystal/crystal.h>
#include <occ/descriptors/packing_similarity.h>
#include <occ/descriptors/pdd_amd.h>
#include <occ/descriptors/promolecule_shape.h>
#include <occ/descriptors/rinse.h>
#include <occ/descriptors/steinhardt.h>

namespace occ::lua_bindings {

using namespace occ::descriptors;
using occ::crystal::Crystal;
namespace lb = luabridge;

void register_descriptors_bindings(lua_State *L) {
  lb::getGlobalNamespace(L)
      .beginNamespace("occ")

      .beginClass<PointwiseDistanceDistributionConfig>("PDDConfig")
      .addConstructor<void (*)()>()
      .addPropertyReadWrite("lexsort",
                            &PointwiseDistanceDistributionConfig::lexsort)
      .addPropertyReadWrite("collapse",
                            &PointwiseDistanceDistributionConfig::collapse)
      .addPropertyReadWrite("collapse_tol",
                            &PointwiseDistanceDistributionConfig::collapse_tol)
      .addPropertyReadWrite("return_groups",
                            &PointwiseDistanceDistributionConfig::return_groups)
      .endClass()

      .beginClass<PointwiseDistanceDistribution>("PDD")
      // Two construction shapes — split into a canonical constructor
      // and a static factory for the configured variant.
      .addConstructor<void (*)(const Crystal &, int)>()
      .addStaticFunction(
          "new_with_config",
          +[](const Crystal &c, int k,
              const PointwiseDistanceDistributionConfig &cfg) {
            return new PointwiseDistanceDistribution(c, k, cfg);
          })
      .addProperty(
          "weights",
          +[](const PointwiseDistanceDistribution *p) -> occ::Vec {
            return p->weights();
          })
      .addProperty(
          "distances",
          +[](const PointwiseDistanceDistribution *p) -> occ::Mat {
            return p->distances();
          })
      .addProperty("average_minimum_distance",
                   &PointwiseDistanceDistribution::average_minimum_distance)
      .addProperty(
          "matrix",
          +[](const PointwiseDistanceDistribution *p) -> occ::Mat {
            return p->matrix();
          })
      .addProperty("size", &PointwiseDistanceDistribution::size)
      .addProperty("k", &PointwiseDistanceDistribution::k)
      .addProperty(
          "groups",
          +[](const PointwiseDistanceDistribution *p) -> occ::IMat {
            return p->groups();
          })
      .endClass()

      .beginClass<Steinhardt>("Steinhardt")
      .addConstructor<void (*)(size_t)>()
      .addFunction(
          "compute_q",
          +[](Steinhardt *st, const lb::LuaRef &positions, lua_State *S) {
            return vec_to_table(S, st->compute_q(table_to_mat3n(positions)));
          })
      .addFunction(
          "compute_w",
          +[](Steinhardt *st, const lb::LuaRef &positions, lua_State *S) {
            return vec_to_table(S, st->compute_w(table_to_mat3n(positions)));
          })
      // sol2's optional<double> radius default = 6.0 — split into two
      // explicit named functions.
      .addFunction(
          "compute_averaged_q",
          +[](Steinhardt *st, const lb::LuaRef &positions, double radius,
              lua_State *S) {
            return vec_to_table(
                S, st->compute_averaged_q(table_to_mat3n(positions), radius));
          })
      .addFunction(
          "compute_averaged_q_default",
          +[](Steinhardt *st, const lb::LuaRef &positions, lua_State *S) {
            return vec_to_table(
                S, st->compute_averaged_q(table_to_mat3n(positions), 6.0));
          })
      .addFunction(
          "compute_averaged_w",
          +[](Steinhardt *st, const lb::LuaRef &positions, double radius,
              lua_State *S) {
            return vec_to_table(
                S, st->compute_averaged_w(table_to_mat3n(positions), radius));
          })
      .addFunction(
          "compute_averaged_w_default",
          +[](Steinhardt *st, const lb::LuaRef &positions, lua_State *S) {
            return vec_to_table(
                S, st->compute_averaged_w(table_to_mat3n(positions), 6.0));
          })
      .addFunction("precompute_wigner3j_coefficients",
                   &Steinhardt::precompute_wigner3j_coefficients)
      .addProperty("size", &Steinhardt::size)
      .addProperty("nlm", &Steinhardt::nlm)
      .endClass()

      .beginClass<PromoleculeDensityShape::InterpolatorParameters>(
          "PromoleculeInterpolatorParameters")
      .addConstructor<void (*)()>()
      .addPropertyReadWrite(
          "num_points",
          &PromoleculeDensityShape::InterpolatorParameters::num_points)
      .addPropertyReadWrite(
          "domain_lower",
          &PromoleculeDensityShape::InterpolatorParameters::domain_lower)
      .addPropertyReadWrite(
          "domain_upper",
          &PromoleculeDensityShape::InterpolatorParameters::domain_upper)
      .endClass()

      .beginClass<RinseParams>("RinseParams")
      .addConstructor<void (*)()>()
      .addPropertyReadWrite("n_max", &RinseParams::n_max)
      .addPropertyReadWrite("l_min", &RinseParams::l_min)
      .addPropertyReadWrite("l_max", &RinseParams::l_max)
      .addPropertyReadWrite("radial_scale", &RinseParams::radial_scale)
      .addPropertyReadWrite("qmax_factor", &RinseParams::qmax_factor)
      .addPropertyReadWrite("monopole_normalisation",
                            &RinseParams::monopole_normalisation)
      .addPropertyReadWrite("log1p", &RinseParams::log1p)
      .addPropertyReadWrite("l2", &RinseParams::l2)
      // Only the volume-uniform basis is reachable from Lua: LuaBridge needs a
      // Stack specialisation per enum, and the other family is a research knob.
      .addProperty("q_max", &RinseParams::q_max)
      .addProperty("q_cutoff", &RinseParams::q_cutoff)
      .addProperty("sin_theta_over_lambda_max",
                   &RinseParams::sin_theta_over_lambda_max)
      .addProperty("num_l_levels", &RinseParams::num_l_levels)
      .addProperty("size", &RinseParams::size)
      .addFunction(
          "fixed_uiso", +[](RinseParams *p, double u) { p->fixed_uiso = u; })
      .addFunction(
          "clear_fixed_uiso", +[](RinseParams *p) { p->fixed_uiso.reset(); })
      .addFunction(
          "l_values",
          +[](const RinseParams *p, lua_State *S) {
            const auto values = p->l_values();
            occ::Vec as_doubles(values.size());
            for (size_t i = 0; i < values.size(); i++)
              as_doubles(i) = values[i];
            return vec_to_table(S, as_doubles);
          })
      .endClass()

      .beginClass<Rinse>("Rinse")
      .addConstructor<void (*)()>()
      .addStaticFunction(
          "new_with_params",
          +[](const RinseParams &params) { return new Rinse(params); })
      .addFunction(
          "power_spectrum",
          +[](const Rinse *r, const Crystal &c, lua_State *S) {
            return mat_to_table(S, (*r)(c));
          })
      .addFunction(
          "compute",
          +[](const Rinse *r, const Crystal &c, lua_State *S) {
            return vec_to_table(S, r->compute(c));
          })
      .addFunction(
          "hash",
          +[](const Rinse *r, const Crystal &c, int num_words) {
            return rinse_hash(r->compute(c), num_words);
          })
      .endClass()

      // Packing similarity (COMPACK). The method is a string ("compack",
      // "rigid" or "overlay"): LuaBridge would need a Stack specialisation
      // for the enum.
      .beginClass<PackingSimilarityOptions>("PackingSimilarityOptions")
      .addConstructor<void (*)()>()
      .addProperty(
          "method",
          +[](const PackingSimilarityOptions *o) -> std::string {
            switch (o->method) {
            case PackingMethod::Compack:
              return "compack";
            case PackingMethod::Rigid:
              return "rigid";
            case PackingMethod::Overlay:
              return "overlay";
            }
            return "";
          },
          +[](PackingSimilarityOptions *o, std::string name) {
            if (name == "compack")
              o->method = PackingMethod::Compack;
            else if (name == "rigid")
              o->method = PackingMethod::Rigid;
            else if (name == "overlay")
              o->method = PackingMethod::Overlay;
            else
              throw std::runtime_error("unknown packing method: " + name);
          })
      .addPropertyReadWrite("n_neighbours",
                            &PackingSimilarityOptions::n_neighbours)
      .addPropertyReadWrite("radius", &PackingSimilarityOptions::radius)
      .addPropertyReadWrite("heavy_only", &PackingSimilarityOptions::heavy_only)
      .addPropertyReadWrite("allow_inversion",
                            &PackingSimilarityOptions::allow_inversion)
      .addPropertyReadWrite("match_tolerance",
                            &PackingSimilarityOptions::match_tolerance)
      .addPropertyReadWrite("distance_tolerance",
                            &PackingSimilarityOptions::distance_tolerance)
      .addPropertyReadWrite("max_rmsd", &PackingSimilarityOptions::max_rmsd)
      .addPropertyReadWrite("max_fit_rmsd",
                            &PackingSimilarityOptions::max_fit_rmsd)
      .endClass()

      // which molecule of a crystal: a unit cell molecule (0-based) and a
      // lattice translation
      .beginClass<MoleculeImage>("MoleculeImage")
      .addProperty("molecule", &MoleculeImage::molecule)
      .addFunction(
          "shift",
          +[](const MoleculeImage *i, lua_State *S) {
            lb::LuaRef t = lb::newTable(S);
            for (int k = 0; k < 3; k++)
              t[k + 1] = i->shift(k);
            return t;
          })
      .endClass()

      .beginClass<PackingMatch>("PackingMatch")
      .addProperty("reference", &PackingMatch::reference)
      .addProperty("candidate", &PackingMatch::candidate)
      .addProperty("rmsd", &PackingMatch::rmsd)
      .addProperty("matched", &PackingMatch::matched)
      .addProperty("reference_image", &PackingMatch::reference_image)
      .addProperty("candidate_image", &PackingMatch::candidate_image)
      .endClass()

      .beginClass<PackingSimilarity>("PackingSimilarity")
      .addProperty("n_matched", &PackingSimilarity::n_matched)
      .addProperty("n_neighbours", &PackingSimilarity::n_neighbours)
      .addProperty("rmsd", &PackingSimilarity::rmsd)
      .addProperty("same_packing", &PackingSimilarity::same_packing)
      .addProperty("inverted", &PackingSimilarity::inverted)
      .addProperty("reference_central", &PackingSimilarity::reference_central)
      .addProperty("candidate_central", &PackingSimilarity::candidate_central)
      .addFunction(
          "matches",
          +[](const PackingSimilarity *p, lua_State *S) {
            lb::LuaRef table = lb::newTable(S);
            for (size_t i = 0; i < p->matches.size(); i++)
              table[static_cast<int>(i + 1)] = p->matches[i];
            return table;
          })
      .addFunction(
          "__tostring",
          +[](const PackingSimilarity *p) {
            return std::to_string(p->n_matched) + "/" +
                   std::to_string(p->n_neighbours) +
                   " rmsd=" + std::to_string(p->rmsd);
          })
      .endClass()

      // a crystal ready to compare: keep one per structure, drop the crystal
      .beginClass<PreparedPacking>("PreparedPacking")
      .addProperty("valid", &PreparedPacking::valid)
      .addProperty("improper_symmetry", &PreparedPacking::improper_symmetry)
      .addProperty("size", &PreparedPacking::size)
      .endClass()

      // compares crystals of one compound, each prepared once
      .beginClass<PackingComparer>("PackingComparer")
      .addConstructor<void (*)(const Crystal &,
                               const PackingSimilarityOptions &)>()
      .addFunction("prepare", &PackingComparer::prepare)
      // compare(a, b [, allow_inversion]) on prepared crystals
      .addFunction(
          "compare",
          +[](const PackingComparer *c, const PreparedPacking &a,
              const PreparedPacking &b, const lb::LuaRef &inversion) {
            std::optional<bool> allow;
            if (inversion.isBool())
              allow = inversion.unsafe_cast<bool>();
            return c->compare(a, b, allow);
          })
      .addFunction(
          "compare_crystals",
          +[](const PackingComparer *c, const Crystal &a, const Crystal &b) {
            return c->compare(a, b);
          })
      .endClass()

      .addFunction(
          "compare_packing",
          +[](const Crystal &a, const Crystal &b,
              const PackingSimilarityOptions &o) {
            return compare_packing(a, b, o);
          })
      .addFunction("has_improper_symmetry", &has_improper_symmetry)

      .endNamespace();
}

} // namespace occ::lua_bindings
