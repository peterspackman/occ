from pathlib import Path

import pytest

from occpy import (
    Crystal,
    PackingMethod,
    PackingSimilarityOptions,
    compare_packing,
    has_improper_symmetry,
)

DATA = Path(__file__).resolve().parents[3] / "tests" / "data" / "compack"

pytestmark = pytest.mark.skipif(
    not DATA.exists(), reason="needs the occ source tree's packing fixtures"
)


def crystal(name):
    return Crystal.from_cif_file(str(DATA / f"{name}.cif"))


def options(method, inversion=True):
    opts = PackingSimilarityOptions()
    opts.method = method
    opts.allow_inversion = inversion
    return opts


@pytest.mark.parametrize(
    "method", [PackingMethod.Compack, PackingMethod.Rigid, PackingMethod.Overlay]
)
def test_inversion_related_minima_are_the_same_packing(method):
    result = compare_packing(crystal("acetic-a"), crystal("acetic-b"), options(method))
    assert result.same_packing
    assert result.n_matched == result.n_neighbours == 15
    assert result.inverted
    assert len(result.matches) == 15


def test_swapped_carboxyls_are_a_different_packing():
    a, b = crystal("acetic-carboxyl-a"), crystal("acetic-carboxyl-b")
    # klasp's and cebuns's counts
    assert compare_packing(a, b, options(PackingMethod.Rigid)).n_matched == 1
    assert compare_packing(a, b, options(PackingMethod.Overlay)).n_matched == 3


def test_p21c_has_improper_symmetry():
    assert has_improper_symmetry(crystal("acetic-a"))


def test_a_comparer_prepares_each_structure_once():
    from occpy import PackingComparer

    a, b = crystal("acetic-a"), crystal("acetic-b")
    comparer = PackingComparer(a, options(PackingMethod.Rigid))
    pa, pb = comparer.prepare(a), comparer.prepare(b)
    assert pa.valid and pa.improper_symmetry and pa.size == 4
    result = comparer.compare(pa, pb)
    assert result.same_packing and result.inverted
    # the inversion-related environment matches properly without it
    proper = comparer.compare(pa, pb, allow_inversion=False)
    assert proper.same_packing and not proper.inverted
    # which molecules matched
    assert result.reference_central.molecule >= 0
    assert all(m.candidate_image.molecule >= 0 for m in result.matches)
