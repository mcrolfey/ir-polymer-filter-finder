import numpy as np
import pytest

from ir_filter.engine.optics import fresnel_R, sheet_transmission
from ir_filter.ingest.nk import nk_to_spectrum, parse_refractiveindex_yml
from ir_filter.store import Library
from ir_filter.tools import DEFAULT_LIBRARY

YML = """# comment
REFERENCES: |
    A. Author. <a href="x">Journal</a>
COMMENTS: |
    Test grade.
DATA:
  - type: tabulated nk
    data: |
        0.50 1.50 1.0E-07
        1.00 1.49 1.0E-06
        3.40 1.45 0.5
        10.0 1.40 1.0E-03
"""


def test_parse_yml():
    d = parse_refractiveindex_yml(YML)
    assert list(d["wavelength_um"]) == [0.5, 1.0, 3.4, 10.0]
    assert d["references"] == "A. Author. Journal" and d["comments"] == "Test grade."


def test_formula_datasets_rejected():
    with pytest.raises(ValueError):
        parse_refractiveindex_yml("DATA:\n  - type: formula 2\n    coefficients: 1 2 3\n")


@pytest.mark.parametrize("d_mm", [0.01, 0.5, 1.0, 3.0])
def test_nk_transmission_matches_closed_form(d_mm):
    wl = np.array([0.5, 1.0, 3.4, 10.0])
    k = np.array([1e-7, 1e-6, 0.5, 1e-3])
    s = nk_to_spectrum(wl, np.full(4, 1.5), k, polymer_id="T", name="T")
    expected = (1 - fresnel_R(1.5)) ** 2 * np.exp(-4 * np.pi * k / wl * d_mm * 1000)
    assert np.allclose(sheet_transmission(s, d_mm).T, expected, rtol=1e-9, atol=1e-300)


def test_nk_strong_band_not_clipped_for_thin_films():
    # k = 0.5 at 3.4 µm gives A ~ 800 at 1 mm; a 1 µm film must still transmit ~16%.
    s = nk_to_spectrum([3.3, 3.4, 3.5], [1.5] * 3, [0.0, 0.5, 0.0], polymer_id="T", name="T")
    T = sheet_transmission(s, 0.001).T[1]
    assert T == pytest.approx(0.9216 * np.exp(-4 * np.pi * 0.5 / 3.4), rel=1e-3)
    assert not sheet_transmission(s, 0.001).saturated.any()


@pytest.mark.skipif(not (DEFAULT_LIBRARY / "index.sqlite").exists(), reason="run scripts/build_library.py")
def test_real_library_matches_known_visible_transmission():
    lib = Library.load(DEFAULT_LIBRARY)

    def vis(pid):
        tr = sheet_transmission(lib.get(pid), 3.0)
        m = (tr.wavelength_um >= 0.45) & (tr.wavelength_um <= 0.65)
        return tr.T[m].mean()

    assert vis("PMMA-ZHANG-MITSUBISHI") == pytest.approx(0.92, abs=0.02)  # datasheet ~92 %
    assert vis("PC-ZHANG") == pytest.approx(0.885, abs=0.02)  # datasheet ~88-89 %


SPLIT = """DATA:
  - type: tabulated n
    data: |
        0.4 1.80
        1.0 1.70
  - type: tabulated k
    data: |
        0.5 1.0E-03
        0.8 2.0E-05
"""


def test_split_n_and_k_blocks_interpolate_n_onto_k_grid():
    d = parse_refractiveindex_yml(SPLIT)
    assert list(d["wavelength_um"]) == [0.5, 0.8]
    assert d["n"] == pytest.approx([1.7833, 1.7333], abs=1e-3)
    assert d["k"] == pytest.approx([1e-3, 2e-5])
