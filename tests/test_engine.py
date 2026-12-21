import numpy as np
import pytest

from ir_filter.engine.models import Confidence, FilterSpec, MeasurementMode, PassBand, Spectrum, StopBand
from ir_filter.engine.optics import A_SATURATION, fresnel_R, sheet_transmission, stack
from ir_filter.engine.scoring import band_metrics, screen_single, screen_stacks
from ir_filter.engine.sensors import check_bands, guess_sensor
from ir_filter.engine.units import band_to_um, find_bands, from_um, to_um
from ir_filter.ingest.synthetic import demo_library

WL = np.linspace(0.4, 25, 3000)


def flat(A, d=1.0, mode=MeasurementMode.transmission, pid="X"):
    return Spectrum(pid, pid, WL, np.full_like(WL, A), mode, ref_thickness_mm=d)


# --- units -------------------------------------------------------------------
def test_unit_round_trips():
    assert to_um(1000, "cm-1") == pytest.approx(10.0)
    assert to_um(850, "nm") == pytest.approx(0.85)
    assert from_um(to_um(2345.6, "cm⁻¹"), "cm-1") == pytest.approx(2345.6)
    assert band_to_um(4000, 2000, "cm-1") == pytest.approx((2.5, 5.0))


def test_find_bands_mixed_units():
    assert find_bands("pass 850-950 nm, block 4000 to 2500 cm-1 and 8–14 µm") == [
        pytest.approx((0.85, 0.95)), pytest.approx((2.5, 4.0)), pytest.approx((8.0, 14.0))]


def test_zero_wavenumber_rejected():
    with pytest.raises(ValueError):
        to_um(0, "cm-1")


# --- optics ------------------------------------------------------------------
@pytest.mark.parametrize("fresnel", [True, False])
def test_beer_lambert_identity_at_reference_thickness(fresnel):
    A = 0.3 + 0.5 * np.sin(WL) ** 2
    s = Spectrum("S", "S", WL, A, "transmission", ref_thickness_mm=2.0)
    tr = sheet_transmission(s, 2.0, include_fresnel=fresnel)
    assert np.allclose(tr.T, 10 ** -A)


def test_fresnel_removed_before_scaling():
    loss = (1 - fresnel_R(1.5)) ** 2
    A_int = 0.5
    s = flat(A_int - np.log10(loss), d=1.0)  # measured = internal + reflection
    T2 = sheet_transmission(s, 2.0).T
    assert np.allclose(T2, loss * 10 ** (-2 * A_int))
    # Naive scaling (no Fresnel) would over-attenuate:
    assert sheet_transmission(s, 2.0, include_fresnel=False).T[0] < T2[0]


def test_saturation_thinner_is_unknown_thicker_is_bound():
    s = flat(A_SATURATION + 0.5)
    assert np.isnan(sheet_transmission(s, 0.5).T).all()
    assert (sheet_transmission(s, 2.0).T < 1e-3).all()


def test_zero_thickness_rejected():
    with pytest.raises(ValueError):
        sheet_transmission(flat(0.1), 0.0)


def test_atr_is_relative_proxy():
    s = flat(0.2, mode=MeasurementMode.atr_ftir)
    assert "atr_approximate" in s.flags
    assert sheet_transmission(s, 1.0).confidence is Confidence.relative_proxy


def test_stack_multiplies():
    a, b = sheet_transmission(flat(0.3), 1.0), sheet_transmission(flat(0.2), 1.0)
    assert np.allclose(stack([a, b]).T, a.T * b.T)


# --- scoring -----------------------------------------------------------------
def test_band_outside_coverage_reports_no_data():
    s = Spectrum("S", "S", np.linspace(2.5, 25, 100), np.zeros(100), "transmission", ref_thickness_mm=1)
    r = band_metrics(sheet_transmission(s, 1.0), PassBand(low_um=0.8, high_um=1.0))
    assert r.mean_T is None and not r.passed and r.coverage == 0


def test_spec_validation():
    with pytest.raises(ValueError):
        FilterSpec()
    with pytest.raises(ValueError):
        PassBand(low_um=1.0, high_um=0.9)


NIR_SPEC = FilterSpec(pass_bands=[PassBand(low_um=0.85, high_um=1.0, min_mean_T=0.7)],
                      stop_bands=[StopBand(low_um=0.45, high_um=0.68, max_mean_T=0.01)],
                      allow_relative_proxy=False)


def test_single_screen_finds_long_pass():
    top = screen_single(demo_library(), NIR_SPEC)[0]
    assert top.ids == ["SYN-LP1"] and top.passed_all


def test_narrow_band_needs_stack():
    spec = FilterSpec(pass_bands=[PassBand(low_um=0.85, high_um=1.0, min_mean_T=0.6)],
                      stop_bands=[StopBand(low_um=0.45, high_um=0.68, max_mean_T=0.01),
                                  StopBand(low_um=1.3, high_um=2.5, max_mean_T=0.01)],
                      allow_relative_proxy=False)
    assert not any(r.passed_all for r in screen_single(demo_library(), spec))
    top = screen_stacks(demo_library(), spec)[0]
    assert top.passed_all and set(top.ids) == {"SYN-LP1", "SYN-SP1"}


# --- sensors -----------------------------------------------------------------
def test_sensor_mismatch_flagged_with_alternatives():
    r = check_bands(guess_sensor("standard silicon CMOS camera"), [(3.0, 5.0)])
    assert not r["all_compatible"]
    assert "mwir_insb" in r["bands"][0]["alternative_sensors"]


def test_partial_coverage_reports_metrics_but_never_passes():
    s = Spectrum("S", "S", np.linspace(2.0, 12.0, 200), np.zeros(200), "transmission", ref_thickness_mm=1)
    r = band_metrics(sheet_transmission(s, 1.0), PassBand(low_um=8.0, high_um=14.0, min_mean_T=0.1))
    assert r.mean_T is not None and not r.passed and r.note.startswith("PARTIAL")


def test_partial_coverage_ranks_below_full_coverage():
    full = Spectrum("FULL", "full", np.linspace(0.3, 2.0, 200), np.full(200, 0.05), "transmission", ref_thickness_mm=1)
    part = Spectrum("PART", "part", np.linspace(0.9, 2.0, 200), np.zeros(200), "transmission", ref_thickness_mm=1)
    spec = FilterSpec(pass_bands=[PassBand(low_um=0.8, high_um=1.2, min_mean_T=0.5)], thicknesses_mm=[1.0])
    assert [r.ids[0] for r in screen_single([part, full], spec)] == ["FULL", "PART"]


def test_relative_proxy_never_meets_spec():
    s = Spectrum("ATR", "atr", WL, np.zeros_like(WL), MeasurementMode.atr_ftir)
    spec = FilterSpec(pass_bands=[PassBand(low_um=1.0, high_um=2.0, min_mean_T=0.5)], thicknesses_mm=[1.0])
    r = screen_single([s], spec)[0]
    assert all(b.passed for b in r.bands) and not r.passed_all


def test_terahertz_sensor_is_recognised():
    from ir_filter.engine.sensors import SENSORS, check_bands, guess_sensor
    assert guess_sensor("a terahertz imager") == "thz" and guess_sensor("thermal camera") == "lwir_microbolometer"
    assert SENSORS["thz"].low_um == 30.0 and check_bands("thz", [(100.0, 300.0)])["all_compatible"]


# --- thickness sweep refinement -------------------------------------------------
def _step_spectrum():
    """A_stop=1.5 (400-700 nm), A_pass=0.15 (else): stop margin reaches 1 only at ~1.33 mm,
    pass margin decays afterwards, so the score peaks strictly between grid points."""
    wl = np.linspace(0.3, 2.0, 2000)
    A = np.where((wl >= 0.4) & (wl <= 0.7), 1.5, 0.15) + 0.0177  # + two-surface reflection floor
    return Spectrum("STEP", "step", wl, A, "transmission", ref_thickness_mm=1.0)


def test_refinement_recovers_interior_optimum():
    spec = FilterSpec(pass_bands=[PassBand(low_um=0.85, high_um=0.95, min_mean_T=0.9)],
                      stop_bands=[StopBand(low_um=0.4, high_um=0.7, max_mean_T=0.01)],
                      thicknesses_mm=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0])
    grid = screen_single([_step_spectrum()], spec, top_k=1, refine=False)[0]
    fine = screen_single([_step_spectrum()], spec, top_k=1, refine=True)[0]
    assert fine.score > grid.score
    assert 1.0 < fine.thicknesses_mm[0] < 2.0  # the true optimum, between two grid points


def test_refinement_never_worsens():
    spec = FilterSpec(pass_bands=[PassBand(low_um=0.85, high_um=0.95, min_mean_T=0.7)],
                      stop_bands=[StopBand(low_um=0.4, high_um=0.7, max_mean_T=0.01)])
    for s in demo_library():
        g = screen_single([s], spec, top_k=1, refine=False)[0]
        f = screen_single([s], spec, top_k=1, refine=True)[0]
        assert f.score >= g.score - 1e-9


def test_triple_search_caps_thickness_grid():
    from ir_filter.engine.scoring import thickness_grid
    wide = [0.025, 0.05, 0.1, 0.125, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10]
    spec = FilterSpec(pass_bands=[PassBand(low_um=0.85, high_um=0.95)], thicknesses_mm=wide)
    assert thickness_grid(spec, 2) == wide
    capped = thickness_grid(spec, 3)
    assert len(capped) <= 8 and capped[0] == wide[0] and capped[-1] == wide[-1]
    assert capped == sorted(capped)
