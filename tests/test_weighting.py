import numpy as np
import pytest

from ir_filter import tools
from ir_filter.engine.models import PassBand, StopBand
from ir_filter.engine.optics import Transmission
from ir_filter.engine.response import SOURCES, _DETECTOR_CURVES, band_weight
from ir_filter.engine.scoring import band_metrics
from ir_filter.engine.sensors import SENSORS


def _tr(T_fn):
    wl = np.linspace(0.3, 3.0, 3000)
    return Transmission(wavelength_um=wl, T=T_fn(wl), saturated=np.zeros_like(wl, bool),
                        confidence="calibrated_transmission")


def test_every_sensor_has_a_response_curve():
    assert set(SENSORS) == set(_DETECTOR_CURVES)


def test_silicon_weighting_discounts_the_long_wavelength_end():
    # filter transmits only 950-1050 nm; silicon barely sees that, so weighted T < flat T
    tr = _tr(lambda wl: np.where(wl > 0.95, 1.0, 0.0))
    b = band_metrics(tr, PassBand(low_um=0.85, high_um=1.05), sensor="silicon_no_ir_cut")
    assert b.flat_mean_T == pytest.approx(0.5, abs=0.02)
    assert b.mean_T < 0.25 and "detector response" in b.weighting


def test_led_concentrates_weight_on_its_peak():
    # dip at 850 nm only: flat average hardly notices, an 850 nm LED sees it fully
    tr = _tr(lambda wl: np.where(np.abs(wl - 0.85) < 0.02, 0.1, 0.9))
    flat = band_metrics(tr, PassBand(low_um=0.75, high_um=0.95))
    led = band_metrics(tr, PassBand(low_um=0.75, high_um=0.95), sensor="silicon_no_ir_cut", source="led_850")
    assert flat.mean_T > 0.7 and flat.flat_mean_T is None and flat.weighting == ""
    assert led.mean_T < 0.5 and "light source" in led.weighting


def test_stop_bands_ignore_the_light_source():
    w, how = band_weight(np.linspace(0.4, 0.7, 50), "stop", "silicon_no_ir_cut", "led_850")
    assert "light source" not in how and w is not None


def test_band_outside_detector_falls_back_to_flat():
    tr = _tr(lambda wl: np.full_like(wl, 0.5))
    b = band_metrics(tr, StopBand(low_um=2.0, high_um=2.5), sensor="silicon_no_ir_cut")
    assert b.mean_T == pytest.approx(0.5) and b.weighting == "" and "flat average" in b.note


def test_tools_accept_light_source_and_toggle():
    kw = dict(pass_bands_um=[[0.8, 0.9]], stop_bands_um=[[0.4, 0.6]], sensor="silicon_no_ir_cut", top_k=3)
    on = tools.screen_single_polymers(**kw, light_source="led_850")
    off = tools.screen_single_polymers(**kw, light_source="led_850", spectral_weighting=False)
    assert on["candidates"][0]["bands"][0].get("weighting")
    assert not off["candidates"][0]["bands"][0].get("weighting")
    with pytest.raises(ValueError):
        tools.build_spec([[0.8, 0.9]], light_source="laser_pointer")
    assert set(SOURCES) >= {"sun", "led_850", "body_310k"}
