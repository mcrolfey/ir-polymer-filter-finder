"""Spectral weighting: detector relative response x light-source spectrum.

A flat band average treats every wavelength equally. A real camera does not: a silicon sensor sees
850 nm at about half its peak and 1000 nm hardly at all. Weighting the band mean by what the detector
(and, for pass bands, the light source) actually delivers turns "passes 82 %" into "the camera
receives 82 % of the signal it would get with no filter".

The detector curves are TYPICAL shapes (relative, peak = 1) for each detector class, not a specific
part's datasheet. Photon detectors (Si, InGaAs, InSb) count photons, so the source is weighted as
photon flux (power x wavelength); thermal detectors (microbolometer, Golay) respond to power.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- detectors
# (wavelength_um, relative response per photon / per watt for thermal); linear interpolation, 0 outside.
_DETECTOR_CURVES: dict[str, tuple[bool, list[tuple[float, float]]]] = {
    # key: (photon_detector, curve)
    "rgb_ir_cut": (True, [(0.38, 0.0), (0.40, 0.25), (0.45, 0.75), (0.53, 1.0), (0.60, 0.85), (0.65, 0.5),
                          (0.68, 0.15), (0.70, 0.02), (0.72, 0.0)]),
    "silicon_no_ir_cut": (True, [(0.33, 0.0), (0.35, 0.25), (0.40, 0.55), (0.50, 0.85), (0.60, 1.0),
                                 (0.70, 0.95), (0.80, 0.75), (0.85, 0.6), (0.90, 0.45), (0.95, 0.3),
                                 (1.00, 0.12), (1.05, 0.03), (1.10, 0.0)]),
    "ingaas": (True, [(0.88, 0.0), (0.90, 0.6), (1.00, 0.8), (1.10, 0.9), (1.30, 0.95), (1.50, 1.0),
                      (1.60, 0.9), (1.65, 0.6), (1.70, 0.1), (1.72, 0.0)]),
    "ingaas_extended": (True, [(0.88, 0.0), (0.90, 0.5), (1.20, 0.75), (1.60, 0.9), (2.00, 1.0),
                               (2.30, 0.9), (2.45, 0.5), (2.50, 0.1), (2.55, 0.0)]),
    "mwir_insb": (True, [(2.95, 0.0), (3.05, 0.9), (4.00, 0.95), (4.90, 1.0), (5.05, 0.0)]),
    "lwir_microbolometer": (False, [(7.3, 0.0), (7.5, 0.6), (8.0, 0.9), (9.0, 1.0), (12.0, 1.0),
                                    (13.0, 0.85), (14.0, 0.5), (14.3, 0.0)]),
    "thz": (False, [(29.0, 0.0), (30.0, 1.0), (3000.0, 1.0), (3100.0, 0.0)]),
}

# ---------------------------------------------------------------- light sources
_H, _C, _K = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def _planck(lam_um: np.ndarray, T: float) -> np.ndarray:
    lam = lam_um * 1e-6
    x = np.clip(_H * _C / (lam * _K * T), None, 700)
    return 1.0 / (lam ** 5 * np.expm1(x))


def _gauss(lam_um: np.ndarray, peak_um: float, fwhm_um: float) -> np.ndarray:
    return np.exp(-4 * np.log(2) * ((lam_um - peak_um) / fwhm_um) ** 2)


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    kind: str  # "blackbody" | "led"
    a: float  # temperature K, or peak um
    b: float = 0.0  # FWHM um for LEDs

    def power(self, lam_um: np.ndarray) -> np.ndarray:
        if self.kind == "blackbody":
            return _planck(lam_um, self.a)
        return _gauss(lam_um, self.a, self.b)


SOURCES: dict[str, Source] = {s.key: s for s in [
    Source("sun", "Sunlight (5800 K blackbody, no atmosphere)", "blackbody", 5778),
    Source("halogen", "Halogen / incandescent lamp (3000 K)", "blackbody", 3000),
    Source("led_850", "850 nm IR LED (FWHM 40 nm)", "led", 0.850, 0.040),
    Source("led_940", "940 nm IR LED (FWHM 50 nm)", "led", 0.940, 0.050),
    Source("sled_1550", "1550 nm SLED / LED (FWHM 60 nm)", "led", 1.550, 0.060),
    Source("hot_773k", "Hot object, 500 °C (773 K blackbody)", "blackbody", 773),
    Source("body_310k", "Human body / room-temperature scene (310 K)", "blackbody", 310),
]}

MIN_RELATIVE_WEIGHT = 0.01  # band gets flat averaging if the weight never reaches 1 % of its in-band peak


def detector_response(sensor: str, lam_um: np.ndarray) -> tuple[np.ndarray, bool]:
    photon, pts = _DETECTOR_CURVES[sensor]
    x, y = np.array(pts).T
    return np.interp(lam_um, x, y, left=0.0, right=0.0), photon


def band_weight(lam_um: np.ndarray, kind: str, sensor: str | None, source: str | None) -> tuple[np.ndarray | None, str]:
    """Weights on `lam_um` for one band, or (None, reason) when flat averaging should be used.

    Pass bands: detector x source. Stop bands: detector only, because what must be blocked is usually
    ambient light, not the chosen source.
    """
    if not sensor and not source:
        return None, ""
    w = np.ones_like(lam_um)
    photon = True
    parts = []
    if sensor:
        r, photon = detector_response(sensor, lam_um)
        w = w * r
        parts.append("detector response")
    if source and kind == "pass":
        p = SOURCES[source].power(lam_um)
        w = w * (p * lam_um if photon else p)
        parts.append("light source")
    if not np.isfinite(w).all() or w.max() <= 0:
        return None, "detector/source has no response in this band: flat average used"
    w = w / w.max()
    if (w > MIN_RELATIVE_WEIGHT).mean() < 0.02:
        return None, "detector/source response is negligible here: flat average used"
    return w, " x ".join(parts)


def describe() -> dict:
    return {"sources": [{"key": s.key, "label": s.label} for s in SOURCES.values()],
            "detector_curves": {k: {"photon_detector": p, "points_um": pts}
                                for k, (p, pts) in _DETECTOR_CURVES.items()}}
