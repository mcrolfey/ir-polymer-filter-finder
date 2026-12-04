"""Synthetic spectra with known answers, for tests and for demoing the servers with no real data.

These are NOT real polymer spectra. Every entry is flagged `synthetic`.
"""
from __future__ import annotations

import numpy as np

from ..engine.models import MeasurementMode, Spectrum


def gaussian_bands(wl: np.ndarray, bands: list[tuple[float, float, float]]) -> np.ndarray:
    """Sum of (centre_um, fwhm_um, peak_absorbance) Gaussians."""
    A = np.zeros_like(wl)
    for c, fwhm, peak in bands:
        A += peak * np.exp(-4 * np.log(2) * ((wl - c) / fwhm) ** 2)
    return A


def edge(wl: np.ndarray, at_um: float, width_um: float, a_max: float, rising: bool) -> np.ndarray:
    s = 1 / (1 + np.exp(-(wl - at_um) / width_um))
    return a_max * (s if rising else 1 - s)


def demo_library() -> list[Spectrum]:
    wl = np.linspace(0.35, 25.0, 6000)
    loss = 0.0177  # -log10((1 - R)^2) for n = 1.5: the reflection floor in measured A
    make = lambda pid, name, A, **kw: Spectrum(pid, name, wl, A + loss, kw.pop("mode", MeasurementMode.transmission),
                                               ref_thickness_mm=kw.pop("d", 1.0), flags=["synthetic"], **kw)
    return [
        make("SYN-LP1", "Synthetic long-pass (visible-black, NIR-clear)",
             edge(wl, 0.78, 0.01, 4.0, rising=False) + gaussian_bands(wl, [(1.72, 0.05, 0.1), (3.4, 0.2, 2.0)])),
        make("SYN-SP1", "Synthetic short-pass (clear to ~1.1 µm, IR-opaque)",
             edge(wl, 1.15, 0.02, 3.0, rising=True)),
        make("SYN-CLR", "Synthetic broadband-clear", np.full_like(wl, 0.01)),
        make("SYN-LWIR", "Synthetic LWIR-window (PE-like)",
             gaussian_bands(wl, [(3.45, 0.15, 3.0), (6.8, 0.1, 1.5), (13.8, 0.2, 1.0)])),
        Spectrum("SYN-ATR", "Synthetic ATR-only entry", wl,
                 gaussian_bands(wl, [(5.8, 0.1, 0.6), (8.0, 0.4, 0.4)]), MeasurementMode.atr_ftir,
                 flags=["synthetic"]),
    ]
