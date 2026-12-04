"""Single-sheet and stacked transmittance.

Model for a calibrated transmission spectrum measured at thickness d_ref:

    T_meas(λ)  = (1 - R)^2 * T_int(λ, d_ref)          (incoherent, no multiple reflections)
    T_int(λ,d) = 10 ** (-A_int(λ) * d / d_ref)        (Beer–Lambert)
    R          = ((n - 1) / (n + 1))^2                (normal incidence)

So the reflection loss is removed before thickness scaling and added back after.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Confidence, Spectrum

A_SATURATION = 2.5  # measured absorbance above this is treated as detector noise floor
NK_FLAG = "nk_derived"  # spectrum computed from complex refractive index, not a measured %T


def fresnel_R(n: float) -> float:
    return ((n - 1.0) / (n + 1.0)) ** 2


@dataclass
class Transmission:
    wavelength_um: np.ndarray
    T: np.ndarray
    saturated: np.ndarray  # bool mask: value is a bound, not a measurement
    confidence: Confidence


def sheet_transmission(spec: Spectrum, thickness_mm: float, include_fresnel: bool = True) -> Transmission:
    if thickness_mm <= 0:
        raise ValueError("thickness_mm must be > 0")
    A_meas = spec.absorbance
    # n,k-derived spectra are computed, not detector-limited: no saturation floor.
    if NK_FLAG in spec.flags:
        saturated = np.zeros_like(A_meas, dtype=bool)
    else:
        saturated = A_meas >= A_SATURATION

    if spec.calibrated:
        loss = (1.0 - fresnel_R(spec.refractive_index)) ** 2 if include_fresnel else 1.0
        # Work in log space so very large absorbances (n,k data: A ~ 1000 at 1 mm) are not clipped.
        A_int = np.clip(A_meas + np.log10(loss), 0.0, None)
        T = loss * 10.0 ** (-A_int * (thickness_mm / spec.ref_thickness_mm))
        # A saturated point only gives a lower bound on absorbance. Thicker sheet: still
        # (more) blocked, so the bound is safe. Thinner: the true T is unknown.
        if thickness_mm < spec.ref_thickness_mm:
            T = np.where(saturated, np.nan, T)
        return Transmission(spec.wavelength_um, T, saturated, Confidence.calibrated_transmission)

    # Uncalibrated / ATR: relative proxy only. ATR penetration depth ∝ λ, so divide it out,
    # normalise strongest band to A=1 at 1 mm, then scale linearly with thickness.
    A = np.clip(A_meas, 0, None)
    if spec.flags and "atr_approximate" in spec.flags:
        A = A * (spec.wavelength_um.min() / spec.wavelength_um)
    peak = A.max()
    A_norm = A / peak if peak > 0 else A
    T = 10.0 ** (-A_norm * thickness_mm)
    return Transmission(spec.wavelength_um, T, saturated, Confidence.relative_proxy)


def stack(layers: list[Transmission]) -> Transmission:
    """Multiply transmittances on the intersection of the layers' wavelength ranges."""
    if not layers:
        raise ValueError("Need at least one layer")
    lo = max(l.wavelength_um[0] for l in layers)
    hi = min(l.wavelength_um[-1] for l in layers)
    if hi <= lo:
        raise ValueError("Layers share no wavelength coverage")
    grid = np.unique(np.concatenate([l.wavelength_um[(l.wavelength_um >= lo) & (l.wavelength_um <= hi)]
                                     for l in layers]))
    T = np.ones_like(grid)
    sat = np.zeros_like(grid, dtype=bool)
    for l in layers:
        T = T * np.interp(grid, l.wavelength_um, l.T)
        sat |= np.interp(grid, l.wavelength_um, l.saturated.astype(float)) > 0.5
    conf = (Confidence.calibrated_transmission
            if all(l.confidence is Confidence.calibrated_transmission for l in layers)
            else Confidence.relative_proxy)
    return Transmission(grid, T, sat, conf)
