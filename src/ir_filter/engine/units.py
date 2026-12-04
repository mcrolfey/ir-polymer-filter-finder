"""Spectral unit conversion. Canonical unit is wavelength in microns."""
from __future__ import annotations

import re
from typing import Literal

import numpy as np

Unit = Literal["um", "nm", "cm-1"]

_UNIT_ALIASES = {
    "um": "um", "µm": "um", "μm": "um", "micron": "um", "microns": "um", "micrometers": "um",
    "micrometres": "um",
    "nm": "nm", "nanometers": "nm", "nanometres": "nm",
    "cm-1": "cm-1", "cm^-1": "cm-1", "cm⁻¹": "cm-1", "1/cm": "cm-1", "wavenumber": "cm-1",
    "wavenumbers": "cm-1",
}


def canonical_unit(unit: str) -> Unit:
    key = unit.strip().lower().replace(" ", "")
    if key not in _UNIT_ALIASES:
        raise ValueError(f"Unknown spectral unit: {unit!r}")
    return _UNIT_ALIASES[key]  # type: ignore[return-value]


def to_um(x, unit: str):
    """Convert value(s) in `unit` to microns. Wavenumber 0 is rejected."""
    u = canonical_unit(unit)
    arr = np.asarray(x, dtype=float)
    if u == "um":
        out = arr
    elif u == "nm":
        out = arr / 1000.0
    else:
        if np.any(arr <= 0):
            raise ValueError("Wavenumbers must be > 0")
        out = 1e4 / arr
    return out if out.ndim else float(out)


def from_um(x, unit: str):
    u = canonical_unit(unit)
    arr = np.asarray(x, dtype=float)
    if u == "um":
        out = arr
    elif u == "nm":
        out = arr * 1000.0
    else:
        if np.any(arr <= 0):
            raise ValueError("Wavelengths must be > 0")
        out = 1e4 / arr
    return out if out.ndim else float(out)


def band_to_um(low: float, high: float, unit: str) -> tuple[float, float]:
    """Convert a band to an ascending (low, high) micron tuple.

    Wavenumber bands invert order, so the result is always sorted.
    """
    a, b = to_um(low, unit), to_um(high, unit)
    lo, hi = sorted((float(a), float(b)))
    if lo <= 0:
        raise ValueError("Band edges must be positive")
    return lo, hi


_BAND_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(?P<hi>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>µm|μm|um|microns?|nm|cm\^?-1|cm⁻¹|1/cm)",
    re.IGNORECASE,
)


def find_bands(text: str) -> list[tuple[float, float]]:
    """Deterministically extract every 'a-b unit' band in free text, in microns."""
    return [band_to_um(float(m["lo"]), float(m["hi"]), m["unit"]) for m in _BAND_RE.finditer(text)]
