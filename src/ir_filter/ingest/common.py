"""Shared y-axis normalisation."""
from __future__ import annotations

import numpy as np

_FLOOR = 1e-6  # avoid log10(0); corresponds to A = 6


def to_absorbance(y: np.ndarray, yunits: str) -> np.ndarray:
    """Convert transmittance (fraction or %) or absorbance to decadic absorbance."""
    u = yunits.strip().lower()
    y = np.asarray(y, dtype=float)
    if "absorb" in u:
        return y
    if "transmit" in u or u in {"t", "%t", "t%"}:
        if "%" in u or "percent" in u or np.nanmax(y) > 1.5:
            y = y / 100.0
        return -np.log10(np.clip(y, _FLOOR, None))
    raise ValueError(f"Unsupported y units {yunits!r}; expected absorbance or transmittance")
