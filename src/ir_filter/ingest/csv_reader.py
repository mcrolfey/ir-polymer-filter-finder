"""Two-column CSV reader (x, y). Units are given explicitly: never guessed from numbers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..engine.models import Spectrum
from ..engine.units import to_um
from .common import to_absorbance


def read_csv(path: str | Path, *, polymer_id: str, name: str, xunits: str, yunits: str,
             mode: str, x_col: int = 0, y_col: int = 1, delimiter: str = ",", **meta) -> Spectrum:
    path = Path(path)
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        parts = [p.strip() for p in line.split(delimiter)]
        try:
            rows.append((float(parts[x_col]), float(parts[y_col])))
        except (ValueError, IndexError):
            continue  # header / comment lines
    if len(rows) < 2:
        raise ValueError(f"{path}: fewer than 2 numeric rows")
    arr = np.array(rows)
    return Spectrum(polymer_id=polymer_id, name=name, wavelength_um=to_um(arr[:, 0], xunits),
                    absorbance=to_absorbance(arr[:, 1], yunits), mode=mode,
                    source=meta.pop("source", path.name), **meta)
