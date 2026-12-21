"""Canonical store: SQLite metadata + one compressed .npz per spectrum (native axis kept).

Swap SQLite for DuckDB/Parquet later if the library grows past ~10k spectra; the
`Library` interface stays the same.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from .engine.models import Spectrum

_SCHEMA = """
CREATE TABLE IF NOT EXISTS polymers (
    polymer_id TEXT PRIMARY KEY, name TEXT, family TEXT, additives TEXT, source TEXT,
    mode TEXT, ref_thickness_mm REAL, refractive_index REAL, flags TEXT,
    min_um REAL, max_um REAL
);
"""


class Library:
    def __init__(self, spectra: list[Spectrum] | None = None):
        self._by_id: dict[str, Spectrum] = {}
        for s in spectra or []:
            self.add(s)

    def add(self, s: Spectrum) -> None:
        if s.polymer_id in self._by_id:
            raise ValueError(f"Duplicate polymer_id {s.polymer_id}")
        self._by_id[s.polymer_id] = s

    def __len__(self) -> int:
        return len(self._by_id)

    def all(self) -> list[Spectrum]:
        return list(self._by_id.values())

    def get(self, polymer_id: str) -> Spectrum:
        try:
            return self._by_id[polymer_id]
        except KeyError:
            raise KeyError(f"Unknown polymer_id {polymer_id!r}") from None

    def save(self, root: str | Path) -> None:
        root = Path(root)
        (root / "arrays").mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(root / "index.sqlite")) as db, db:  # close: Windows locks open files
            db.executescript(_SCHEMA)
            for s in self._by_id.values():
                db.execute("INSERT OR REPLACE INTO polymers VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                    s.polymer_id, s.name, s.family, s.additives, s.source, s.mode.value,
                    s.ref_thickness_mm, s.refractive_index, json.dumps(s.flags), *s.coverage_um))
                np.savez_compressed(root / "arrays" / f"{s.polymer_id}.npz",
                                    wavelength_um=s.wavelength_um, absorbance=s.absorbance)

    @classmethod
    def load(cls, root: str | Path) -> "Library":
        root = Path(root)
        lib = cls()
        with closing(sqlite3.connect(root / "index.sqlite")) as db:
            db.row_factory = sqlite3.Row
            for r in db.execute("SELECT * FROM polymers"):
                with np.load(root / "arrays" / f"{r['polymer_id']}.npz") as arr:
                    wl, absorb = arr["wavelength_um"], arr["absorbance"]
                lib.add(Spectrum(
                    polymer_id=r["polymer_id"], name=r["name"], wavelength_um=wl,
                    absorbance=absorb, mode=r["mode"], ref_thickness_mm=r["ref_thickness_mm"],
                    refractive_index=r["refractive_index"], family=r["family"] or "",
                    additives=r["additives"] or "", source=r["source"] or "", flags=json.loads(r["flags"])))
        return lib
