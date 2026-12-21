"""User-uploaded spectra: parse, validate, store separately from the built library.

Uploads live in data/user/library (IRFF_USER_LIBRARY overrides), so rebuilding the public
library never touches them. A spectrum with a known sample thickness measured in transmission
is *calibrated*: the engine rescales it to any thickness exactly like the n,k data.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import numpy as np

from .engine.models import MeasurementMode, Spectrum
from .engine.units import to_um
from .ingest.common import to_absorbance
from .ingest.jcamp import parse_jcamp_text
from .store import Library

_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "user" / "library"


def user_dir() -> Path:
    """Read on every call so tests and IRFF_USER_LIBRARY changes take effect immediately."""
    return Path(os.environ.get("IRFF_USER_LIBRARY", _DEFAULT_DIR))
MAX_BYTES = 5_000_000
MIN_POINTS = 20
USER_FLAG = "user_measured"


# ------------------------------------------------------------------ parsing
def _numbers(line: str) -> list[float] | None:
    """Split one data line on comma / semicolon / tab / whitespace; handles '1,23;4,56' decimal commas."""
    s = line.strip()
    if not s or s[0] in "#%;/!" or s.startswith("##"):
        return None
    if ";" in s:  # European CSV: ';' separates, ',' is the decimal mark
        parts = [p.replace(",", ".") for p in s.split(";")]
    elif "\t" in s:
        parts = s.split("\t")
    elif "," in s:
        parts = s.split(",")
    else:
        parts = s.split()
    try:
        vals = [float(p.strip().strip('"')) for p in parts if p.strip()]
    except ValueError:
        return None
    return vals if len(vals) >= 2 else None


def _guess_xunits(x: np.ndarray) -> str:
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if lo >= 200 and hi <= 15000 and hi > 1000:
        return "cm-1"  # typical FTIR axis 400-4000 (or NIR 4000-12500) cm-1
    if lo >= 150 and hi <= 3000:
        return "nm"
    return "um"


def _guess_yunits(y: np.ndarray) -> str:
    hi = float(np.nanpercentile(y, 99))
    if hi > 1.5 and hi <= 120:
        return "transmittance_percent"
    if np.nanmin(y) >= -0.05 and hi <= 1.05:
        return "transmittance_fraction"  # could also be low absorbance: the user confirms
    return "absorbance"


def read_upload(content: bytes, filename: str) -> dict:
    """Raw x/y plus detected format and unit guesses. Nothing is converted yet."""
    if len(content) > MAX_BYTES:
        raise ValueError(f"File is larger than {MAX_BYTES // 1_000_000} MB.")
    text = content.decode("utf-8", errors="replace")
    info: dict = {"filename": filename, "warnings": []}
    if "##XYDATA" in text.upper() or text.lstrip().startswith("##"):
        header, x, y = parse_jcamp_text(text)
        info["format"] = "JCAMP-DX"
        xu = header.get("XUNITS", "").upper()
        info["xunits_guess"] = {"1/CM": "cm-1", "MICROMETERS": "um", "MICRONS": "um", "NANOMETERS": "nm"}.get(xu) \
            or _guess_xunits(x)
        yu = header.get("YUNITS", "").upper()
        info["yunits_guess"] = "absorbance" if "ABSORB" in yu else (
            _guess_yunits(y) if "TRANSMIT" in yu or not yu else _guess_yunits(y))
        info["title"] = header.get("TITLE", "")
        tech = (header.get("SAMPLINGPROCEDURE", "") + " " + header.get("SPECTROMETER/DATASYSTEM", "")).lower()
        info["technique_guess"] = "atr_ftir" if "atr" in tech else "transmission"
    else:
        rows = [r for r in (_numbers(l) for l in text.splitlines()) if r]
        if not rows:
            raise ValueError("No numeric data found. Expected two columns: wavelength/wavenumber and signal.")
        width = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
        if width > 2:
            info["warnings"].append(f"{width} columns found; using the first two (x, y).")
        arr = np.array([r[:2] for r in rows if len(r) >= 2], float)
        x, y = arr[:, 0], arr[:, 1]
        info["format"] = "CSV/text"
        info["xunits_guess"] = _guess_xunits(x)
        info["yunits_guess"] = _guess_yunits(y)
        info["title"] = Path(filename).stem
        info["technique_guess"] = "transmission"
    ok = np.isfinite(x) & np.isfinite(y)
    if (~ok).any():
        info["warnings"].append(f"Dropped {(~ok).sum()} rows with missing values.")
    x, y = np.asarray(x, float)[ok], np.asarray(y, float)[ok]
    if len(x) < MIN_POINTS:
        raise ValueError(f"Only {len(x)} data points; at least {MIN_POINTS} are needed.")
    info.update(x=x, y=y, n_points=int(len(x)), x_range=[float(x.min()), float(x.max())],
                y_range=[float(np.nanmin(y)), float(np.nanmax(y))])
    return info


def build_spectrum(info: dict, *, name: str, xunits: str, yunits: str, technique: str = "transmission",
                   thickness_mm: float | None = None, refractive_index: float = 1.5, family: str = "",
                   notes: str = "", polymer_id: str | None = None) -> Spectrum:
    name = name.strip() or info.get("title") or "My spectrum"
    if thickness_mm is not None and not (0 < thickness_mm <= 100):
        raise ValueError("Thickness must be between 0 and 100 mm.")
    if not (1.0 <= refractive_index <= 4.0):
        raise ValueError("Refractive index must be between 1.0 and 4.0.")
    wl = to_um(info["x"], xunits)
    if wl.min() < 0.1 or wl.max() > 3500:  # library spans 0.02-3000 um
        raise ValueError(f"Wavelengths come out as {wl.min():.3g}-{wl.max():.3g} um: check the x units.")
    yu = {"transmittance_percent": "%T", "transmittance_fraction": "transmittance", "absorbance": "absorbance"}[yunits]
    y = np.asarray(info["y"], float)
    if yunits == "transmittance_percent":
        y = y / 100.0  # to_absorbance must not re-guess
        yu = "transmittance"
    if yu == "transmittance" and np.nanmax(y) > 1.2:
        raise ValueError("Transmittance above 120 %: is the y axis really transmittance (fraction)?")
    A = to_absorbance(y, yu)
    if yunits == "absorbance":
        A = np.clip(A, 0, None)
    mode = MeasurementMode(technique)
    flags = [USER_FLAG]
    if mode is not MeasurementMode.transmission or not thickness_mm:
        flags.append("uncalibrated_thickness")
    else:
        flags.append("user_calibrated")
    if family:
        family = family.strip().lower()
    src = f"uploaded by user: {info['filename']} ({info['format']})"
    if notes.strip():
        src += f"; {notes.strip()}"
    return Spectrum(polymer_id=polymer_id or "USER-NEW", name=f"{name} (my measurement)", wavelength_um=wl,
                    absorbance=A, mode=mode,
                    ref_thickness_mm=thickness_mm if mode is MeasurementMode.transmission else None,
                    refractive_index=refractive_index, family=family, additives=notes.strip(), source=src,
                    flags=flags)


# ------------------------------------------------------------------ storage
def load_user_library() -> Library:
    d = user_dir()
    if (d / "index.sqlite").exists():
        return Library.load(d)
    return Library()


def user_mtime() -> float:
    p = user_dir() / "index.sqlite"
    return p.stat().st_mtime if p.exists() else 0.0


def _rewrite(lib: Library) -> None:
    d = user_dir()
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    lib.save(tmp)
    if d.exists():
        shutil.rmtree(d)
    tmp.replace(d)


def new_id(name: str, taken: set[str]) -> str:
    slug = re.sub(r"[^A-Z0-9]+", "-", name.upper()).strip("-")[:40] or "SPECTRUM"
    pid, i = f"USER-{slug}", 2
    while pid in taken:
        pid, i = f"USER-{slug}-{i}", i + 1
    return pid


def add_user_spectrum(s: Spectrum, taken: set[str]) -> Spectrum:
    lib = load_user_library()
    s.polymer_id = new_id(s.name.replace(" (my measurement)", ""), taken | {x.polymer_id for x in lib.all()})
    lib.add(s)
    _rewrite(lib)
    return s


def delete_user_spectrum(polymer_id: str) -> None:
    if not polymer_id.startswith("USER-"):
        raise ValueError("Only your own uploads (ids starting with USER-) can be deleted.")
    lib = load_user_library()
    keep = [s for s in lib.all() if s.polymer_id != polymer_id]
    if len(keep) == len(lib):
        raise KeyError(f"No uploaded spectrum {polymer_id!r}")
    if keep:
        _rewrite(Library(keep))
    elif user_dir().exists():
        shutil.rmtree(user_dir())
