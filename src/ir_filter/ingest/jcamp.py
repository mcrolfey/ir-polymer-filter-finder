"""Minimal JCAMP-DX reader for uncompressed (AFFN) XYDATA and XYPOINTS blocks.

Compressed forms (SQZ/DIF/DUP) raise NotImplementedError; add the `jcamp` PyPI package
as a fallback if your library uses them.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..engine.models import MeasurementMode, Spectrum
from ..engine.units import to_um
from .common import to_absorbance

_NUM = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_COMPRESSED = re.compile(r"[@A-Za-z%]")


def parse_jcamp_text(text: str) -> tuple[dict[str, str], np.ndarray, np.ndarray]:
    header: dict[str, str] = {}
    data_kind, rows = None, []
    for raw in text.splitlines():
        line = raw.split("$$", 1)[0].strip()
        if not line:
            continue
        if line.startswith("##"):
            key, _, val = line[2:].partition("=")
            key = key.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
            val = val.strip()
            if key in {"XYDATA", "XYPOINTS"}:
                data_kind = (key, val.replace(" ", "").upper())
                continue
            if key == "END":
                break
            header[key] = val
            continue
        if data_kind:
            if _COMPRESSED.search(line.replace("E", "").replace("e", "")):
                raise NotImplementedError("Compressed JCAMP-DX (SQZ/DIF) not supported")
            rows.append([float(v) for v in _NUM.findall(line)])
    if not data_kind or not rows:
        raise ValueError("No XYDATA/XYPOINTS block found")

    xf = float(header.get("XFACTOR", 1) or 1)
    yf = float(header.get("YFACTOR", 1) or 1)
    kind, fmt = data_kind
    if kind == "XYPOINTS" or fmt.startswith("(XY"):
        flat = np.array([v for r in rows for v in r])
        x, y = flat[0::2] * xf, flat[1::2] * yf
    else:  # (X++(Y..Y))
        n = int(float(header["NPOINTS"]))
        first, last = float(header["FIRSTX"]), float(header["LASTX"])
        dx = (last - first) / (n - 1)
        ys = []
        for r in rows:
            ys.extend(r[1:])
        # Some writers repeat the last Y of a line as a check value on the next line; trim to n.
        y = np.array(ys[:n]) * yf
        x = first + dx * np.arange(len(y))
    return header, x, y


def read_jcamp(path: str | Path, polymer_id: str | None = None, **meta) -> Spectrum:
    path = Path(path)
    header, x, y = parse_jcamp_text(path.read_text(errors="replace"))
    xunits = header.get("XUNITS", "1/CM")
    xu = {"1/CM": "cm-1", "MICROMETERS": "um", "MICRONS": "um", "NANOMETERS": "nm"}.get(xunits.upper(), xunits)
    wl = to_um(x, xu)
    absorb = to_absorbance(y, header.get("YUNITS", "TRANSMITTANCE"))
    technique = (header.get("SAMPLINGPROCEDURE", "") + header.get("SPECTROMETER/DATASYSTEM", "")).lower()
    mode = meta.pop("mode", MeasurementMode.atr_ftir if "atr" in technique else MeasurementMode.transmission)
    return Spectrum(
        polymer_id=polymer_id or path.stem,
        name=meta.pop("name", header.get("TITLE", path.stem)),
        wavelength_um=wl, absorbance=absorb, mode=mode,
        source=meta.pop("source", str(path.name)), **meta,
    )
