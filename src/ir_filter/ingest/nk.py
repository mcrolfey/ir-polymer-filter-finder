"""Complex refractive index (n, k) -> canonical Spectrum.

For a slab of thickness d, internal transmittance follows from the extinction coefficient:

    alpha(λ) = 4πk(λ) / λ          T_int = exp(-alpha d)       A_int = alpha d / ln 10

The spectrum is stored at REF_THICKNESS_MM as "measured" absorbance, i.e. with the
two-surface Fresnel loss for a representative n added, so the engine's calibrated
path reproduces exp(-alpha d) * (1-R)^2 at any thickness exactly.

Reads the refractiveindex.info YAML format ("tabulated nk" blocks) without a YAML
dependency.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..engine.models import MeasurementMode, Spectrum
from ..engine.optics import NK_FLAG, fresnel_R

REF_THICKNESS_MM = 1.0
K_TRANSPARENT = 1e-3  # below this k, a region counts as transparent for picking representative n


def parse_refractiveindex_yml(text: str) -> dict:
    blocks: dict[str, str] = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^([A-Z_]+):\s*\|?\s*$", line)
        if m:
            current = m.group(1)
            blocks[current] = ""
            continue
        if current:
            blocks[current] += line + "\n"
    if "tabulated nk" not in blocks.get("DATA", ""):
        raise ValueError("Only 'tabulated nk' datasets are supported")
    rows = []
    for line in blocks["DATA"].splitlines():
        parts = line.split()
        if len(parts) == 3:
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue
    if len(rows) < 2:
        raise ValueError("No n,k rows found")
    arr = np.array(rows)
    clean = lambda s: re.sub(r"<[^>]+>", "", s or "").strip()
    return {"wavelength_um": arr[:, 0], "n": arr[:, 1], "k": arr[:, 2],
            "references": clean(blocks.get("REFERENCES")), "comments": clean(blocks.get("COMMENTS"))}


def nk_to_spectrum(wavelength_um, n, k, *, polymer_id: str, name: str, family: str = "",
                   source: str = "", additives: str = "", extra_flags: list[str] | None = None) -> Spectrum:
    wl = np.asarray(wavelength_um, float)
    n = np.asarray(n, float)
    k = np.clip(np.asarray(k, float), 0.0, None)
    order = np.argsort(wl)
    wl, n, k = wl[order], n[order], k[order]
    # Representative n for the Fresnel loss: transparent points, preferring the visible/NIR
    # (n dips near strong IR bands, which would bias a whole-range median low).
    clear = k < K_TRANSPARENT
    vis_nir = clear & (wl <= 2.5)
    pick = vis_nir if vis_nir.sum() >= 5 else clear
    n_rep = float(np.median(n[pick])) if pick.any() else float(np.median(n))
    alpha_per_um = 4 * np.pi * k / wl
    A_int = alpha_per_um * (REF_THICKNESS_MM * 1000.0) / np.log(10)
    A_loss = -np.log10((1 - fresnel_R(n_rep)) ** 2)
    return Spectrum(polymer_id=polymer_id, name=name, wavelength_um=wl, absorbance=A_int + A_loss,
                    mode=MeasurementMode.transmission, ref_thickness_mm=REF_THICKNESS_MM,
                    refractive_index=round(n_rep, 4), family=family, additives=additives,
                    source=source, flags=[NK_FLAG, "neat_polymer", *(extra_flags or [])])


def read_refractiveindex(paths: list[str | Path], **meta) -> Spectrum:
    """One or more files for the same material (e.g. NIR + IR parts) merged into one spectrum.
    Where ranges overlap, the first file wins."""
    wl, n, k, refs = [], [], [], []
    for p in paths:
        d = parse_refractiveindex_yml(Path(p).read_text(encoding="utf-8", errors="replace"))
        keep = np.ones_like(d["wavelength_um"], bool)
        if wl:
            lo, hi = min(x.min() for x in wl), max(x.max() for x in wl)
            keep = (d["wavelength_um"] < lo) | (d["wavelength_um"] > hi)
        wl.append(d["wavelength_um"][keep]); n.append(d["n"][keep]); k.append(d["k"][keep])
        refs.append(d["references"] + (" | " + d["comments"] if d["comments"] else ""))
    meta.setdefault("source", "refractiveindex.info (CC0): " + " || ".join(refs))
    return nk_to_spectrum(np.concatenate(wl), np.concatenate(n), np.concatenate(k), **meta)
