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
    # DATA holds one or more "- type: <kind>" entries: "tabulated nk" (λ n k), or separate
    # "tabulated n" (λ n) and "tabulated k" (λ k). Formula entries carry no k and are skipped.
    tables: dict[str, np.ndarray] = {}
    for entry in re.split(r"^\s*-\s*type:\s*", blocks.get("DATA", ""), flags=re.M)[1:]:
        kind = entry.splitlines()[0].strip()
        width = {"tabulated nk": 3, "tabulated n": 2, "tabulated k": 2}.get(kind)
        if not width:
            continue
        rows = []
        for line in entry.splitlines()[1:]:
            parts = line.split()
            if len(parts) == width:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue
        if len(rows) >= 2:
            arr = np.array(rows)
            tables[kind] = arr[np.argsort(arr[:, 0])]
    if "tabulated nk" in tables:
        t = tables["tabulated nk"]
        wl, n, k = t[:, 0], t[:, 1], t[:, 2]
    elif "tabulated k" in tables:
        t = tables["tabulated k"]
        wl, k = t[:, 0], t[:, 1]
        if "tabulated n" in tables:
            tn = tables["tabulated n"]
            n = np.interp(wl, tn[:, 0], tn[:, 1])  # clamps to end values outside the n range
        else:
            n = np.full_like(wl, np.nan)  # caller must supply n_fallback
    else:
        raise ValueError("No tabulated k data (formula/n-only datasets cannot give absorption)")
    clean = lambda s: re.sub(r"<[^>]+>", "", s or "").strip()
    return {"wavelength_um": wl, "n": n, "k": k,
            "references": clean(blocks.get("REFERENCES")), "comments": clean(blocks.get("COMMENTS"))}


def nk_to_spectrum(wavelength_um, n, k, *, polymer_id: str, name: str, family: str = "",
                   source: str = "", additives: str = "", extra_flags: list[str] | None = None,
                   neat_polymer: bool = True) -> Spectrum:
    wl = np.asarray(wavelength_um, float)
    n = np.asarray(n, float)
    k = np.clip(np.asarray(k, float), 0.0, None)
    order = np.argsort(wl)
    wl, n, k = wl[order], n[order], k[order]
    # Representative n for the Fresnel loss: transparent points, preferring the visible/NIR
    # (n dips near strong IR bands, which would bias a whole-range median low).
    clear = k < K_TRANSPARENT
    # Only when the data really starts in the visible: IR-only sets can have edge artefacts near 2 um.
    vis_nir = clear & (wl <= 2.5)
    if wl.min() < 1.0 and vis_nir.sum() >= 5:
        pick = vis_nir
    elif clear.any():
        pick = clear
    else:
        # No transparent point anywhere (a phonon resonance can dominate the table, e.g. CaF2):
        # take the n at the most transparent point instead of a whole-range median, which can
        # land on the resonance (CaF2: median 2.89 vs 1.30 at the transparency minimum).
        pick = np.zeros_like(k, bool)
        pick[int(np.argmin(k))] = True
    n_rep = float(np.median(n[pick]))
    alpha_per_um = 4 * np.pi * k / wl
    A_int = alpha_per_um * (REF_THICKNESS_MM * 1000.0) / np.log(10)
    A_loss = -np.log10((1 - fresnel_R(n_rep)) ** 2)
    flags = [NK_FLAG] + (["neat_polymer"] if neat_polymer else []) + list(extra_flags or [])
    return Spectrum(polymer_id=polymer_id, name=name, wavelength_um=wl, absorbance=A_int + A_loss,
                    mode=MeasurementMode.transmission, ref_thickness_mm=REF_THICKNESS_MM,
                    refractive_index=round(n_rep, 4), family=family, additives=additives,
                    source=source, flags=flags)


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
