"""Adapters for open FTIR datasets without known sample thickness (-> ranking-only entries).

FTIR-Plastics (Zenodo 10736650, CC-BY 4.0)
    One wide CSV per resolution: IDE, Polymer, Technic, Sample, BR, RST, then x,y pairs
    (cm-1, %T). 500 replicates per polymer; some replicates are blank (flat ~100 %T), so we take
    the median after dropping replicates that correlate poorly with the first-pass median.

Penso FTIR_Spectra (Zenodo 19355069, CC-BY 4.0)
    Hamamatsu NIR FTIR engine, 1.05-2.58 um, absorbance (a.u., baseline-referenced: can be < 0).
    CSVs use decimal commas inside comma-separated rows, so every number spans two fields.
    A spreadsheet gives product, colour, opacity and thickness per sample.
"""
from __future__ import annotations

import csv
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..engine.models import MeasurementMode, Spectrum

UNCAL = "uncalibrated_thickness"
_FAMILY = {"PET": "polyester", "HDPE": "polyolefin", "LDPE": "polyolefin", "PP": "polyolefin",
           "PS": "styrenic", "PVC": "vinyl"}
_NAME = {"PET": "PET", "HDPE": "High-density polyethylene (HDPE)", "LDPE": "Low-density polyethylene (LDPE)",
         "PP": "Polypropylene (PP)", "PS": "Polystyrene", "PVC": "PVC"}


# ---------------------------------------------------------------- FTIR-Plastics
def robust_median(Y: np.ndarray, min_corr: float = 0.8) -> tuple[np.ndarray, int]:
    """Median spectrum after dropping replicates whose shape disagrees with the first-pass median."""
    med = np.median(Y, axis=0)
    dev = Y - Y.mean(axis=1, keepdims=True)
    m0 = med - med.mean()
    corr = (dev @ m0) / (np.linalg.norm(dev, axis=1) * np.linalg.norm(m0) + 1e-12)
    keep = corr >= min_corr
    if keep.sum() < 5:  # nothing sensible to filter on
        return med, len(Y)
    return np.median(Y[keep], axis=0), int(keep.sum())


def read_ftir_plastics(csv_path: str | Path, source: str) -> list[Spectrum]:
    csv.field_size_limit(10**9)
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    x_ref = None
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            x = np.asarray(row[6::2], float)
            y = np.asarray(row[7::2], float)
            if x_ref is None:
                x_ref = x
            groups[row[1].strip().upper()].append(np.interp(x_ref, x, y))
    out = []
    for poly, ys in sorted(groups.items()):
        med, n_used = robust_median(np.array(ys))
        baseline = np.percentile(med, 95)  # spectra sit near (sometimes above) 100 %T
        T = np.clip(med / baseline, 1e-4, 1.0)
        out.append(Spectrum(
            polymer_id=f"{poly}-FTIRPLASTICS", name=f"{_NAME.get(poly, poly)} (FTIR-Plastics, consumer)",
            wavelength_um=1e4 / x_ref, absorbance=-np.log10(T), mode=MeasurementMode.transmission,
            ref_thickness_mm=None, family=_FAMILY.get(poly, ""), additives="consumer plastic, grade unknown",
            source=f"{source}; median of {n_used}/{len(ys)} replicates",
            flags=[UNCAL, "consumer_plastic", "mid_ir_only"]))
    return out


# ---------------------------------------------------------------- Penso
def _xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Minimal .xlsx reader: every sheet's rows as dicts keyed by the header row."""
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8"), re.S):
            ss.append("".join(re.findall(r"<t[^>]*>([^<]*)</t>", si)))
    rows_out = []
    for name in sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)):
        header = None
        for row in re.findall(r"<row[^>]*>(.*?)</row>", z.read(name).decode("utf-8"), re.S):
            cells = {}
            for col, attrs, body in re.findall(r'<c r="([A-Z]+)\d+"([^>]*)>(.*?)</c>', row, re.S):
                v = re.search(r"<v>(.*?)</v>", body)
                v = v.group(1) if v else ""
                if 't="s"' in attrs and v:
                    v = ss[int(v)]
                cells[col] = v.strip()
            if header is None:
                header = cells
                continue
            rows_out.append({header.get(c, c): v for c, v in cells.items()})
    return rows_out


def _comma_decimal_row(line: str) -> list[float]:
    """'1051,2077,0,1963,-Inf,-0,0361' -> [1051.2077, 0.1963, nan, -0.0361].

    An integer field takes the next field as its fraction; Inf/NaN fields stand alone (-> nan).
    """
    tok = [t.strip() for t in line.split(",") if t.strip() != ""]
    out, i = [], 0
    while i < len(tok):
        t = tok[i]
        if re.fullmatch(r"-?\d+", t) and i + 1 < len(tok) and re.fullmatch(r"\d+", tok[i + 1]):
            out.append(float(f"{t}.{tok[i + 1]}"))
            i += 2
        elif re.fullmatch(r"-?\d+", t):
            out.append(float(t))
            i += 1
        else:
            out.append(float("nan"))  # -Inf / NaN from the instrument
            i += 1
    return out


def read_penso_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(i for i, l in enumerate(lines) if l.lower().startswith("wavelength(nm)")) + 1
    rows = [_comma_decimal_row(l) for l in lines[start:] if l.strip() and l.strip()[0].isdigit()]
    width = max(len(r) for r in rows)
    arr = np.array([r for r in rows if len(r) == width])
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)  # rows where every scan is -Inf
        A = np.nanmean(arr[:, 1:], axis=1)  # mean of replicate scans, ignoring Inf/NaN readings
    ok = np.isfinite(A)
    return arr[ok, 0] / 1000.0, A[ok]  # nm -> um


def read_penso(root: str | Path, source: str) -> tuple[list[Spectrum], list[str]]:
    root = Path(root)
    info = {r.get("Sample", "").upper(): r for r in _xlsx_rows(next(root.glob("*.xlsx")))}
    out, skipped = [], []
    for f in sorted(root.glob("*_Spectra/*.csv")):
        m = re.search(r"_(PET|HDPE|PP)_(\d+)\.csv$", f.name, re.I)
        if not m:
            skipped.append(f"{f.name}: no sample id in file name")
            continue
        poly, idx = m.group(1).upper(), int(m.group(2))
        meta = info.get(f"{poly}_{idx}")
        if meta is None:
            skipped.append(f"{f.name}: sample {poly}_{idx} not in spreadsheet")
            continue
        wl, A = read_penso_csv(f)
        colour = meta.get("Colour", "").strip()
        colour = {"nocolor": "no colour", "no color": "no colour", "": "unknown colour"}.get(colour.lower(), colour)
        # PET sheet says transparent/opaque; HDPE and PP sheets answer the column with yes/no.
        raw_op = meta.get("Transparent / Opaque", "").strip().lower().replace("transprent", "transparent")
        opacity = {"yes": "transparent", "no": "opaque"}.get(raw_op, raw_op or "opacity unknown")
        thick = meta.get("Thickness", "").replace(",", ".").strip()
        if not re.fullmatch(r"\d+(\.\d+)?\s*mm", thick):
            thick = "thickness unknown"  # e.g. a bare '35' recorded for bottle lids
        desc = re.sub(r"\s+", " ", meta.get("Description", "")).strip()
        flags = [UNCAL, "consumer_plastic", "nir_reflectance_like"]
        if colour.lower() not in ("no colour", "no color", "") or opacity.lower() == "opaque":
            flags.append("pigmented_or_opaque")
        out.append(Spectrum(
            polymer_id=f"{poly}-PENSO-{idx}", name=f"{poly} - {desc} ({colour}, {opacity}, {thick})",
            wavelength_um=wl, absorbance=A, mode=MeasurementMode.transmission, ref_thickness_mm=None,
            family=_FAMILY[poly], additives=f"{colour}; {opacity}; product: {desc}",
            source=f"{source}; sample {poly}_{idx}, nominal thickness {thick}", flags=flags))
    return out, skipped
