"""Pass/stop band metrics, single-polymer screening and two-layer stacks."""
from __future__ import annotations

import itertools

import numpy as np

from .models import BandResult, CandidateResult, Confidence, FilterSpec, PassBand, Spectrum, StopBand
from .optics import Transmission, sheet_transmission, stack
from .response import band_weight

MIN_COVERAGE = 0.95  # needed to pass
MIN_PARTIAL = 0.5  # enough to report metrics (marked partial, never passes)
_SAMPLES_PER_BAND = 200


def band_metrics(tr: Transmission, band: PassBand | StopBand, sensor: str | None = None,
                 source: str | None = None) -> BandResult:
    kind = "pass" if isinstance(band, PassBand) else "stop"
    lo, hi = band.low_um, band.high_um
    d_lo, d_hi = float(tr.wavelength_um[0]), float(tr.wavelength_um[-1])
    coverage = max(0.0, min(hi, d_hi) - max(lo, d_lo)) / (hi - lo)
    if coverage < MIN_PARTIAL:
        return BandResult(kind=kind, low_um=lo, high_um=hi, coverage=round(coverage, 3),
                          mean_T=None, min_T=None, max_T=None, passed=False,
                          note=f"no data: spectrum covers {d_lo:.2f}-{d_hi:.2f} um only")
    partial = coverage < MIN_COVERAGE
    grid = np.linspace(max(lo, d_lo), min(hi, d_hi), _SAMPLES_PER_BAND)
    T = np.interp(grid, tr.wavelength_um, tr.T)
    sat = np.interp(grid, tr.wavelength_um, tr.saturated.astype(float)) > 0.5
    unknown = np.isnan(T)
    note = ""
    if unknown.any():
        note = "saturated reference data; T unknown at this thinner gauge for part of band"
        if kind == "pass":
            return BandResult(kind=kind, low_um=lo, high_um=hi, coverage=round(coverage, 3),
                              mean_T=None, min_T=None, max_T=None,
                              saturated_fraction=round(float(sat.mean()), 3), passed=False, note=note)
        T = np.where(unknown, 1.0, T)  # pessimistic for a stop band
    flat_mean = float(T.mean())
    w, weighting = band_weight(grid, kind, sensor, source)
    mean_T = float((T * w).sum() / w.sum()) if w is not None else flat_mean
    if w is None and weighting:
        note = (note + " " + weighting).strip()
        weighting = ""
    min_T, max_T = float(T.min()), float(T.max())
    if kind == "pass":
        passed = mean_T >= band.min_mean_T and min_T >= band.min_floor_T
    else:
        passed = mean_T <= band.max_mean_T
    if partial:
        passed = False
        note = (f"PARTIAL: data covers only {coverage:.0%} of band ({max(lo, d_lo):.2f}-{min(hi, d_hi):.2f} um); "
                f"metrics are for that part; rest unknown. " + note).strip()
    return BandResult(kind=kind, low_um=lo, high_um=hi, coverage=round(coverage, 3),
                      mean_T=round(mean_T, 4), flat_mean_T=round(flat_mean, 4) if weighting else None,
                      weighting=weighting, min_T=round(min_T, 4), max_T=round(max_T, 4),
                      saturated_fraction=round(float(sat.mean()), 3), passed=passed, note=note)


def _score(bands: list[BandResult], spec: FilterSpec, conf: Confidence) -> float:
    """0..1. Geometric mean of per-band margins; relative proxies are down-weighted."""
    parts = []
    for b, req in zip(bands, [*spec.pass_bands, *spec.stop_bands]):
        if b.mean_T is None:
            parts.append(0.0)
        elif b.kind == "pass":
            parts.append(min(1.0, b.mean_T / max(req.min_mean_T, 1e-6)))
        else:
            parts.append(min(1.0, max(req.max_mean_T, 1e-6) / max(b.mean_T, 1e-9)))
        if b.mean_T is not None and b.coverage < MIN_COVERAGE:
            parts[-1] *= 0.5 * b.coverage  # partial data: rank below fully covered candidates
    s = float(np.prod(parts) ** (1 / len(parts))) if parts else 0.0
    return round(s * (1.0 if conf is Confidence.calibrated_transmission else 0.5), 4)


def _evaluate(tr: Transmission, spec: FilterSpec, specs: list[Spectrum], thicknesses: list[float]) -> CandidateResult:
    sensor, source = (spec.sensor, spec.light_source) if spec.spectral_weighting else (None, None)
    bands = [band_metrics(tr, b, sensor, source) for b in [*spec.pass_bands, *spec.stop_bands]]
    flags = sorted({f for s in specs for f in s.flags})
    return CandidateResult(
        ids=[s.polymer_id for s in specs], names=[s.name for s in specs], thicknesses_mm=thicknesses,
        confidence=tr.confidence, score=_score(bands, spec, tr.confidence),
        # Relative proxies (unknown thickness) can rank but never certify a numeric spec.
        passed_all=all(b.passed for b in bands) and tr.confidence is Confidence.calibrated_transmission,
        bands=bands, flags=flags,
    )


def _eligible(library: list[Spectrum], spec: FilterSpec) -> list[Spectrum]:
    return [s for s in library if s.calibrated or spec.allow_relative_proxy]


def screen_single(library: list[Spectrum], spec: FilterSpec, top_k: int = 10) -> list[CandidateResult]:
    """Best thickness per polymer, ranked by score."""
    results = []
    for s in _eligible(library, spec):
        best = max((_evaluate(sheet_transmission(s, d, spec.include_fresnel), spec, [s], [d])
                    for d in spec.thicknesses_mm), key=lambda r: (r.passed_all, r.score, r.thicknesses_mm[0]))
        # ties go to the thicker (stiffer, easier to source) sheet
        results.append(best)
    results.sort(key=lambda r: (r.passed_all, r.score), reverse=True)
    return results[:top_k]


def screen_stacks(library: list[Spectrum], spec: FilterSpec, top_k: int = 10,
                  max_materials: int = 40) -> list[CandidateResult]:
    """All unordered pairs × thickness pairs. Pre-trims to `max_materials` best singles."""
    pool = _eligible(library, spec)
    if len(pool) > max_materials:
        keep = {r.ids[0] for r in screen_single(pool, spec, top_k=max_materials)}
        pool = [s for s in pool if s.polymer_id in keep]
    cache = {(s.polymer_id, d): sheet_transmission(s, d, spec.include_fresnel)
             for s in pool for d in spec.thicknesses_mm}
    results = []
    for a, b in itertools.combinations(pool, 2):
        if a.family and a.family == b.family:
            continue  # two grades of the same polymer add nothing a thicker single sheet doesn't
        best = None
        for da, db in itertools.product(spec.thicknesses_mm, repeat=2):
            try:
                tr = stack([cache[(a.polymer_id, da)], cache[(b.polymer_id, db)]])
            except ValueError:
                break
            r = _evaluate(tr, spec, [a, b], [da, db])
            if best is None or (r.passed_all, r.score, -(da + db)) > (best.passed_all, best.score, -sum(best.thicknesses_mm)):
                best = r
        if best:
            results.append(best)
    results.sort(key=lambda r: (r.passed_all, r.score), reverse=True)
    return results[:top_k]
