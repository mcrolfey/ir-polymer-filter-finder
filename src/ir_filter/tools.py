"""The LLM-facing tools. Single source of truth for MCP, REST and the agent loop.

Each takes JSON-able arguments and returns a JSON-able dict. Every number returned
carries the polymer IDs and a confidence tier so answers can be checked.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .engine import sensors as sensor_mod
from .engine.models import CandidateResult, Confidence, FilterSpec, PassBand, StopBand
from .engine.optics import fresnel_R, sheet_transmission, stack
from .engine.scoring import _eligible, _evaluate, band_metrics, screen_single, screen_stacks, thickness_grid
from .engine.units import find_bands
from .ingest.synthetic import demo_library
from .store import Library


DEFAULT_LIBRARY = Path(__file__).resolve().parents[2] / "data" / "processed" / "library"


@lru_cache(maxsize=1)
def _base_library() -> Library:
    """Load, in order: IRFF_LIBRARY=<dir> | data/processed/library (scripts/build_library.py)
    | the synthetic demo library. IRFF_LIBRARY=demo forces the demo."""
    root = os.environ.get("IRFF_LIBRARY")
    if root == "demo":
        return Library(demo_library())
    if root:
        return Library.load(root)
    if (DEFAULT_LIBRARY / "index.sqlite").exists():
        return Library.load(DEFAULT_LIBRARY)
    return Library(demo_library())


_COMBINED: dict = {"key": None, "lib": None}


def get_library() -> Library:
    """Built library plus the user's uploads (data/user/library). Uploads are re-read whenever
    their index changes, so a long-running MCP server sees new uploads without a restart."""
    from . import user_lib
    base = _base_library()
    if os.environ.get("IRFF_LIBRARY") == "demo" and "IRFF_USER_LIBRARY" not in os.environ:
        return base  # tests: never mix in a real user's uploads
    key = (id(base), str(user_lib.user_dir()), user_lib.user_mtime())
    if _COMBINED["key"] != key:
        user = user_lib.load_user_library().all()
        _COMBINED.update(key=key, lib=Library(base.all() + [s for s in user if s.polymer_id not in
                                                            {b.polymer_id for b in base.all()}]))
    return _COMBINED["lib"]


def _clear_library_cache() -> None:
    _base_library.cache_clear()
    _COMBINED["key"] = None


get_library.cache_clear = _clear_library_cache  # type: ignore[attr-defined]


SPEC_FILE = Path(os.environ.get("IRFF_SPEC_FILE", Path(__file__).resolve().parents[2] / "logs" / "current_spec.json"))
_SPEC_KEYS = ("pass_bands_um", "stop_bands_um", "min_pass_T", "max_stop_T", "sensor", "light_source", "spectral_weighting",
              "thicknesses_mm", "mode", "layers")


def save_current_spec(spec: dict) -> dict:
    """Store the filter spec currently set in the web UI, so any LLM client can read it."""
    data = {k: spec.get(k) for k in _SPEC_KEYS}
    data["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    SPEC_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SPEC_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(SPEC_FILE)
    return data


def get_current_filter_spec() -> dict:
    """The filter spec the user has set in the web UI form (bands in um, T as 0-1 fractions)."""
    if not SPEC_FILE.exists():
        return {"error": "No filter spec has been set in the web UI yet. Ask the user for the bands and detector."}
    data = json.loads(SPEC_FILE.read_text(encoding="utf-8"))
    if not data.get("pass_bands_um") and not data.get("stop_bands_um"):
        data["note"] = "The UI form has no pass or stop bands filled in. Ask the user for them."
    else:
        data["note"] = ("Pass these values unchanged to screen_single_polymers / evaluate_stacked_filters "
                        "(mode 'stack' means the user chose two-sheet stacks).")
    return data


def parse_filter_request(text: str) -> dict:
    """Deterministic pre-parse of free text: bands (converted to µm), sensor, and open questions.

    The LLM uses this to build a FilterSpec; it does not decide units itself.
    """
    bands = find_bands(text)
    sensor = sensor_mod.guess_sensor(text)
    questions = []
    if not bands:
        questions.append("No wavelength bands found. Which range should pass, and which should be blocked?")
    if sensor is None:
        questions.append(f"Which detector? Options: {sorted(sensor_mod.SENSORS)}")
    if "mm" not in text.lower() and "thick" not in text.lower():
        questions.append("Any thickness limit? Defaults to sweeping 0.5, 1, 2, 3 mm.")
    gate = sensor_mod.check_bands(sensor, bands) if sensor and bands else None
    return {"bands_um": bands, "sensor": sensor, "sensor_check": gate, "open_questions": questions,
            "note": "Band roles (pass vs stop) are not inferred; assign them in the FilterSpec."}


def check_sensor(sensor: str, bands_um: list[list[float]]) -> dict:
    return sensor_mod.check_bands(sensor, [tuple(b) for b in bands_um])


def _with_gate(spec: FilterSpec) -> dict | None:
    if not spec.sensor:
        return None
    return sensor_mod.check_bands(spec.sensor, [(b.low_um, b.high_um) for b in spec.pass_bands])


def build_spec(pass_bands_um: list[list[float]] | None = None, stop_bands_um: list[list[float]] | None = None,
               min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
               thicknesses_mm: list[float] | None = None, include_relative_proxy: bool = True,
               light_source: str | None = None, spectral_weighting: bool = True) -> FilterSpec:
    """Flat arguments -> FilterSpec. Flat because small local models (and LM Studio's
    schema engine, which rejects $ref/$defs) handle nested objects poorly."""
    def _bands(bs):
        out = []
        for b in bs or []:
            if len(b) != 2:
                raise ValueError(f"Each band must be [low_um, high_um], got {b}")
            out.append(sorted(float(x) for x in b))
        return out
    return FilterSpec(
        pass_bands=[PassBand(low_um=lo, high_um=hi, min_mean_T=min_pass_T) for lo, hi in _bands(pass_bands_um)],
        stop_bands=[StopBand(low_um=lo, high_um=hi, max_mean_T=max_stop_T) for lo, hi in _bands(stop_bands_um)],
        sensor=sensor or None, allow_relative_proxy=include_relative_proxy,
        light_source=light_source or None, spectral_weighting=spectral_weighting is not False,
        **({"thicknesses_mm": thicknesses_mm} if thicknesses_mm else {}),
    )


_FLAG_TEXT = {
    "nk_derived": "computed from measured complex refractive index (n,k) of the bulk polymer; valid at any thickness",
    "neat_polymer": "unpigmented, unfilled resin; commercial sheet additives/UV stabilisers not included",
    "inorganic_window": "inorganic bulk window material (crystal or glass); measured complex index of the "
                        "bulk solid, not a polymer — no pigments, fillers or UV stabilisers to speak of",
    "bulk_semiconductor": "bulk elemental or III-V semiconductor (single crystal); measured complex index of the "
                          "solid, not a polymer; narrow band gap, so it is opaque at wavelengths shorter than the "
                          "band edge (visible and most of the NIR) and transparent across the mid/far-IR",
    "coarse_ir_sampling_above_2um": "IR data sampled at ~0.04 um above 2 um, so narrow absorption peaks are smoothed",
    "ir_only": "no data below ~1.3-2.5 um",
    "visible_only": "visible data only (0.375-1.0 um); says nothing about the mid- or far-IR",
    "far_ir_only": "far-infrared / terahertz data only (from ~29 um); says nothing about visible, NIR or mid-IR",
    "thin_film_semiconductor": "organic semiconductor measured as a thin film (0.19-1.7 um); a research material, "
                               "not sold as sheet stock",
    "biofouled": "measured after biofouling/weathering in the environment, not as-new plastic",
    "user_measured": "your own uploaded measurement",
    "user_calibrated": "measured in transmission at a known thickness; rescaled to other thicknesses with "
                       "Beer-Lambert (surface reflection removed using the refractive index you gave)",
    "lab_cured_resin": "lab-made cured resin (research sample), not a commercial sheet",
    "interpolated_gap_0.43_0.48um": "no measurement between 0.43 and 0.48 um; values there are interpolated across the absorption edge",
    "nir_only": "data covers 0.25-2.5 um only (no mid-IR)",
    "atr_approximate": "ATR spectrum: relative ranking only, not real transmittance",
    "synthetic": "SYNTHETIC test data, not a real material",
    "uncalibrated_thickness": "measured spectrum with unknown sample thickness: RANKING ONLY, the %T shown is a relative proxy, not a real transmittance",
    "consumer_plastic": "real consumer product, grade and additives unknown",
    "mid_ir_only": "mid-IR data only (from 2.5 um); says nothing about visible/NIR",
    "microparticle": "measured on microscope particles/fibres (uFTIR), not sheet stock",
    "nir_reflectance_like": "portable NIR FTIR, 1.05-2.58 um, baseline-referenced absorbance",
    "pigmented_or_opaque": "coloured and/or opaque product: pigments/fillers dominate, scattering likely",
}


_FLAG_SHORT = {
    "nk_derived": "from n,k", "neat_polymer": "neat resin", "inorganic_window": "inorganic window", "bulk_semiconductor": "bulk semiconductor", "coarse_ir_sampling_above_2um": "coarse IR",
    "ir_only": "IR only", "far_ir_only": "far-IR/THz only", "visible_only": "visible only",
    "thin_film_semiconductor": "thin-film semiconductor", "biofouled": "biofouled", "user_measured": "my measurement", "user_calibrated": "known thickness", "lab_cured_resin": "lab resin", "nir_only": "UV-NIR only", "atr_approximate": "ATR proxy", "synthetic": "SYNTHETIC",
    "interpolated_gap_0.43_0.48um": "gap 430-480 nm",
    "uncalibrated_thickness": "ranking only", "consumer_plastic": "consumer product",
    "mid_ir_only": "mid-IR only", "nir_reflectance_like": "NIR 1.05-2.6 um", "pigmented_or_opaque": "pigmented/opaque", "microparticle": "uFTIR particles",
}


def _data_tags(flags: list[str]) -> list[str]:
    return [_FLAG_SHORT.get(f, f) for f in flags]


def _data_basis(flags: list[str]) -> str:
    return "; ".join(_FLAG_TEXT.get(f, f) for f in flags)


def _compact(r: CandidateResult) -> dict:
    """Trimmed result so tool output fits a small model's context."""
    d = r.model_dump(mode="json")
    d["bands"] = [{k: b[k] for k in ("kind", "low_um", "high_um", "coverage", "mean_T", "flat_mean_T", "weighting",
                                     "min_T", "passed", "note")
                   if k in ("mean_T", "passed") or (b.get(k) not in ("", None) and not (k == "coverage" and b[k] >= 1))}
                  for b in d["bands"]]
    flags = d.pop("flags")
    d["data_basis"] = _data_basis(flags)
    d["data_tags"] = _data_tags(flags)
    return d


def screen_spec(fs: FilterSpec, top_k: int = 5) -> dict:
    res = screen_single(get_library().all(), fs, top_k=top_k)
    return {"thicknesses_tested_mm": fs.thicknesses_mm, "sensor_check": _with_gate(fs),
            "candidates": [_compact(r) for r in res],
            "any_passed": any(r.passed_all for r in res)}


def stack_spec(fs: FilterSpec, top_k: int = 5, layers: int = 2) -> dict:
    res = screen_stacks(get_library().all(), fs, top_k=top_k, layers=layers)
    return {"thicknesses_tested_mm": thickness_grid(fs, layers), "layers": layers,
            "sensor_check": _with_gate(fs),
            "stacks": [_compact(r) for r in res],
            "any_passed": any(r.passed_all for r in res)}


def screen_single_polymers(pass_bands_um=None, stop_bands_um=None, min_pass_T=0.7, max_stop_T=0.01,
                           sensor=None, thicknesses_mm=None, top_k=5, light_source=None,
                           spectral_weighting=True) -> dict:
    return screen_spec(build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, thicknesses_mm,
                                  light_source=light_source, spectral_weighting=spectral_weighting), top_k)


def evaluate_stacked_filters(pass_bands_um=None, stop_bands_um=None, min_pass_T=0.7, max_stop_T=0.01,
                             sensor=None, thicknesses_mm=None, top_k=5, light_source=None,
                             spectral_weighting=True, layers=2) -> dict:
    return stack_spec(build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, thicknesses_mm,
                                 light_source=light_source, spectral_weighting=spectral_weighting),
                      top_k, layers)


_ALIASES = {"pp": "polypropylene", "pe": "polyethylene", "hdpe": "polyethylene", "ldpe": "polyethylene",
            "pmma": "pmma acrylic", "pc": "polycarbonate", "ps": "polystyrene", "pet": "pet polyester",
            "pvc": "pvc vinyl", "pei": "polyetherimide ultem", "pdms": "pdms silicone", "kapton": "kapton polyimide",
            "eva": "eva", "acrylic": "pmma acrylic", "silicone": "pdms silicone", "ultem": "polyetherimide"}


def find_polymers(query: str = "") -> dict:
    """Library entries whose id/name/family match every word of `query` (empty = all), calibrated first."""
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w]
    out = []
    for s in get_library().all():
        hay = f"{s.polymer_id} {s.name} {s.family}".lower()
        hay += " " + " ".join(v for k, v in _ALIASES.items() if re.search(rf"{k}", hay))
        if all(any(w in hay for w in [word, _ALIASES.get(word, word)]) for word in words):
            out.append({"polymer_id": s.polymer_id, "name": s.name,
                        "coverage_um": [round(x, 3) for x in s.coverage_um],
                        "confidence": "calibrated_transmission" if s.calibrated else "relative_proxy"})
    out.sort(key=lambda d: d["confidence"] != "calibrated_transmission")
    return {"query": query, "count": len(out), "polymers": out}


def inspect_polymer_spectrum(polymer_id: str, thickness_mm: float = 1.0, n_features: int = 8) -> dict:
    """Metadata, caveats and strongest absorption features (local maxima of absorbance)."""
    try:
        s = get_library().get(polymer_id)
    except KeyError:
        guess = find_polymers(re.sub(r"[-_]", " ", polymer_id).split()[0] if polymer_id else "")["polymers"][:8]
        return {"error": f"Unknown polymer_id {polymer_id!r}. Use an exact id from a tool result or find_polymers.",
                "did_you_mean": [g["polymer_id"] for g in guess]}
    A = s.absorbance
    peaks = np.where((A[1:-1] > A[:-2]) & (A[1:-1] >= A[2:]))[0] + 1
    peaks = peaks[np.argsort(A[peaks])[::-1][:n_features]]
    tr = sheet_transmission(s, thickness_mm)
    # Coarse summary curve: 40 log-spaced points so the LLM sees the shape, not 6000 numbers.
    grid = np.geomspace(*s.coverage_um, 40)
    T = np.interp(grid, tr.wavelength_um, tr.T)
    return {
        "polymer_id": s.polymer_id, "name": s.name, "family": s.family, "additives": s.additives,
        "source": s.source, "mode": s.mode.value, "ref_thickness_mm": s.ref_thickness_mm,
        "coverage_um": list(s.coverage_um), "data_basis": _data_basis(s.flags), "confidence": tr.confidence.value,
        "absorption_features": [{"wavelength_um": round(float(s.wavelength_um[i]), 3),
                                 "wavenumber_cm-1": round(1e4 / float(s.wavelength_um[i]), 1),
                                 "absorbance": round(float(A[i]), 3)} for i in sorted(peaks)],
        "summary_curve": {"thickness_mm": thickness_mm,
                          "wavelength_um": [round(float(x), 3) for x in grid],
                          "T": [None if np.isnan(t) else round(float(t), 4) for t in T]},
    }


def compare_materials(polymer_ids: list[str], thickness_mm: float = 1.0,
                      pass_bands_um: list[list[float]] | None = None,
                      stop_bands_um: list[list[float]] | None = None,
                      min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
                      light_source: str | None = None, spectral_weighting: bool = True) -> dict:
    """Side-by-side physics comparison of specific materials at one fixed thickness.

    Screening answers "which material wins"; this explains WHY. Per band it reports the mean
    and flat T, the margin to the requirement, and two physics numbers:

    * reflection_floor = (1 - R)^2, R = ((n-1)/(n+1))^2 -- the most any sheet of this
      material transmits, even at 0 mm (normal incidence, incoherent). A material whose
      mean T sits at its floor is reflection-limited: thickness cannot help.
    * headroom_below_floor = floor - mean_T -- what absorption still removes at this
      thickness. Large headroom = absorption-limited (thinner passes more, thicker blocks
      better); ~0 = the reflection floor is the whole story.

    Ranking-only proxies (ATR / unknown thickness) get reflection_floor = None: their T
    values are relative, so a floor would be meaningless.
    """
    lib = get_library()
    resolved, unknown, seen = [], [], set()
    for pid in polymer_ids:
        if pid in seen:
            continue
        seen.add(pid)
        try:
            resolved.append(lib.get(pid))
        except KeyError:
            unknown.append(pid)
    if unknown:
        return {"error": f"Unknown polymer_id(s): {unknown}. Use exact ids from find_polymers or a tool result.",
                "did_you_mean": {u: [g["polymer_id"] for g in
                                   find_polymers(re.sub(r"[-_]", " ", u).split()[0] if u else "")["polymers"][:5]]
                                   for u in unknown}}
    if thickness_mm <= 0:
        return {"error": "thickness_mm must be > 0"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, [thickness_mm],
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}
    materials = []
    for s in resolved:
        tr = sheet_transmission(s, thickness_mm, spec.include_fresnel)
        cand = _evaluate(tr, spec, [s], [thickness_mm])
        floor = (round((1.0 - fresnel_R(s.refractive_index)) ** 2, 4)
                 if tr.confidence is Confidence.calibrated_transmission else None)
        bands = []
        for b in cand.bands:
            d = b.model_dump(mode="json")
            margin = headroom = None
            if b.mean_T is not None:
                margin = round(b.mean_T - min_pass_T, 4) if b.kind == "pass" else round(max_stop_T - b.mean_T, 4)
                headroom = round(floor - b.mean_T, 4) if floor is not None else None
            d.update(margin=margin, headroom_below_floor=headroom)
            bands.append(d)
        materials.append({"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                          "thickness_mm": thickness_mm, "reflection_floor": floor,
                          "floor_note": (None if floor is not None else
                                        "ranking-only proxy (unknown thickness): T is relative, no real floor"),
                          "score": cand.score, "passed_all": cand.passed_all,
                          "confidence": cand.confidence.value, "data_basis": _data_basis(cand.flags),
                          "data_tags": _data_tags(cand.flags), "bands": bands})
    materials.sort(key=lambda m: (m["passed_all"], m["score"]), reverse=True)
    return {"thickness_mm": thickness_mm, "min_pass_T": min_pass_T, "max_stop_T": max_stop_T,
            "sensor": sensor, "light_source": light_source, "materials": materials,
            "ranking": [m["polymer_id"] for m in materials],
            "how_to_read": ("reflection_floor = (1-R)^2 is the most a sheet of this material transmits, even at "
                            "0 mm. headroom_below_floor = floor - mean_T: what absorption still removes at this "
                            "thickness (~0 = reflection-limited, thickness cannot help; larger = absorption "
                            "headroom). margin = mean_T - required (pass) or required - mean_T (stop); positive "
                            "meets the spec.")}


def thickness_scan(polymer_id: str, pass_bands_um: list[list[float]] | None = None,
                   stop_bands_um: list[list[float]] | None = None,
                   min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
                   thicknesses_mm: list[float] | None = None, light_source: str | None = None,
                   spectral_weighting: bool = True) -> dict:
    """Sweep a thickness range for ONE material and report, at each thickness, the per-band mean T,
    whether the spec is met, the score and the headroom below the reflection floor.

    Screening answers "which material wins"; compare_materials explains "why" at one fixed
    thickness; this answers "which thickness works" for a chosen material.

    reflection_floor = (1-R)^2, R = ((n-1)/(n+1))^2 -- the most a sheet of this material transmits
    even at 0 mm (normal incidence, incoherent). headroom_below_floor = floor - mean_T is what
    absorption still removes at that thickness: ~0 means reflection-limited (a thicker sheet cannot
    help), larger means absorption-limited (thinner passes more, thicker blocks more). Ranking-only
    proxies (ATR / unknown thickness) get reflection_floor = None: their T is relative, so a floor
    would be meaningless.
    """
    lib = get_library()
    try:
        s = lib.get(polymer_id)
    except KeyError:
        guess = find_polymers(re.sub(r"[-_]", " ", polymer_id).split()[0] if polymer_id else "")["polymers"][:8]
        return {"error": f"Unknown polymer_id {polymer_id!r}. Use an exact id from a tool result or find_polymers.",
                "did_you_mean": [g["polymer_id"] for g in guess]}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, thicknesses_mm,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}
    floor = round((1.0 - fresnel_R(s.refractive_index)) ** 2, 4) if s.calibrated else None
    rows = []
    for d in sorted(spec.thicknesses_mm):
        tr = sheet_transmission(s, d, spec.include_fresnel)
        cand = _evaluate(tr, spec, [s], [d])
        bands = []
        for b in cand.bands:
            bd = {"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um, "coverage": b.coverage,
                  "mean_T": b.mean_T, "passed": b.passed}
            if b.mean_T is not None:
                bd["margin"] = (round(b.mean_T - min_pass_T, 4) if b.kind == "pass"
                                else round(max_stop_T - b.mean_T, 4))
                if floor is not None:
                    bd["headroom_below_floor"] = round(floor - b.mean_T, 4)
            bands.append(bd)
        rows.append({"thickness_mm": d, "score": cand.score, "passed_all": cand.passed_all,
                     "confidence": cand.confidence.value, "bands": bands})
    best = max(rows, key=lambda r: (r["passed_all"], r["score"], r["thickness_mm"]))
    return {"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
            "reflection_floor": floor,
            "floor_note": (None if floor is not None else
                          "ranking-only proxy (unknown thickness): T is relative, no real floor"),
            "min_pass_T": min_pass_T, "max_stop_T": max_stop_T, "sensor": sensor,
            "light_source": light_source, "spectral_weighting": spectral_weighting,
            "thicknesses_mm": [r["thickness_mm"] for r in rows],
            "best_thickness_mm": best["thickness_mm"], "best_passed_all": best["passed_all"],
            "scan": rows,
            "how_to_read": ("Each row is one sheet thickness. Per band: mean_T and margin to the requirement "
                            "(positive meets spec); headroom_below_floor = reflection_floor - mean_T is what "
                            "absorption removes at that thickness (~0 = reflection-limited, thickness cannot "
                            "help; larger = absorption-limited). best_thickness_mm maximises "
                            "(passed_all, score, thickness).")}


def absorption_scan(polymer_id: str, thickness_mm: float = 1.0,
                    t_threshold: float = 0.5, n_features: int = 5) -> dict:
    """Coarse map of where a material transmits and where it absorbs, at one thickness.

    Splits the coverage into contiguous transparent windows (T >= t_threshold) and absorption
    bands (T < t_threshold), reporting each feature's range, centre and mean T, plus the
    material's reflection floor (the ceiling any sheet of it reaches). Answers "where can I use
    this material as a window" and "what does it absorb" -- complements inspect_polymer_spectrum
    (peak points) and compare_materials (spec-band margins). Ranking-only proxies (ATR / unknown
    thickness) get reflection_floor = None: their T is relative, so a floor would be meaningless.
    """
    lib = get_library()
    try:
        s = lib.get(polymer_id)
    except KeyError:
        guess = find_polymers(re.sub(r"[-_]", " ", polymer_id).split()[0] if polymer_id else "")["polymers"][:8]
        return {"error": f"Unknown polymer_id {polymer_id!r}. Use an exact id from a tool result or find_polymers.",
                "did_you_mean": [g["polymer_id"] for g in guess]}
    tr = sheet_transmission(s, thickness_mm)
    wl, T = tr.wavelength_um, tr.T
    floor = round((1.0 - fresnel_R(s.refractive_index)) ** 2, 4) if s.calibrated else None

    def runs(mask: np.ndarray) -> list[tuple[int, int]]:
        """Index ranges of consecutive True points, at least 2 points long."""
        out, start = [], None
        for i, m in enumerate(mask):
            if m and start is None:
                start = i
            elif not m and start is not None:
                if i - start >= 2:
                    out.append((start, i - 1))
                start = None
        if start is not None and len(wl) - start >= 2:
            out.append((start, len(wl) - 1))
        return out

    def feature(lo: int, hi: int) -> dict:
        seg = T[lo:hi + 1]
        return {"low_um": round(float(wl[lo]), 3), "high_um": round(float(wl[hi]), 3),
                "center_um": round(float(wl[(lo + hi) // 2]), 3),
                "mean_T": round(float(np.mean(seg)), 4), "min_T": round(float(np.min(seg)), 4)}

    windows = sorted((feature(a, b) for a, b in runs(T >= t_threshold)),
                     key=lambda d: d["mean_T"], reverse=True)[:n_features]
    bands = sorted((feature(a, b) for a, b in runs(T < t_threshold)),
                   key=lambda d: d["mean_T"])[:n_features]
    widest = max((feature(a, b) for a, b in runs(T >= t_threshold)),
                 key=lambda d: d["high_um"] - d["low_um"], default=None)
    return {"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
            "thickness_mm": thickness_mm, "t_threshold": t_threshold,
            "reflection_floor": floor,
            "floor_note": (None if floor is not None else
                          "ranking-only proxy (unknown thickness): T is relative, no real floor"),
            "transparent_windows": windows, "absorption_bands": bands, "widest_window": widest,
            "how_to_read": ("transparent_windows are contiguous wavelength ranges where a sheet of this "
                            "thickness transmits >= t_threshold; absorption_bands are the ranges where it "
                            "absorbs below it. reflection_floor = (1-R)^2 is the ceiling any sheet of this "
                            "material reaches (absorption only lowers T below it). widest_window is the "
                            "longest usable range. Ranking-only proxies have no real floor.")}


def stack_explain(polymer_ids: list[str], thicknesses_mm: list[float],
                  pass_bands_um: list[list[float]] | None = None,
                  stop_bands_um: list[list[float]] | None = None,
                  min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                  sensor: str | None = None, light_source: str | None = None,
                  spectral_weighting: bool = True) -> dict:
    """Explain a specific stack layer by layer: what each layer contributes and which is the bottleneck.

    evaluate_stacked_filters searches for the best stack; compare_materials explains why a material
    wins at one thickness. This answers "why does THIS stack pass or fail": for every layer, the
    single-sheet per-band mean T, its reflection floor (1-R)^2 and the headroom below it; the stack
    result (per-band mean T, score, pass/fail); and the bottleneck per band -- the layer whose
    deficit against that band's requirement (min_pass_T - mean_T for a pass band, mean_T - max_stop_T
    for a stop band) is largest, i.e. the layer dragging the stack down.
    """
    lib = get_library()
    if not polymer_ids or len(polymer_ids) != len(thicknesses_mm):
        return {"error": "polymer_ids and thicknesses_mm must be the same non-empty length",
                "polymer_ids": len(polymer_ids), "thicknesses_mm": len(thicknesses_mm)}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                          thicknesses_mm, light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}
    try:
        trs = [sheet_transmission(s, float(d)) for s, d in zip(specs, thicknesses_mm)]
        tr_stack = stack(trs) if len(trs) > 1 else trs[0]
    except ValueError as e:
        return {"error": str(e),
                "layers": [{"polymer_id": s.polymer_id, "thickness_mm": d}
                           for s, d in zip(specs, thicknesses_mm)]}
    sensor_name, source = (spec.sensor, spec.light_source) if spec.spectral_weighting else (None, None)
    bands = [*spec.pass_bands, *spec.stop_bands]
    per_layer = []
    for s, d, tr in zip(specs, thicknesses_mm, trs):
        floor = round((1.0 - fresnel_R(s.refractive_index)) ** 2, 4) if s.calibrated else None
        layer_bands = []
        for b in bands:
            br = band_metrics(tr, b, sensor_name, source)
            row = {"kind": "pass" if isinstance(b, PassBand) else "stop", "low_um": b.low_um, "high_um": b.high_um,
                   "coverage": br.coverage, "mean_T": br.mean_T, "passed": br.passed}
            if br.mean_T is not None and floor is not None:
                row["headroom_below_floor"] = round(floor - br.mean_T, 4)
            layer_bands.append(row)
        per_layer.append({"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                          "thickness_mm": d, "reflection_floor": floor,
                          "confidence": tr.confidence.value, "bands": layer_bands})
    cand = _evaluate(tr_stack, spec, specs, [float(d) for d in thicknesses_mm])
    stack_bands = [{"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um, "coverage": b.coverage,
                    "mean_T": b.mean_T, "min_T": b.min_T, "passed": b.passed, "note": b.note}
                   for b in cand.bands]
    bottlenecks = []
    for i, b in enumerate(bands):
        scored = [(pl["polymer_id"], pl["bands"][i]["mean_T"]) for pl in per_layer
                  if pl["bands"][i]["mean_T"] is not None]
        if not scored:
            continue
        deficit = (lambda mt: min_pass_T - mt) if isinstance(b, PassBand) else (lambda mt: mt - max_stop_T)
        pid, mt = max(scored, key=lambda r: deficit(r[1]))
        bottlenecks.append({"band": f"{'pass' if isinstance(b, PassBand) else 'stop'} "
                            f"{b.low_um}-{b.high_um} um", "polymer_id": pid,
                            "mean_T": mt, "deficit": round(deficit(mt), 4)})
    return {"stack": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                                  "thickness_mm": d} for s, d in zip(specs, thicknesses_mm)],
                      "band_results": stack_bands, "score": cand.score,
                      "passed_all": cand.passed_all, "confidence": cand.confidence.value},
            "per_layer": per_layer, "bottlenecks": bottlenecks,
            "how_to_read": ("stack.band_results is the evaluated stack: per-band mean T, pass/fail and score. "
                            "per_layer reports each layer's own single-sheet mean T per band, its reflection "
                            "floor (1-R)^2 and headroom_below_floor (floor - mean_T: what absorption removes at "
                            "that thickness). bottleneck per band names the layer with the largest deficit against "
                            "that band's requirement (min_pass_T - mean_T for pass, mean_T - max_stop_T for stop) -- "
                            "the layer dragging the stack down. Ranking-only proxies (ATR / unknown thickness) get "
                            "reflection_floor = None: their T is relative, so a floor is meaningless.")}


DEFAULT_STACK_GRID = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]  # mm thicknesses swept per layer


def stack_scan(polymer_ids: list[str],
               pass_bands_um: list[list[float]] | None = None,
               stop_bands_um: list[list[float]] | None = None,
               min_pass_T: float = 0.7, max_stop_T: float = 0.01,
               sensor: str | None = None, light_source: str | None = None,
               spectral_weighting: bool = True,
               thickness_grid_mm: list[float] | None = None, top_k: int = 5) -> dict:
    """Sweep thickness combinations for a CHOSEN stack and report the best ones.

    thickness_scan sweeps one material; evaluate_stacked_filters discovers which stacks to try;
    stack_explain explains a fixed stack. This answers "which thicknesses should THIS stack be":
    every layer is swept over the grid independently, every combination is stacked and evaluated,
    and the top_k are returned ranked by score with per-band mean T and pass flags. Ties break
    toward the thinner stack (less absorption loss), matching evaluate_stacked_filters.
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    grid = sorted({float(d) for d in (thickness_grid_mm if thickness_grid_mm else DEFAULT_STACK_GRID)})
    if not grid or any(d <= 0 for d in grid):
        return {"error": "thickness_grid_mm must be a non-empty list of thicknesses (mm)"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, grid,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}
    candidates = []
    evaluated = 0
    for ds in itertools.product(grid, repeat=len(specs)):
        try:
            trs = [sheet_transmission(s, d) for s, d in zip(specs, ds)]
            tr = stack(trs) if len(trs) > 1 else trs[0]
        except ValueError:  # no shared wavelength coverage for this combination
            continue
        evaluated += 1
        candidates.append(_evaluate(tr, spec, specs, list(ds)))
    # same ranking as the screeners: pass/fail first, score, then the thinner stack
    candidates.sort(key=lambda r: (r.passed_all, r.score, -sum(r.thicknesses_mm)), reverse=True)

    def compact(r: CandidateResult) -> dict:
        return {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family, "thickness_mm": d}
                           for s, d in zip(specs, r.thicknesses_mm)],
                "band_results": [{"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um, "coverage": b.coverage,
                                  "mean_T": b.mean_T, "passed": b.passed, "note": b.note} for b in r.bands],
                "score": r.score, "passed_all": r.passed_all, "confidence": r.confidence.value}

    return {"stack": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family}
                                  for s in specs],
                      "thickness_grid_mm": grid, "combinations_evaluated": evaluated, "top_k": top_k},
            "candidates": [compact(r) for r in candidates[:max(1, top_k)]],
            "how_to_read": ("candidates are ranked by (passed_all, score, then thinner stack). Each candidate is "
                            "one thickness combination of the stack: layers give the per-layer thickness, "
                            "band_results the per-band mean T / pass flag for that combination, score 0-1, "
                            "passed_all whether every band passes. thickness_grid_mm is swept for every layer "
                            "independently, so the grid is the full Cartesian product -- a wide grid covers more, "
                            "a coarse grid may miss the optimum. Ranking-only layers (proxy confidence) never "
                            "certify; see stack_explain to find which layer drags a fixed stack down.")}


DEFAULT_ROBUST_FRACS = [0.05, 0.10, 0.20]  # relative thickness errors swept per layer


def thickness_robustness(polymer_ids: list[str], thicknesses_mm: list[float],
                         pass_bands_um: list[list[float]] | None = None,
                         stop_bands_um: list[list[float]] | None = None,
                         min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                         sensor: str | None = None, light_source: str | None = None,
                         spectral_weighting: bool = True,
                         delta_fracs: list[float] | None = None) -> dict:
    """How much can each layer's thickness be off before the stack fails?

    stack_scan picks the best thickness; this answers the manufacturing question -- "if the layer
    is really 10-20% off, does the stack still pass?". For every layer, sweep +/-delta_frac of its
    thickness, re-evaluate the whole stack, and report each perturbation's score, pass flags and
    worst per-band mean T. Layers that survive every error are robust; the layer that flips first
    (and by how much) is the fragile one. Answers "how tolerant is this design".
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    if len(thicknesses_mm) != len(polymer_ids):
        return {"error": "thicknesses_mm must match polymer_ids length"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    if any(d <= 0 for d in thicknesses_mm):
        return {"error": "thicknesses_mm must be positive thicknesses (mm)"}
    fracs = sorted({float(f) for f in (delta_fracs if delta_fracs else DEFAULT_ROBUST_FRACS)})
    if not fracs or any(f <= 0 or f >= 1 for f in fracs):
        return {"error": "delta_fracs must be relative errors in (0, 1), e.g. [0.05, 0.1]"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                          list(thicknesses_mm), light_source=light_source,
                          spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}

    def evaluate(ds):
        trs = [sheet_transmission(s, d) for s, d in zip(specs, ds)]
        tr = stack(trs) if len(trs) > 1 else trs[0]
        return _evaluate(tr, spec, specs, list(ds))

    nominal = evaluate(list(thicknesses_mm))

    def point(r):
        bands = [{"kind": b.kind, "mean_T": b.mean_T, "passed": b.passed} for b in r.bands]
        pass_T = [b["mean_T"] for b in bands if b["kind"] == "pass" and b["mean_T"] is not None]
        stop_T = [b["mean_T"] for b in bands if b["kind"] == "stop" and b["mean_T"] is not None]
        return {"score": r.score, "passed_all": r.passed_all,
                "pass_mean_T": min(pass_T) if pass_T else None,   # worst case: the weakest pass band
                "stop_mean_T": max(stop_T) if stop_T else None}   # worst case: the worst stop band

    layers = []
    for i, s in enumerate(specs):
        base = float(thicknesses_mm[i])
        sweeps = []
        for f in fracs:
            for sign, direction in ((1, "up"), (-1, "down")):
                ds = list(thicknesses_mm)
                ds[i] = base * (1 + sign * f)
                sweeps.append({"frac": f, "direction": direction, "thickness_mm": round(ds[i], 4),
                               **point(evaluate(ds))})
        drops = [(max(0.0, nominal.score - sw["score"]), sw) for sw in sweeps]
        max_drop = max(d for d, _ in drops)
        layers.append({"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                       "thickness_mm": base, "sweeps": sweeps,
                       "max_drop": round(max_drop, 4),
                       "passes_at_all_errors": all(sw["passed_all"] for sw in sweeps)})
    layers.sort(key=lambda l: (-l["max_drop"], l["polymer_id"]))
    worst_layer = layers[0]
    worst_sweep = min(worst_layer["sweeps"], key=lambda sw: sw["score"]) if worst_layer["max_drop"] > 0 else None
    return {"stack": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                                   "thickness_mm": d} for s, d in zip(specs, thicknesses_mm)],
                      "nominal": point(nominal) | {"band_results": [
                          {"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um, "coverage": b.coverage,
                           "mean_T": b.mean_T, "passed": b.passed, "note": b.note} for b in nominal.bands]},
                      "delta_fracs": fracs},
            "layers": layers,
            "most_sensitive": {"polymer_id": worst_layer["polymer_id"], "name": worst_layer["name"],
                               "thickness_mm": worst_layer["thickness_mm"], "max_drop": worst_layer["max_drop"],
                               "worst_frac": worst_sweep["frac"] if worst_sweep else None,
                               "worst_direction": worst_sweep["direction"] if worst_sweep else None},
            "robust_layers": [l["polymer_id"] for l in layers if l["passes_at_all_errors"]],
            "how_to_read": ("layers is ranked by max_drop (score lost at the worst +/-delta_frac error, higher "
                            "worse). Each layer's sweeps list every perturbation: frac/direction/thickness_mm of "
                            "that layer, score and passed_all after it, and pass_mean_T / stop_mean_T -- the worst "
                            "per-band mean T at that error. passes_at_all_errors: the layer survives every error "
                            "(robust); False means a thickness slip of that frac breaks the spec. most_sensitive "
                            "names the fragile layer and the worst error direction. This is the manufacturing "
                            "complement to stack_scan: stack_scan picks the best thickness, this says how "
                            "forgiving it is. A layer that never flips has zero max_drop: its thickness is "
                            "irrelevant (e.g. a clear layer whose absorption is negligible).")}


def robustness_scan(polymer_ids: list[str],
                    pass_bands_um: list[list[float]] | None = None,
                    stop_bands_um: list[list[float]] | None = None,
                    min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                    sensor: str | None = None, light_source: str | None = None,
                    spectral_weighting: bool = True,
                    thickness_grid_mm: list[float] | None = None,
                    delta_fracs: list[float] | None = None, top_k: int = 5) -> dict:
    """Which thickness design tolerates thickness error best?

    stack_scan picks the best nominal thickness; thickness_robustness checks ONE fixed stack for
    error tolerance. This bridges the two: it sweeps the whole thickness grid (Cartesian product)
    AND, for every combination, the +/- delta_frac errors on every layer, scoring each design by its
    WORST-case score across all perturbations (nominal included). The most robust design stays
    closest to spec even when layers are off. Answers "which thicknesses should this stack be to
    survive fabrication slip".
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    grid = sorted({float(d) for d in (thickness_grid_mm if thickness_grid_mm else DEFAULT_STACK_GRID)})
    if not grid or any(d <= 0 for d in grid):
        return {"error": "thickness_grid_mm must be a non-empty list of thicknesses (mm)"}
    fracs = sorted({float(f) for f in (delta_fracs if delta_fracs else DEFAULT_ROBUST_FRACS)})
    if not fracs or any(f <= 0 or f >= 1 for f in fracs):
        return {"error": "delta_fracs must be relative errors in (0, 1), e.g. [0.05, 0.1]"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, grid,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}

    def evaluate(ds):
        trs = [sheet_transmission(s, d) for s, d in zip(specs, ds)]
        tr = stack(trs) if len(trs) > 1 else trs[0]
        return _evaluate(tr, spec, specs, list(ds))

    def point(r):
        bands = [{"kind": b.kind, "mean_T": b.mean_T, "passed": b.passed} for b in r.bands]
        pass_T = [b["mean_T"] for b in bands if b["kind"] == "pass" and b["mean_T"] is not None]
        stop_T = [b["mean_T"] for b in bands if b["kind"] == "stop" and b["mean_T"] is not None]
        return {"score": r.score, "passed_all": r.passed_all,
                "pass_mean_T": min(pass_T) if pass_T else None,   # worst case: the weakest pass band
                "stop_mean_T": max(stop_T) if stop_T else None}   # worst case: the worst stop band

    candidates = []
    evaluated = 0
    for ds in itertools.product(grid, repeat=len(specs)):
        try:
            base = evaluate(list(ds))
        except ValueError:  # no shared wavelength coverage for this combination
            continue
        evaluated += 1
        worst = point(base)
        robust_pass = base.passed_all
        # worst-case over every +/- frac error on every layer (nominal included)
        for i in range(len(specs)):
            for f in fracs:
                for sign in (1, -1):
                    pds = list(ds)
                    pds[i] = ds[i] * (1 + sign * f)
                    try:
                        pt = point(evaluate(pds))
                    except ValueError:
                        continue
                    if pt["score"] < worst["score"]:
                        worst = pt
                    robust_pass = robust_pass and pt["passed_all"]
        candidates.append({"thicknesses_mm": list(ds), "nominal": point(base),
                           "robust": worst, "robust_pass": robust_pass})
    # robust designs first, then worst-case score, then nominal score, then the thinner stack
    candidates.sort(key=lambda c: (c["robust_pass"], c["robust"]["score"], c["nominal"]["score"],
                                   -sum(c["thicknesses_mm"])), reverse=True)

    def compact(c):
        return {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family, "thickness_mm": d}
                           for s, d in zip(specs, c["thicknesses_mm"])],
                "nominal": c["nominal"], "robust": c["robust"], "robust_pass": c["robust_pass"]}

    return {"stack": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family}
                                  for s in specs],
                      "thickness_grid_mm": grid, "delta_fracs": fracs,
                      "combinations_evaluated": evaluated, "top_k": top_k},
            "candidates": [compact(c) for c in candidates[:max(1, top_k)]],
            "how_to_read": ("candidates are ranked by (robust_pass, robust score, nominal score, then thinner "
                            "stack). Each candidate is one thickness combination: layers give the per-layer "
                            "thickness, nominal the score/pass flags at the exact thickness, robust the WORST-case "
                            "score/pass flags and worst per-band mean T across every +/-delta_frac error on every "
                            "layer. robust_pass: the design passes even at its worst thickness error. So two "
                            "designs can both pass nominally, but the one with the higher robust score / robust_pass "
                            "is the one that survives fabrication slip. This is the manufacturing complement: "
                            "stack_scan picks the best nominal thickness, thickness_robustness checks one fixed "
                            "stack, this picks the thickness design that tolerates error best.")}


def stack_optimize(polymer_ids: list[str],
                   pass_bands_um: list[list[float]] | None = None,
                   stop_bands_um: list[list[float]] | None = None,
                   min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                   sensor: str | None = None, light_source: str | None = None,
                   spectral_weighting: bool = True,
                   thickness_grid_mm: list[float] | None = None,
                   start_thicknesses_mm: list[float] | None = None,
                   max_passes: int = 8, top_k: int = 5) -> dict:
    """Actively optimise a stack's thicknesses to maximise score (coordinate ascent).

    stack_scan evaluates every grid combination (Cartesian, expensive); this instead refines each
    layer's thickness greedily -- pick the grid point that maximises the stack score, move there,
    repeat passes until no layer improves. Answers "what is the best thickness for THIS stack,
    actively optimised, not just sampled on a grid". Reports the optimised thicknesses, the final
    score and per-band results, plus the optimisation trace (which layer moved, from/to, to what
    score). Complements stack_scan (best grid combination), thickness_robustness / robustness_scan
    (error tolerance): this is the active maximiser.
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    grid = sorted({float(d) for d in (thickness_grid_mm if thickness_grid_mm else DEFAULT_STACK_GRID)})
    if not grid or any(d <= 0 for d in grid):
        return {"error": "thickness_grid_mm must be a non-empty list of thicknesses (mm)"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, grid,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}
    if start_thicknesses_mm is None:
        start = [1.0] * len(specs)
    else:
        start = [float(d) for d in start_thicknesses_mm]
        if len(start) != len(specs):
            return {"error": "start_thicknesses_mm must have one thickness per layer"}
        if any(d <= 0 for d in start):
            return {"error": "start_thicknesses_mm must be positive thicknesses (mm)"}

    def evaluate(ds):
        trs = [sheet_transmission(s, d) for s, d in zip(specs, ds)]
        tr = stack(trs) if len(trs) > 1 else trs[0]
        return _evaluate(tr, spec, specs, list(ds))

    def band_rows(res):
        return [{"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um, "coverage": b.coverage,
                 "mean_T": b.mean_T, "passed": b.passed, "note": b.note} for b in res.bands]

    cur = list(start)
    cur_res = evaluate(cur)
    cur_score = cur_res.score
    best_res, best_ds = cur_res, list(cur)
    evaluated = 1
    trace = []
    passes = 0
    for _ in range(max(1, max_passes)):
        passes += 1
        improved = False
        for i in range(len(specs)):
            best_d, best_s, best_r = cur[i], cur_score, cur_res
            for d in grid:
                if d == cur[i]:
                    continue
                pds = list(cur)
                pds[i] = d
                try:
                    res = evaluate(pds)
                except ValueError:
                    continue
                evaluated += 1
                if res.score > best_s + 1e-12:
                    best_d, best_s, best_r = d, res.score, res
            if best_s > cur_score + 1e-12:  # accepted move strictly improves this layer
                cur[i] = best_d
                cur_score = best_s
                best_res, best_ds = best_r, list(cur)
                trace.append({"pass": passes, "layer_index": i,
                              "polymer_id": specs[i].polymer_id, "thickness_mm": best_d,
                              "score": round(best_s, 4)})
                improved = True
        if not improved:
            break

    return {"stack": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family}
                                  for s in specs],
                      "thickness_grid_mm": grid, "start_thicknesses_mm": start,
                      "passes_run": passes, "combinations_evaluated": evaluated, "top_k": top_k},
            "optimised": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                                       "thickness_mm": d}
                                      for s, d in zip(specs, best_ds)],
                          "band_results": band_rows(best_res),
                          "score": best_res.score, "passed_all": best_res.passed_all,
                          "confidence": best_res.confidence.value},
            "trace": trace,
            "how_to_read": ("stack.start_thicknesses_mm is where the optimiser began (default 1 mm/layer). "
                            "optimised.layers gives the actively optimised per-layer thickness; optimised. "
                            "band_results the evaluated per-band mean T / pass flags and score at that design. "
                            "trace is the optimisation path: each entry is a pass number, the layer whose "
                            "thickness changed, the new thickness and the resulting score. So a layer that "
                            "never appears in the trace was already at its best grid point. stack_optimize is "
                            "the active maximiser (coordinate ascent over the grid); stack_scan evaluates "
                            "every grid combination, thickness_robustness / robustness_scan check error "
                            "tolerance. Use stack_optimize to drive the score up, then robustness_scan to "
                            "check the design survives fabrication slip.")}


def stack_absorption_scan(polymer_ids: list[str], thicknesses_mm: list[float],
                          t_threshold: float = 0.5, n_features: int = 5) -> dict:
    """Coarse map of where a STACK transmits and absorbs, at the given layer thicknesses.

    absorption_scan maps ONE material; stack_explain reports per-band mean T and the bottleneck.
    This maps the whole stack's transmission into contiguous transparent windows (T >= t_threshold)
    and absorption bands (T < t_threshold), each with its range, centre, mean and min T. Answers
    "where does this stack act as a filter -- where does it pass and where does it block", and
    complements stack_scan / stack_optimize (which optimise thickness) by showing the resulting
    pass/stop layout of the design. Incoherent multi-layer Fresnel, so there is no single
    reflection floor; the practical ceiling is the stack's own max T.
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    if len(thicknesses_mm) != len(polymer_ids):
        return {"error": "thicknesses_mm must match polymer_ids length"}
    if any(d <= 0 for d in thicknesses_mm):
        return {"error": "thicknesses_mm must be positive thicknesses (mm)"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    trs = [sheet_transmission(s, d) for s, d in zip(specs, thicknesses_mm)]
    try:
        tr = stack(trs) if len(trs) > 1 else trs[0]
    except ValueError as e:  # no shared wavelength coverage for this stack
        return {"error": str(e)}
    wl, T = tr.wavelength_um, tr.T

    def runs(mask):
        """Index ranges of consecutive True points, at least 2 points long."""
        out, start = [], None
        for i, m in enumerate(mask):
            if m and start is None:
                start = i
            elif not m and start is not None:
                if i - start >= 2:
                    out.append((start, i - 1))
                start = None
        if start is not None and len(wl) - start >= 2:
            out.append((start, len(wl) - 1))
        return out

    def feature(lo: int, hi: int) -> dict:
        seg = T[lo:hi + 1]
        return {"low_um": round(float(wl[lo]), 3), "high_um": round(float(wl[hi]), 3),
                "center_um": round(float(wl[(lo + hi) // 2]), 3),
                "mean_T": round(float(np.mean(seg)), 4), "min_T": round(float(np.min(seg)), 4)}

    windows = sorted((feature(a, b) for a, b in runs(T >= t_threshold)),
                     key=lambda d: d["mean_T"], reverse=True)[:n_features]
    bands = sorted((feature(a, b) for a, b in runs(T < t_threshold)),
                   key=lambda d: d["mean_T"])[:n_features]
    widest = max((feature(a, b) for a, b in runs(T >= t_threshold)),
                 key=lambda d: d["high_um"] - d["low_um"], default=None)
    return {"stack": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                                  "thickness_mm": d}
                                 for s, d in zip(specs, thicknesses_mm)],
                      "t_threshold": t_threshold},
            "confidence": tr.confidence.value,
            "transparent_windows": windows, "absorption_bands": bands, "widest_window": widest,
            "how_to_read": ("transparent_windows are contiguous wavelength ranges where the STACK transmits "
                            ">= t_threshold; absorption_bands are the ranges where it absorbs below it. Each "
                            "feature gives its range, centre, mean and min T. widest_window is the longest "
                            "usable range. The stack is incoherent multi-layer Fresnel, so there is no single "
                            "reflection floor -- the practical ceiling is the stack's own max T. Use "
                            "stack_explain for per-band mean T / bottleneck and stack_scan / stack_optimize to "
                            "optimise the layer thicknesses.")}


def robustness_screen(pass_bands_um: list[list[float]] | None = None,
                      stop_bands_um: list[list[float]] | None = None,
                      min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                      sensor: str | None = None, light_source: str | None = None,
                      spectral_weighting: bool = True,
                      thickness_grid_mm: list[float] | None = None,
                      delta_fracs: list[float] | None = None, top_k: int = 5) -> dict:
    """Which single material survives fabrication slip best? (whole-library robustness screen)

    screen_single_polymers picks each material's best NOMINAL thickness; thickness_robustness and
    robustness_scan check error tolerance of ONE chosen stack. This bridges them at the screening
    level: for EVERY library material, sweep the thickness grid and, per thickness, take the
    worst-case score across +/- delta_frac thickness perturbations (nominal included). Each
    material is kept at its most robust thickness; materials rank by (robust_pass, robust score,
    nominal score, then thicker sheet). Answers "which single-sheet material still meets spec if
    the sheet comes out 5-20% off".
    """
    lib = get_library()
    grid = sorted({float(d) for d in (thickness_grid_mm if thickness_grid_mm else DEFAULT_STACK_GRID)})
    if not grid or any(d <= 0 for d in grid):
        return {"error": "thickness_grid_mm must be a non-empty list of thicknesses (mm)"}
    fracs = sorted({float(f) for f in (delta_fracs if delta_fracs else DEFAULT_ROBUST_FRACS)})
    if not fracs or any(f <= 0 or f >= 1 for f in fracs):
        return {"error": "delta_fracs must be relative errors in (0, 1), e.g. [0.05, 0.1]"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, grid,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}

    def point(r):
        bands = [{"kind": b.kind, "mean_T": b.mean_T, "passed": b.passed} for b in r.bands]
        pass_T = [b["mean_T"] for b in bands if b["kind"] == "pass" and b["mean_T"] is not None]
        stop_T = [b["mean_T"] for b in bands if b["kind"] == "stop" and b["mean_T"] is not None]
        return {"score": r.score, "passed_all": r.passed_all,
                "pass_mean_T": min(pass_T) if pass_T else None,   # worst case: the weakest pass band
                "stop_mean_T": max(stop_T) if stop_T else None}   # worst case: the worst stop band

    pool = [s for s in lib.all() if s.calibrated or spec.allow_relative_proxy]
    bests = []
    for s in pool:
        best = None
        for d in grid:
            try:
                nominal = point(_evaluate(sheet_transmission(s, d, spec.include_fresnel), spec, [s], [d]))
            except ValueError:
                continue
            robust, robust_pass = nominal, nominal["passed_all"]
            for f in fracs:
                for sign in (1, -1):
                    pt = d * (1 + sign * f)
                    if pt <= 0:
                        continue
                    try:
                        p = point(_evaluate(sheet_transmission(s, pt, spec.include_fresnel), spec, [s], [pt]))
                    except ValueError:
                        continue
                    if p["score"] < robust["score"]:
                        robust = p
                    robust_pass = robust_pass and p["passed_all"]
            key = (robust_pass, robust["score"], nominal["score"], d)  # ties -> thicker (stiffer) sheet
            if best is None or key > best[0]:
                best = (key, d, nominal, robust, robust_pass)
        if best is not None:
            bests.append((best[0], s, best[1], best[2], best[3], best[4]))
    bests.sort(key=lambda b: b[0], reverse=True)
    candidates = [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                   "confidence": "calibrated_transmission" if s.calibrated else "relative_proxy",
                   "thickness_mm": d, "nominal": nominal, "robust": robust, "robust_pass": rp}
                  for _key, s, d, nominal, robust, rp in bests[:max(1, top_k)]]
    return {"thicknesses_tested_mm": grid, "delta_fracs": fracs, "sensor_check": _with_gate(spec),
            "materials_scanned": len(pool), "candidates": candidates,
            "any_passed": any(c["robust_pass"] for c in candidates),
            "how_to_read": ("candidates are ranked by (robust_pass, robust score, nominal score, then thicker "
                            "sheet). Each is one library material at its MOST ROBUST thickness: nominal the "
                            "score/pass flags at the exact thickness, robust the WORST-case score/pass flags "
                            "and worst per-band mean T across every +/-delta_frac thickness error (nominal "
                            "included). robust_pass: the material meets spec even when the sheet is off by "
                            "the largest swept error. This is the whole-library complement of "
                            "screen_single_polymers (best nominal thickness per material) and of "
                            "thickness_robustness / robustness_scan (error tolerance of one chosen stack): "
                            "it says which single sheet survives fabrication slip best. Materials whose "
                            "thickness is irrelevant (clear sheets) keep their thickest swept grid point.")}


def compare_stacks(stack_a_ids: list[str], stack_a_thicknesses_mm: list[float],
                   stack_b_ids: list[str], stack_b_thicknesses_mm: list[float],
                   pass_bands_um: list[list[float]] | None = None,
                   stop_bands_um: list[list[float]] | None = None,
                   min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                   sensor: str | None = None, light_source: str | None = None,
                   spectral_weighting: bool = True) -> dict:
    """Side-by-side physics comparison of two stacks: which one wins, per band and overall.

    compare_materials explains WHY single materials rank as they do; stack_explain unpacks ONE stack.
    This answers "stack A or stack B?" -- both stacks are evaluated against the same spec and, per band,
    it reports each stack's mean T, the delta (a - b) and the winner (higher mean T wins a pass band,
    lower wins a stop band), plus scores, pass flags and total thicknesses. The head-to-head complement
    of compare_materials for stacks.
    """
    lib = get_library()

    def resolve(ids, thicknesses, label):
        if not ids:
            return {"error": f"stack_{label}_ids must be a non-empty list of stack layers"}
        if len(thicknesses) != len(ids):
            return {"error": f"stack_{label}_thicknesses_mm must match stack_{label}_ids length"}
        if any(d <= 0 for d in thicknesses):
            return {"error": f"stack_{label}_thicknesses_mm must be positive thicknesses (mm)"}
        specs = []
        for pid in ids:
            try:
                specs.append(lib.get(pid))
            except KeyError:
                guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
                return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                        "did_you_mean": [g["polymer_id"] for g in guess]}
        return {"specs": specs, "thicknesses": list(thicknesses)}

    a, b = resolve(stack_a_ids, stack_a_thicknesses_mm, "a"), resolve(stack_b_ids, stack_b_thicknesses_mm, "b")
    if "error" in a:
        return a
    if "error" in b:
        return b
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}

    def evaluate(side):
        trs = [sheet_transmission(s, d, spec.include_fresnel) for s, d in zip(side["specs"], side["thicknesses"])]
        tr = stack(trs) if len(trs) > 1 else trs[0]
        return _evaluate(tr, spec, side["specs"], side["thicknesses"])

    try:
        ra, rb = evaluate(a), evaluate(b)
    except ValueError as e:  # no shared wavelength coverage within a stack
        return {"error": str(e)}

    def band_row(ba, bb):
        a_t, b_t = ba.mean_T, bb.mean_T
        if a_t is None and b_t is None:
            winner = "tie"
        elif a_t is None:
            winner = "b"          # uncovered band is pessimistic: the other stack wins it
        elif b_t is None:
            winner = "a"
        elif ba.kind == "stop":
            winner = "a" if a_t < b_t else ("b" if b_t < a_t else "tie")
        else:
            winner = "a" if a_t > b_t else ("b" if b_t > a_t else "tie")
        return {"kind": ba.kind, "low_um": ba.low_um, "high_um": ba.high_um,
                "a_mean_T": a_t, "b_mean_T": b_t,
                "delta_T": None if a_t is None or b_t is None else round(a_t - b_t, 4),
                "winner": winner, "a_passed": ba.passed, "b_passed": bb.passed}

    bands = [band_row(ba, bb) for ba, bb in zip(ra.bands, rb.bands)]
    ta, tb = round(sum(a["thicknesses"]), 4), round(sum(b["thicknesses"]), 4)
    if ra.score != rb.score:
        overall = "a" if ra.score > rb.score else "b"
    elif ta != tb:
        overall = "a" if ta < tb else "b"   # score tie -> the thinner stack
    else:
        overall = "tie"
    wins_a = sum(1 for x in bands if x["winner"] == "a")
    wins_b = sum(1 for x in bands if x["winner"] == "b")
    ties = sum(1 for x in bands if x["winner"] == "tie")
    verdict_bits = []
    if overall == "tie":
        verdict_bits.append(f"The stacks tie overall (score {ra.score} vs {rb.score}).")
    else:
        hi, lo = (ra.score, rb.score) if overall == "a" else (rb.score, ra.score)
        verdict_bits.append(f"Stack {overall.upper()} wins overall (score {hi} vs {lo}).")
    if bands:
        verdict_bits.append(f"Band wins: A {wins_a}, B {wins_b}" + (f", ties {ties}" if ties else "") + ".")
    if ra.passed_all and rb.passed_all:
        verdict_bits.append("Both stacks pass every band.")
    elif ra.passed_all != rb.passed_all:
        passing, failing = ("A", "B") if ra.passed_all else ("B", "A")
        verdict_bits.append(f"Stack {passing} passes every band; stack {failing} does not.")

    def side_dict(ids, thicknesses, r):
        return {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family, "thickness_mm": d}
                           for s, d in zip(ids, thicknesses)],
                "total_thickness_mm": round(sum(thicknesses), 4),
                "score": r.score, "passed_all": r.passed_all, "confidence": r.confidence.value}

    return {"stack_a": side_dict(a["specs"], stack_a_thicknesses_mm, ra),
            "stack_b": side_dict(b["specs"], stack_b_thicknesses_mm, rb),
            "bands": bands, "scores": {"a": ra.score, "b": rb.score, "winner": overall},
            "verdict": " ".join(verdict_bits),
            "how_to_read": ("stack_a / stack_b give each stack's layers, total thickness, score, pass flags "
                            "and confidence. bands reports, per band, each stack's mean T, delta_T (a - b) "
                            "and the winner -- higher mean T wins a pass band, lower wins a stop band; a None "
                            "mean T means the data does not cover that band (pessimistic: the other stack "
                            "wins it). scores.winner: higher score wins; a tie goes to the thinner stack. "
                            "This is the head-to-head complement of compare_materials (single materials) and "
                            "stack_explain (one stack's internals): it says WHICH of two stacks fits the spec "
                            "better, band by band.")}


DEFAULT_MIN_THICK_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]


def min_thickness_screen(pass_bands_um: list[list[float]] | None = None,
                         stop_bands_um: list[list[float]] | None = None,
                         min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                         sensor: str | None = None, light_source: str | None = None,
                         spectral_weighting: bool = True,
                         thickness_grid_mm: list[float] | None = None,
                         layers: int = 1, top_k: int = 5) -> dict:
    """Thinnest designs that meet spec: per material (layers=1) or per material pair/triple
    (layers=2/3), the MINIMUM total thickness on the swept grid that passes every band.

    screen_single_polymers / stack_scan answer "best score"; robustness_screen answers "most
    forgiving". This answers "thinnest that works": each single material is swept over the grid and
    keeps its thinnest PASSING thickness; for stacks, the top materials by score feed an exhaustive
    pair/triple sweep and each combination keeps its thinnest passing thickness combination.
    Designs rank by (passes every band, then thinner total, then higher score). The swept grid is
    the limit -- a finer grid may find thinner passing designs (no sub-grid refinement, by design).
    """
    lib = get_library()
    if layers not in (1, 2, 3):
        return {"error": "layers must be 1 (single sheet), 2 (pair) or 3 (triple)"}
    grid = sorted({float(d) for d in (thickness_grid_mm if thickness_grid_mm else DEFAULT_MIN_THICK_GRID)})
    if not grid or any(d <= 0 for d in grid):
        return {"error": "thickness_grid_mm must be a non-empty list of thicknesses (mm)"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, grid,
                          light_source=light_source, spectral_weighting=spectral_weighting)
    except ValueError as e:
        return {"error": str(e)}

    pool = [s for s in lib.all() if s.calibrated or spec.allow_relative_proxy]

    def thinnest(results):
        """Thinnest passing result; if none pass, the best-scoring one (failures still rank)."""
        passing = [r for r in results if r.passed_all]
        if passing:
            return min(passing, key=lambda r: (sum(r.thicknesses_mm), -r.score))
        return max(results, key=lambda r: (r.score, -sum(r.thicknesses_mm)))

    designs: list[tuple] = []  # (rank key, spectrum list, result)
    scanned = len(pool)
    if layers == 1:
        for s in pool:
            results = []
            for d in grid:
                try:
                    results.append(_evaluate(sheet_transmission(s, d, spec.include_fresnel), spec, [s], [d]))
                except ValueError:
                    continue
            if results:
                r = thinnest(results)
                designs.append(((r.passed_all, -sum(r.thicknesses_mm), r.score), [s], r))
    else:
        keep = 20 if layers == 2 else 10  # the top singles by score feed the combination sweep
        top = screen_single(pool, spec, top_k=keep)
        pool = [s for s in pool if s.polymer_id in {r.ids[0] for r in top}]
        scanned = len(pool)
        g = thickness_grid(spec, layers)  # caps the grid for three layers
        cache = {(s.polymer_id, d): sheet_transmission(s, d, spec.include_fresnel)
                 for s in pool for d in g}
        combos = sorted(itertools.product(g, repeat=layers), key=lambda ds: (sum(ds), ds))
        for combo in itertools.combinations(pool, layers):
            if any(a.family and a.family == b.family for a, b in itertools.combinations(combo, 2)):
                continue  # two grades of the same polymer: a thicker single sheet does the job
            r_pass = r_best = None
            for ds in combos:  # ascending total: the first pass is the thinnest on the grid
                try:
                    tr = stack([cache[(a.polymer_id, d)] for a, d in zip(combo, ds)])
                except ValueError:  # no shared wavelength coverage
                    continue
                r = _evaluate(tr, spec, list(combo), list(ds))
                if r_best is None or (r.score, -sum(r.thicknesses_mm)) > (r_best.score, -sum(r_best.thicknesses_mm)):
                    r_best = r
                if r.passed_all:
                    r_pass = r
                    break
            r = r_pass if r_pass is not None else r_best
            if r is not None:
                designs.append(((r.passed_all, -sum(r.thicknesses_mm), r.score), list(combo), r))

    designs.sort(key=lambda x: x[0], reverse=True)
    candidates = [{"materials": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                                  "thickness_mm": d} for s, d in zip(specs, r.thicknesses_mm)],
                   "total_thickness_mm": round(sum(r.thicknesses_mm), 4),
                   "score": r.score, "passed_all": r.passed_all, "confidence": r.confidence.value,
                   "bands": [{"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um,
                              "mean_T": b.mean_T, "passed": b.passed} for b in r.bands]}
                  for _key, specs, r in designs[:max(1, top_k)]]
    return {"thicknesses_tested_mm": grid, "layers": layers, "sensor_check": _with_gate(spec),
            "materials_scanned": scanned, "designs_scanned": len(designs),
            "candidates": candidates, "any_passed": any(c["passed_all"] for c in candidates),
            "how_to_read": ("candidates are ranked by (passes every band, then thinner total thickness, then "
                            "higher score); each keeps its THINNEST passing thickness on the swept grid -- or, "
                            "if nothing passes, its best-scoring thickness (passed_all is then false). "
                            "total_thickness_mm sums the layers. Thicknesses are grid points: no sub-grid "
                            "refinement by design, so a finer thickness_grid_mm may find thinner passing "
                            "designs. layers=1 sweeps every material; layers=2/3 feed the top singles by score "
                            "into an exhaustive pair/triple sweep (same-family pairs skipped). This is the "
                            "thinnest-design complement of screen_single_polymers (best score), "
                            "robustness_screen (most fabrication-robust) and compare_stacks (head-to-head).")}


SHARP_EDGE_MAX = 0.05     # relative 90-10 width (width / edge wavelength) up to here: "sharp" edge
MODERATE_EDGE_MAX = 0.20  # ... up to here: "moderate"; above: "gradual"


def edge_steepness(polymer_ids: list[str], thicknesses_mm: list[float],
                   t_threshold: float | None = None, min_contrast: float = 0.25) -> dict:
    """How sharp are this material's or stack's cutoffs?

    absorption_scan / stack_absorption_scan map where a design transmits and where it absorbs.
    This measures the QUALITY of every major transmission transition: for each junction between a
    transparent window (T >= t_threshold) and an absorption band (T < t_threshold), the edge
    wavelength (midpoint crossing), the 90->10% transition width, the width relative to the edge
    wavelength, and a sharp / moderate / gradual class. Points below the detector saturation
    floor at this thickness (engine NaNs: "at least this blocked") count as opaque. A spec band
    sitting just past a sharp edge needs little guard band; a gradual edge (polymer overtone
    tails, band-edge tails) needs margin.
    Complements the run mapping (absorption_scan, stack_absorption_scan) and band margins
    (compare_materials, stack_explain) by answering "how cleanly does this design cut".
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    if len(thicknesses_mm) != len(polymer_ids):
        return {"error": "thicknesses_mm must match polymer_ids length"}
    if any(d <= 0 for d in thicknesses_mm):
        return {"error": "thicknesses_mm must be positive thicknesses (mm)"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    trs = [sheet_transmission(s, d) for s, d in zip(specs, thicknesses_mm)]
    try:
        tr = stack(trs) if len(trs) > 1 else trs[0]
    except ValueError as e:  # no shared wavelength coverage for this stack
        return {"error": str(e)}
    wl, T = tr.wavelength_um, tr.T
    # Window/band split threshold. None = half the design's own T range, so high-index materials
    # (whose reflection floor puts the whole transparent plateau below any fixed 0.5) still split.
    fin = T[np.isfinite(T)]
    t_eff = (float(t_threshold) if t_threshold is not None else
             (float((fin.max() + fin.min()) / 2.0) if fin.size else 0.5))
    # NaN points (calibrated spectrum thinner than its reference: saturated points are only a
    # lower bound on absorbance) mean "at least this blocked" -- they count as opaque-unknown,
    # so they join the low class and never a transparent plateau.
    opaque_unknown = ~np.isfinite(T)

    def runs(mask):
        """Index ranges of consecutive True points, at least 2 points long."""
        out, start = [], None
        for i, m in enumerate(mask):
            if m and start is None:
                start = i
            elif not m and start is not None:
                if i - start >= 2:
                    out.append((start, i - 1))
                start = None
        if start is not None and len(wl) - start >= 2:
            out.append((start, len(wl) - 1))
        return out

    def plateau(a: int, b: int):
        """Mean T of the finite points in [a..b]; None if the segment is all NaN (unknown)."""
        vals = T[a:b + 1]
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else None

    # Maximal contiguous same-class segments, in wavelength order (a same-class pair split by a
    # <2-point dip merges).
    segs = sorted([("hi", a, b) for a, b in runs(T >= t_eff)]
                  + [("lo", a, b) for a, b in runs((T < t_eff) | opaque_unknown)],
                  key=lambda s: s[1])
    merged: list[list] = []
    for cls, a, b in segs:
        if merged and merged[-1][0] == cls:
            merged[-1][2] = b
        else:
            merged.append([cls, a, b])

    def first_pass(a: int, b: int, level: float, rising: bool):
        """First index in [a..b] where T passes level (rising: at or above; falling: at or below)."""
        for i in range(a, b + 1):
            if (T[i] >= level) if rising else (T[i] <= level):
                return i
        return None

    def last_pass(a: int, b: int, level: float, rising: bool):
        """Last index in [a..b] where T passes level."""
        for i in range(b, a - 1, -1):
            if (T[i] >= level) if rising else (T[i] <= level):
                return i
        return None

    def cross_at(j: int, level: float) -> float:
        """Interpolated wavelength of the level crossing at index j (between j-1 and j).

        Walks back over NaN (unknown) points: the crossing is then placed between the last known
        point below the level and j -- linear over the unknown gap, an approximation by design.
        """
        p = j - 1
        while p >= 0 and not np.isfinite(T[p]):
            p -= 1
        if p < 0 or T[j] == T[p]:
            return float(wl[j])
        return float(wl[p] + (level - T[p]) * (wl[j] - wl[p]) / (T[j] - T[p]))

    edges = []
    for (cls_a, a_lo, a_hi), (cls_b, b_lo, b_hi) in zip(merged, merged[1:]):
        mA = plateau(a_lo, a_hi)
        mB = plateau(b_lo, b_hi)
        if mA is None or mB is None:
            continue  # an all-NaN (unknown) plateau has no level to measure against
        contrast = abs(mB - mA)
        if contrast < min_contrast:
            continue
        rising = mB > mA
        falling = not rising
        L10 = mA + 0.1 * (mB - mA)  # 10% of the way from the start plateau to the end one
        L90 = mA + 0.9 * (mB - mA)  # 90% of the way
        mid = (mA + mB) / 2.0
        # Deep anchor: the last index of segment A still near its own plateau (T at or below L10
        # for a rising edge, at or above L10 for a falling one). All three level crossings are then
        # found as first passes from there through to the end of segment B -- the transition may
        # run well inside either plateau segment, so the gap alone is too narrow a window.
        deep = last_pass(a_lo, a_hi, L10, not rising)
        r0 = a_hi if deep is None else deep
        j10 = first_pass(r0, b_hi, L10, rising)
        j90 = first_pass(r0, b_hi, L90, rising)
        jmid = first_pass(r0, b_hi, mid, rising)
        if j10 is None or j90 is None or jmid is None:
            continue
        lam10, lam90 = cross_at(j10, L10), cross_at(j90, L90)
        edge_um = cross_at(jmid, mid)
        width = abs(lam90 - lam10)
        rel = width / edge_um if edge_um > 0 else float("inf")
        steep = "sharp" if rel <= SHARP_EDGE_MAX else ("moderate" if rel <= MODERATE_EDGE_MAX else "gradual")
        edges.append({"direction": "falling" if falling else "rising",
                      "from_T": round(mA, 4), "to_T": round(mB, 4), "contrast": round(contrast, 4),
                      "from_range_um": [round(float(wl[a_lo]), 3), round(float(wl[a_hi]), 3)],
                      "to_range_um": [round(float(wl[b_lo]), 3), round(float(wl[b_hi]), 3)],
                      "edge_um": round(edge_um, 3), "width_90_10_um": round(width, 4),
                      "relative_width": round(rel, 4), "steepness": steep})
    edges.sort(key=lambda e: e["edge_um"])
    steepest = min(edges, key=lambda e: e["relative_width"], default=None)
    shallowest = max(edges, key=lambda e: e["relative_width"], default=None)
    design = ({"polymer_id": specs[0].polymer_id, "name": specs[0].name, "family": specs[0].family,
               "thickness_mm": float(thicknesses_mm[0])} if len(specs) == 1 else
              {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                           "thickness_mm": d} for s, d in zip(specs, thicknesses_mm)]})
    return {("material" if len(specs) == 1 else "stack"): design,
            "t_threshold": round(t_eff, 4),
            "t_threshold_note": (None if t_threshold is not None else
                                 "auto: half the design's own T range (a fixed 0.5 would miss the "
                                 "edges of high-index materials, whose reflection floor sits below it)"),
            "min_contrast": min_contrast,
            "confidence": tr.confidence.value,
            "edges": edges, "steepest": steepest, "shallowest": shallowest,
            "how_to_read": ("edges lists every major transmission transition -- each junction between a "
                            "transparent window (T >= t_threshold) and an absorption band (T < t_threshold) "
                            "whose plateau levels differ by at least min_contrast -- ordered by wavelength. "
                            "Points below the detector saturation floor at this thickness (NaNs: only a "
                            "lower bound on absorbance) count as opaque. "
                            "Each edge gives direction (rising/falling), the plateau levels from_T/to_T and "
                            "their contrast, the plateau wavelength ranges, edge_um (the midpoint crossing), "
                            "width_90_10_um (the wavelength span between the 90% and 10% points of the "
                            "transition), relative_width (width / edge_um) and the steepness class: sharp "
                            f"(relative_width <= {SHARP_EDGE_MAX}), moderate (<= {MODERATE_EDGE_MAX}), else "
                            "gradual. steepest / shallowest name the extreme edges. A spec band just past a "
                            "sharp edge needs little guard band; a gradual edge needs margin. Works on one "
                            "material or a stack; ranking-only proxies still give relative edges. "
                            "absorption_scan / stack_absorption_scan map where the design cuts; this says "
                            "how cleanly.")}


DEFAULT_STOCK_MM = [0.05, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75,
                    1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]  # common sheet stock, mm


def thickness_quantise(polymer_ids: list[str], thicknesses_mm: list[float], steps_mm: list[float] | None = None,
                       pass_bands_um: list[list[float]] | None = None, stop_bands_um: list[list[float]] | None = None,
                       min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
                       light_source: str | None = None, spectral_weighting: bool = True, top_k: int = 3) -> dict:
    """Can this design be bought or cut from stock?

    The screens and optimisers pick thicknesses on a swept grid; real sheets come in stock steps.
    This snaps each layer of a chosen design to the nearest manufacturable thickness (ties go to the
    thinner step -- less material), re-evaluates the snapped design against the spec, and reports the
    per-layer snap deltas, the score the snap costs (negative if the snap happened to help) and, when
    the snapped design fails, the cheapest single-step neighbour fixes: one layer moved one stock step
    up or down, all others unchanged. Complements min_thickness_screen (thinnest on the swept grid)
    and stack_optimize (best nominal): this is the manufacturability last mile.
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    if len(thicknesses_mm) != len(polymer_ids):
        return {"error": "thicknesses_mm must match polymer_ids length"}
    if any(d <= 0 for d in thicknesses_mm):
        return {"error": "thicknesses_mm must be positive thicknesses (mm)"}
    steps = sorted({float(s) for s in (steps_mm or DEFAULT_STOCK_MM) if s > 0})
    if not steps:
        return {"error": "steps_mm must contain at least one positive thickness (mm)"}
    if not (pass_bands_um or stop_bands_um):
        return {"error": "Give at least one pass or stop band: the snap is only meaningful against a spec"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, None,
                      light_source=light_source, spectral_weighting=spectral_weighting)

    def evaluate(ds: list[float]):
        trs = [sheet_transmission(s, d) for s, d in zip(specs, ds)]
        tr = stack(trs) if len(trs) > 1 else trs[0]
        return _evaluate(tr, spec, specs, list(ds))

    snapped = [min(steps, key=lambda s: (abs(s - d), s)) for d in thicknesses_mm]  # ties -> thinner step
    try:
        r_req = evaluate(list(thicknesses_mm))
        r_q = evaluate(snapped)
    except ValueError as e:  # no shared wavelength coverage for this stack
        return {"error": str(e)}
    layers = [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
               "requested_mm": float(d), "stock_mm": float(sn),
               "delta_mm": round(sn - d, 4), "delta_pct": round(100.0 * (sn - d) / d, 2)}
              for s, d, sn in zip(specs, thicknesses_mm, snapped)]
    worst = max(range(len(layers)), key=lambda i: abs(layers[i]["delta_pct"]))
    recovery: list[dict] = []
    if not r_q.passed_all:
        for i in range(len(snapped)):
            j = steps.index(snapped[i])
            for jj, move in ((j - 1, "-1 step"), (j + 1, "+1 step")):
                if 0 <= jj < len(steps):
                    ds = list(snapped)
                    ds[i] = steps[jj]
                    r = evaluate(ds)
                    if r.passed_all:
                        recovery.append({"change_layer": specs[i].polymer_id, "move": move,
                                         "thicknesses_mm": ds, "score": r.score,
                                         "bands": _compact(r)["bands"]})
        recovery.sort(key=lambda r: r["score"], reverse=True)
        recovery = recovery[:max(1, top_k)]
    return {"layers": layers, "stock_steps_mm": steps,
            "total_mm": {"requested": round(sum(thicknesses_mm), 4), "stock": round(sum(snapped), 4)},
            "requested": _compact(r_req), "quantised": _compact(r_q),
            "score_loss": round(r_req.score - r_q.score, 4),
            "worst_layer": layers[worst]["polymer_id"],
            "still_passes": r_q.passed_all,
            "recovery": recovery,
            "confidence": r_q.confidence.value,
            "sensor_check": _with_gate(spec),
            "how_to_read": ("Each layer's thickness is snapped to the nearest entry in stock_steps_mm "
                            "(ties go to the thinner step -- less material); thicknesses outside the list "
                            "snap to the nearest end. layers reports requested_mm, stock_mm and the "
                            "per-layer delta (delta_mm, delta_pct); worst_layer is the largest relative "
                            "move. requested / quantised are the design before and after the snap, "
                            "evaluated against the spec in the screening tools' compact band format; "
                            "score_loss = requested score - quantised score (negative if the snap "
                            "happened to help). still_passes says whether the snapped design passes "
                            "every band. recovery (only when the snapped design fails) lists the "
                            "cheapest fixes: one layer moved one stock step up or down, "
                            "all others unchanged, ranked by score. steps_mm is sorted and de-duplicated "
                            "internally. The manufacturability complement of "
                            "min_thickness_screen (thinnest on the swept grid) and stack_optimize (best "
                            "nominal thickness).")}


def band_feasibility(pass_bands_um: list[list[float]] | None = None,
                     stop_bands_um: list[list[float]] | None = None,
                     min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
                     thicknesses_mm: list[float] | None = None, light_source: str | None = None,
                     spectral_weighting: bool = True, top_k: int = 3) -> dict:
    """Which of my bands can a single sheet do at all?

    The screens rank whole designs; this asks the per-band question instead. For every spec band it
    sweeps the whole calibrated library on the thickness grid and reports, for that band alone, the
    best mean T any single material reaches (with its best thickness), how many materials meet the
    band on their own, and the band's best margin. The hardest band -- the one with the fewest
    meeting materials, then the smallest margin -- is flagged: when a combined spec fails, that is
    usually the band to relax or the reason to stack. Bands are judged independently (the per-band
    bests need not be the same sheet), so 'achievable alone' per band does not imply the whole spec
    passes in one layer.
    """
    lib = get_library()
    if not (pass_bands_um or stop_bands_um):
        return {"error": "Give at least one pass or stop band: feasibility is per spec band"}
    try:
        fs = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, thicknesses_mm,
                        light_source=light_source, spectral_weighting=spectral_weighting)
        top_k = max(1, int(top_k))
    except ValueError as e:
        return {"error": str(e)}
    bands = [*fs.pass_bands, *fs.stop_bands]
    sensor_w, source = (fs.sensor, fs.light_source) if fs.spectral_weighting else (None, None)
    pool = [s for s in lib.all() if s.calibrated]
    best: dict[int, dict] = {i: {} for i in range(len(bands))}
    for s in pool:
        for d in fs.thicknesses_mm:
            tr = sheet_transmission(s, d, fs.include_fresnel)
            for i, band in enumerate(bands):
                b = band_metrics(tr, band, sensor_w, source)
                if b.mean_T is None:
                    continue
                cur = best[i].get(s.polymer_id)
                # Pass bands keep each material's HIGHEST mean_T, stop bands its LOWEST.
                if cur is None or ((b.mean_T > cur[0]) if i < len(fs.pass_bands) else (b.mean_T < cur[0])):
                    best[i][s.polymer_id] = (b.mean_T, d, b)
    out_bands = []
    for i, band in enumerate(bands):
        kind = "pass" if i < len(fs.pass_bands) else "stop"
        req = band.min_mean_T if kind == "pass" else band.max_mean_T
        ranked = sorted(best[i].items(),
                        key=lambda kv: (kv[1][2].passed, (kv[1][0] - req) if kind == "pass"
                                        else (req - kv[1][0]), -kv[1][1]),
                        reverse=True)  # ties: thinner sheet first (less material)
        entry_list = []
        for pid, (mean_t, d, b) in ranked[:top_k]:
            s = lib.get(pid)
            entry = {"polymer_id": pid, "name": s.name, "family": s.family, "thickness_mm": d,
                     "mean_T": b.mean_T, "coverage": b.coverage, "meets": b.passed}
            if b.note:
                entry["note"] = b.note
            entry_list.append(entry)
        meeting = sum(1 for (_, _, b) in best[i].values() if b.passed)
        margin = round(entry_list[0]["mean_T"] - req, 4) if kind == "pass" and entry_list else \
            (round(req - entry_list[0]["mean_T"], 4) if entry_list else None)
        out_bands.append({"kind": kind, "band_um": [band.low_um, band.high_um],
                          "required": f"mean T {'>=' if kind == 'pass' else '<='} {req}",
                          "achievable_alone": meeting > 0, "materials_meeting": meeting,
                          "best_margin": margin, "best": entry_list})
    hardest = min(range(len(out_bands)),
                  key=lambda i: (out_bands[i]["materials_meeting"],
                                 out_bands[i]["best_margin"] if out_bands[i]["best_margin"] is not None else -9e9))
    return {"bands": out_bands, "hardest_band_index": hardest,
            "hardest_band_um": out_bands[hardest]["band_um"],
            "all_bands_alone": all(b["achievable_alone"] for b in out_bands),
            "materials_considered": len(pool),
            "thicknesses_tested_mm": fs.thicknesses_mm,
            "sensor_check": _with_gate(fs),
            "how_to_read": ("For each spec band, every calibrated library material was evaluated on "
                            "thicknesses_tested_mm and only its best result for THAT band is kept "
                            "(bands are judged independently: the per-band bests need not be one "
                            "sheet). best lists the top materials for the band with their best "
                            "thickness and mean_T (sensor-weighted like the screens); meets says "
                            "whether that entry satisfies the band's requirement on its own (full "
                            "coverage, calibrated data). materials_meeting counts all materials that "
                            "meet the band; achievable_alone is whether any single sheet does. "
                            "best_margin is the winner's distance from the requirement (pass: "
                            "mean_T - required; stop: required - mean_T; negative = does not meet). "
                            "hardest_band_index flags the band with the fewest meeting materials "
                            "(then the smallest margin) -- when a combined spec fails, that band is "
                            "the one to relax, or the reason to stack: feed its band to "
                            "evaluate_stacked_filters. 'achievable_alone' per band does NOT imply the "
                            "whole spec passes in one layer.")}


def layer_swap(polymer_ids: list[str],
               thicknesses_mm: list[float] | None = None,
               pass_bands_um: list[list[float]] | None = None,
               stop_bands_um: list[list[float]] | None = None,
               min_pass_T: float = 0.7, max_stop_T: float = 0.01,
               sensor: str | None = None, light_source: str | None = None,
               spectral_weighting: bool = True, top_k: int = 2) -> dict:
    """Is there a better sheet for each slot of this stack? Sweep materials per slot, thicknesses fixed.

    stack_optimize refines thicknesses with the materials fixed; stack_scan samples thickness
    combinations; this is the mirror image -- the thicknesses are held at the current design and
    each slot's material is swept over the whole library (same eligibility as the screens) while the
    other layers stay put. For every slot it reports the current material's score and the top
    alternative materials with their score deltas, per-band mean T and pass flags, plus the single
    best swap across the stack. Answers "which layer drags this stack down, and what would replace
    it?" with precomputed deltas. Pairs with stack_optimize: swap a material, then re-optimise the
    thicknesses.
    """
    lib = get_library()
    if not polymer_ids:
        return {"error": "polymer_ids must be a non-empty list of stack layers"}
    specs = []
    for pid in polymer_ids:
        try:
            specs.append(lib.get(pid))
        except KeyError:
            guess = find_polymers(re.sub(r"[-_]", " ", pid).split()[0] if pid else "")["polymers"][:8]
            return {"error": f"Unknown polymer_id {pid!r}. Use an exact id from a tool result or find_polymers.",
                    "did_you_mean": [g["polymer_id"] for g in guess]}
    ds = [float(d) for d in thicknesses_mm] if thicknesses_mm is not None else [1.0] * len(specs)
    if len(ds) != len(specs):
        return {"error": "thicknesses_mm must have one thickness per layer"}
    if any(d <= 0 for d in ds):
        return {"error": "thicknesses_mm must be positive thicknesses (mm)"}
    if not (pass_bands_um or stop_bands_um):
        return {"error": "Give at least one pass or stop band: swaps are ranked by band score"}
    try:
        spec = build_spec(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor, None,
                          light_source=light_source, spectral_weighting=spectral_weighting)
        top_k = max(1, int(top_k))
    except ValueError as e:
        return {"error": str(e)}

    def evaluate(pspecs):
        trs = [sheet_transmission(s, d, spec.include_fresnel) for s, d in zip(pspecs, ds)]
        tr = stack(trs) if len(trs) > 1 else trs[0]
        return _evaluate(tr, spec, pspecs, list(ds))

    def band_rows(res):
        return [{"kind": b.kind, "low_um": b.low_um, "high_um": b.high_um, "coverage": b.coverage,
                 "mean_T": b.mean_T, "passed": b.passed, "note": b.note} for b in res.bands]

    pool = _eligible(lib.all(), spec)
    cur_res = evaluate(specs)
    slots = []
    best_swap = None
    for i, cur in enumerate(specs):
        cands = []
        for s in pool:
            if s.polymer_id == cur.polymer_id:
                continue
            pspecs = list(specs)
            pspecs[i] = s
            try:
                res = evaluate(pspecs)
            except ValueError:
                continue
            cands.append((res, s))
        cands.sort(key=lambda rs: (rs[0].passed_all, rs[0].score), reverse=True)
        alts = [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                 "score": res.score, "score_delta": round(res.score - cur_res.score, 4),
                 "passed_all": res.passed_all, "band_results": band_rows(res)}
                for res, s in cands[:top_k]]
        best_delta = alts[0]["score_delta"] if alts else None
        improved = best_delta is not None and best_delta > 0
        slots.append({"slot": i, "polymer_id": cur.polymer_id, "name": cur.name, "family": cur.family,
                      "thickness_mm": ds[i], "current_score": cur_res.score,
                      "alternatives": alts, "best_delta": best_delta, "improved": improved})
        if improved and (best_swap is None or best_delta > best_swap["score_delta"]):
            best_swap = {"slot": i, "from": cur.polymer_id, "to": alts[0]["polymer_id"],
                         "score_delta": best_delta}
    return {"current": {"layers": [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family}
                                    for s in specs],
                        "thicknesses_mm": ds, "score": cur_res.score,
                        "band_results": band_rows(cur_res), "passed_all": cur_res.passed_all},
            "slots": slots, "best_swap": best_swap,
            "materials_considered": len(pool),
            "sensor_check": _with_gate(spec),
            "how_to_read": ("current is the stack as given -- its thicknesses are held fixed while "
                            "materials are swept. For each slot, alternatives ranks the best replacement "
                            "materials from the whole library (the other layers stay put): score, "
                            "score_delta against the current material, per-band mean T and pass flags. "
                            "improved says whether any replacement beats the current sheet at these "
                            "thicknesses; best_swap is the single largest-scoring swap across the stack "
                            "(None = every slot is already its best). Deltas are precomputed -- quote "
                            "them as given. Thicknesses are held fixed, so a swap that only pays off at "
                            "another thickness needs stack_optimize afterwards: swap the material, "
                            "re-optimise, re-check.")}


def match_spectrum(polymer_id: str, top_k: int = 5, min_coverage: float = 0.6,
                   feature_tol_um: float = 0.1) -> dict:
    """Which library material does my measured spectrum LOOK LIKE? Shape-match it against all others.

    The identification-side tool: the query's absorbance and every candidate's absorbance are
    resampled onto a common grid over their wavelength overlap and scored by the Pearson
    correlation of the two curves -- invariant to thickness scaling and baseline offset, the two
    things that differ between an uploaded ATR measurement and a calibrated transmission spectrum.
    Also reports absorption-feature agreement: the query's top-3 peaks matched against the nearest
    candidate peak within feature_tol_um. Candidates whose overlap covers less than min_coverage
    of the query's range are skipped. The query's own id is excluded. Answers "what is this
    plastic?" -- find_polymers matches names, this matches spectra.
    """
    lib = get_library()
    try:
        q = lib.get(polymer_id)
    except KeyError:
        guess = find_polymers(re.sub(r"[-_]", " ", polymer_id).split()[0] if polymer_id else "")["polymers"][:8]
        return {"error": f"Unknown polymer_id {polymer_id!r}. Use an exact id from a tool result or find_polymers.",
                "did_you_mean": [g["polymer_id"] for g in guess]}
    qw, qA = q.wavelength_um, q.absorbance
    if len(qw) < 3:
        return {"error": "The query spectrum needs at least 3 wavelength points"}
    q_lo, q_hi = float(qw.min()), float(qw.max())
    q_span = q_hi - q_lo

    def top_peaks(wl, A, n_feat: int = 3) -> list[float]:
        """Wavelengths of the n_feat largest smoothed local maxima (deterministic, no scipy)."""
        n = len(A)
        w = max(1, n // 50)
        s = A if w == 1 else np.convolve(A, np.ones(w) / w, mode="same")
        idx = [i for i in range(1, n - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1]]
        idx.sort(key=lambda i: -s[i])
        return [float(wl[i]) for i in idx[:n_feat]]

    q_peaks = top_peaks(qw, qA)
    matches: list[dict] = []
    skipped = 0
    for s in lib.all():
        if s.polymer_id == q.polymer_id:
            continue
        sw, sA = s.wavelength_um, s.absorbance
        lo, hi = max(q_lo, float(sw.min())), min(q_hi, float(sw.max()))
        cov = (hi - lo) / q_span if q_span > 0 else 0.0
        m = (qw >= lo) & (qw <= hi)
        if hi <= lo or cov < min_coverage or int(m.sum()) < 8:
            skipped += 1
            continue
        cw = qw[m]
        Aq, Ac = qA[m], np.interp(cw, sw, sA)
        r = None if (np.std(Aq) < 1e-12 or np.std(Ac) < 1e-12) else float(np.corrcoef(Aq, Ac)[0, 1])
        c_peaks = top_peaks(cw, Ac)
        matched, shifts = 0, []
        for ql in q_peaks:
            if c_peaks:
                nearest = min(c_peaks, key=lambda p: abs(p - ql))
                if abs(nearest - ql) <= feature_tol_um:
                    matched += 1
                    shifts.append(abs(nearest - ql))
        matches.append({"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
                        "correlation": None if r is None else round(r, 4),
                        "coverage_um": [round(lo, 3), round(hi, 3)],
                        "coverage_fraction": round(cov, 3), "points": int(m.sum()),
                        "matched_features": matched,
                        "mean_feature_shift_um": round(float(np.mean(shifts)), 3) if shifts else None,
                        "confidence": "calibrated_transmission" if s.calibrated else "relative_proxy"})
    matches.sort(key=lambda d: (d["correlation"] is not None,
                                d["correlation"] if d["correlation"] is not None else -1.0,
                                d["coverage_fraction"], d["matched_features"]), reverse=True)
    return {"query": {"polymer_id": q.polymer_id, "name": q.name, "family": q.family,
                      "mode": q.mode.value, "coverage_um": [round(q_lo, 3), round(q_hi, 3)],
                      "n_points": int(len(qw)), "top_peaks_um": [round(p, 3) for p in q_peaks],
                      "confidence": "calibrated_transmission" if q.calibrated else "relative_proxy"},
            "matches": matches[:max(1, int(top_k))],
            "best_match": matches[0]["polymer_id"] if matches else None,
            "materials_considered": len(lib.all()) - 1, "scored": len(matches),
            "skipped_low_coverage": skipped,
            "how_to_read": ("matches rank the library by absorbance SHAPE against the query over the "
                            "wavelength overlap: correlation is the Pearson r of the two curves "
                            "(thickness- and baseline-invariant, so an uploaded ATR spectrum can still "
                            "match a calibrated transmission entry), coverage_fraction is the fraction of "
                            "the query's range the candidate covers (below min_coverage it is skipped), "
                            "matched_features counts the query's top-3 absorption peaks that have a "
                            "candidate peak within feature_tol_um, and mean_feature_shift_um is the mean "
                            "peak mismatch. The query's own id is excluded. Correlation is shape only: a "
                            "flat spectrum has no shape (correlation None, ranked last), and ATR vs "
                            "transmission band shapes differ somewhat -- weigh peak positions and family "
                            "too, then confirm with inspect_polymer_spectrum.")}


def spectrum_qa(polymer_id: str) -> dict:
    """Is this spectrum clean enough to trust? Quality metrics on any stored spectrum.

    The identification pipeline's quality gate, before match_spectrum (or any user of the
    spectrum) relies on it. All numbers are computed here: point count and sampling evenness,
    high-frequency noise (RMS of the second difference, the standard derivative-noise
    estimator), single-point spikes (deviation from a 7-point rolling median), flat plateaus
    (runs of identical values at the trace maximum -- detector clipping/saturation shows up as
    these), baseline
    offset, dynamic range and feature count. Verdict is "clean" or a list of cautions with
    plain-English advice, plus whether the spectrum has enough shape for match_spectrum.
    Works on any library material, so a suspicious built-in entry can be checked too.
    """
    lib = get_library()
    try:
        s = lib.get(polymer_id)
    except KeyError:
        guess = find_polymers(re.sub(r"[-_]", " ", polymer_id).split()[0] if polymer_id else "")["polymers"][:8]
        return {"error": f"Unknown polymer_id {polymer_id!r}. Use an exact id from a tool result or find_polymers.",
                "did_you_mean": [g["polymer_id"] for g in guess]}
    wl, A = s.wavelength_um, s.absorbance
    n = len(wl)
    if n < 3:
        return {"error": "The spectrum needs at least 3 points"}

    # Sampling: evenness of the wavelength grid.
    dw = np.diff(wl)
    med_dw = float(np.median(dw))
    spacing_ratio = float(dw.max() / med_dw) if med_dw > 0 else float("inf")

    # Noise: RMS of the second difference (white noise on A gives std(d2) = sqrt(6) * sigma).
    d2 = A[2:] - 2 * A[1:-1] + A[:-2]
    noise_rms = float(np.sqrt(np.mean(d2 ** 2)) / np.sqrt(6.0))
    a_min, a_max = float(A.min()), float(A.max())
    a_range = a_max - a_min

    # Spikes: interior points far from a 7-point rolling median AND larger than both their
    # neighbours' deviations (a genuine single-point outlier, not a sharp peak tip or an edge).
    # The floor scales with the dynamic range: an nk-derived absorber can carry a 40000 absorbance
    # range, where a 0.02 excursion is nothing.
    roll = np.array([np.median(A[max(0, i - 3):i + 4]) for i in range(n)])
    dev = np.abs(A - roll)
    mad = float(np.median(dev))
    spike_thr = max(6.0 * mad, 0.005 * a_range, 0.02)
    spikes = [i for i in range(3, n - 3)
              if dev[i] > spike_thr and dev[i] > 2.0 * max(dev[i - 1], dev[i + 1])]
    spike_frac = len(spikes) / n
    worst_spike = float(dev[max(spikes, key=lambda i: dev[i])]) if spikes else 0.0

    # Plateaus: runs of >= 5 bit-identical values at the trace maximum -- what detector
    # clipping/saturation leaves behind (a smooth tail is flat to ~1e-6 per step but not identical).
    same = np.diff(A) == 0.0
    at_max = A >= A.max() - 1e-12
    run, plateau_pts = 0, 0
    for i in range(len(same)):
        run = run + 1 if same[i] else 0
        if run >= 5 and at_max[i]:
            plateau_pts += 1
    plateau_frac = plateau_pts / n

    # Feature count: local maxima of a light 5-point smooth standing above 10% of the range.
    s5 = np.convolve(A, np.ones(min(5, n)) / min(5, n), mode="same")
    feats = sum(1 for i in range(1, n - 1)
                if s5[i] >= s5[i - 1] and s5[i] > s5[i + 1] and s5[i] - a_min > 0.1 * a_range)

    problems, advice = [], []
    if n < 50:
        problems.append("coarse_sampling")
        advice.append(f"only {n} points: resample or measure at finer spacing for peak positions to be meaningful")
    if spacing_ratio > 5:
        problems.append("uneven_sampling")
        advice.append(f"the wavelength grid jumps by up to {spacing_ratio:.1f}x the median step: "
                      "match_spectrum resamples itself, but a manual point-by-point comparison wants a "
                      "uniform grid")
    noise_pct = 100.0 * noise_rms / a_range if a_range > 1e-9 else 0.0  # flat: no relative noise to speak of
    if noise_pct > 2.0:
        problems.append("noisy")
        advice.append(f"high-frequency noise is {noise_pct:.1f}% of the dynamic range: average several "
                      "scans or smooth before reading small peaks")
    if spike_frac > 0.02:
        problems.append("spiky")
        advice.append(f"{len(spikes)} single-point spikes (worst deviation {worst_spike:.3f} absorbance): "
                      "cosmic rays or bad pixels -- remove them")
    if a_range < 0.05:
        problems.append("nearly_flat")
        advice.append("the whole spectrum spans less than 0.05 absorbance: no measurable features, "
                      "so shape matching has nothing to work with")
    if plateau_frac > 0.25 and a_range >= 0.05:
        problems.append("flat_plateaus")
        advice.append(f"{100 * plateau_frac:.0f}% of the points sit on flat plateaus: the detector "
                      "clipped (saturation or a dark trace) -- re-measure with a different gain")

    # match_spectrum resamples onto a common grid itself, so uneven sampling does not block it;
    # only a shapeless (flat) or tiny spectrum does.
    shape_ok = a_range >= 0.05 and n >= 20
    return {
        "polymer_id": s.polymer_id, "name": s.name, "family": s.family,
        "mode": s.mode.value, "confidence": "calibrated_transmission" if s.calibrated else "relative_proxy",
        "coverage_um": [round(s.coverage_um[0], 3), round(s.coverage_um[1], 3)],
        "n_points": n, "median_spacing_um": round(med_dw, 4), "spacing_ratio": round(spacing_ratio, 2),
        "noise_rms": round(noise_rms, 4), "noise_pct_of_range": round(noise_pct, 2),
        "spike_count": len(spikes), "worst_spike_dev": round(worst_spike, 4),
        "plateau_fraction": round(plateau_frac, 3),
        "baseline_min_absorbance": round(a_min, 4), "absorbance_range": round(a_range, 4),
        "feature_count": feats,
        "verdict": "clean" if not problems else "caution",
        "problems": problems, "advice": advice,
        "match_spectrum_ready": shape_ok,
        "how_to_read": ("noise_rms is the RMS of the second difference divided by sqrt(6) -- the standard "
                        "white-noise estimator, in absorbance units; noise_pct_of_range compares it to the "
                        "spectrum's dynamic range. spike_count counts single points more than max(6x median "
                        "deviation, 0.5% of the dynamic range, 0.02) away from a 7-point rolling median and "
                        "more than twice their "
                        "neighbours' deviation (an isolated single point, not a peak tip; the 3-point "
                        "edges are excluded). plateau_fraction is the share "
                        "of points in runs of 5+ bit-identical values at the trace maximum (detector "
                        "clipping). match_spectrum_ready "
                        "is True when the spectrum has enough points and dynamic range for shape matching "
                        "to mean something (match_spectrum resamples uneven grids itself); a flat or very "
                        "spiky spectrum still ranks, but its "
                        "correlations are not trustworthy. Verdict 'clean' means no problem fired."),
    }


TOOLS = {
    "get_current_filter_spec": get_current_filter_spec,
    "find_polymers": find_polymers,
    "parse_filter_request": parse_filter_request,
    "check_sensor": check_sensor,
    "screen_single_polymers": screen_single_polymers,
    "evaluate_stacked_filters": evaluate_stacked_filters,
    "inspect_polymer_spectrum": inspect_polymer_spectrum,
    "compare_materials": compare_materials,
    "thickness_scan": thickness_scan,
    "absorption_scan": absorption_scan,
    "stack_explain": stack_explain,
    "stack_scan": stack_scan,
    "thickness_robustness": thickness_robustness,
    "robustness_scan": robustness_scan,
    "stack_optimize": stack_optimize,
    "stack_absorption_scan": stack_absorption_scan,
    "robustness_screen": robustness_screen,
    "compare_stacks": compare_stacks,
    "min_thickness_screen": min_thickness_screen,
    "edge_steepness": edge_steepness,
    "thickness_quantise": thickness_quantise,
    "band_feasibility": band_feasibility,
    "layer_swap": layer_swap,
    "match_spectrum": match_spectrum,
    "spectrum_qa": spectrum_qa,
}


def list_polymers() -> list[dict]:
    """Library index for the UI (no spectral arrays)."""
    return [{"polymer_id": s.polymer_id, "name": s.name, "family": s.family,
             "coverage_um": [round(x, 3) for x in s.coverage_um],
             "confidence": "calibrated_transmission" if s.calibrated else "relative_proxy",
             "data_basis": _data_basis(s.flags), "data_tags": _data_tags(s.flags)} for s in get_library().all()]


def transmission_curves(items: list[dict], low_um: float = 0.3, high_um: float = 25.0, n: int = 500) -> dict:
    """T(λ) for one sheet or a stack per item: {"ids": [...], "thicknesses_mm": [...]}.

    Log-spaced grid; points outside an item's data coverage are null, never extrapolated.
    """
    from .engine.optics import stack as stack_layers
    if not (0 < low_um < high_um):
        raise ValueError("Need 0 < low_um < high_um")
    grid = np.geomspace(low_um, high_um, n)
    lib = get_library()
    out = []
    for it in items:
        ids, ds = it["ids"], it["thicknesses_mm"]
        if len(ids) != len(ds) or not ids:
            raise ValueError("ids and thicknesses_mm must be the same non-empty length")
        layers = [sheet_transmission(lib.get(i), float(d)) for i, d in zip(ids, ds)]
        tr = layers[0] if len(layers) == 1 else stack_layers(layers)
        T = np.interp(grid, tr.wavelength_um, tr.T)
        outside = (grid < tr.wavelength_um[0]) | (grid > tr.wavelength_um[-1]) | np.isnan(T)
        label = " + ".join(f"{lib.get(i).name} {d:g} mm" for i, d in zip(ids, ds))
        out.append({"label": label, "ids": ids, "thicknesses_mm": ds, "confidence": tr.confidence.value,
                    "T": [None if o else round(float(t), 5) for t, o in zip(T, outside)]})
    return {"wavelength_um": [round(float(x), 5) for x in grid], "curves": out}
