"""The four LLM-facing tools. Single source of truth for MCP, REST and the agent loop.

Each takes JSON-able arguments and returns a JSON-able dict. Every number returned
carries the polymer IDs and a confidence tier so answers can be checked.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .engine import sensors as sensor_mod
from .engine.models import FilterSpec
from .engine.optics import sheet_transmission
from .engine.scoring import screen_single, screen_stacks
from .engine.units import find_bands
from .ingest.synthetic import demo_library
from .store import Library


@lru_cache(maxsize=1)
def get_library() -> Library:
    """IRFF_LIBRARY=<dir> loads a saved store; otherwise the synthetic demo library."""
    root = os.environ.get("IRFF_LIBRARY")
    return Library.load(root) if root else Library(demo_library())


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


def screen_single_polymers(spec: dict, top_k: int = 10) -> dict:
    fs = FilterSpec.model_validate(spec)
    res = screen_single(get_library().all(), fs, top_k=top_k)
    return {"spec": fs.model_dump(), "sensor_check": _with_gate(fs),
            "candidates": [r.model_dump(mode="json") for r in res],
            "any_passed": any(r.passed_all for r in res)}


def evaluate_stacked_filters(spec: dict, top_k: int = 10) -> dict:
    fs = FilterSpec.model_validate(spec)
    res = screen_stacks(get_library().all(), fs, top_k=top_k)
    return {"spec": fs.model_dump(), "sensor_check": _with_gate(fs),
            "stacks": [r.model_dump(mode="json") for r in res],
            "any_passed": any(r.passed_all for r in res)}


def inspect_polymer_spectrum(polymer_id: str, thickness_mm: float = 1.0, n_features: int = 8) -> dict:
    """Metadata, caveats and strongest absorption features (local maxima of absorbance)."""
    s = get_library().get(polymer_id)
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
        "coverage_um": list(s.coverage_um), "flags": s.flags, "confidence": tr.confidence.value,
        "absorption_features": [{"wavelength_um": round(float(s.wavelength_um[i]), 3),
                                 "wavenumber_cm-1": round(1e4 / float(s.wavelength_um[i]), 1),
                                 "absorbance": round(float(A[i]), 3)} for i in sorted(peaks)],
        "summary_curve": {"thickness_mm": thickness_mm,
                          "wavelength_um": [round(float(x), 3) for x in grid],
                          "T": [None if np.isnan(t) else round(float(t), 4) for t in T]},
    }


TOOLS = {
    "parse_filter_request": parse_filter_request,
    "check_sensor": check_sensor,
    "screen_single_polymers": screen_single_polymers,
    "evaluate_stacked_filters": evaluate_stacked_filters,
    "inspect_polymer_spectrum": inspect_polymer_spectrum,
}
