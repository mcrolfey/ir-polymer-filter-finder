"""Detector spectral response ranges and the band/sensor compatibility gate."""
from __future__ import annotations

from pydantic import BaseModel


class Sensor(BaseModel):
    key: str
    label: str
    low_um: float
    high_um: float
    note: str = ""


SENSORS: dict[str, Sensor] = {s.key: s for s in [
    Sensor(key="rgb_ir_cut", label="Unmodified RGB camera (internal IR-cut)", low_um=0.40, high_um=0.70),
    Sensor(key="silicon_no_ir_cut", label="Full-spectrum silicon CMOS/CCD", low_um=0.35, high_um=1.05,
           note="QE falls steeply past ~1.0 µm"),
    Sensor(key="ingaas", label="InGaAs SWIR", low_um=0.90, high_um=1.70),
    Sensor(key="ingaas_extended", label="Extended InGaAs SWIR (cooled)", low_um=0.90, high_um=2.50),
    Sensor(key="mwir_insb", label="InSb / MWIR cooled", low_um=3.0, high_um=5.0),
    Sensor(key="lwir_microbolometer", label="Microbolometer LWIR", low_um=7.5, high_um=14.0),
    Sensor(key="thz", label="Terahertz detector (Golay cell / bolometer)", low_um=30.0, high_um=3000.0,
           note="0.1-10 THz"),
]}

_KEYWORDS = [
    ("terahertz", "thz"), ("thz", "thz"), ("golay", "thz"),
    ("extended ingaas", "ingaas_extended"), ("ingaas", "ingaas"), ("swir", "ingaas"),
    ("microbolometer", "lwir_microbolometer"), ("lwir", "lwir_microbolometer"),
    ("thermal camera", "lwir_microbolometer"), ("insb", "mwir_insb"), ("mwir", "mwir_insb"),
    ("full spectrum", "silicon_no_ir_cut"), ("full-spectrum", "silicon_no_ir_cut"),
    ("no ir cut", "silicon_no_ir_cut"), ("no-ir-cut", "silicon_no_ir_cut"),
    ("ir-cut removed", "silicon_no_ir_cut"), ("cmos", "silicon_no_ir_cut"), ("ccd", "silicon_no_ir_cut"),
    ("silicon", "silicon_no_ir_cut"), ("rgb", "rgb_ir_cut"), ("webcam", "rgb_ir_cut"),
]


def guess_sensor(text: str) -> str | None:
    t = text.lower()
    for kw, key in _KEYWORDS:
        if kw in t:
            return key
    return None


def check_bands(sensor_key: str, bands: list[tuple[float, float]]) -> dict:
    """Return per-band overlap with the sensor's response and alternative sensors that fit."""
    if sensor_key not in SENSORS:
        raise ValueError(f"Unknown sensor {sensor_key!r}; choose from {sorted(SENSORS)}")
    s = SENSORS[sensor_key]
    out = []
    for lo, hi in bands:
        overlap = max(0.0, min(hi, s.high_um) - max(lo, s.low_um)) / (hi - lo)
        alternatives = [k.key for k in SENSORS.values() if k.low_um <= lo and hi <= k.high_um]
        out.append({
            "band_um": [lo, hi],
            "fraction_in_sensor_range": round(overlap, 3),
            "compatible": overlap >= 0.999,
            "alternative_sensors": alternatives,
        })
    return {"sensor": s.model_dump(), "bands": out, "all_compatible": all(b["compatible"] for b in out)}
