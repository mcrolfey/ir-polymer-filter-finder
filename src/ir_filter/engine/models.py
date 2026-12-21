"""Typed data models shared by engine, tools and servers."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from pydantic import BaseModel, Field, model_validator


class MeasurementMode(str, Enum):
    transmission = "transmission"
    atr_ftir = "atr_ftir"
    reflectance = "reflectance"


class Confidence(str, Enum):
    """How far a predicted transmittance can be trusted, best first."""
    calibrated_transmission = "calibrated_transmission"
    relative_proxy = "relative_proxy"  # ATR / uncalibrated: ranking only, not a real %T


@dataclass
class Spectrum:
    """One polymer spectrum on its native (ascending micron) axis.

    `absorbance` is measured decadic absorbance, -log10(T_measured), so it still
    contains the sample's surface-reflection loss.
    """
    polymer_id: str
    name: str
    wavelength_um: np.ndarray
    absorbance: np.ndarray
    mode: MeasurementMode
    ref_thickness_mm: float | None = None
    refractive_index: float = 1.5
    family: str = ""
    additives: str = ""
    source: str = ""
    flags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        wl = np.asarray(self.wavelength_um, dtype=float)
        a = np.asarray(self.absorbance, dtype=float)
        if wl.shape != a.shape or wl.ndim != 1 or wl.size < 2:
            raise ValueError(f"{self.polymer_id}: wavelength/absorbance must be equal-length 1-D arrays")
        order = np.argsort(wl)
        self.wavelength_um, self.absorbance = wl[order], a[order]
        self.mode = MeasurementMode(self.mode)
        if self.mode is MeasurementMode.atr_ftir and "atr_approximate" not in self.flags:
            self.flags.append("atr_approximate")

    @property
    def coverage_um(self) -> tuple[float, float]:
        return float(self.wavelength_um[0]), float(self.wavelength_um[-1])

    @property
    def calibrated(self) -> bool:
        return self.mode is MeasurementMode.transmission and bool(self.ref_thickness_mm)


class PassBand(BaseModel):
    low_um: float = Field(gt=0)
    high_um: float = Field(gt=0)
    min_mean_T: float = Field(0.7, ge=0, le=1)
    min_floor_T: float = Field(0.0, ge=0, le=1)

    @model_validator(mode="after")
    def _order(self):
        if self.high_um <= self.low_um:
            raise ValueError("high_um must exceed low_um")
        return self


class StopBand(BaseModel):
    low_um: float = Field(gt=0)
    high_um: float = Field(gt=0)
    max_mean_T: float = Field(0.01, ge=0, le=1)

    @model_validator(mode="after")
    def _order(self):
        if self.high_um <= self.low_um:
            raise ValueError("high_um must exceed low_um")
        return self


class FilterSpec(BaseModel):
    """Flat, LLM-friendly request. All wavelengths in microns."""
    pass_bands: list[PassBand] = Field(default_factory=list)
    stop_bands: list[StopBand] = Field(default_factory=list)
    sensor: str | None = Field(None, description="Key from the sensor table, e.g. 'silicon_no_ir_cut'")
    thicknesses_mm: list[float] = Field(default_factory=lambda: [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0])
    light_source: str | None = Field(None, description="Key from the light-source table, e.g. 'led_850'")
    spectral_weighting: bool = Field(True, description="Weight band means by detector response (and the "
                                     "light source for pass bands); off = flat average")
    include_fresnel: bool = True
    allow_relative_proxy: bool = Field(True, description="Include ATR/uncalibrated spectra (ranked lower)")

    @model_validator(mode="after")
    def _check(self):
        if not self.pass_bands and not self.stop_bands:
            raise ValueError("Specify at least one pass or stop band")
        if any(t <= 0 for t in self.thicknesses_mm):
            raise ValueError("Thicknesses must be > 0 mm")
        from .response import SOURCES
        if self.light_source and self.light_source not in SOURCES:
            raise ValueError(f"Unknown light source {self.light_source!r}; choose from {sorted(SOURCES)}")
        return self


class BandResult(BaseModel):
    kind: str
    low_um: float
    high_um: float
    coverage: float = Field(description="Fraction of the band covered by measured data")
    mean_T: float | None = Field(description="Band mean used for pass/fail; detector/source weighted "
                                             "when `weighting` is set")
    flat_mean_T: float | None = Field(None, description="Plain unweighted average, for comparison")
    weighting: str = ""
    min_T: float | None
    max_T: float | None
    saturated_fraction: float = 0.0
    passed: bool
    note: str = ""


class CandidateResult(BaseModel):
    ids: list[str]
    names: list[str]
    thicknesses_mm: list[float]
    confidence: Confidence
    score: float
    passed_all: bool
    bands: list[BandResult]
    flags: list[str]
