"""REST API + web UI.

    uvicorn ir_filter.server_api:app --port 8000      UI at http://localhost:8000, API docs at /docs
"""
from __future__ import annotations

from pathlib import Path

from fastapi import File, Form, UploadFile, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import tools
from .engine.models import FilterSpec

app = FastAPI(title="IR-Polymer Filter Finder")
_STATIC = Path(__file__).parent / "static"


class ParseIn(BaseModel):
    text: str


class ChatIn(BaseModel):
    prompt: str
    spec: dict | None = None  # current UI form, so the LLM can see it


class ScreenIn(BaseModel):
    """Same flat arguments the LLM tools take."""
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thicknesses_mm: list[float] | None = None
    mode: str = Field("single", pattern="^(single|stack|stack3)$")
    layers: int = Field(2, ge=2, le=3, description="Sheet count for stack modes")
    top_k: int = 10


class AskSpecIn(ScreenIn):
    question: str = ""


class CurveItem(BaseModel):
    ids: list[str]
    thicknesses_mm: list[float]


class CurvesIn(BaseModel):
    items: list[CurveItem]
    low_um: float = 0.3
    high_um: float = 25.0


class CompareIn(BaseModel):
    """Same flat arguments the compare_materials tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    thickness_mm: float = 1.0
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True


class ScanIn(BaseModel):
    """Same flat arguments the thickness_scan tool takes, for the UI / scripts."""
    polymer_id: str
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thicknesses_mm: list[float] | None = None


class AbsScanIn(BaseModel):
    """Same flat arguments the absorption_scan tool takes, for the UI / scripts."""
    polymer_id: str
    thickness_mm: float = 1.0
    t_threshold: float = 0.5
    n_features: int = 5


class StackExplainIn(BaseModel):
    """Same flat arguments the stack_explain tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    thicknesses_mm: list[float]
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True


class StackScanIn(BaseModel):
    """Same flat arguments the stack_scan tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thickness_grid_mm: list[float] | None = None
    top_k: int = 5


class ThicknessRobustnessIn(BaseModel):
    """Same flat arguments the thickness_robustness tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    thicknesses_mm: list[float]
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    delta_fracs: list[float] | None = None


class RobustnessScanIn(BaseModel):
    """Same flat arguments the robustness_scan tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thickness_grid_mm: list[float] | None = None
    delta_fracs: list[float] | None = None
    top_k: int = 5


class StackOptimizeIn(BaseModel):
    """Same flat arguments the stack_optimize tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thickness_grid_mm: list[float] | None = None
    start_thicknesses_mm: list[float] | None = None
    max_passes: int = 8
    top_k: int = 5


class StackAbsorptionScanIn(BaseModel):
    """Same flat arguments the stack_absorption_scan tool takes, for the UI / scripts."""
    polymer_ids: list[str]
    thicknesses_mm: list[float]
    t_threshold: float = 0.5
    n_features: int = 5


class RobustnessScreenIn(BaseModel):
    """Same flat arguments the robustness_screen tool takes, for the UI / scripts."""
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thickness_grid_mm: list[float] | None = None
    delta_fracs: list[float] | None = None
    top_k: int = 5


class CompareStacksIn(BaseModel):
    """Same flat arguments the compare_stacks tool takes, for the UI / scripts."""
    stack_a_ids: list[str]
    stack_a_thicknesses_mm: list[float]
    stack_b_ids: list[str]
    stack_b_thicknesses_mm: list[float]
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True


class MinThicknessScreenIn(BaseModel):
    """Same flat arguments the min_thickness_screen tool takes, for the UI / scripts."""
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    thickness_grid_mm: list[float] | None = None
    layers: int = 1
    top_k: int = 5


class EdgeSteepnessIn(BaseModel):
    """Same flat arguments the edge_steepness tool takes, for the UI / scripts."""
    polymer_ids: list[str] = Field(default_factory=list)
    thicknesses_mm: list[float] = Field(default_factory=list)
    t_threshold: float | None = None
    min_contrast: float = 0.25


class ThicknessQuantiseIn(BaseModel):
    """Same flat arguments the thickness_quantise tool takes, for the UI / scripts."""
    polymer_ids: list[str] = Field(default_factory=list)
    thicknesses_mm: list[float] = Field(default_factory=list)
    steps_mm: list[float] | None = None
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    top_k: int = 3


class BandFeasibilityIn(BaseModel):
    """Same flat arguments the band_feasibility tool takes, for the UI / scripts."""
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    thicknesses_mm: list[float] | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    top_k: int = 3


class LayerSwapIn(BaseModel):
    """Same flat arguments the layer_swap tool takes, for the UI / scripts."""
    polymer_ids: list[str] = Field(default_factory=list)
    thicknesses_mm: list[float] | None = None
    pass_bands_um: list[list[float]] = Field(default_factory=list)
    stop_bands_um: list[list[float]] = Field(default_factory=list)
    min_pass_T: float = 0.7
    max_stop_T: float = 0.01
    sensor: str | None = None
    light_source: str | None = None
    spectral_weighting: bool = True
    top_k: int = 2


class MatchSpectrumIn(BaseModel):
    """Same flat arguments the match_spectrum tool takes, for the UI / scripts."""
    polymer_id: str
    top_k: int = 5
    min_coverage: float = 0.6
    feature_tol_um: float = 0.1


class SpectrumQaIn(BaseModel):
    """Same flat argument the spectrum_qa tool takes, for the UI / scripts."""
    polymer_id: str


def _guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(_STATIC / "index.html")


@app.get("/api/meta")
def meta():
    from .agent import DEFAULT_MODEL
    import os
    from .engine.sensors import SENSORS
    from .engine.response import describe as _resp
    return {"sensors": [s.model_dump() for s in SENSORS.values()], "light_sources": _resp()["sources"],
            "model": os.environ.get("IRFF_MODEL", DEFAULT_MODEL),
            "llm_base_url": os.environ.get("IRFF_BASE_URL", "http://localhost:1234/v1")}


@app.get("/api/polymers")
def polymers():
    return tools.list_polymers()


@app.post("/api/screen")
def screen(body: ScreenIn):
    args = (body.pass_bands_um, body.stop_bands_um, body.min_pass_T, body.max_stop_T, body.sensor,
            body.thicknesses_mm, body.top_k, body.light_source, body.spectral_weighting)
    if body.mode == "single":
        return _guard(tools.screen_single_polymers, *args)
    return _guard(tools.evaluate_stacked_filters, *args, 3 if body.mode == "stack3" else body.layers)


@app.put("/api/spec")
def put_spec(body: ScreenIn):
    """The UI calls this whenever the form changes; get_current_filter_spec reads it back."""
    return tools.save_current_spec(body.model_dump())


@app.post("/api/ask_spec")
def ask_spec(body: AskSpecIn):
    """Form -> deterministic screening -> LLM report built only from those results."""
    from .agent import analyse_spec
    spec = body.model_dump()
    tools.save_current_spec(spec)
    try:
        return analyse_spec(spec, body.question)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:  # LM Studio not running, model not loaded, ...
        raise HTTPException(503, f"LLM backend unavailable: {type(e).__name__}: {e}")


def _upload_summary(info: dict) -> dict:
    x, y = info["x"], info["y"]
    step = max(1, len(x) // 400)
    return {k: v for k, v in info.items() if k not in ("x", "y")} | {
        "preview": {"x": [float(v) for v in x[::step]], "y": [float(v) for v in y[::step]]}}


@app.post("/api/upload/preview")
async def upload_preview(file: UploadFile = File(...)):
    """Read a CSV/TXT/JCAMP file and report what was found plus unit guesses. Nothing is saved."""
    from .user_lib import read_upload
    try:
        return _upload_summary(read_upload(await file.read(), file.filename or "upload"))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), name: str = Form(""), xunits: str = Form(...),
                 yunits: str = Form(...), technique: str = Form("transmission"),
                 thickness_mm: float | None = Form(None), refractive_index: float = Form(1.5),
                 family: str = Form(""), notes: str = Form("")):
    """Save an uploaded spectrum to the user library (data/user/library)."""
    from . import user_lib
    if xunits not in ("cm-1", "um", "nm") or yunits not in ("transmittance_percent", "transmittance_fraction",
                                                            "absorbance"):
        raise HTTPException(422, "Unsupported units.")
    if technique not in ("transmission", "atr_ftir", "reflectance"):
        raise HTTPException(422, "Unsupported technique.")
    try:
        info = user_lib.read_upload(await file.read(), file.filename or "upload")
        s = user_lib.build_spectrum(info, name=name, xunits=xunits, yunits=yunits, technique=technique,
                                    thickness_mm=thickness_mm or None, refractive_index=refractive_index,
                                    family=family, notes=notes)
        s = user_lib.add_user_spectrum(s, {x.polymer_id for x in tools.get_library().all()})
    except ValueError as e:
        raise HTTPException(422, str(e))
    entry = next(p for p in tools.list_polymers() if p["polymer_id"] == s.polymer_id)
    return entry | {"warnings": info["warnings"]}


@app.get("/api/user_spectra")
def user_spectra():
    return [p for p in tools.list_polymers() if p["polymer_id"].startswith("USER-")]


@app.delete("/api/user_spectra/{polymer_id}")
def delete_user_spectrum(polymer_id: str):
    from . import user_lib
    try:
        user_lib.delete_user_spectrum(polymer_id)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e))
    return {"deleted": polymer_id}


@app.get("/api/spec")
def get_spec():
    return tools.get_current_filter_spec()


@app.post("/api/curves")
def curves(body: CurvesIn):
    return _guard(tools.transmission_curves, [i.model_dump() for i in body.items], body.low_um, body.high_um)


@app.post("/parse")
def parse(body: ParseIn):
    return tools.parse_filter_request(body.text)


@app.post("/screen/single")
def screen_single(spec: FilterSpec, top_k: int = 10):
    return tools.screen_spec(spec, top_k)


@app.post("/screen/stacks")
def screen_stacks(spec: FilterSpec, top_k: int = 10):
    return tools.stack_spec(spec, top_k)


@app.get("/polymers/{polymer_id}")
def inspect(polymer_id: str, thickness_mm: float = 1.0):
    return _guard(tools.inspect_polymer_spectrum, polymer_id, thickness_mm)


@app.post("/api/compare")
def compare(body: CompareIn):
    """Side-by-side explanation of why materials win: per-band margin, reflection floor, absorption headroom."""
    return _guard(tools.compare_materials, body.polymer_ids, body.thickness_mm, body.pass_bands_um,
                  body.stop_bands_um, body.min_pass_T, body.max_stop_T, body.sensor, body.light_source,
                  body.spectral_weighting)


@app.post("/api/thickness_scan")
def thickness_scan(body: ScanIn):
    """Sweep thicknesses for one material: per-band mean T, meets-spec, score, headroom below the floor."""
    return _guard(tools.thickness_scan, body.polymer_id, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.thicknesses_mm,
                  body.light_source, body.spectral_weighting)


@app.post("/api/absorption_scan")
def absorption_scan(body: AbsScanIn):
    """Map where one material transmits (transparent windows) and absorbs (bands) at one thickness."""
    return _guard(tools.absorption_scan, body.polymer_id, body.thickness_mm, body.t_threshold, body.n_features)


@app.post("/api/stack_explain")
def stack_explain(body: StackExplainIn):
    """Explain a specific stack layer by layer: per-layer mean T and floor, stack result, bottleneck per band."""
    return _guard(tools.stack_explain, body.polymer_ids, body.thicknesses_mm,
                  body.pass_bands_um, body.stop_bands_um, body.min_pass_T, body.max_stop_T,
                  body.sensor, body.light_source, body.spectral_weighting)


@app.post("/api/stack_scan")
def stack_scan(body: StackScanIn):
    """Sweep stack thickness combinations: top candidates ranked by score with per-band mean T and pass flags."""
    return _guard(tools.stack_scan, body.polymer_ids, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.light_source,
                  body.spectral_weighting, body.thickness_grid_mm, body.top_k)


@app.post("/api/thickness_robustness")
def thickness_robustness(body: ThicknessRobustnessIn):
    """Sweep +/- thickness errors per layer: score/pass flags per error, most fragile layer ranked."""
    return _guard(tools.thickness_robustness, body.polymer_ids, body.thicknesses_mm,
                  body.pass_bands_um, body.stop_bands_um, body.min_pass_T, body.max_stop_T,
                  body.sensor, body.light_source, body.spectral_weighting, body.delta_fracs)


@app.post("/api/robustness_scan")
def robustness_scan(body: RobustnessScanIn):
    """Sweep the thickness grid + +/- errors per layer: designs ranked by worst-case (robust) score."""
    return _guard(tools.robustness_scan, body.polymer_ids, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.light_source,
                  body.spectral_weighting, body.thickness_grid_mm, body.delta_fracs, body.top_k)


@app.post("/api/stack_optimize")
def stack_optimize(body: StackOptimizeIn):
    """Actively optimise a stack's thicknesses (coordinate ascent): optimised per-layer thickness, final score, per-band results and the optimisation trace."""
    return _guard(tools.stack_optimize, body.polymer_ids, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.light_source,
                  body.spectral_weighting, body.thickness_grid_mm, body.start_thicknesses_mm,
                  body.max_passes, body.top_k)


@app.post("/api/stack_absorption_scan")
def stack_absorption_scan(body: StackAbsorptionScanIn):
    """Coarse map of where a STACK transmits and absorbs: transparent windows and absorption bands (range, centre, mean and min T) at the given layer thicknesses."""
    return _guard(tools.stack_absorption_scan, body.polymer_ids, body.thicknesses_mm,
                  body.t_threshold, body.n_features)


@app.post("/api/robustness_screen")
def robustness_screen(body: RobustnessScreenIn):
    """Whole-library fabrication-robustness screen: every material scored at its worst-case +/- thickness error, most forgiving single sheets first."""
    return _guard(tools.robustness_screen, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.light_source,
                  body.spectral_weighting, body.thickness_grid_mm, body.delta_fracs, body.top_k)


@app.post("/api/compare_stacks")
def compare_stacks(body: CompareStacksIn):
    """Side-by-side physics comparison of two stacks: per-band mean T, delta and winner, scores, pass flags and total thicknesses."""
    return _guard(tools.compare_stacks, body.stack_a_ids, body.stack_a_thicknesses_mm,
                  body.stack_b_ids, body.stack_b_thicknesses_mm, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.light_source, body.spectral_weighting)


@app.post("/api/min_thickness_screen")
def min_thickness_screen(body: MinThicknessScreenIn):
    """Thinnest designs that meet spec: minimum total thickness passing every band, thinnest first."""
    return _guard(tools.min_thickness_screen, body.pass_bands_um, body.stop_bands_um,
                  body.min_pass_T, body.max_stop_T, body.sensor, body.light_source, body.spectral_weighting,
                  body.thickness_grid_mm, body.layers, body.top_k)


@app.post("/api/edge_steepness")
def edge_steepness(body: EdgeSteepnessIn):
    """How cleanly the material or stack cuts: every major transmission transition with edge wavelength, 90-10% width and steepness class."""
    return _guard(tools.edge_steepness, body.polymer_ids, body.thicknesses_mm,
                  body.t_threshold, body.min_contrast)


@app.post("/api/thickness_quantise")
def thickness_quantise(body: ThicknessQuantiseIn):
    """Snap the design's thicknesses to stock steps, re-evaluate against the spec: per-layer deltas, score cost and single-step recovery options."""
    return _guard(tools.thickness_quantise, body.polymer_ids, body.thicknesses_mm, body.steps_mm,
                  body.pass_bands_um, body.stop_bands_um, body.min_pass_T, body.max_stop_T, body.sensor,
                  body.light_source, body.spectral_weighting, body.top_k)


@app.post("/api/band_feasibility")
def band_feasibility(body: BandFeasibilityIn):
    """Per spec band, the best single material's mean T (with its best thickness), how many materials meet the band alone and the band's best margin; hardest band flagged."""
    return _guard(tools.band_feasibility, body.pass_bands_um, body.stop_bands_um, body.min_pass_T,
                  body.max_stop_T, body.sensor, body.thicknesses_mm, body.light_source,
                  body.spectral_weighting, body.top_k)


@app.post("/api/layer_swap")
def layer_swap(body: LayerSwapIn):
    """Per slot of a chosen stack, the best alternative materials at the given thicknesses: score deltas, per-band mean T and pass/fail flips; best swap flagged."""
    return _guard(tools.layer_swap, body.polymer_ids, body.thicknesses_mm, body.pass_bands_um,
                  body.stop_bands_um, body.min_pass_T, body.max_stop_T, body.sensor, body.light_source,
                  body.spectral_weighting, body.top_k)


@app.post("/api/match_spectrum")
def match_spectrum(body: MatchSpectrumIn):
    """Rank the library by absorbance-shape similarity to the query spectrum: Pearson correlation over the wavelength overlap, coverage, and top-3 peak agreement. The query's own id is excluded."""
    return _guard(tools.match_spectrum, body.polymer_id, body.top_k, body.min_coverage, body.feature_tol_um)


@app.post("/api/spectrum_qa")
def spectrum_qa(body: SpectrumQaIn):
    """Quality-check any stored spectrum: noise, spikes, clipped plateaus, sampling evenness, flatness -- clean/caution verdict with advice and match_spectrum_ready."""
    return _guard(tools.spectrum_qa, body.polymer_id)


@app.post("/chat")
def chat(body: ChatIn):
    """LLM-orchestrated answer; backend chosen by IRFF_BASE_URL / IRFF_MODEL."""
    from .agent import run
    try:
        if body.spec:
            tools.save_current_spec(body.spec)
        return run(body.prompt, ui_spec=body.spec)
    except Exception as e:  # LM Studio not running, model not loaded, ...
        raise HTTPException(503, f"LLM backend unavailable: {type(e).__name__}: {e}")
