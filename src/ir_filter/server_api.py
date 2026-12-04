"""REST API + web UI.

    uvicorn ir_filter.server_api:app --port 8000      UI at http://localhost:8000, API docs at /docs
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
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
    thicknesses_mm: list[float] | None = None
    mode: str = Field("single", pattern="^(single|stack)$")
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
    return {"sensors": [s.model_dump() for s in SENSORS.values()],
            "model": os.environ.get("IRFF_MODEL", DEFAULT_MODEL),
            "llm_base_url": os.environ.get("IRFF_BASE_URL", "http://localhost:1234/v1")}


@app.get("/api/polymers")
def polymers():
    return tools.list_polymers()


@app.post("/api/screen")
def screen(body: ScreenIn):
    fn = tools.screen_single_polymers if body.mode == "single" else tools.evaluate_stacked_filters
    return _guard(fn, body.pass_bands_um, body.stop_bands_um, body.min_pass_T, body.max_stop_T,
                  body.sensor, body.thicknesses_mm, body.top_k)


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
