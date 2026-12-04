"""REST API. Run: uvicorn ir_filter.server_api:app --port 8000   (docs at /docs)"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import tools
from .engine.models import FilterSpec

app = FastAPI(title="IR-Polymer Filter Finder")


class ParseIn(BaseModel):
    text: str


class ChatIn(BaseModel):
    prompt: str


@app.post("/parse")
def parse(body: ParseIn):
    return tools.parse_filter_request(body.text)


@app.post("/screen/single")
def screen_single(spec: FilterSpec, top_k: int = 10):
    return tools.screen_single_polymers(spec.model_dump(), top_k)


@app.post("/screen/stacks")
def screen_stacks(spec: FilterSpec, top_k: int = 10):
    return tools.evaluate_stacked_filters(spec.model_dump(), top_k)


@app.get("/polymers/{polymer_id}")
def inspect(polymer_id: str, thickness_mm: float = 1.0):
    try:
        return tools.inspect_polymer_spectrum(polymer_id, thickness_mm)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/chat")
def chat(body: ChatIn):
    """LLM-orchestrated answer; backend chosen by IRFF_BASE_URL / IRFF_MODEL."""
    from .agent import run
    return run(body.prompt)
