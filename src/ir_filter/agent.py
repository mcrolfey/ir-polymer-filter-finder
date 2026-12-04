"""Provider-agnostic agent loop over any OpenAI-compatible endpoint.

    LM Studio : defaults (http://localhost:1234/v1, model qwen/qwen3.5-9b); key ignored
    OpenAI    : IRFF_BASE_URL=https://api.openai.com/v1 IRFF_API_KEY=...       IRFF_MODEL=...
    Claude    : via an OpenAI-compatible proxy such as LiteLLM, or add an Anthropic adapter here.

Every turn is appended to logs/agent.jsonl for the benchtop validation loop.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from . import tools
from .engine.sensors import SENSORS

SYSTEM_PROMPT = """You help choose polymer sheets as optical filters. You never compute optics yourself.
Rules:
- Every transmittance, wavelength, thickness or score you state must appear in a tool result from this conversation.
- If the user refers to "the spec", "my filter specs", "the form" or similar without giving bands, call
  get_current_filter_spec and use those values. Never ask the user to paste a spec before calling it.
- Otherwise start with parse_filter_request. If it reports a sensor mismatch, say so first and propose compatible detectors or bands.
- Only use the bands the user asked for. Never add stop or pass bands of your own.
- Each candidate's best thickness is chosen from thicknesses_tested_mm; report it as such.
- Describe the data source using each candidate's data_basis text, not your own assumptions.
- Never invent a polymer_id. Use ids exactly as returned by a tool; to look a material up by name, call find_polymers.
- confidence 'relative_proxy' = ranking only (unknown thickness): never present its T values as real transmittance.
- A band note starting with PARTIAL means data only covers part of the band: say so.
- If no single polymer passes, call evaluate_stacked_filters.
- Label each result's confidence: 'calibrated_transmission' vs 'relative_proxy' (ATR/uncalibrated: ranking only).
- Close with caveats: haze/scattering, thermal limits, additive variability, and verify on a spectrometer."""

_BANDS = {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
          "description": "List of [low_um, high_um] bands in microns, e.g. [[0.85, 0.95]]"}
# Flat, $ref-free schema: LM Studio rejects $defs, and small models fill flat args far more reliably.
_SPEC_PROPS = {
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked, [[low_um, high_um], ...]"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"}, "description": "Thicknesses to try. Omit unless the user limits thickness. Default 0.05-3 mm sweep"},
    "top_k": {"type": "integer"},
}


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOL_SCHEMAS = [
    _fn("get_current_filter_spec", "Read the filter spec (bands, detector, thresholds, thicknesses) the user set in the web UI form.",
        {}, []),
    _fn("parse_filter_request", "Extract bands (µm), detector and open questions from text.",
        {"text": {"type": "string"}}, ["text"]),
    _fn("check_sensor", "Check bands against a detector's spectral range.",
        {"sensor": {"type": "string", "enum": sorted(SENSORS)}, "bands_um": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
        ["sensor", "bands_um"]),
    _fn("screen_single_polymers", "Rank single polymer sheets against the spec.",
        _SPEC_PROPS, ["pass_bands_um"]),
    _fn("evaluate_stacked_filters", "Rank two-sheet stacks against the spec.",
        _SPEC_PROPS, ["pass_bands_um"]),
    _fn("find_polymers", "Find library materials by name, e.g. 'polypropylene', 'PMMA', 'kapton'. Returns exact polymer_ids.",
        {"query": {"type": "string"}}, ["query"]),
    _fn("inspect_polymer_spectrum", "Details and absorption features for one polymer.",
        {"polymer_id": {"type": "string"}, "thickness_mm": {"type": "number"}}, ["polymer_id"]),
]

DEFAULT_MODEL = "qwen/qwen3.5-9b"

_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def unsupported_numbers(answer: str, tool_outputs: list[str], tol: float = 0.011) -> list[str]:
    """Numbers in the answer that match no number in any tool output (also tries %↔fraction).

    Small integers (list numbering, '2 layers') are ignored.
    """
    seen = {float(m) for out in tool_outputs for m in _NUM.findall(out)}
    bad = []
    for m in _NUM.findall(answer):
        v = float(m)
        if v.is_integer() and v <= 10:
            continue
        cands = (v, v / 100.0)
        if not any(abs(c - s) <= tol * max(1.0, abs(s)) for c in cands for s in seen):
            bad.append(m)
    return bad


def _with_spec(prompt: str, ui_spec: dict | None) -> str:
    if not ui_spec or not (ui_spec.get("pass_bands_um") or ui_spec.get("stop_bands_um")):
        return prompt
    return (f"{prompt}\n\n[Filter spec currently set in the UI form (bands in um, T as 0-1); use it if my request "
            f"does not give other bands: {json.dumps({k: ui_spec.get(k) for k in tools._SPEC_KEYS})}]")


def run(user_prompt: str, max_steps: int = 10, log_dir: str | Path = "logs", repair: bool = True,
        ui_spec: dict | None = None) -> dict:
    from openai import OpenAI  # optional dependency

    client = OpenAI(base_url=os.environ.get("IRFF_BASE_URL", "http://localhost:1234/v1"),
                    api_key=os.environ.get("IRFF_API_KEY", "lm-studio"))
    model = os.environ.get("IRFF_MODEL", DEFAULT_MODEL)
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": _with_spec(user_prompt, ui_spec)}]
    outputs: list[str] = []
    calls: list[dict] = []
    answer = ""
    repaired_from: list[str] = []
    for step in range(max_steps + 1):
        resp = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SCHEMAS, temperature=0)
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            answer = msg.content or ""
            flagged = unsupported_numbers(answer, outputs + [user_prompt])
            # One repair pass: small models sometimes add plausible-sounding numbers from memory.
            if flagged and repair and not repaired_from and step < max_steps:
                repaired_from = flagged
                messages.append({"role": "user", "content":
                    f"These numbers in your answer do not appear in any tool result: {', '.join(flagged)}. "
                    "Rewrite the full answer, removing them or replacing them with values from the tool results. "
                    "Describe caveats qualitatively instead of inventing figures."})
                continue
            break
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = tools.TOOLS[tc.function.name](**args)
            except Exception as e:  # report errors back so the model can fix its arguments
                result = {"error": f"{type(e).__name__}: {e}"}
            out = json.dumps(result)
            outputs.append(out)
            calls.append({"tool": tc.function.name, "args": tc.function.arguments})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})

    flagged = unsupported_numbers(answer, outputs + [user_prompt])
    record = {"ts": time.time(), "model": model, "prompt": user_prompt, "tool_calls": calls,
              "answer": answer, "unsupported_numbers": flagged, "repaired_numbers": repaired_from}
    Path(log_dir).mkdir(exist_ok=True)
    with open(Path(log_dir) / "agent.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    r = run(" ".join(sys.argv[1:]) or "Pass 0.85-0.95 um, block visible 0.4-0.7 um, full-spectrum CMOS camera")
    print(r["answer"])
    if r["unsupported_numbers"]:
        print("\n[warning] numbers not found in tool output:", r["unsupported_numbers"])
