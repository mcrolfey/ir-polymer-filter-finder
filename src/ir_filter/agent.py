"""Provider-agnostic agent loop over any OpenAI-compatible endpoint.

    LM Studio : IRFF_BASE_URL=http://localhost:1234/v1  IRFF_MODEL=qwen3-14b  (key ignored)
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
from .engine.models import FilterSpec

SYSTEM_PROMPT = """You help choose polymer sheets as optical filters. You never compute optics yourself.
Rules:
- Every transmittance, wavelength, thickness or score you state must appear in a tool result from this conversation.
- Start with parse_filter_request. If it reports a sensor mismatch, say so first and propose compatible detectors or bands.
- If no single polymer passes, call evaluate_stacked_filters.
- Label each result's confidence: 'calibrated_transmission' vs 'relative_proxy' (ATR/uncalibrated: ranking only).
- Close with caveats: haze/scattering, thermal limits, additive variability, and verify on a spectrometer."""

_SPEC_SCHEMA = FilterSpec.model_json_schema()


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOL_SCHEMAS = [
    _fn("parse_filter_request", "Extract bands (µm), detector and open questions from text.",
        {"text": {"type": "string"}}, ["text"]),
    _fn("check_sensor", "Check bands against a detector's spectral range.",
        {"sensor": {"type": "string"}, "bands_um": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
        ["sensor", "bands_um"]),
    _fn("screen_single_polymers", "Rank single polymer sheets against the spec.",
        {"spec": _SPEC_SCHEMA, "top_k": {"type": "integer"}}, ["spec"]),
    _fn("evaluate_stacked_filters", "Rank two-sheet stacks against the spec.",
        {"spec": _SPEC_SCHEMA, "top_k": {"type": "integer"}}, ["spec"]),
    _fn("inspect_polymer_spectrum", "Details and absorption features for one polymer.",
        {"polymer_id": {"type": "string"}, "thickness_mm": {"type": "number"}}, ["polymer_id"]),
]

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


def run(user_prompt: str, max_steps: int = 8, log_dir: str | Path = "logs") -> dict:
    from openai import OpenAI  # optional dependency

    client = OpenAI(base_url=os.environ.get("IRFF_BASE_URL", "http://localhost:1234/v1"),
                    api_key=os.environ.get("IRFF_API_KEY", "lm-studio"))
    model = os.environ.get("IRFF_MODEL", "local-model")
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt}]
    outputs: list[str] = []
    calls: list[dict] = []
    answer = ""
    for _ in range(max_steps):
        resp = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SCHEMAS, temperature=0)
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            answer = msg.content or ""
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

    flagged = unsupported_numbers(answer, outputs)
    record = {"ts": time.time(), "model": model, "prompt": user_prompt, "tool_calls": calls,
              "answer": answer, "unsupported_numbers": flagged}
    Path(log_dir).mkdir(exist_ok=True)
    with open(Path(log_dir) / "agent.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


if __name__ == "__main__":
    import sys
    r = run(" ".join(sys.argv[1:]) or "Pass 0.85-0.95 um, block visible 0.4-0.7 um, full-spectrum CMOS camera")
    print(r["answer"])
    if r["unsupported_numbers"]:
        print("\n[warning] numbers not found in tool output:", r["unsupported_numbers"])
