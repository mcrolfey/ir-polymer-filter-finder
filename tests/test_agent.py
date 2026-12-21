"""Regression tests for the deterministic layer of the LLM front end.

The agent does no optics: these tests pin the formatting/grounding helpers
(`unsupported_numbers`, `_band_facts`, `build_fact_sheet`, `_assemble`) and the
tool-calling loop (`_loop`) behind a fake client, so they run with no LLM.
"""
import json
from types import SimpleNamespace

from ir_filter import agent, tools


# --- number grounding -----------------------------------------------------------
def test_unsupported_numbers_flags_only_unknown_values():
    outputs = ['{"mean_T": 0.85, "thickness_mm": 0.5}']
    assert agent.unsupported_numbers("Mean T is 85% at 0.5 mm", outputs) == []  # %<->fraction + exact
    assert agent.unsupported_numbers("42.5% of the light gets through", outputs) == ["42.5"]
    assert agent.unsupported_numbers("2 layers, 3 sheets", outputs) == []       # small integers ignored


def test_unsupported_numbers_respects_tolerance():
    outputs = ['{"score": 0.8512}']
    assert agent.unsupported_numbers("score 0.85", outputs) == []   # within tol
    assert agent.unsupported_numbers("score 0.7", outputs) == ["0.7"]


# --- fact sheet ------------------------------------------------------------------
_SPEC = {"pass_bands_um": [[0.85, 0.95]], "stop_bands_um": [[0.4, 0.7]],
         "min_pass_T": 0.7, "max_stop_T": 0.01}


def _band(kind, lo, hi, T, note=""):
    return {"kind": kind, "low_um": lo, "high_um": hi, "mean_T": T, "flat_mean_T": T,
            "passed": T is not None and (T >= 0.7 if kind == "pass" else T <= 0.01),
            "weighting": None, "note": note}


def _cand(pid, name, bands, passed, score, conf="calibrated_transmission"):
    return {"ids": [pid], "names": [name], "thicknesses_mm": [0.5], "passed_all": passed,
            "score": score, "confidence": conf, "data_basis": "measured n,k", "bands": bands}


def _fake_results():
    single = {"candidates": [
        _cand("PASSER", "Passer film", [_band("pass", .85, .95, .90), _band("stop", .4, .7, .005)], True, 1.0),
        _cand("FAILER", "Failer film", [_band("pass", .85, .95, .60), _band("stop", .4, .7, .03)], False, 0.4),
        _cand("NODATA", "No-data film", [_band("pass", .85, .95, None), _band("stop", .4, .7, .005)], False, 0.1,
              conf="relative_proxy"),
    ], "thicknesses_tested_mm": [0.05, 0.5], "any_passed": True}
    stacks = {"stacks": [_cand("STACK", "Stack", [_band("pass", .85, .95, .75), _band("stop", .4, .7, .008)],
                               True, 0.9)],
              "thicknesses_tested_mm": [0.05, 0.5], "any_passed": True}
    return single, stacks


def test_band_facts_margins_and_needs():
    failer = _cand("FAILER", "F", [_band("pass", .85, .95, .60), _band("stop", .4, .7, .03)], False, 0.4)
    lines, need = agent._band_facts(failer, _SPEC)
    assert any("FAILS, short by 10.0 %" in l for l in lines)
    assert any("leaks 2.0 % too much" in l for l in lines)
    assert need == {"pass": 0.6, "stop": 0.03}


def test_band_facts_no_data_and_partial():
    lines, need = agent._band_facts(
        _cand("X", "X", [_band("pass", .85, .95, None), _band("stop", .4, .7, .005, "PARTIAL: 60% covered")], False, 0.1), _SPEC)
    assert lines[0].startswith("pass band 0.85-0.95 um: NO DATA")
    assert lines[1].endswith("(PARTIAL data coverage)")
    assert need == {"pass": None, "stop": 0.005}


def test_build_fact_sheet_is_deterministic_and_complete():
    single, stacks = _fake_results()
    facts1, table1, verdict1 = agent.build_fact_sheet(_SPEC, None, single, stacks)
    facts2, table2, verdict2 = agent.build_fact_sheet(_SPEC, None, single, stacks)
    assert (facts1, table1, verdict1) == (facts2, table2, verdict2)
    assert facts1.startswith("VERDICT:")
    assert verdict1.startswith("**Meets the spec:** S1 Passer film at 0.5 mm")
    for code in ("S1.", "S2.", "S3.", "K1."):
        assert code in facts1
    assert "| S1 | Passer film | 0.5 | 90.0 % | 0.5 % | yes | calibrated |" in table1
    # failing calibrated candidate gets the "what you would have to accept" line…
    assert "to use this option you would have to accept: pass >= 60.0 % and stop <= 3.0 %" in facts1
    # …ranking-only candidates are flagged and never get that line
    assert "[RANKING ONLY, thickness unknown]" in facts1
    assert "TRADE-OFFS" in facts1 and "anything meets the spec: YES" in facts1
    assert "at its best thickness (searched over that range, then refined locally)" in facts1


def test_build_fact_sheet_demo_library_integration():
    single = tools.screen_single_polymers(pass_bands_um=_SPEC["pass_bands_um"], stop_bands_um=_SPEC["stop_bands_um"],
                                          min_pass_T=0.7, max_stop_T=0.01, top_k=5)
    stacks = tools.evaluate_stacked_filters(pass_bands_um=_SPEC["pass_bands_um"], stop_bands_um=_SPEC["stop_bands_um"],
                                            min_pass_T=0.7, max_stop_T=0.01, top_k=5)
    facts, table, verdict = agent.build_fact_sheet(_SPEC, None, single, stacks)
    assert verdict.startswith("**Meets the spec:**")
    assert "S1." in facts and "K1." in facts
    assert "Synthetic long-pass" in facts          # demo-library material, named exactly
    assert "| S1 |" in table and "| K1 |" in table
    assert "highest pass-band T" in facts and "strongest stop-band blocking" in facts


# --- report assembly -------------------------------------------------------------
def test_assemble_puts_verdict_and_table_first():
    answer = ("## Verdict\nLLM's own verdict\n## Why\n- bullet with margin\n"
              "## Best options\n| x |\n## Caveats\n- verify")
    out = agent._assemble("V-verdict", "| tbl |", answer)
    assert out.startswith("## Verdict\nV-verdict\n\n## Best options\n| tbl |\n\n")
    assert "LLM's own verdict" not in out          # LLM-written verdict dropped
    assert "| x |" not in out                      # LLM-written table dropped
    assert "- bullet with margin" in out and "- verify" in out


def test_assemble_drops_empty_question_section():
    answer = "## Why\n- b\n## Your question\n- none\n## Caveats\n- v"
    out = agent._assemble("V", "T", answer)
    assert "## Your question" not in out
    assert "- b" in out and "- v" in out


# --- the loop, behind a fake client ----------------------------------------------
class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.role, self.content, self.tool_calls = "assistant", content, tool_calls

    def model_dump(self, exclude_none=True):
        d = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in self.tool_calls]
        return d


class _TC:
    def __init__(self, name, args):
        self.id = "call_" + name
        self.function = SimpleNamespace(name=name, arguments=json.dumps(args))

    def model_dump(self, exclude_none=True):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)

    def create(self, **kwargs):
        msg = self.script.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _FakeClient:
    def __init__(self, script):
        self.chat = SimpleNamespace(completions=_FakeCompletions(script))


def _loop_with(script, monkeypatch, max_steps=5):
    monkeypatch.setattr(agent, "_client", lambda: (_FakeClient(script), "fake-model"))
    return agent._loop([{"role": "user", "content": "q"}], [], [], [], max_steps, True)


def test_loop_runs_tools_then_answers(monkeypatch):
    script = [_Msg(tool_calls=[_TC("check_sensor", {"sensor": "silicon_no_ir_cut",
                                                   "bands_um": [[0.4, 0.7], [0.85, 0.95]]})]),
              _Msg(content="Sensor is compatible.")]
    answer, repaired, model = _loop_with(script, monkeypatch)
    assert answer == "Sensor is compatible." and repaired == [] and model == "fake-model"


def test_loop_reports_tool_errors_back(monkeypatch):
    script = [_Msg(tool_calls=[_TC("check_sensor", {"sensor": "no_such_sensor", "bands_um": [[0.4, 0.7]]})]),
              _Msg(content="Fallback: use another detector.")]
    answer, _, _ = _loop_with(script, monkeypatch)
    assert answer == "Fallback: use another detector."


def test_loop_repairs_unsupported_numbers(monkeypatch):
    script = [_Msg(content="It blocks 42.5% of visible light."),
              _Msg(content="It blocks most visible light.")]
    answer, repaired, _ = _loop_with(script, monkeypatch)
    assert answer == "It blocks most visible light."
    assert repaired == ["42.5"]


def test_loop_stops_at_max_steps(monkeypatch):
    script = [_Msg(tool_calls=[_TC("check_sensor", {"sensor": "silicon_no_ir_cut", "bands_um": [[0.4, 0.7]]})])
              for _ in range(3)]
    answer, repaired, model = _loop_with(script, monkeypatch, max_steps=1)
    assert answer == "" and repaired == [] and model == "fake-model"
