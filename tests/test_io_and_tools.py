import json

import numpy as np
import pytest

from ir_filter import tools
from ir_filter.agent import unsupported_numbers
from ir_filter.ingest.csv_reader import read_csv
from ir_filter.ingest.jcamp import read_jcamp
from ir_filter.ingest.synthetic import demo_library
from ir_filter.store import Library

JDX = """##TITLE=Test PE film
##JCAMP-DX=4.24
##DATA TYPE=INFRARED SPECTRUM
##XUNITS=1/CM
##YUNITS=TRANSMITTANCE
##XFACTOR=1.0
##YFACTOR=0.01
##FIRSTX=4000
##LASTX=3000
##NPOINTS=6
##XYDATA=(X++(Y..Y))
4000 90 80 70
3400 60 50 40
##END=
"""


def test_jcamp_xydata(tmp_path):
    p = tmp_path / "pe.jdx"
    p.write_text(JDX)
    s = read_jcamp(p, ref_thickness_mm=0.1)
    assert s.name == "Test PE film"
    assert s.wavelength_um[0] == pytest.approx(2.5) and s.wavelength_um[-1] == pytest.approx(1e4 / 3000)
    assert s.absorbance[0] == pytest.approx(-np.log10(0.9))  # 4000 cm-1 = shortest λ
    assert np.all(np.diff(s.wavelength_um) > 0)


def test_csv_percent_transmittance(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("nm,%T\n900,50\n800,10\n")
    s = read_csv(p, polymer_id="X", name="X", xunits="nm", yunits="%T", mode="transmission")
    assert list(s.wavelength_um) == [0.8, 0.9]
    assert s.absorbance[1] == pytest.approx(-np.log10(0.5))


def test_store_round_trip(tmp_path):
    lib = Library(demo_library())
    lib.save(tmp_path)
    back = Library.load(tmp_path)
    assert len(back) == len(lib)
    a, b = lib.get("SYN-ATR"), back.get("SYN-ATR")
    assert np.allclose(a.absorbance, b.absorbance) and b.flags == a.flags


def test_parse_request_flags_mismatch():
    r = tools.parse_filter_request("I need to pass 3-5 um with my silicon CMOS camera, 2 mm sheet")
    assert r["sensor"] == "silicon_no_ir_cut"
    assert r["sensor_check"]["all_compatible"] is False


def test_inorganic_window_flag_has_help_text():
    assert "inorganic" in tools._FLAG_TEXT["inorganic_window"]
    assert tools._FLAG_SHORT["inorganic_window"] == "inorganic window"


def test_bulk_semiconductor_flag_has_help_text():
    assert "band edge" in tools._FLAG_TEXT["bulk_semiconductor"]
    assert tools._FLAG_SHORT["bulk_semiconductor"] == "bulk semiconductor"


def test_tools_are_json_serialisable():
    spec = dict(pass_bands_um=[[0.85, 1.0]], stop_bands_um=[[0.68, 0.45]], sensor="silicon_no_ir_cut")
    for out in (tools.screen_single_polymers(**spec), tools.evaluate_stacked_filters(**spec, top_k=3),
                tools.inspect_polymer_spectrum("SYN-LP1"),
                tools.stack_explain(["SYN-LP1", "SYN-SP1"], [1.0, 1.0], **spec),
                tools.stack_scan(["SYN-LP1", "SYN-SP1"], **spec),
                tools.thickness_robustness(["SYN-LP1", "SYN-SP1"], [1.0, 1.0], **spec),
                tools.robustness_scan(["SYN-LP1", "SYN-SP1"], thickness_grid_mm=[1.0], **spec),
                tools.stack_optimize(["SYN-LP1", "SYN-SP1"], thickness_grid_mm=[1.0], **spec),
                tools.stack_absorption_scan(["SYN-LP1", "SYN-SP1"], [1.0, 1.0]),
                tools.robustness_screen(thickness_grid_mm=[1.0], **spec),
                tools.compare_stacks(["SYN-LP1", "SYN-SP1"], [1.0, 1.0],
                                     ["SYN-CLR", "SYN-LWIR"], [1.0, 1.0], **spec),
                tools.min_thickness_screen(thickness_grid_mm=[0.5, 1.0], **spec),
                tools.min_thickness_screen(layers=2, thickness_grid_mm=[0.5, 1.0], **spec),
                tools.edge_steepness(["SYN-LWIR"], [1.0]),
                tools.edge_steepness(["SYN-SP1"], [0.5]),
                tools.edge_steepness(["SYN-LWIR", "SYN-SP1"], [1.0, 0.5]),
                tools.thickness_quantise(["SYN-LWIR"], [1.1], steps_mm=[0.5, 1.0, 2.0],
                                         stop_bands_um=[[3.35, 3.55]]),
                tools.band_feasibility(pass_bands_um=[[0.4, 1.0]], stop_bands_um=[[3.35, 3.55]]),
                tools.layer_swap(["SYN-LP1", "SYN-SP1"], [1.0, 1.0], **spec),
                tools.match_spectrum("SYN-LWIR"),
                tools.spectrum_qa("SYN-LWIR")):
        json.dumps(out, allow_nan=False)


def test_unsupported_number_guard():
    outs = [json.dumps({"mean_T": 0.8731, "thickness_mm": 2.0})]
    assert unsupported_numbers("Use 2.0 mm; mean T is 87.3%.", outs) == []
    assert unsupported_numbers("Mean T is 95%.", outs) == ["95"]


def test_tool_schemas_have_no_refs():
    from ir_filter.agent import TOOL_SCHEMAS
    assert "$ref" not in json.dumps(TOOL_SCHEMAS)


def test_flat_tool_finds_long_pass():
    out = tools.screen_single_polymers([[0.85, 1.0]], [[0.45, 0.68]])
    assert out["candidates"][0]["ids"] == ["SYN-LP1"] and out["any_passed"]


def test_comma_decimal_rows_with_inf():
    from ir_filter.ingest.open_ftir import _comma_decimal_row
    out = _comma_decimal_row("1051,2077,0,1963,-Inf,-0,0361,2")
    assert out[:2] == [1051.2077, 0.1963] and np.isnan(out[2]) and out[3:] == [-0.0361, 2.0]


def test_robust_median_drops_blank_replicates():
    from ir_filter.ingest.open_ftir import robust_median
    x = np.linspace(0, 1, 50)
    good = [100 - 40 * np.exp(-((x - 0.5) / 0.05) ** 2) + np.random.default_rng(i).normal(0, 0.5, 50) for i in range(20)]
    blank = [np.full(50, 101.0) + np.random.default_rng(99 + i).normal(0, 0.5, 50) for i in range(15)]
    med, used = robust_median(np.array(good + blank))
    assert used == 20 and med.min() < 65


def test_kozloski_reader_skips_duplicate_folders(tmp_path):
    from ir_filter.ingest.open_ftir import read_kozloski
    rows = "\n".join(f"{x},{0.1 + 0.5 * np.exp(-((x - 2900) / 30) ** 2) + 0.0001 * i}"
                     for i, x in enumerate(np.linspace(675, 4000, 200)))
    for folder in ("PP", "PTFE", "Cotton"):
        (tmp_path / folder).mkdir()
        for k in range(6):
            (tmp_path / folder / f"PP_{k}.CSV").write_text('"wavenumber","intensity"\n' + rows)
    spectra, skipped = read_kozloski(tmp_path, "test")
    assert [s.polymer_id for s in spectra] == ["PP-KOZLOSKI"]  # Cotton not a polymer, PTFE duplicates PP
    assert any("PTFE" in m for m in skipped)
    s = spectra[0]
    assert s.ref_thickness_mm is None and "microparticle" in s.flags
    assert np.all(np.diff(s.wavelength_um) > 0) and s.absorbance.min() >= 0
    assert abs(s.wavelength_um[np.argmax(s.absorbance)] - 1e4 / 2900) < 0.05


def test_current_spec_roundtrip(tmp_path, monkeypatch):
    from ir_filter import tools
    from ir_filter.agent import _with_spec
    monkeypatch.setattr(tools, "SPEC_FILE", tmp_path / "spec.json")
    assert "error" in tools.get_current_filter_spec()
    spec = {"pass_bands_um": [[0.85, 0.95]], "stop_bands_um": [[0.4, 0.7]], "min_pass_T": 0.7,
            "max_stop_T": 0.01, "sensor": "silicon_no_ir_cut", "thicknesses_mm": [0.5, 1], "mode": "single", "top_k": 10}
    tools.save_current_spec(spec)
    got = tools.get_current_filter_spec()
    assert got["pass_bands_um"] == [[0.85, 0.95]] and got["sensor"] == "silicon_no_ir_cut" and "top_k" not in got
    assert "0.85" in _with_spec("screen my spec", spec)
    assert _with_spec("hi", {"pass_bands_um": [], "stop_bands_um": []}) == "hi"
    tools.save_current_spec({"pass_bands_um": [], "stop_bands_um": []})
    assert "no pass or stop bands" in tools.get_current_filter_spec()["note"]


def test_spec_report_facts_are_deterministic():
    from ir_filter import tools
    from ir_filter.agent import _assemble, build_fact_sheet
    a = dict(pass_bands_um=[[0.85, 0.95]], stop_bands_um=[[0.4, 0.7]], min_pass_T=0.7, max_stop_T=0.01,
             sensor=None, thicknesses_mm=[0.5, 1, 2])
    single, stacks = tools.screen_single_polymers(**a, top_k=5), tools.evaluate_stacked_filters(**a, top_k=5)
    facts, table, verdict = build_fact_sheet(a, None, single, stacks)
    assert facts.startswith("VERDICT:") and "S1." in facts and "K1." in facts
    assert table.count("\n") >= 2 and table.startswith("| # | Option")
    assert ("Meets the spec" in verdict) == bool(single["any_passed"] or stacks["any_passed"])
    out = _assemble(verdict, table, "## Verdict\nwrong\n## Why\n- because\n## Your question\nNone.\n## Caveats\n- c")
    assert out.count("## Verdict") == 1 and "wrong" not in out and "Your question" not in out
    assert out.index("## Best options") < out.index("## Why")


def test_kozloski_biofouled_reader(tmp_path):
    from ir_filter.ingest.open_ftir import read_kozloski_biofouled
    rows = "\n".join(f"{x},{0.1 + 0.5 * np.exp(-((x - 2900) / 30) ** 2)}" for x in np.linspace(675, 4000, 200))
    for folder in ("pp_irregular_biofouled_Mekong_wet", "PP_irregular_pristine", "PS_biofouled_mekong_dry", "junk"):
        (tmp_path / folder).mkdir()
        for k in range(6):
            (tmp_path / folder / f"s{k}.CSV").write_text('"wavenumber","intensity"\n' + rows)
    spectra, skipped = read_kozloski_biofouled(tmp_path, "test")
    assert sorted(s.polymer_id for s in spectra) == ["PP-KOZLOSKI-BIOFOULED-WET", "PS-KOZLOSKI-BIOFOULED-DRY"]
    assert any("pristine" in m for m in skipped) and any("junk" in m for m in skipped)
    assert all("biofouled" in s.flags and s.ref_thickness_mm is None for s in spectra)


def test_compare_materials_reports_floor_margin_and_headroom():
    out = tools.compare_materials(["SYN-CLR", "SYN-ATR"], thickness_mm=1.0,
                                  pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[4.0, 6.0]])
    assert "error" not in out
    mats = {m["polymer_id"]: m for m in out["materials"]}
    # synthetic n = 1.5 -> floor = (1 - ((1.5-1)/(1.5+1))^2)^2 = 0.9216
    assert mats["SYN-CLR"]["reflection_floor"] == pytest.approx(0.9216, abs=1e-3)
    assert mats["SYN-ATR"]["reflection_floor"] is None  # proxy: no real floor
    assert mats["SYN-ATR"]["floor_note"]
    clr_pass = next(b for b in mats["SYN-CLR"]["bands"] if b["kind"] == "pass")
    assert clr_pass["margin"] == pytest.approx(clr_pass["mean_T"] - 0.7, abs=1e-3)
    assert clr_pass["headroom_below_floor"] == pytest.approx(
        mats["SYN-CLR"]["reflection_floor"] - clr_pass["mean_T"], abs=1e-3)
    # calibrated candidates rank above the down-weighted proxy
    assert out["ranking"] == [m["polymer_id"] for m in out["materials"]]
    assert out["materials"][-1]["polymer_id"] == "SYN-ATR"


def test_compare_materials_error_paths():
    assert "error" in tools.compare_materials(["SYN-CLR"], thickness_mm=0.0, pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.compare_materials(["SYN-CLR"])  # no bands
    out = tools.compare_materials(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "error" in out and "did_you_mean" in out


def test_thickness_scan_sweeps_and_reports_floor_headroom():
    out = tools.thickness_scan("SYN-CLR", pass_bands_um=[[0.8, 1.1]], thicknesses_mm=[0.5, 1.0, 2.0])
    assert "error" not in out
    # synthetic n = 1.5 -> floor = (1 - ((1.5-1)/(1.5+1))^2)^2 = 0.9216
    assert out["reflection_floor"] == pytest.approx(0.9216, abs=1e-3)
    assert out["thicknesses_mm"] == [0.5, 1.0, 2.0]
    assert len(out["scan"]) == 3
    # SYN-CLR is broadband-clear: T sits at the floor at every thickness, so it always passes
    assert all(r["passed_all"] for r in out["scan"])
    for r in out["scan"]:
        pass_band = next(b for b in r["bands"] if b["kind"] == "pass")
        assert pass_band["mean_T"] == pytest.approx(out["reflection_floor"], abs=1e-3)
        assert pass_band["headroom_below_floor"] == pytest.approx(
            out["reflection_floor"] - pass_band["mean_T"], abs=1e-3)
    assert out["best_thickness_mm"] in (0.5, 1.0, 2.0)


def test_thickness_scan_proxy_has_no_floor():
    out = tools.thickness_scan("SYN-ATR", pass_bands_um=[[0.8, 1.1]], thicknesses_mm=[1.0])
    assert out["reflection_floor"] is None and out["floor_note"]


def test_thickness_scan_error_paths():
    assert "error" in tools.thickness_scan("NOT-A-MATERIAL", pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.thickness_scan("SYN-CLR")  # no bands
    assert "error" in tools.thickness_scan("SYN-CLR", pass_bands_um=[[0.8, 1.1]], thicknesses_mm=[0])


def test_absorption_scan_maps_windows_and_bands():
    out = tools.absorption_scan("SYN-LWIR", thickness_mm=1.0)
    assert "error" not in out
    # synthetic n = 1.5 -> floor = (1 - 0.04)^2 = 0.9216
    assert out["reflection_floor"] == pytest.approx(0.9216, abs=1e-3)
    assert out["polymer_id"] == "SYN-LWIR" and out["thickness_mm"] == 1.0
    # SYN-LWIR absorbs at 3.45, 6.8 and 13.8 um -> reported as absorption bands
    centers = [b["center_um"] for b in out["absorption_bands"]]
    assert any(abs(c - 3.45) < 0.2 for c in centers)
    assert any(abs(c - 6.8) < 0.2 for c in centers)
    assert any(abs(c - 13.8) < 0.3 for c in centers)
    # the rest of the range is transparent, reported as a window
    assert out["transparent_windows"] and out["widest_window"]


def test_absorption_scan_clear_material_has_no_bands():
    out = tools.absorption_scan("SYN-CLR", thickness_mm=1.0)
    assert out["absorption_bands"] == []
    assert out["transparent_windows"]
    assert out["reflection_floor"] == pytest.approx(0.9216, abs=1e-3)


def test_absorption_scan_proxy_has_no_floor():
    out = tools.absorption_scan("SYN-ATR", thickness_mm=1.0)
    assert out["reflection_floor"] is None and out["floor_note"]


def test_absorption_scan_error_paths():
    out = tools.absorption_scan("NOT-A-MATERIAL")
    assert "error" in out and "did_you_mean" in out


def test_stack_explain_reports_per_layer_and_bottleneck():
    out = tools.stack_explain(["SYN-CLR", "SYN-LWIR"], [1.0, 1.0],
                              pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]])
    assert "error" not in out
    assert [l["polymer_id"] for l in out["stack"]["layers"]] == ["SYN-CLR", "SYN-LWIR"]
    assert out["stack"]["passed_all"]
    # stack pass-band mean = product of the two floors (0.9216^2), not one floor
    pass_res = next(b for b in out["stack"]["band_results"] if b["kind"] == "pass")
    assert pass_res["mean_T"] == pytest.approx(0.9216 ** 2, abs=1e-3)
    for pl in out["per_layer"]:
        assert pl["reflection_floor"] == pytest.approx(0.9216, abs=1e-3)
        headroom = next(b for b in pl["bands"] if b["kind"] == "pass")
        assert headroom["headroom_below_floor"] == pytest.approx(0.9216 - headroom["mean_T"], abs=1e-3)
    # SYN-LWIR blocks 3.4-3.5, so the bottleneck of that stop band is the clear layer SYN-CLR
    stop_bn = next(b for b in out["bottlenecks"] if b["band"].startswith("stop"))
    assert stop_bn["polymer_id"] == "SYN-CLR"
    assert stop_bn["deficit"] == pytest.approx(0.9216 - 0.01, abs=1e-3)


def test_stack_explain_proxy_stack_has_no_floor():
    out = tools.stack_explain(["SYN-CLR", "SYN-ATR"], [1.0, 1.0],
                              pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]])
    assert out["stack"]["confidence"] == "relative_proxy"
    assert out["stack"]["passed_all"] is False  # proxy stack cannot certify
    syn_atr = next(pl for pl in out["per_layer"] if pl["polymer_id"] == "SYN-ATR")
    assert syn_atr["reflection_floor"] is None


def test_stack_explain_error_paths():
    assert "error" in tools.stack_explain(["NOT-A-MATERIAL"], [1.0], pass_bands_um=[[0.8, 1.1]])
    assert "did_you_mean" in tools.stack_explain(["NOT-A-MATERIAL"], [1.0], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.stack_explain(["SYN-CLR", "SYN-LWIR"], [1.0])  # length mismatch
    assert "error" in tools.stack_explain([], [])  # empty
    assert "error" in tools.stack_explain(["SYN-CLR"], [1.0])  # no bands
    assert "error" in tools.stack_explain(["SYN-CLR"], [0.0], pass_bands_um=[[0.8, 1.1]])


def test_stack_scan_sweeps_and_ranks():
    out = tools.stack_scan(["SYN-CLR", "SYN-LWIR"], pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                          thickness_grid_mm=[0.1, 1.0, 10.0])
    assert "error" not in out
    assert out["stack"]["combinations_evaluated"] == 9  # 3 x 3 grid
    assert [l["polymer_id"] for l in out["stack"]["layers"]] == ["SYN-CLR", "SYN-LWIR"]
    assert len(out["candidates"]) == 5  # default top_k
    # ranked by (passed_all, score, thinner stack): 0.1 mm SYN-LWIR is too thin to block
    # 3.4-3.5, so its combos fail; the 1.1 mm (0.1+1.0) combo passes and ranks first
    top = out["candidates"][0]
    assert top["passed_all"] and top["score"] == max(c["score"] for c in out["candidates"])
    assert sum(l["thickness_mm"] for l in top["layers"]) == pytest.approx(1.1, abs=1e-6)
    assert {"kind", "mean_T", "passed", "note"} <= set(top["band_results"][0])
    # 0.2 mm combos exist but are ranked below (they fail the stop band)
    full = tools.stack_scan(["SYN-CLR", "SYN-LWIR"], pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                            thickness_grid_mm=[0.1, 1.0], top_k=9)
    assert any(not c["passed_all"] for c in full["candidates"])
    # top_k respected
    assert len(tools.stack_scan(["SYN-CLR", "SYN-LWIR"], pass_bands_um=[[0.8, 1.1]],
                                thickness_grid_mm=[0.5, 2.0], top_k=2)["candidates"]) == 2


def test_stack_scan_error_paths():
    assert "error" in tools.stack_scan([], pass_bands_um=[[0.8, 1.1]])  # empty
    assert "error" in tools.stack_scan(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "did_you_mean" in tools.stack_scan(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.stack_scan(["SYN-CLR"])  # no bands
    assert "error" in tools.stack_scan(["SYN-CLR"], thickness_grid_mm=[0.0, 5.0], pass_bands_um=[[0.8, 1.1]])


def test_thickness_robustness_ranks_fragile_layer():
    out = tools.thickness_robustness(["SYN-CLR", "SYN-LWIR"], [1.0, 1.0],
                                     pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                                     delta_fracs=[0.05, 0.2, 0.5])
    assert "error" not in out
    assert [l["polymer_id"] for l in out["layers"]] == ["SYN-LWIR", "SYN-CLR"]  # max_drop descending
    lwir, clr = out["layers"][0], out["layers"][1]
    # SYN-LWIR below its 1.0 mm reference gauge hits the saturation path (T unknown ->
    # pessimistic 1.0 in the stop band), so thinner layers break 3.4-3.5; SYN-CLR never flips
    assert lwir["passes_at_all_errors"] is False
    assert lwir["max_drop"] > 0.5
    assert clr["passes_at_all_errors"] is True and clr["max_drop"] == 0.0
    assert out["most_sensitive"]["polymer_id"] == "SYN-LWIR"
    assert out["most_sensitive"]["worst_frac"] == 0.5 and out["most_sensitive"]["worst_direction"] == "down"
    assert out["robust_layers"] == ["SYN-CLR"]
    worst = next(s for s in lwir["sweeps"] if s["frac"] == 0.5 and s["direction"] == "down")
    assert worst["stop_mean_T"] == pytest.approx(0.826, abs=1e-3)
    assert worst["score"] == pytest.approx(0.11, abs=1e-2)
    assert {"frac", "direction", "thickness_mm", "score", "passed_all", "pass_mean_T", "stop_mean_T"} <= set(lwir["sweeps"][0])
    assert out["stack"]["nominal"]["passed_all"] and out["stack"]["nominal"]["score"] == 1.0


def test_thickness_robustness_error_paths():
    assert "error" in tools.thickness_robustness([], [1.0], pass_bands_um=[[0.8, 1.1]])  # empty
    assert "error" in tools.thickness_robustness(["SYN-CLR", "SYN-LWIR"], [1.0])  # length mismatch
    assert "error" in tools.thickness_robustness(["NOT-A-MATERIAL"], [1.0], pass_bands_um=[[0.8, 1.1]])
    assert "did_you_mean" in tools.thickness_robustness(["NOT-A-MATERIAL"], [1.0], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.thickness_robustness(["SYN-CLR"], [1.0])  # no bands
    assert "error" in tools.thickness_robustness(["SYN-CLR"], [0.0], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.thickness_robustness(["SYN-CLR"], [1.0], pass_bands_um=[[0.8, 1.1]], delta_fracs=[0.0])
    assert "error" in tools.thickness_robustness(["SYN-CLR"], [1.0], pass_bands_um=[[0.8, 1.1]], delta_fracs=[1.5])


def test_robustness_scan_ranks_forgiving_design():
    out = tools.robustness_scan(["SYN-CLR", "SYN-LWIR"],
                                pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                                thickness_grid_mm=[1.0, 5.0], delta_fracs=[0.05, 0.2], top_k=9)
    assert "error" not in out
    assert out["stack"]["combinations_evaluated"] == 4
    assert out["stack"]["delta_fracs"] == [0.05, 0.2]
    # SYN-LWIR at 5 mm stays above the saturation floor even at -20% -> robust; at 1 mm the
    # down-error flips the stop band -> not robust. Robust designs rank first, thinnest wins ties.
    top = out["candidates"][0]
    assert top["robust_pass"] is True
    assert top["robust"]["score"] == pytest.approx(1.0)
    assert top["layers"][1]["thickness_mm"] == 5.0  # the robust design uses thick SYN-LWIR
    fragile = [c for c in out["candidates"] if c["robust_pass"] is False]
    assert fragile and fragile[0]["robust"]["score"] < 0.2
    # every candidate carries nominal + robust worst-case dicts
    for c in out["candidates"]:
        assert {"score", "passed_all", "pass_mean_T", "stop_mean_T"} <= set(c["robust"])
        assert {"score", "passed_all"} <= set(c["nominal"])
        assert {"polymer_id", "name", "family", "thickness_mm"} <= set(c["layers"][0])


def test_robustness_scan_error_paths():
    assert "error" in tools.robustness_scan([], pass_bands_um=[[0.8, 1.1]])  # empty
    assert "error" in tools.robustness_scan(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "did_you_mean" in tools.robustness_scan(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.robustness_scan(["SYN-CLR"])  # no bands
    assert "error" in tools.robustness_scan(["SYN-CLR"], thickness_grid_mm=[0.0, 5.0], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.robustness_scan(["SYN-CLR"], pass_bands_um=[[0.8, 1.1]], delta_fracs=[0.0])
    assert "error" in tools.robustness_scan(["SYN-CLR"], pass_bands_um=[[0.8, 1.1]], delta_fracs=[1.5])


def test_stack_optimize_improves_from_bad_start():
    out = tools.stack_optimize(["SYN-CLR", "SYN-LWIR"],
                               pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                               thickness_grid_mm=[0.1, 0.2, 1.0, 5.0, 10.0],
                               start_thicknesses_mm=[0.1, 0.1], max_passes=8)
    assert "error" not in out
    opt = out["optimised"]
    assert opt["score"] == pytest.approx(1.0)
    assert opt["passed_all"] is True
    # SYN-LWIR must have been driven up to the thickness that blocks 3.4-3.5 um
    lwir = next(l for l in opt["layers"] if l["polymer_id"] == "SYN-LWIR")
    assert lwir["thickness_mm"] == 1.0
    # the trace records the improving move (layer 1 = SYN-LWIR, new thickness 1.0)
    assert any(t["layer_index"] == 1 and t["thickness_mm"] == 1.0 and t["score"] == pytest.approx(1.0)
               for t in out["trace"])
    assert out["stack"]["start_thicknesses_mm"] == [0.1, 0.1]


def test_stack_optimize_already_optimal_no_trace():
    out = tools.stack_optimize(["SYN-CLR", "SYN-LWIR"],
                               pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                               thickness_grid_mm=[0.1, 0.2, 1.0, 5.0, 10.0],
                               start_thicknesses_mm=[1.0, 1.0], max_passes=8)
    assert "error" not in out
    assert out["optimised"]["score"] == pytest.approx(1.0)
    assert out["optimised"]["passed_all"] is True
    # already at the optimum -> no moves recorded, one confirming pass
    assert out["trace"] == []
    assert out["stack"]["passes_run"] == 1


def test_stack_optimize_error_paths():
    assert "error" in tools.stack_optimize([], pass_bands_um=[[0.8, 1.1]])  # empty
    assert "error" in tools.stack_optimize(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "did_you_mean" in tools.stack_optimize(["NOT-A-MATERIAL"], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.stack_optimize(["SYN-CLR"])  # no bands
    assert "error" in tools.stack_optimize(["SYN-CLR"], thickness_grid_mm=[0.0, 5.0], pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.stack_optimize(["SYN-CLR", "SYN-LWIR"], pass_bands_um=[[0.8, 1.1]],
                                           start_thicknesses_mm=[1.0])  # wrong length
    assert "error" in tools.stack_optimize(["SYN-CLR"], pass_bands_um=[[0.8, 1.1]],
                                           start_thicknesses_mm=[0.0])  # non-positive


def test_stack_absorption_scan_maps_stack_windows():
    out = tools.stack_absorption_scan(["SYN-CLR", "SYN-LWIR"], [1.0, 1.0], t_threshold=0.5)
    assert "error" not in out
    assert out["confidence"] == "calibrated_transmission"
    # SYN-LWIR blocks 3.4-3.5 um -> the stack map must show an absorption band overlapping it
    blocking = [b for b in out["absorption_bands"] if b["low_um"] <= 3.5 and b["high_um"] >= 3.4]
    assert blocking, "no absorption band covering the SYN-LWIR 3.4-3.5 um stop"
    assert blocking[0]["mean_T"] < 0.5
    # the stack transmits outside the stop band -> transparent windows exist
    assert out["transparent_windows"]
    assert out["stack"]["layers"][0]["polymer_id"] == "SYN-CLR"
    assert out["stack"]["layers"][1]["thickness_mm"] == 1.0
    assert out["stack"]["t_threshold"] == 0.5


def test_stack_absorption_scan_error_paths():
    assert "error" in tools.stack_absorption_scan([], [1.0])  # empty
    assert "error" in tools.stack_absorption_scan(["NOT-A-MATERIAL"], [1.0])
    assert "did_you_mean" in tools.stack_absorption_scan(["NOT-A-MATERIAL"], [1.0])
    assert "error" in tools.stack_absorption_scan(["SYN-CLR", "SYN-LWIR"], [1.0])  # wrong length
    assert "error" in tools.stack_absorption_scan(["SYN-CLR"], [0.0])  # non-positive


def test_robustness_screen_ranks_forgiving_material():
    out = tools.robustness_screen(pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                                  thickness_grid_mm=[0.5, 1.0, 5.0], delta_fracs=[0.05, 0.2], top_k=9)
    assert "error" not in out
    assert out["materials_scanned"] == 5  # the demo library: 4 calibrated + 1 ATR proxy
    assert out["any_passed"] is True
    # the blocking materials survive every +/- error at their chosen thickness and rank first
    top = out["candidates"][0]
    assert top["robust_pass"] is True
    assert top["robust"]["score"] == pytest.approx(1.0)
    assert top["thickness_mm"] == 5.0  # ties go to the thicker (stiffer) sheet
    # SYN-LWIR blocks 3.4-3.5 um from ~1 mm up: the screen must not pick 0.5 mm, where it never blocks
    lwir = next(c for c in out["candidates"] if c["polymer_id"] == "SYN-LWIR")
    assert lwir["robust_pass"] is True
    assert lwir["thickness_mm"] >= 1.0
    # SYN-CLR never blocks -> never robust, whatever the thickness
    clr = next(c for c in out["candidates"] if c["polymer_id"] == "SYN-CLR")
    assert clr["robust_pass"] is False
    assert clr["robust"]["stop_mean_T"] > 0.01
    # the ATR proxy is ranked but flagged relative_proxy
    atr = next(c for c in out["candidates"] if c["polymer_id"] == "SYN-ATR")
    assert atr["confidence"] == "relative_proxy"
    for c in out["candidates"]:
        assert {"score", "passed_all", "pass_mean_T", "stop_mean_T"} <= set(c["robust"])
        assert {"score", "passed_all"} <= set(c["nominal"])
        assert {"polymer_id", "name", "family", "thickness_mm", "confidence"} <= set(c)
    # worst-case really bites: at 0.5 mm SYN-LP1 blocks nominally but its -20% error leaks more,
    # so the robust score sits below the nominal one
    thin = tools.robustness_screen(pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]],
                                   thickness_grid_mm=[0.5], delta_fracs=[0.2], top_k=9)
    lp1 = next(c for c in thin["candidates"] if c["polymer_id"] == "SYN-LP1")
    assert lp1["robust"]["score"] < lp1["nominal"]["score"]


def test_robustness_screen_error_paths():
    assert "error" in tools.robustness_screen()  # no bands
    assert "error" in tools.robustness_screen(pass_bands_um=[[0.8, 1.1]], thickness_grid_mm=[0.0, 5.0])
    assert "error" in tools.robustness_screen(pass_bands_um=[[0.8, 1.1]], delta_fracs=[0.0])
    assert "error" in tools.robustness_screen(pass_bands_um=[[0.8, 1.1]], delta_fracs=[1.5])


def test_compare_stacks_head_to_head():
    out = tools.compare_stacks(["SYN-CLR", "SYN-LWIR"], [1.0, 1.0], ["SYN-CLR"], [1.0],
                               pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]])
    assert "error" not in out
    # the LWIR stack blocks 3.4-3.5 um and wins the stop band; the clear stack wins the pass band
    stop = next(b for b in out["bands"] if b["kind"] == "stop")
    assert stop["winner"] == "a" and stop["a_passed"] is True and stop["b_passed"] is False
    assert stop["delta_T"] == pytest.approx(stop["a_mean_T"] - stop["b_mean_T"])
    assert out["scores"]["winner"] == "a"
    assert out["stack_a"]["total_thickness_mm"] == pytest.approx(2.0)
    assert out["stack_b"]["total_thickness_mm"] == pytest.approx(1.0)
    assert out["stack_a"]["layers"][0]["polymer_id"] == "SYN-CLR"
    assert "wins overall" in out["verdict"] and "passes every band" in out["verdict"]
    for side in (out["stack_a"], out["stack_b"]):
        assert {"layers", "total_thickness_mm", "score", "passed_all", "confidence"} <= set(side)
    for b in out["bands"]:
        assert {"kind", "low_um", "high_um", "a_mean_T", "b_mean_T", "delta_T", "winner",
                "a_passed", "b_passed"} <= set(b)


def test_compare_stacks_tie_goes_to_thinner():
    out = tools.compare_stacks(["SYN-CLR"], [2.0], ["SYN-CLR"], [1.0], pass_bands_um=[[0.8, 1.1]])
    assert "error" not in out
    assert out["scores"]["winner"] == "b"  # same score, same material -> the thinner stack wins
    assert "tie overall" in out["verdict"] or "wins overall" in out["verdict"]


def test_compare_stacks_error_paths():
    kw = dict(pass_bands_um=[[0.8, 1.1]])
    assert "error" in tools.compare_stacks([], [1.0], ["SYN-CLR"], [1.0], **kw)        # empty a
    assert "error" in tools.compare_stacks(["SYN-CLR"], [1.0], [], [1.0], **kw)        # empty b
    assert "error" in tools.compare_stacks(["SYN-CLR"], [1.0, 2.0], ["SYN-LWIR"], [1.0], **kw)  # length mismatch
    assert "error" in tools.compare_stacks(["SYN-CLR"], [0.0], ["SYN-LWIR"], [1.0], **kw)       # non-positive
    bad = tools.compare_stacks(["SYN-CLR"], [1.0], ["NOT-A-MATERIAL"], [1.0], **kw)
    assert "error" in bad and "did_you_mean" in bad
    assert "error" in tools.compare_stacks(["SYN-CLR"], [1.0], ["SYN-LWIR"], [1.0])  # no bands


def test_min_thickness_screen_single():
    out = tools.min_thickness_screen(pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]])
    assert "error" not in out and out["layers"] == 1 and out["any_passed"] is True
    grid = set(out["thicknesses_tested_mm"])
    passing = [c for c in out["candidates"] if c["passed_all"]]
    assert passing and out["candidates"][0]["passed_all"] is True
    # passing candidates rank thinnest-first; each sits on a swept grid point
    totals = [c["total_thickness_mm"] for c in passing]
    assert totals == sorted(totals)
    assert "SYN-SP1" in {m["polymer_id"] for c in passing for m in c["materials"]}
    for c in passing:
        assert all(m["thickness_mm"] in grid for m in c["materials"])
        assert c["total_thickness_mm"] == pytest.approx(sum(m["thickness_mm"] for m in c["materials"]))
    # the clear sheet never passes (no stop-band blocking at any thickness) but still ranks
    assert any(any(m["polymer_id"] == "SYN-CLR" for m in c["materials"]) for c in out["candidates"])


def test_min_thickness_screen_pair():
    out = tools.min_thickness_screen(layers=2, pass_bands_um=[[0.8, 1.1]], stop_bands_um=[[3.4, 3.5]])
    assert "error" not in out and out["layers"] == 2 and out["any_passed"] is True
    top = out["candidates"][0]
    assert top["passed_all"] is True and len(top["materials"]) == 2
    assert top["total_thickness_mm"] == pytest.approx(sum(m["thickness_mm"] for m in top["materials"]))
    for c in out["candidates"]:  # no same-family pairs; two distinct materials per design
        ids = [m["polymer_id"] for m in c["materials"]]
        assert len(ids) == len(set(ids)) == 2


def test_min_thickness_screen_stop_only_and_errors():
    out = tools.min_thickness_screen(stop_bands_um=[[3.4, 3.5]])
    assert "error" not in out and out["any_passed"] is True
    assert "error" in tools.min_thickness_screen()                                        # no bands
    assert "error" in tools.min_thickness_screen(layers=0, pass_bands_um=[[0.8, 1.1]])   # layers too low
    assert "error" in tools.min_thickness_screen(layers=4, pass_bands_um=[[0.8, 1.1]])   # layers too high
    assert "error" in tools.min_thickness_screen(thickness_grid_mm=[1.0, 0.0], pass_bands_um=[[0.8, 1.1]])
    # an empty grid list falls back to the default sweep (falsy), like the other screens
    assert "error" not in tools.min_thickness_screen(thickness_grid_mm=[], stop_bands_um=[[3.4, 3.5]])


def test_edge_steepness_single_material():
    out = tools.edge_steepness(["SYN-LWIR"], [1.0])
    assert "error" not in out
    assert out["material"]["polymer_id"] == "SYN-LWIR" and out["material"]["thickness_mm"] == 1.0
    assert out["confidence"] == "calibrated_transmission"
    assert out["t_threshold_note"] is not None                      # auto threshold explains itself
    assert out["edges"], "the demo LWIR sheet's band edges must show up"
    wl = [e["edge_um"] for e in out["edges"]]
    assert wl == sorted(wl)                                          # ordered by wavelength
    assert any(e["direction"] == "falling" and 3.2 < e["edge_um"] < 3.4 for e in out["edges"])
    assert any(e["direction"] == "rising" and 3.5 < e["edge_um"] < 3.7 for e in out["edges"])
    for e in out["edges"]:
        assert e["steepness"] in ("sharp", "moderate", "gradual")
        assert e["relative_width"] == pytest.approx(e["width_90_10_um"] / e["edge_um"], abs=2e-4)
        assert e["contrast"] == pytest.approx(abs(e["to_T"] - e["from_T"]), abs=1e-3)
    assert out["steepest"] == min(out["edges"], key=lambda e: e["relative_width"])
    assert out["shallowest"] == max(out["edges"], key=lambda e: e["relative_width"])
    assert all(e["steepness"] == "sharp" for e in out["edges"])      # demo bands are narrow
    # the short-pass sheet: one falling edge at its cutoff, moderate
    sp = tools.edge_steepness(["SYN-SP1"], [1.0])
    assert len(sp["edges"]) == 1 and sp["edges"][0]["direction"] == "falling"
    assert 1.0 < sp["edges"][0]["edge_um"] < 1.3 and sp["edges"][0]["steepness"] == "moderate"
    # the clear sheet transmits everywhere: no junctions at all
    clr = tools.edge_steepness(["SYN-CLR"], [1.0])
    assert clr["edges"] == [] and clr["steepest"] is None and clr["shallowest"] is None


def test_edge_steepness_thresholds_and_stack():
    lw = tools.edge_steepness(["SYN-LWIR"], [1.0], t_threshold=0.5)
    assert lw["t_threshold"] == 0.5 and lw["t_threshold_note"] is None
    assert lw["edges"]                                                 # same edges as the auto run
    # a threshold above every T leaves no transparent window -> no edges
    assert tools.edge_steepness(["SYN-LWIR"], [1.0], t_threshold=0.99)["edges"] == []
    # min_contrast above every plateau difference suppresses every junction
    assert tools.edge_steepness(["SYN-LWIR"], [1.0], min_contrast=0.99)["edges"] == []
    # a stack: the short-pass cutoff dominates; the LWIR band sits inside the opaque region
    st = tools.edge_steepness(["SYN-LWIR", "SYN-SP1"], [1.0, 0.5])
    assert "error" not in st and "stack" in st and "material" not in st
    assert [l["polymer_id"] for l in st["stack"]["layers"]] == ["SYN-LWIR", "SYN-SP1"]
    assert len(st["edges"]) == 1 and st["edges"][0]["direction"] == "falling"
    assert 1.0 < st["edges"][0]["edge_um"] < 1.3
    # a thin SP1 layer has saturated (NaN) points below its cutoff: they count as opaque,
    # not as unknown -- the edge must still be found (no NaN leaking into the numbers)
    thin = tools.edge_steepness(["SYN-SP1"], [0.5])
    assert len(thin["edges"]) == 1 and thin["edges"][0]["direction"] == "falling"


def test_edge_steepness_errors():
    assert "error" in tools.edge_steepness([], [1.0])
    assert "error" in tools.edge_steepness(["SYN-LWIR"], [])                       # length mismatch
    assert "error" in tools.edge_steepness(["SYN-LWIR"], [0.0])                    # non-positive
    bad = tools.edge_steepness(["NOPE"], [1.0])
    assert "error" in bad and "did_you_mean" in bad


def test_thickness_quantise_snap_and_deltas():
    out = tools.thickness_quantise(["SYN-CLR"], [1.03], steps_mm=[0.1, 0.5, 1.0, 2.0],
                                   pass_bands_um=[[0.4, 1.0]])
    assert "error" not in out
    lay = out["layers"][0]
    assert lay["polymer_id"] == "SYN-CLR" and lay["requested_mm"] == 1.03 and lay["stock_mm"] == 1.0
    assert lay["delta_mm"] == pytest.approx(-0.03)
    assert lay["delta_pct"] == pytest.approx(-2.91, abs=0.01)
    assert out["total_mm"] == {"requested": 1.03, "stock": 1.0}
    assert out["worst_layer"] == "SYN-CLR" and out["still_passes"] is True
    assert out["score_loss"] == pytest.approx(0.0, abs=1e-4)  # wide margin: the snap costs nothing
    assert out["recovery"] == []                              # the snapped design still passes
    # equidistant ties go to the thinner step; the default stock list applies when steps_mm is omitted
    tie = tools.thickness_quantise(["SYN-CLR"], [0.5], steps_mm=[0.4, 0.6], pass_bands_um=[[0.4, 1.0]])
    assert tie["layers"][0]["stock_mm"] == 0.4
    dflt = tools.thickness_quantise(["SYN-CLR"], [0.93], pass_bands_um=[[0.4, 1.0]])
    assert dflt["layers"][0]["stock_mm"] == 1.0 and dflt["stock_steps_mm"] == tools.DEFAULT_STOCK_MM


def test_thickness_quantise_loss_and_recovery():
    # stop band: 1.1 mm requested snaps to 1.0 mm -- weaker blocking, the score drops, and the snapped
    # design fails; one step up (2.0 mm) blocks enough and passes: the recovery option.
    out = tools.thickness_quantise(["SYN-LWIR"], [1.1], steps_mm=[0.5, 1.0, 2.0],
                                   stop_bands_um=[[3.35, 3.55]])
    assert out["layers"][0]["stock_mm"] == 1.0 and out["still_passes"] is False
    assert out["score_loss"] == pytest.approx(0.1413, abs=0.001)
    assert out["requested"]["passed_all"] is False and out["quantised"]["passed_all"] is False
    assert out["recovery"] and out["recovery"][0]["change_layer"] == "SYN-LWIR"
    assert out["recovery"][0]["move"] == "+1 step" and out["recovery"][0]["thicknesses_mm"] == [2.0]
    assert out["recovery"][0]["score"] == 1.0
    # a barely-moving snap: tiny loss, no recovery -- even the neighbour steps miss the tight band
    thin = tools.thickness_quantise(["SYN-LWIR"], [0.62], steps_mm=[0.5, 1.0, 2.0],
                                    stop_bands_um=[[3.35, 3.55]], max_stop_T=0.005)
    assert thin["layers"][0]["stock_mm"] == 0.5 and thin["still_passes"] is False
    assert thin["score_loss"] == pytest.approx(0.0007, abs=0.0005) and thin["recovery"] == []


def test_thickness_quantise_stack_and_errors():
    # two layers, both already on stock: the saturated SP1 band fails pessimistically (mean_T 1.0),
    # and thickening SP1 to its reference (1.0 mm) clears it -- the recovery option.
    st = tools.thickness_quantise(["SYN-LWIR", "SYN-SP1"], [1.0, 0.5], steps_mm=[0.5, 1.0, 2.0],
                                  stop_bands_um=[[3.35, 3.55]])
    assert [l["stock_mm"] for l in st["layers"]] == [1.0, 0.5]
    assert st["total_mm"] == {"requested": 1.5, "stock": 1.5} and st["still_passes"] is False
    assert st["score_loss"] == pytest.approx(0.0, abs=1e-4)
    assert [(r["change_layer"], r["move"], r["thicknesses_mm"]) for r in st["recovery"]] == \
        [("SYN-SP1", "+1 step", [1.0, 1.0])]
    # errors: empty / mismatched / non-positive, no usable steps, no band, unknown id
    assert "error" in tools.thickness_quantise([], [1.0], stop_bands_um=[[3.4, 3.5]])
    assert "error" in tools.thickness_quantise(["SYN-LWIR"], [], stop_bands_um=[[3.4, 3.5]])
    assert "error" in tools.thickness_quantise(["SYN-LWIR"], [0.0], stop_bands_um=[[3.4, 3.5]])
    assert "error" in tools.thickness_quantise(["SYN-LWIR"], [1.0], steps_mm=[0.0], stop_bands_um=[[3.4, 3.5]])
    assert "error" in tools.thickness_quantise(["SYN-LWIR"], [1.0])  # no band: nothing to evaluate against
    bad = tools.thickness_quantise(["NOPE"], [1.0], stop_bands_um=[[3.4, 3.5]])
    assert "error" in bad and "did_you_mean" in bad


def test_band_feasibility_per_band_best():
    out = tools.band_feasibility(pass_bands_um=[[0.4, 1.0]], stop_bands_um=[[3.35, 3.55]])
    assert "error" not in out
    assert out["thicknesses_tested_mm"] == [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0]
    pb, sb = out["bands"]
    assert pb["kind"] == "pass" and pb["band_um"] == [0.4, 1.0] and pb["required"] == "mean T >= 0.7"
    assert pb["achievable_alone"] is True and pb["materials_meeting"] == 3
    assert pb["best_margin"] == pytest.approx(0.2216)  # winner 0.9216 vs required 0.7
    assert {e["polymer_id"] for e in pb["best"]} == {"SYN-SP1", "SYN-CLR", "SYN-LWIR"}
    assert all(e["mean_T"] == pytest.approx(0.9216) and e["meets"] for e in pb["best"])
    # SYN-SP1 blocks everything past its short-pass edge: the perfect single-sheet stopper.
    assert sb["kind"] == "stop" and sb["band_um"] == [3.35, 3.55] and sb["required"] == "mean T <= 0.01"
    assert sb["best"][0]["polymer_id"] == "SYN-SP1" and sb["best"][0]["thickness_mm"] == 2.0
    assert sb["best"][0]["mean_T"] == pytest.approx(0.0, abs=1e-4) and sb["best"][0]["meets"] is True
    assert sb["materials_meeting"] == 3 and sb["best_margin"] == pytest.approx(0.01)
    assert out["all_bands_alone"] is True and out["materials_considered"] == 4
    # Both bands have three meeting materials; the stop band's smaller margin makes it the hardest.
    assert out["hardest_band_index"] == 1 and out["hardest_band_um"] == [3.35, 3.55]


def test_band_feasibility_nobody_band_and_errors():
    # No demo sheet reaches mean T 0.95 in the visible: the band is unreachable alone, margin negative.
    out = tools.band_feasibility(pass_bands_um=[[0.4, 1.0]], min_pass_T=0.95)
    b = out["bands"][0]
    assert b["achievable_alone"] is False and b["materials_meeting"] == 0
    assert b["best_margin"] == pytest.approx(-0.0284)  # best sheet 0.9216, short by 0.0284
    assert all(not e["meets"] for e in b["best"])
    assert out["all_bands_alone"] is False and out["hardest_band_index"] == 0
    # Mixed spec: the unreachable band is flagged hardest (zero meeting materials beats any margin).
    mixed = tools.band_feasibility(pass_bands_um=[[0.4, 1.0]], stop_bands_um=[[3.35, 3.55]], min_pass_T=0.95)
    assert mixed["hardest_band_index"] == 0 and mixed["hardest_band_um"] == [0.4, 1.0]
    assert mixed["all_bands_alone"] is False
    # errors: no band at all, malformed band; reversed bands are sorted, not an error; top_k clamps to 1.
    assert "error" in tools.band_feasibility()
    assert "error" in tools.band_feasibility(pass_bands_um=[[1.0]])
    rev = tools.band_feasibility(pass_bands_um=[[1.0, 0.5]])
    assert rev["bands"][0]["band_um"] == [0.5, 1.0]
    assert len(tools.band_feasibility(pass_bands_um=[[0.4, 1.0]], top_k=0)["bands"][0]["best"]) == 1


def test_layer_swap_slot_sweep():
    # Stack [SYN-LP1, SYN-SP1] @ 1 mm: the long-pass layer blocks the visible, so the pass band
    # fails -- and slot 0 has a clear replacement (the short-pass sheet lifts the score to 1.0).
    out = tools.layer_swap(["SYN-LP1", "SYN-SP1"], [1.0, 1.0],
                           pass_bands_um=[[0.4, 1.0]], stop_bands_um=[[3.35, 3.55]])
    assert "error" not in out
    assert out["current"]["score"] == pytest.approx(0.6286)
    assert out["current"]["passed_all"] is False
    assert out["materials_considered"] == 5  # the whole demo pool, proxies included
    s0, s1 = out["slots"]
    assert s0["polymer_id"] == "SYN-LP1" and s0["current_score"] == pytest.approx(0.6286)
    assert s0["improved"] is True and s0["best_delta"] == pytest.approx(0.3714)
    assert s0["alternatives"][0]["polymer_id"] == "SYN-SP1"  # tie with CLR at 1.0: pool order decides
    assert s0["alternatives"][0]["score"] == pytest.approx(1.0) and s0["alternatives"][0]["passed_all"] is True
    assert s0["alternatives"][0]["band_results"][0]["mean_T"] == pytest.approx(0.8493)  # pass band flips
    assert s0["alternatives"][0]["band_results"][1]["mean_T"] == pytest.approx(0.0)      # stop stays blocked
    # Slot 1: the short-pass layer is already this slot's best (the LWIR window ties on score, the
    # long-pass loses on both bands), so no improvement and best_swap stays on slot 0.
    assert s1["improved"] is False and s1["best_delta"] == pytest.approx(0.0)
    assert s1["alternatives"][0]["polymer_id"] == "SYN-LWIR"
    assert s1["alternatives"][1]["polymer_id"] == "SYN-LP1"
    assert s1["alternatives"][1]["score_delta"] == pytest.approx(-0.1027)
    assert out["best_swap"] == {"slot": 0, "from": "SYN-LP1", "to": "SYN-SP1",
                                "score_delta": pytest.approx(0.3714)}


def test_layer_swap_single_slot_and_errors():
    one = tools.layer_swap(["SYN-LP1"], [1.0], pass_bands_um=[[0.4, 1.0]])
    assert one["current"]["score"] == pytest.approx(0.4287)
    assert one["slots"][0]["improved"] is True
    assert one["best_swap"]["to"] == "SYN-SP1" and one["best_swap"]["score_delta"] == pytest.approx(0.5713)
    assert "error" in tools.layer_swap([], [1.0], pass_bands_um=[[0.4, 1.0]])
    assert "error" in tools.layer_swap(["SYN-LP1"], [1.0, 1.0], pass_bands_um=[[0.4, 1.0]])
    assert "error" in tools.layer_swap(["SYN-LP1"], [0.0], pass_bands_um=[[0.4, 1.0]])
    assert tools.layer_swap(["SYN-LP1"], [1.0])["error"].startswith("Give at least one")
    bad = tools.layer_swap(["NOPE"], [1.0], pass_bands_um=[[0.4, 1.0]])
    assert "error" in bad and "did_you_mean" in bad
    # top_k clamps to 1; omitted thicknesses default to 1 mm per layer.
    tk = tools.layer_swap(["SYN-LP1", "SYN-SP1"], pass_bands_um=[[0.4, 1.0]],
                          stop_bands_um=[[3.35, 3.55]], top_k=0)
    assert [len(s["alternatives"]) for s in tk["slots"]] == [1, 1]
    assert tk["current"]["thicknesses_mm"] == [1.0, 1.0]


def test_match_spectrum_shape_invariance(monkeypatch):
    from ir_filter.engine.models import MeasurementMode, Spectrum
    from ir_filter.ingest.synthetic import gaussian_bands
    wl = np.linspace(1.0, 10.0, 400)
    a = gaussian_bands(wl, [(5.0, 0.6, 1.0)])
    lib = Library([
        Spectrum("M-A", "Peak at 5 um", wl, a, MeasurementMode.transmission, ref_thickness_mm=1.0),
        Spectrum("M-B", "Same peak, scaled + offset", wl, 2.5 * a + 0.3,
                 MeasurementMode.transmission, ref_thickness_mm=1.0),
        Spectrum("M-C", "Peak at 9 um", wl, gaussian_bands(wl, [(9.0, 0.6, 1.0)]),
                 MeasurementMode.transmission, ref_thickness_mm=1.0),
    ])
    fake_base = lambda: lib
    fake_base.cache_clear = lambda: None  # get_library's cache-clear hook calls this
    monkeypatch.setattr(tools, "_base_library", fake_base)
    tools.get_library.cache_clear()
    out = tools.match_spectrum("M-A")
    assert "error" not in out
    ids = [m["polymer_id"] for m in out["matches"]]
    assert ids == ["M-B", "M-C"]  # self excluded; the scaled+offset twin ranks first
    assert out["best_match"] == "M-B" and out["materials_considered"] == 2
    b = out["matches"][0]
    assert b["correlation"] == pytest.approx(1.0, abs=1e-3)  # Pearson ignores thickness and baseline
    assert b["matched_features"] == 1 and b["mean_feature_shift_um"] == pytest.approx(0.0, abs=0.02)
    assert b["coverage_fraction"] == pytest.approx(1.0) and b["points"] == 400
    assert out["matches"][1]["correlation"] < 0.5  # the 9 um peak does not resemble the 5 um one
    assert out["query"]["polymer_id"] == "M-A" and out["query"]["top_peaks_um"]


def test_match_spectrum_demo_and_errors():
    out = tools.match_spectrum("SYN-LWIR")
    assert "error" not in out
    assert out["query"]["polymer_id"] == "SYN-LWIR" and out["query"]["mode"] == "transmission"
    ids = [m["polymer_id"] for m in out["matches"]]
    assert "SYN-LWIR" not in ids and out["materials_considered"] == 4
    corrs = [m["correlation"] for m in out["matches"] if m["correlation"] is not None]
    assert corrs == sorted(corrs, reverse=True)  # ranked by correlation
    clr = next(m for m in out["matches"] if m["polymer_id"] == "SYN-CLR")
    assert clr["correlation"] is None and ids[-1] == "SYN-CLR"  # a flat spectrum has no shape: last
    assert out["best_match"] in ids and out["scored"] == 4
    bad = tools.match_spectrum("NOPE")
    assert "error" in bad and "did_you_mean" in bad


def test_spectrum_qa_metrics(monkeypatch):
    from ir_filter.engine.models import MeasurementMode, Spectrum
    from ir_filter.ingest.synthetic import gaussian_bands
    rng = np.random.default_rng(7)
    wl = np.linspace(1.0, 10.0, 400)
    clean = gaussian_bands(wl, [(5.0, 0.6, 1.0)])
    noisy = clean + rng.normal(0.0, 0.05, len(wl))          # jitter well above the 2% range threshold
    spiked = clean.copy(); spiked[200] += 1.5               # one cosmic ray
    clipped = np.zeros_like(clean); clipped[120:280] = 0.5  # a 40%-of-grid saturated plateau
    lib = Library([
        Spectrum("Q-CLEAN", "clean", wl, clean, MeasurementMode.transmission, ref_thickness_mm=1.0),
        Spectrum("Q-NOISY", "noisy", wl, noisy, MeasurementMode.transmission, ref_thickness_mm=1.0),
        Spectrum("Q-SPIKE", "spiked", wl, spiked, MeasurementMode.transmission, ref_thickness_mm=1.0),
        Spectrum("Q-CLIP", "clipped", wl, clipped, MeasurementMode.transmission, ref_thickness_mm=1.0),
    ])
    fake_base = lambda: lib
    fake_base.cache_clear = lambda: None
    monkeypatch.setattr(tools, "_base_library", fake_base)
    tools.get_library.cache_clear()

    c = tools.spectrum_qa("Q-CLEAN")
    assert "error" not in c and c["verdict"] == "clean" and not c["problems"]
    assert c["spike_count"] == 0 and c["n_points"] == 400 and c["spacing_ratio"] == pytest.approx(1.0, abs=0.01)
    assert c["match_spectrum_ready"] is True and c["feature_count"] >= 1

    n = tools.spectrum_qa("Q-NOISY")
    assert "noisy" in n["problems"] and n["noise_rms"] > c["noise_rms"]
    assert n["noise_pct_of_range"] > 2.0

    s = tools.spectrum_qa("Q-SPIKE")
    assert s["spike_count"] >= 1 and s["worst_spike_dev"] >= 1.4

    p = tools.spectrum_qa("Q-CLIP")
    assert "flat_plateaus" in p["problems"]
    # 160-point block, minus the 5-step warm-up of the run detector: 155/400 of the grid.
    assert p["plateau_fraction"] == pytest.approx(155 / 400, abs=0.005)
    assert p["advice"]  # every problem comes with plain-English advice


def test_spectrum_qa_demo_and_errors():
    out = tools.spectrum_qa("SYN-LWIR")
    assert "error" not in out and out["verdict"] in ("clean", "caution")
    assert out["polymer_id"] == "SYN-LWIR" and out["n_points"] > 0 and out["mode"] == "transmission"
    assert isinstance(out["problems"], list) and len(out["problems"]) == len(out["advice"])
    clr = tools.spectrum_qa("SYN-CLR")  # a constant spectrum: flat, nothing to match
    assert "nearly_flat" in clr["problems"] and clr["match_spectrum_ready"] is False
    assert clr["absorbance_range"] == pytest.approx(0.0, abs=1e-9)
    bad = tools.spectrum_qa("NOPE")
    assert "error" in bad and "did_you_mean" in bad
