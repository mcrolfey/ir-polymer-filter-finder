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
from .engine.response import SOURCES
from .engine.sensors import SENSORS

SYSTEM_PROMPT = """You help choose optical filter sheets from the measured-spectra library — polymer resins,
inorganic window crystals/glasses and bulk semiconductors. You never compute optics yourself.
Rules:
- Every transmittance, wavelength, thickness or score you state must appear in a tool result from this conversation.
- If the user refers to "the spec", "my filter specs", "the form" or similar without giving bands, call
  get_current_filter_spec and use those values. Never ask the user to paste a spec before calling it.
- If the user names the illumination (an 850/940 nm LED, sunlight, a halogen lamp, a hot object, body heat), pass light_source. With a sensor or light_source, mean_T is weighted by detector response x source (flat_mean_T is the plain average); say 'weighted' when quoting it.
- Otherwise start with parse_filter_request. If it reports a sensor mismatch, say so first and propose compatible detectors or bands.
- Only use the bands the user asked for. Never add stop or pass bands of your own.
- Each candidate's best thickness is chosen from thicknesses_tested_mm; report it as such.
- Describe the data source using each candidate's data_basis text, not your own assumptions.
- Never invent a polymer_id. Use ids exactly as returned by a tool; to look a material up by name, call find_polymers.
- The library also holds inorganic window crystals (NaCl, CsI, ZnSe, ZnS, BaF2, sapphire, fused silica, YAG, MgO)
  and bulk semiconductors (Si, GaAs, Ge, InSb, InAs, GaSb, InP, GaP, AlSb), tagged inorganic_window or
  bulk_semiconductor instead of neat_polymer. They are real IR-window solids, not polymers: recommend them when
  the polymer options are poor or all fail, and quote their data_basis (reflection-limited; semiconductors are
  opaque below the band edge).
- confidence 'relative_proxy' = ranking only (unknown thickness): never present its T values as real transmittance.
- A band note starting with PARTIAL means data only covers part of the band: say so.
- If no single polymer passes, call evaluate_stacked_filters. If even two sheets cannot block
  enough, try it again with layers=3.
- When the user asks WHY a material wins (or you must explain the ranking), call compare_materials on the top
  candidates: it reports each band's margin plus the reflection floor (1-R)^2 and the absorption headroom
  below it, so you can say whether a material is reflection-limited or absorption-limited.
- When the user asks WHICH THICKNESS works for a material you have chosen (or you must pick a thickness), call
  thickness_scan: it sweeps a thickness range for one material and reports, per thickness, the per-band mean T,
  meets-spec, score and headroom below the reflection floor, so you can say whether the material is
  reflection-limited (thicker cannot help) or absorption-limited (thinner passes more, thicker blocks more).
- When the user asks what a material absorbs or where it can be used as a window, call absorption_scan:
  it maps contiguous transparent windows (T >= threshold) and absorption bands (T < threshold) at one
  thickness, each with range, centre and mean T, plus the reflection floor (the ceiling any sheet reaches).
- When the user asks why a SPECIFIC stack (that they picked, or one you recommended) passes or fails, call
  stack_explain: it reports each layer's single-sheet per-band mean T and headroom below its reflection floor,
  the stack result (mean T, score, pass/fail) and the bottleneck per band -- the layer with the largest deficit
  against that band's requirement -- so you can say which layer drags the stack down.
- When the user asks which of two stacks is better (head-to-head), call compare_stacks: it evaluates both
  stacks against the same spec and reports, per band, each stack's mean T, the delta and the winner (higher T
  wins a pass band, lower a stop band), plus scores, pass flags and total thicknesses -- the stack-level
  complement of compare_materials (single materials).
- When the user asks which thicknesses a stack should be (or wants to tune one you found), call stack_scan:
  it sweeps a thickness grid for every layer of the chosen stack, stacks and evaluates every combination, and
  returns the top candidates ranked by score -- the per-candidate thicknesses, per-band mean T and pass flags.
- When the user asks how tolerant a chosen stack is to thickness error (fabrication slip), call
  thickness_robustness: it sweeps +/- delta_frac per layer, re-evaluates, and names the fragile layer and how
  much score it loses at the worst error.
- When the user asks which thickness design survives fabrication slip (tolerant to thickness error), call
  robustness_scan: it sweeps the whole thickness grid AND the +/- delta_frac errors per layer for every
  combination, scoring each by its worst-case score, and returns the designs ranked by robustness -- the
  most forgiving thicknesses, not just the best nominal ones.
- When the user asks which SINGLE material tolerates thickness error (or wants the whole library screened
  for robustness), call robustness_screen: it sweeps the thickness grid over every library material, scores
  each at its worst-case +/- delta_frac thickness error, and returns the most forgiving single sheets -- the
  whole-library complement of robustness_scan for a chosen stack.
- When the user asks how THIN a design can be (or wants the thinnest sheet/stack that meets spec), call
  min_thickness_screen: per material (layers=1) or pair/triple (layers=2/3) it keeps the thinnest PASSING
  thickness on the swept grid and ranks designs by (passes, thinner total, higher score). Thicknesses are
  grid points -- offer a finer thickness_grid_mm if the user needs thinner still.
- When the user asks how SHARP a cutoff is (or whether a spec band sits safely past an edge), call
  edge_steepness: for one material or a stack it lists every major transmission transition with its edge
  wavelength, 90-10% width and a sharp / moderate / gradual class -- a band just past a sharp edge needs
  little guard band, a gradual edge (overtone tails, band-edge tails) needs margin.
- When the user asks whether a chosen design can be made from stock (or wants its thicknesses snapped to
  manufacturable steps), call thickness_quantise: each layer snaps to the nearest stock step, the snapped
  design is re-evaluated against the spec, and it reports the per-layer snap deltas, the score the snap
  costs, and -- when the snap breaks a band -- the cheapest single-step neighbour fixes.
- When the user asks which of their bands a SINGLE sheet can do at all (or which band is the bottleneck),
  call band_feasibility: for every spec band it sweeps the whole calibrated library and reports the best
  single material for that band alone (with its best thickness), how many materials meet the band, the
  band's best margin, and flags the hardest band -- the one to relax, or the reason to stack, when a
  combined spec fails.
- When the user asks whether a better sheet exists for one slot of a chosen stack (or which layer is the
  weak link and what would replace it), call layer_swap: with the thicknesses held fixed, it sweeps each
  slot's material over the whole library while the other layers stay put, and reports the current score,
  the top alternatives with precomputed score deltas and per-band mean T, and whether the swap flips
  pass/fail. Pairs with stack_optimize: swap a material, then re-optimise the thicknesses.
- When the user asks for the BEST thickness for a stack (actively maximise, not sample the grid), call
  stack_optimize: it does coordinate ascent over the grid -- each pass sweeps one layer's thickness, keeps the
  grid point that improves the score, repeats until no layer improves -- and returns the optimised per-layer
  thicknesses, the final score and per-band results plus the optimisation trace. Use it to drive the score up,
  then robustness_scan to check the design survives fabrication slip.
- When the user asks where a STACK transmits and absorbs (or wants to see the design's pass/stop layout), call
  stack_absorption_scan: it maps the stack's transmission into contiguous transparent windows and absorption
  bands (range, centre, mean and min T each) at the given layer thicknesses -- the stack-level complement of
  absorption_scan (one material) and stack_explain (per-band mean T / bottleneck).
- When the user asks what an uploaded or measured spectrum IS (or which library material it most resembles), call
  match_spectrum: it shape-matches the query's absorbance against every other library spectrum -- Pearson
  correlation over the wavelength overlap (invariant to thickness and baseline offset, so an ATR upload can still
  match a calibrated entry) plus top-3 peak agreement -- the identification complement of find_polymers (names).
- Before trusting an uploaded (or any) spectrum's shape, run spectrum_qa on it: deterministic quality metrics
  (noise, single-point spikes, clipped plateaus, uneven sampling, flatness) with a clean/caution verdict, plain-English
  advice, and match_spectrum_ready saying whether shape matching has anything to work with. QC first, identify second.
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
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED, sunlight). Omit otherwise"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"}, "description": "Thicknesses to try. Omit unless the user limits thickness. Default 0.05-3 mm sweep"},
    "top_k": {"type": "integer"},
}
_STACK_PROPS = _SPEC_PROPS | {
    "layers": {"type": "integer", "enum": [2, 3],
               "description": "Sheets in the stack. Default 2. Use 3 when two sheets cannot block enough"},
}
_COMPARE_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Exact polymer_ids to compare, from find_polymers or a screening result"},
    "thickness_mm": {"type": "number", "description": "One fixed thickness (mm) for every material. Default 1.0"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
}
_SCAN_PROPS = {
    "polymer_id": {"type": "string",
                   "description": "Exact polymer_id to scan, from find_polymers or a screening result"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "Thicknesses (mm) to sweep. Omit for the default 0.05-3 mm sweep"},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
}
_ABS_PROPS = {
    "polymer_id": {"type": "string",
                   "description": "Exact polymer_id to map, from find_polymers or a screening result"},
    "thickness_mm": {"type": "number", "description": "Sheet thickness (mm) to map. Default 1.0"},
    "t_threshold": {"type": "number", "description": "T separating absorption bands (below) from transparent "
                     "windows (above). Default 0.5"},
    "n_features": {"type": "integer", "description": "Max windows/bands to report per list. Default 5"},
}
_STACK_EXPLAIN_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Stack layers in order, exact ids from find_polymers or a screening result"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "One thickness (mm) per layer, same order as polymer_ids"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
}
_STACK_SCAN_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Stack layers, exact ids from find_polymers or a screening result"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
    "thickness_grid_mm": {"type": "array", "items": {"type": "number"},
                         "description": "Thicknesses (mm) to sweep for every layer, e.g. [0.1, 0.5, 1, 2, 5]. "
                         "Omit for the default 0.1-10 mm sweep"},
    "top_k": {"type": "integer", "description": "Max candidates to return. Default 5"},
}
_ROBUST_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Stack layers in order, exact ids from find_polymers or a screening result"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "One thickness (mm) per layer, same order as polymer_ids"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
    "delta_fracs": {"type": "array", "items": {"type": "number"},
                    "description": "Relative thickness errors (+/-) to sweep per layer, e.g. [0.05, 0.1, 0.2]. "
                    "Omit for the default +/-5%, 10%, 20% sweep"},
}
_ROBUST_SCAN_PROPS = _STACK_SCAN_PROPS | {
    "delta_fracs": {"type": "array", "items": {"type": "number"},
                    "description": "Relative thickness errors (+/-) to sweep per layer, e.g. [0.05, 0.1, 0.2]. "
                    "Omit for the default +/-5%, 10%, 20% sweep"},
}
_STACK_OPT_PROPS = _STACK_SCAN_PROPS | {
    "start_thicknesses_mm": {"type": "array", "items": {"type": "number"},
                             "description": "One starting thickness (mm) per layer for the optimiser, same "
                             "order as polymer_ids. Omit to start at 1 mm/layer"},
    "max_passes": {"type": "integer",
                   "description": "Max coordinate-ascent passes over the grid. Default 8"},
}
_STACK_ABS_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Stack layers in order, exact ids from find_polymers or a screening result"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "One thickness (mm) per layer, same order as polymer_ids"},
    "t_threshold": {"type": "number", "description": "T separating absorption bands (below) from transparent "
                     "windows (above). Default 0.5"},
    "n_features": {"type": "integer", "description": "Max windows/bands to report per list. Default 5"},
}
_ROBUST_SCREEN_PROPS = {
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
    "thickness_grid_mm": {"type": "array", "items": {"type": "number"},
                          "description": "Thicknesses (mm) to sweep for every material, e.g. [0.1, 0.5, 1, 2, 5]. "
                          "Omit for the default 0.1-10 mm sweep"},
    "delta_fracs": {"type": "array", "items": {"type": "number"},
                    "description": "Relative thickness errors (+/-) to sweep per material, e.g. [0.05, 0.1, 0.2]. "
                    "Omit for the default +/-5%, 10%, 20% sweep"},
    "top_k": {"type": "integer", "description": "Max candidates to return. Default 5"},
}
_COMPARE_STACKS_PROPS = {
    "stack_a_ids": {"type": "array", "items": {"type": "string"},
                    "description": "First stack's layers in order, exact ids from find_polymers or a screening result"},
    "stack_a_thicknesses_mm": {"type": "array", "items": {"type": "number"},
                               "description": "One thickness (mm) per layer of stack A, same order as stack_a_ids"},
    "stack_b_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Second stack's layers in order, exact ids"},
    "stack_b_thicknesses_mm": {"type": "array", "items": {"type": "number"},
                               "description": "One thickness (mm) per layer of stack B, same order as stack_b_ids"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
}
_MIN_THICK_SCREEN_PROPS = {
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
    "thickness_grid_mm": {"type": "array", "items": {"type": "number"},
                          "description": "Thicknesses (mm) to sweep, e.g. [0.05, 0.1, 0.2, 0.5, 1, 2]. "
                          "Omit for the default dense thin-end grid 0.05-10 mm"},
    "layers": {"type": "integer", "description": "1 = single sheet, 2 = pair, 3 = triple. Default 1"},
    "top_k": {"type": "integer", "description": "Max candidates to return. Default 5"},
}
_EDGE_STEEPNESS_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "One material, or a stack's layers in order; exact ids from find_polymers "
                    "or a screening result"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "One thickness (mm) per layer, same order as polymer_ids"},
    "t_threshold": {"type": "number", "description": "T level (0-1) splitting transparent windows from "
                     "absorption bands. Omit for auto: half the design's own T range"},
    "min_contrast": {"type": "number", "description": "Minimum plateau-level difference (0-1) for a "
                     "junction to count as an edge. Default 0.25"},
}
_QUANTISE_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "One material, or a stack's layers in order; exact ids from find_polymers "
                                   "or a screening result"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "One thickness (mm) per layer, same order as polymer_ids"},
    "steps_mm": {"type": "array", "items": {"type": "number"},
                 "description": "Manufacturable sheet thicknesses (mm) to snap to, e.g. [0.1, 0.2, 0.25, 0.5, 1]. "
                                "Omit for the default common-stock list, 0.05-5 mm"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
    "top_k": {"type": "integer", "description": "Max recovery designs to return. Default 3"},
}
_BAND_FEAS_PROPS = _SPEC_PROPS | {
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
}
_LAYER_SWAP_PROPS = {
    "polymer_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Stack layers in order, exact ids from find_polymers or a screening result"},
    "thicknesses_mm": {"type": "array", "items": {"type": "number"},
                       "description": "One thickness (mm) per layer, same order as polymer_ids. Held fixed "
                                      "while materials are swapped; omit to use 1 mm/layer"},
    "pass_bands_um": _BANDS | {"description": "Bands that must transmit, [[low_um, high_um], ...]"},
    "stop_bands_um": _BANDS | {"description": "Bands that must be blocked"},
    "min_pass_T": {"type": "number", "description": "Required mean transmittance in pass bands, 0-1. Default 0.7"},
    "max_stop_T": {"type": "number", "description": "Allowed mean transmittance in stop bands, 0-1. Default 0.01"},
    "sensor": {"type": "string", "enum": sorted(SENSORS)},
    "light_source": {"type": "string", "enum": sorted(SOURCES),
                     "description": "What lights the scene, if the user says (e.g. 850 nm LED). Omit otherwise"},
    "spectral_weighting": {"type": "boolean", "description": "Weight band means by detector response. Default true"},
    "top_k": {"type": "integer", "description": "Max alternative materials per slot. Default 2"},
}
_MATCH_PROPS = {
    "polymer_id": {"type": "string",
                   "description": "The query spectrum's exact id (usually a USER-* upload, or any library "
                                  "material); exact ids come from find_polymers or a screening result"},
    "top_k": {"type": "integer", "description": "Max matches to return. Default 5"},
    "min_coverage": {"type": "number",
                     "description": "Minimum fraction of the query's wavelength range a candidate must "
                                      "cover to be scored, 0-1. Default 0.6"},
    "feature_tol_um": {"type": "number",
                       "description": "Peak-match tolerance in microns for the top-3 feature agreement "
                                      "count. Default 0.1"},
}
_SPECTRUM_QA_PROPS = {
    "polymer_id": {"type": "string",
                   "description": "The spectrum to QC: a USER-* upload, or any library material id"},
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
    _fn("evaluate_stacked_filters", "Rank two- or three-sheet stacks against the spec.",
        _STACK_PROPS, ["pass_bands_um"]),
    _fn("find_polymers", "Find library materials by name, e.g. 'polypropylene', 'PMMA', 'kapton'. Returns exact polymer_ids.",
        {"query": {"type": "string"}}, ["query"]),
    _fn("inspect_polymer_spectrum", "Details and absorption features for one polymer.",
        {"polymer_id": {"type": "string"}, "thickness_mm": {"type": "number"}}, ["polymer_id"]),
    _fn("compare_materials", "Side-by-side explanation of WHY materials win or lose at one fixed thickness: "
         "per-band mean T, margin to the requirement, the Fresnel reflection floor (1-R)^2 and the absorption "
         "headroom below it (reflection-limited vs absorption-limited).",
        _COMPARE_PROPS, ["polymer_ids"]),
    _fn("thickness_scan", "Sweep a thickness range for ONE material and report, at each thickness, the per-band "
         "mean T, meets-spec, score and the headroom below the reflection floor (1-R)^2: answers 'which thickness "
         "works' for a chosen material (reflection-limited vs absorption-limited across thickness).",
        _SCAN_PROPS, ["polymer_id"]),
    _fn("absorption_scan", "Coarse map of where ONE material transmits and where it absorbs, at one thickness: "
         "contiguous transparent windows (T >= threshold) and absorption bands (T < threshold), each with range, "
         "centre and mean T, plus the reflection floor. Answers 'where can I use this material as a window' and "
         "'what does it absorb'.",
        _ABS_PROPS, ["polymer_id"]),
    _fn("stack_explain", "Explain a SPECIFIC stack layer by layer: each layer's single-sheet per-band mean T, its "
         "reflection floor (1-R)^2 and headroom below it, the stack result (per-band mean T, score, pass/fail) and "
         "the bottleneck per band -- the layer whose deficit against that band's requirement is largest. Answers "
         "'why does THIS stack pass or fail' and 'which layer drags the stack down'.",
         _STACK_EXPLAIN_PROPS, ["polymer_ids", "thicknesses_mm"]),
    _fn("stack_scan", "Sweep thickness combinations for a CHOSEN stack: every layer is swept over the grid, all "
         "combinations stacked and evaluated, and the top candidates are returned ranked by score with per-band "
         "mean T and pass flags. Answers 'which thicknesses should this stack be'.",
         _STACK_SCAN_PROPS, ["polymer_ids"]),
    _fn("thickness_robustness", "Sweep relative thickness errors (+/- delta_frac) for every layer of a chosen "
         "stack and re-evaluate: reports per-error score, pass flags and worst per-band mean T, and ranks the "
         "layers by how much score they lose at the worst error. Answers 'how tolerant is this design to "
         "thickness error' (which layer is fragile, how much slack it has).",
         _ROBUST_PROPS, ["polymer_ids", "thicknesses_mm"]),
    _fn("robustness_scan", "Sweep the whole thickness grid for a chosen stack AND, for every combination, the "
         "+/- delta_frac errors on every layer, scoring each design by its WORST-case score across all "
         "perturbations. Returns the top designs ranked by (robust_pass, robust score, nominal score) with the "
         "worst-case per-band mean T. Answers 'which thicknesses should this stack be to survive fabrication "
         "slip' -- the most forgiving design, not just the best nominal one.",
         _ROBUST_SCAN_PROPS, ["polymer_ids"]),
    _fn("stack_optimize", "Actively optimise a stack's thicknesses (coordinate ascent over the grid) to "
         "maximise the score: each pass sweeps one layer's thickness, keeps the grid point that improves "
         "the stack score, and repeats until no layer improves. Returns the optimised per-layer thickness, "
         "the final score and per-band results, plus the optimisation trace (which layer moved, to what "
         "thickness, to what score). Answers 'what is the best thickness for THIS stack' -- the active "
         "maximiser, not a grid sample.",
         _STACK_OPT_PROPS, ["polymer_ids"]),
    _fn("stack_absorption_scan", "Coarse map of where a STACK transmits and absorbs, at the given layer "
         "thicknesses: contiguous transparent windows (T >= threshold) and absorption bands (T < threshold), "
         "each with range, centre, mean and min T, plus the widest usable window. Answers 'where does this "
         "stack act as a filter -- where does it pass and where does it block' -- the stack-level complement "
         "of absorption_scan (one material) and stack_explain (per-band mean T / bottleneck).",
         _STACK_ABS_PROPS, ["polymer_ids", "thicknesses_mm"]),
    _fn("robustness_screen", "Whole-library fabrication-robustness screen: for EVERY library material, sweep "
         "the thickness grid and score each material by its worst-case score across +/- delta_frac thickness "
         "errors, keeping its most robust thickness. Answers 'which single sheet still meets spec if it comes "
         "out 5-20% off' -- the whole-library complement of robustness_scan (which picks the most forgiving "
         "thickness design for one chosen stack).",
         _ROBUST_SCREEN_PROPS, ["pass_bands_um"]),
    _fn("compare_stacks", "Side-by-side physics comparison of two stacks: both evaluated against the same "
         "spec, per-band mean T, delta (a - b) and winner (higher mean T wins a pass band, lower wins a stop "
         "band), plus scores, pass flags and total thicknesses. Answers 'stack A or stack B?' -- the "
         "head-to-head complement of compare_materials (single materials) and stack_explain (one stack's internals).",
         _COMPARE_STACKS_PROPS, ["stack_a_ids", "stack_a_thicknesses_mm", "stack_b_ids", "stack_b_thicknesses_mm"]),
    _fn("min_thickness_screen", "Thinnest designs that meet spec: per material (layers=1) or pair/triple "
         "(layers=2/3), the minimum total thickness on the swept grid that passes every band; each design "
         "keeps its thinnest passing thickness and designs rank by (passes, thinner total, higher score). "
         "Answers 'how thin can this spec get?' -- the thinnest-design complement of screen_single_polymers "
         "(best score) and robustness_screen (most fabrication-robust).",
         _MIN_THICK_SCREEN_PROPS, ["pass_bands_um"]),
    _fn("edge_steepness", "How cleanly does this material or stack cut? For every major transmission "
         "transition (transparent window <-> absorption band) it reports the edge wavelength, the 90-10% "
         "transition width and a sharp / moderate / gradual class, plus the steepest and shallowest edges. "
         "Answers 'how sharp is this cutoff?' -- the quality complement of absorption_scan / "
         "stack_absorption_scan (where the design cuts).",
         _EDGE_STEEPNESS_PROPS, ["polymer_ids", "thicknesses_mm"]),
    _fn("thickness_quantise", "Can this design be bought or cut from stock? Snaps each layer's thickness "
         "to the nearest manufacturable sheet step, re-evaluates the snapped design against the spec, and "
         "reports the per-layer snap deltas, the score the snap costs, and -- when the snapped design "
         "fails -- the cheapest single-step neighbour fixes. Answers 'what is the nearest stock design?' "
         "-- the manufacturability last mile after min_thickness_screen (thinnest on the grid) and "
         "stack_optimize (best nominal).",
         _QUANTISE_PROPS, ["polymer_ids", "thicknesses_mm"]),
    _fn("band_feasibility", "Which of my bands can a single sheet do at all? For every spec band it sweeps "
         "the whole calibrated library on the thickness grid and reports, per band, the best mean T any "
         "single material reaches (with its best thickness), how many materials meet the band on their own "
         "and the band's best margin; the hardest band (fewest meeting materials, then smallest margin) is "
         "flagged. Bands are judged independently, so 'achievable alone' per band does not imply the whole "
         "spec passes in one layer. Answers 'which band is the bottleneck?' -- the per-band complement of "
         "screen_single_polymers (whole-design ranking).",
         _BAND_FEAS_PROPS, []),
    _fn("layer_swap", "Is there a better sheet for this slot? With a stack's thicknesses held fixed, "
         "sweeps each slot's material over the whole library (the other layers stay put) and reports "
         "the current score, the top alternative materials with precomputed score deltas, per-band "
         "mean T and pass flags, and the single best swap across the stack. Answers 'which layer "
         "drags this stack down, and what would replace it?' -- the material sweep complement of "
         "stack_optimize (thickness sweep at fixed materials).",
         _LAYER_SWAP_PROPS, ["polymer_ids"]),
     _fn("match_spectrum", "Which library material does my measured spectrum look like? Shape-matches the "
          "query's absorbance against every other library spectrum over their wavelength overlap: Pearson "
          "correlation (invariant to thickness scaling and baseline offset, so an uploaded ATR spectrum can "
          "still match a calibrated transmission entry), coverage, and top-3 peak agreement within "
          "feature_tol_um. Answers 'what is this plastic?' -- the identification complement of find_polymers "
          "(name match); the query's own id is excluded.",
          _MATCH_PROPS, ["polymer_id"]),
     _fn("spectrum_qa", "Is this spectrum clean enough to trust? Deterministic quality metrics on any "
          "stored spectrum: sampling evenness, high-frequency noise (second-difference RMS), single-point "
          "spikes (deviation from a rolling median), flat plateaus (detector clipping), baseline, dynamic "
          "range and feature count -- a clean/caution verdict with advice, and match_spectrum_ready. The "
          "quality gate before match_spectrum (or any reading of an upload) relies on it.",
          _SPECTRUM_QA_PROPS, ["polymer_id"]),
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


def _client():
    from openai import OpenAI  # optional dependency
    return (OpenAI(base_url=os.environ.get("IRFF_BASE_URL", "http://localhost:1234/v1"),
                   api_key=os.environ.get("IRFF_API_KEY", "lm-studio")),
            os.environ.get("IRFF_MODEL", DEFAULT_MODEL))


def _loop(messages: list[dict], outputs: list[str], calls: list[dict], grounding: list[str],
          max_steps: int, repair: bool) -> tuple[str, list[str], str]:
    """Tool-calling loop with one repair pass for numbers not found in tool output."""
    client, model = _client()
    answer, repaired_from = "", []
    for step in range(max_steps + 1):
        resp = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SCHEMAS, temperature=0)
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            answer = msg.content or ""
            flagged = unsupported_numbers(answer, outputs + grounding)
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
    return answer, repaired_from, model


def _log(record: dict, log_dir: str | Path) -> dict:
    Path(log_dir).mkdir(exist_ok=True)
    with open(Path(log_dir) / "agent.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def run(user_prompt: str, max_steps: int = 10, log_dir: str | Path = "logs", repair: bool = True,
        ui_spec: dict | None = None) -> dict:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": _with_spec(user_prompt, ui_spec)}]
    outputs: list[str] = []
    calls: list[dict] = []
    answer, repaired_from, model = _loop(messages, outputs, calls, [user_prompt], max_steps, repair)
    flagged = unsupported_numbers(answer, outputs + [user_prompt])
    return _log({"ts": time.time(), "model": model, "prompt": user_prompt, "tool_calls": calls,
                 "answer": answer, "unsupported_numbers": flagged, "repaired_numbers": repaired_from}, log_dir)


# ------------------------------------------------------------------ spec report (form -> LLM)
# Small local models reason badly over raw JSON, so the engine pre-computes everything that needs
# arithmetic (pass/fail margins, the comparison table, trade-offs) and the LLM only explains it.
REPORT_PROMPT = """You are an optical-materials engineer writing a short filter-selection report for a user
who filled in a filter specification form. The screening engine has already been run. You are given a FACT
SHEET with every number you may use. The comparison table is inserted by the software; do not write one.

Hard rules:
- Every number you write must appear in the FACT SHEET. Never compute, round to new values, or estimate.
- Use material names exactly as in the FACT SHEET. Never invent materials, bands, data or additives.
- Only candidates marked MEETS SPEC meet the spec. If none do, say so plainly in the first sentence.
- Candidates marked RANKING ONLY have unknown thickness: never quote their T as real transmittance.
- Physics you may rely on: a thicker sheet absorbs more, so T falls in EVERY band at once. Thinner sheets
  never block better. Stacking two sheets multiplies their transmittances, so a stack blocks better than either
  sheet but also passes less.
- Do not suggest other detectors, coatings, pigments or materials that are not in the FACT SHEET.
- The VERDICT at the top of the FACT SHEET is final and is shown to the user above your text. Agree with it;
  never recommend a different option as the best one. Always name options by their code (S1, K1, ...) and
  full name, exactly as in the FACT SHEET, and only quote numbers listed under that same code.
- You know nothing about cost, availability, weathering, UV or chemical resistance beyond the FACT SHEET.
  If the user asks about those, say they must be checked on the supplier datasheet; do not guess.
- If the FACT SHEET reports a detector problem, lead the Verdict with it.

Write exactly these Markdown sections, concise, no preamble, no table, no Verdict section:
## Why
2-4 bullets explaining what limits the leaders, quoting the margins from the FACT SHEET.
## How to get closer to the spec
2-4 bullets. For the two most promising options, state what the user would have to accept, copied from its
'to use this option you would have to accept' line. Then use the TRADE-OFFS lines. Do not give generic advice.
## Your question
Only if the user asked something: answer it in 1-3 bullets from the FACT SHEET, or say what must be checked.
## Caveats
3-5 short bullets: the data basis of the best option (from the FACT SHEET), haze/scattering, temperature limits,
grade/additive variability, and measure a sample on a spectrometer before use."""


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def _band_facts(c: dict, spec: dict) -> tuple[list[str], dict]:
    """Per-band verdicts with margins, plus the loosest thresholds this candidate would satisfy."""
    lines, need = [], {"pass": None, "stop": None}
    for b in c["bands"]:
        rng = f"{b['low_um']}-{b['high_um']} um"
        if b.get("mean_T") is None:
            lines.append(f"{b['kind']} band {rng}: NO DATA ({b.get('note', '')})")
            continue
        T = b["mean_T"]
        if b["kind"] == "pass":
            req = spec["min_pass_T"]
            ok = T >= req
            lines.append(f"pass band {rng}: mean T {_pct(T)} vs required >= {_pct(req)} -> "
                         + ("OK" if ok else f"FAILS, short by {_pct(req - T)}"))
            need["pass"] = T if need["pass"] is None else min(need["pass"], T)
        else:
            req = spec["max_stop_T"]
            ok = T <= req
            lines.append(f"stop band {rng}: mean T {_pct(T)} vs allowed <= {_pct(req)} -> "
                         + ("OK" if ok else f"FAILS, leaks {_pct(T - req)} too much"))
            need["stop"] = T if need["stop"] is None else max(need["stop"], T)
        if b.get("note", "").startswith("PARTIAL"):
            lines[-1] += " (PARTIAL data coverage)"
    return lines, need


def _label(c: dict) -> str:
    names = " + ".join(c["names"])
    th = " + ".join(f"{t:g}" for t in c["thicknesses_mm"])
    return f"{names} at {th} mm"


def build_fact_sheet(spec: dict, sensor_check: dict | None, single: dict, stacks: dict) -> tuple[str, str, str]:
    """Returns (fact sheet for the LLM, Markdown comparison table, verdict sentence) - all deterministic."""
    out = []
    if sensor_check and not sensor_check.get("all_compatible", True):
        bad = [b for b in sensor_check["bands"] if not b["compatible"]]
        out.append("DETECTOR PROBLEM: " + "; ".join(
            f"band {b['band_um'][0]}-{b['band_um'][1]} um is only {b['fraction_in_sensor_range']:.0%} inside the "
            f"detector range; detectors that cover it: {', '.join(b['alternative_sensors']) or 'none'}" for b in bad))
    rows = ["| # | Option | Thickness (mm) | Pass-band mean T | Stop-band mean T | Meets spec? | Data |",
            "|---|---|---|---|---|---|---|"]
    best_pass = best_stop = None
    for title, res, prefix in (("SINGLE SHEETS", single, "S"), ("TWO-SHEET STACKS", stacks, "K")):
        out.append(f"\n{title} (ranked by the engine, best first):")
        for i, c in enumerate((res.get("candidates") or res.get("stacks") or [])[:3], 1):
            facts, need = _band_facts(c, spec)
            proxy = c["confidence"] != "calibrated_transmission"
            status = "MEETS SPEC" if c["passed_all"] else "does not meet spec"
            out.append(f"{prefix}{i}. {_label(c)}: {status}" + (" [RANKING ONLY, thickness unknown]" if proxy else ""))
            out += [f"   - {f}" for f in facts]
            if not c["passed_all"] and not proxy:
                parts = []
                if need["pass"] is not None:
                    parts.append(f"pass >= {_pct(need['pass'])}")
                if need["stop"] is not None:
                    parts.append(f"stop <= {_pct(need['stop'])}")
                out.append(f"   - to use this option you would have to accept: {' and '.join(parts)}")
            out.append(f"   - data basis: {c.get('data_basis', '')}")
            pass_T = [b["mean_T"] for b in c["bands"] if b["kind"] == "pass" and b.get("mean_T") is not None]
            stop_T = [b["mean_T"] for b in c["bands"] if b["kind"] == "stop" and b.get("mean_T") is not None]
            if pass_T and not proxy and (best_pass is None or min(pass_T) > best_pass[1]):
                best_pass = (_label(c), min(pass_T))
            if stop_T and not proxy and (best_stop is None or max(stop_T) < best_stop[1]):
                best_stop = (_label(c), max(stop_T))
            rows.append(f"| {prefix}{i} | {' + '.join(c['names'])} | {' + '.join(f'{t:g}' for t in c['thicknesses_mm'])} | "
                        f"{', '.join(_pct(t) for t in pass_T) or '-'} | {', '.join(_pct(t) for t in stop_T) or '-'} | "
                        f"{'yes' if c['passed_all'] else 'no'} | {'ranking only' if proxy else 'calibrated'} |")
    shown = [(f"{p}{i}", c) for p, res in (("S", single), ("K", stacks))
             for i, c in enumerate((res.get("candidates") or res.get("stacks") or [])[:3], 1)]
    pool = [x for x in shown if x[1]["confidence"] == "calibrated_transmission"] or shown
    verdict = "No candidates had data for these bands."
    if pool:
        code, best = max(pool, key=lambda x: (x[1]["passed_all"], x[1]["score"]))
        bands = "; ".join(f"{b['kind']} band mean T {_pct(b.get('mean_T'))}" for b in best["bands"])
        if best["passed_all"]:
            verdict = f"**Meets the spec:** {code} {_label(best)} ({bands})."
        else:
            verdict = (f"**No single sheet or two-sheet stack meets the spec.** Closest overall (highest engine "
                       f"score, balancing all bands): {code} {_label(best)} ({bands}).")
    if out and out[0].startswith("DETECTOR PROBLEM"):
        verdict = f"**{out[0]}**\n\n{verdict}"
    out.insert(0, f"VERDICT: {verdict}\n")
    out.append("\nTRADE-OFFS among the options above:")
    if best_pass:
        out.append(f"- highest pass-band T: {best_pass[0]} ({_pct(best_pass[1])})")
    if best_stop:
        out.append(f"- strongest stop-band blocking: {best_stop[0]} ({_pct(best_stop[1])})")
    out.append(f"- thicknesses the engine tried (mm): {single.get('thicknesses_tested_mm')}; each option above is "
                "at its best thickness (searched over that range, then refined locally)")
    out.append(f"- anything meets the spec: {'YES' if single.get('any_passed') or stacks.get('any_passed') else 'NO'}")
    return "\n".join(out), "\n".join(rows), verdict


def _describe_spec(spec: dict, sensor_names: dict[str, str]) -> str:
    lines = ["Filter specification from the form:"]
    for kind, key in (("Pass (must transmit)", "pass_bands_um"), ("Stop (must block)", "stop_bands_um")):
        bands = spec.get(key) or []
        lines.append(f"- {kind}: " + (", ".join(f"{lo}-{hi} um" for lo, hi in bands) if bands else "none"))
    lines.append(f"- Pass-band mean T must be >= {_pct(spec.get('min_pass_T'))}; "
                 f"stop-band mean T must be <= {_pct(spec.get('max_stop_T'))}")
    sensor = spec.get("sensor")
    lines.append(f"- Detector: {sensor_names.get(sensor, sensor) if sensor else 'not specified'}")
    src = spec.get("light_source")
    lines.append(f"- Light source: {SOURCES[src].label if src in SOURCES else 'not specified'}")
    if (sensor or src) and spec.get("spectral_weighting", True) is not False:
        lines.append("- Band means are weighted by detector response (and the light source in pass bands), "
                     "i.e. they are the fraction of usable signal the detector receives.")
    return "\n".join(lines)


def _assemble(verdict: str, table: str, answer: str) -> str:
    """Deterministic verdict + table first, then the LLM's explanation (minus any Verdict/table it wrote)."""
    answer = re.sub(r"(?ms)^##\s*(Verdict|Best options)\b.*?(?=^##\s|\Z)", "", answer).strip()
    answer = re.sub(r"(?ims)^##\s*Your question\s*\n\s*(-\s*)?(none|n/a|no question)[^\n]*\n*(?=^##|\Z)", "",
                    answer).strip()
    return f"## Verdict\n{verdict}\n\n## Best options\n{table}\n\n{answer}"


def analyse_spec(spec: dict, question: str = "", max_steps: int = 4, log_dir: str | Path = "logs",
                 repair: bool = True, top_k: int = 5) -> dict:
    """Form spec -> deterministic screening + fact sheet -> LLM writes the explanation around a fixed table."""
    args = {k: spec.get(k) for k in ("pass_bands_um", "stop_bands_um", "min_pass_T", "max_stop_T", "sensor",
                                     "thicknesses_mm", "light_source", "spectral_weighting")}
    args["spectral_weighting"] = args["spectral_weighting"] is not False
    if not (args["pass_bands_um"] or args["stop_bands_um"]):
        raise ValueError("The spec needs at least one pass or stop band.")
    args["min_pass_T"] = 0.7 if args["min_pass_T"] is None else args["min_pass_T"]
    args["max_stop_T"] = 0.01 if args["max_stop_T"] is None else args["max_stop_T"]
    layers = int(spec.get("layers") or (3 if spec.get("mode") == "stack3" else 2))
    sensor_check = None
    if args["sensor"]:
        bands = (args["pass_bands_um"] or []) + (args["stop_bands_um"] or [])
        sensor_check = tools.check_sensor(args["sensor"], bands)
    single = tools.screen_single_polymers(**args, top_k=top_k)
    stacks = tools.evaluate_stacked_filters(**args, top_k=top_k, layers=layers)
    facts, table, verdict = build_fact_sheet(args, sensor_check, single, stacks)

    user = _describe_spec(args, {k: f"{v.label} ({v.low_um}-{v.high_um} um)" for k, v in SENSORS.items()})
    if question.strip():
        user += f"\n\nThe user also asks: {question.strip()}\nAnswer it inside the sections, using only the FACT SHEET."
    user += f"\n\nFACT SHEET\n{facts}\n\nWrite the report."
    messages: list[dict] = [{"role": "system", "content": REPORT_PROMPT}, {"role": "user", "content": user}]
    outputs: list[str] = [json.dumps(single), json.dumps(stacks), facts]
    calls: list[dict] = [{"tool": "screen_single_polymers", "args": json.dumps(args), "precomputed": True},
                         {"tool": "evaluate_stacked_filters", "args": json.dumps(args), "precomputed": True}]
    answer, repaired_from, model = _loop(messages, outputs, calls, [user], max_steps, repair)
    flagged = unsupported_numbers(answer, outputs + [user])
    return _log({"ts": time.time(), "model": model, "prompt": user, "spec": args, "tool_calls": calls,
                 "answer": _assemble(verdict, table, answer), "unsupported_numbers": flagged,
                 "repaired_numbers": repaired_from, "single": single, "stacks": stacks}, log_dir)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    r = run(" ".join(sys.argv[1:]) or "Pass 0.85-0.95 um, block visible 0.4-0.7 um, full-spectrum CMOS camera")
    print(r["answer"])
    if r["unsupported_numbers"]:
        print("\n[warning] numbers not found in tool output:", r["unsupported_numbers"])
