"""MCP server (stdio). Load in LM Studio, Claude Desktop or Claude Code.

LM Studio: Program → Install → Edit mcp.json, then add:
  "ir-filter": {"command": "<venv>/Scripts/irff-mcp.exe", "env": {"IRFF_LIBRARY": "<path or omit for demo>"}}
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .. import tools

INSTRUCTIONS = """IR filter screening: polymer resins, inorganic window crystals/glasses and bulk semiconductors. All numbers must come from these tools.
Workflow: (get_current_filter_spec if the user means the UI form) or parse_filter_request -> (ask user if open_questions matter) -> screen_single_polymers
-> if none pass, evaluate_stacked_filters -> compare_materials on the top picks to explain why they win -> thickness_scan on a chosen material to pick its
thickness -> stack_explain to explain a specific stack layer by layer (each layer's contribution and the bottleneck per band) -> compare_stacks to put two candidate stacks head-to-head (per-band mean T, delta and winner, scores, total thicknesses) -> min_thickness_screen for the thinnest design that meets spec (thinnest passing thickness first, per material or pair/triple) -> stack_scan to sweep a stack's thickness grid and pick the best combination
-> thickness_robustness to check how tolerant the chosen stack is to thickness error (which layer is fragile) -> robustness_scan to pick the thickness design that tolerates error best (most forgiving, not just best nominal) -> robustness_screen to screen the whole library for the single material that tolerates thickness error best -> stack_optimize to actively maximise the score for the chosen stack (coordinate ascent, with the optimisation trace) -> absorption_scan to map where that material
transmits vs absorbs -> stack_absorption_scan to map where the STACK transmits vs absorbs (transparent windows / absorption bands) -> edge_steepness to measure how cleanly the design cuts (edge wavelengths, 90-10% widths, sharp / moderate / gradual classes) -> thickness_quantise to snap a design's thicknesses to manufacturable sheet stock (per-layer deltas, score cost, single-step recovery options) -> band_feasibility to find which spec band is hardest for a single sheet (per-band best material, meeting count, hardest-band flag) -> layer_swap to check whether a better sheet exists for any slot of the chosen stack (per-slot library sweep, score deltas, pass/fail flips) -> inspect_polymer_spectrum for details. When the user asks what an uploaded or measured spectrum IS (identification), match_spectrum shape-matches it against the whole library (Pearson correlation over the overlap plus top-3 peak agreement, invariant to thickness and baseline offset); spectrum_qa quality-checks any spectrum first (noise, spikes, clipping, sampling -- clean/caution verdict).
Only use the bands the user asked for. Never invent polymer_ids; use find_polymers. Describe data sources with each candidate's data_basis.
The library also holds inorganic window crystals and bulk semiconductors (tagged inorganic_window / bulk_semiconductor, not neat_polymer): recommend them when the polymers are poor or all fail; semiconductors are opaque below the band edge.
Always state each result's confidence tier; 'relative_proxy' values are rankings, not real %T."""

mcp = MCPServer("ir-filter", instructions=INSTRUCTIONS)


@mcp.tool()
def get_current_filter_spec() -> dict:
    """Read the filter spec (bands in um, detector, thresholds, thicknesses) the user set in the web UI.
    Call this when the user mentions 'the spec', 'my filter specs' or 'the form' without giving bands."""
    return tools.get_current_filter_spec()


@mcp.tool()
def parse_filter_request(text: str) -> dict:
    """Extract bands (converted to µm), detector type and open questions from the user's request."""
    return tools.parse_filter_request(text)


@mcp.tool()
def check_sensor(sensor: str, bands_um: list[list[float]]) -> dict:
    """Check whether [low, high] µm bands fall inside a detector's spectral response."""
    return tools.check_sensor(sensor, bands_um)


@mcp.tool()
def screen_single_polymers(pass_bands_um: list[list[float]], stop_bands_um: list[list[float]] | None = None,
        min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
        thicknesses_mm: list[float] | None = None, top_k: int = 5, light_source: str | None = None,
        spectral_weighting: bool = True) -> dict:
    """Rank single polymer sheets (best thickness each) against pass/stop bands. Bands are [[low_um, high_um], ...] in microns; T values are 0-1. light_source (optional): sun, halogen, led_850, led_940, sled_1550, hot_773k, body_310k. With a sensor/light_source, band means are weighted by detector response x source (spectral_weighting=False for flat averages)."""
    return tools.screen_single_polymers(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                        thicknesses_mm, top_k, light_source, spectral_weighting)


@mcp.tool()
def evaluate_stacked_filters(pass_bands_um: list[list[float]], stop_bands_um: list[list[float]] | None = None,
        min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
        thicknesses_mm: list[float] | None = None, top_k: int = 5, light_source: str | None = None,
        spectral_weighting: bool = True, layers: int = 2) -> dict:
    """Rank two- or three-sheet stacks when no single polymer meets the spec. Bands are [[low_um, high_um], ...] in microns; T values are 0-1. light_source as for screen_single_polymers. layers=3 searches triples (slower; use when two sheets cannot block enough)."""
    return tools.evaluate_stacked_filters(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                          thicknesses_mm, top_k, light_source, spectral_weighting, layers)


@mcp.tool()
def find_polymers(query: str = "") -> dict:
    """Find library materials by name (e.g. 'polypropylene', 'PMMA', 'kapton'); returns exact polymer_ids."""
    return tools.find_polymers(query)


@mcp.tool()
def inspect_polymer_spectrum(polymer_id: str, thickness_mm: float = 1.0) -> dict:
    """Metadata, caveats, absorption features and a coarse T curve for one polymer."""
    return tools.inspect_polymer_spectrum(polymer_id, thickness_mm)


@mcp.tool()
def compare_materials(polymer_ids: list[str], thickness_mm: float = 1.0,
        pass_bands_um: list[list[float]] | None = None, stop_bands_um: list[list[float]] | None = None,
        min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
        light_source: str | None = None, spectral_weighting: bool = True) -> dict:
    """Side-by-side physics comparison of specific materials at one fixed thickness. Explains WHY a material
    wins: per-band mean T, margin to the requirement, the Fresnel reflection floor (1-R)^2 (the most any sheet
    of it transmits, even at 0 mm) and the absorption headroom below it. Give at least one band
    (pass or stop) and exact ids from find_polymers or a screening result."""
    return tools.compare_materials(polymer_ids, thickness_mm, pass_bands_um, stop_bands_um, min_pass_T,
                                   max_stop_T, sensor, light_source, spectral_weighting)


@mcp.tool()
def thickness_scan(polymer_id: str, pass_bands_um: list[list[float]] | None = None,
        stop_bands_um: list[list[float]] | None = None, min_pass_T: float = 0.7, max_stop_T: float = 0.01,
        sensor: str | None = None, thicknesses_mm: list[float] | None = None,
        light_source: str | None = None, spectral_weighting: bool = True) -> dict:
    """Sweep a thickness range for ONE material and report, at each thickness, the per-band mean T,
    meets-spec, score and the headroom below the reflection floor (1-R)^2. Answers "which thickness works"
    for a chosen material: ~0 headroom = reflection-limited (a thicker sheet cannot help), larger =
    absorption-limited (thinner passes more, thicker blocks more). Give an exact id from find_polymers and
    at least one band (pass or stop); thicknesses_mm defaults to a 0.05-3 mm sweep."""
    return tools.thickness_scan(polymer_id, pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                thicknesses_mm, light_source, spectral_weighting)


@mcp.tool()
def absorption_scan(polymer_id: str, thickness_mm: float = 1.0, t_threshold: float = 0.5,
                    n_features: int = 5) -> dict:
    """Coarse map of where ONE material transmits and where it absorbs, at one thickness. Returns contiguous
    transparent windows (T >= t_threshold) and absorption bands (T < t_threshold), each with range, centre and
    mean T, plus the reflection floor (1-R)^2 -- the ceiling any sheet of it reaches. Answers "where can I use
    this material as a window" and "what does it absorb". Give an exact id from find_polymers."""
    return tools.absorption_scan(polymer_id, thickness_mm, t_threshold, n_features)


@mcp.tool()
def stack_explain(polymer_ids: list[str], thicknesses_mm: list[float],
        pass_bands_um: list[list[float]] | None = None, stop_bands_um: list[list[float]] | None = None,
        min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
        light_source: str | None = None, spectral_weighting: bool = True) -> dict:
    """Explain a SPECIFIC stack layer by layer. Returns each layer's single-sheet per-band mean T, its reflection
    floor (1-R)^2 and headroom below it, the stack result (per-band mean T, score, pass/fail) and the bottleneck
    per band -- the layer whose deficit against that band's requirement is largest, i.e. the layer dragging the
    stack down. Give exact ids (from find_polymers or a screening result), one thickness per layer in the same
    order, and at least one band (pass or stop). Answers "why does THIS stack pass or fail"."""
    return tools.stack_explain(polymer_ids, thicknesses_mm, pass_bands_um, stop_bands_um, min_pass_T,
                               max_stop_T, sensor, light_source, spectral_weighting)


@mcp.tool()
def stack_scan(polymer_ids: list[str], pass_bands_um: list[list[float]] | None = None,
        stop_bands_um: list[list[float]] | None = None, min_pass_T: float = 0.7, max_stop_T: float = 0.01,
        sensor: str | None = None, light_source: str | None = None, spectral_weighting: bool = True,
        thickness_grid_mm: list[float] | None = None, top_k: int = 5) -> dict:
    """Sweep thickness combinations for a CHOSEN stack: every layer is swept over the grid, all combinations
    are stacked and evaluated, and the top candidates are returned ranked by score with per-band mean T and
    pass flags. Give exact ids (from find_polymers or a screening result), an optional thickness grid, and at
    least one band (pass or stop). Answers "which thicknesses should this stack be"."""
    return tools.stack_scan(polymer_ids, pass_bands_um, stop_bands_um, min_pass_T, max_stop_T,
                            sensor, light_source, spectral_weighting, thickness_grid_mm, top_k)


@mcp.tool()
def thickness_robustness(polymer_ids: list[str], thicknesses_mm: list[float],
        pass_bands_um: list[list[float]] | None = None, stop_bands_um: list[list[float]] | None = None,
        min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
        light_source: str | None = None, spectral_weighting: bool = True,
        delta_fracs: list[float] | None = None) -> dict:
    """Sweep relative thickness errors (+/- delta_frac) for every layer of a chosen stack and re-evaluate:
    reports per-error score, pass flags and worst per-band mean T, and ranks layers by how much score they
    lose at the worst error. Give exact ids (from find_polymers or a screening result), one thickness per
    layer in the same order, and at least one band (pass or stop). Answers "how tolerant is this design to
    thickness error" -- which layer is fragile and how much slack it has."""
    return tools.thickness_robustness(polymer_ids, thicknesses_mm, pass_bands_um, stop_bands_um,
                                      min_pass_T, max_stop_T, sensor, light_source, spectral_weighting,
                                      delta_fracs)


@mcp.tool()
def robustness_scan(polymer_ids: list[str], pass_bands_um: list[list[float]] | None = None,
        stop_bands_um: list[list[float]] | None = None, min_pass_T: float = 0.7, max_stop_T: float = 0.01,
        sensor: str | None = None, light_source: str | None = None, spectral_weighting: bool = True,
        thickness_grid_mm: list[float] | None = None, delta_fracs: list[float] | None = None,
        top_k: int = 5) -> dict:
    """Sweep the whole thickness grid for a chosen stack AND, for every combination, the +/- delta_frac
    errors on every layer, scoring each design by its WORST-case score across all perturbations. Give exact
    ids (from find_polymers or a screening result), an optional thickness grid, optional delta_fracs, and at
    least one band (pass or stop). Returns the top designs ranked by (robust_pass, robust score, nominal
    score) with the worst-case per-band mean T. Answers "which thicknesses should this stack be to survive
    fabrication slip" -- the most forgiving design, not just the best nominal one."""
    return tools.robustness_scan(polymer_ids, pass_bands_um, stop_bands_um, min_pass_T, max_stop_T,
                                 sensor, light_source, spectral_weighting, thickness_grid_mm,
                                 delta_fracs, top_k)


@mcp.tool()
def stack_optimize(polymer_ids: list[str], pass_bands_um: list[list[float]] | None = None,
        stop_bands_um: list[list[float]] | None = None, min_pass_T: float = 0.7, max_stop_T: float = 0.01,
        sensor: str | None = None, light_source: str | None = None, spectral_weighting: bool = True,
        thickness_grid_mm: list[float] | None = None, start_thicknesses_mm: list[float] | None = None,
        max_passes: int = 8, top_k: int = 5) -> dict:
    """Actively optimise a stack's thicknesses (coordinate ascent over the grid) to maximise the score:
    each pass sweeps one layer's thickness, keeps the grid point that improves the stack score, and
    repeats until no layer improves. Give exact ids (from find_polymers or a screening result), an
    optional thickness grid, an optional starting thickness per layer, and at least one band (pass or
    stop). Returns the optimised per-layer thickness, the final score and per-band results, plus the
    optimisation trace (which layer moved, to what thickness, to what score). Answers "what is the best
    thickness for THIS stack" -- the active maximiser, not a grid sample."""
    return tools.stack_optimize(polymer_ids, pass_bands_um, stop_bands_um, min_pass_T, max_stop_T,
                                sensor, light_source, spectral_weighting, thickness_grid_mm,
                                start_thicknesses_mm, max_passes, top_k)


@mcp.tool()
def stack_absorption_scan(polymer_ids: list[str], thicknesses_mm: list[float],
                          t_threshold: float = 0.5, n_features: int = 5) -> dict:
    """Coarse map of where a STACK transmits and absorbs, at the given layer thicknesses: contiguous
    transparent windows (T >= threshold) and absorption bands (T < threshold), each with range, centre,
    mean and min T, plus the widest usable window. Give exact ids (from find_polymers or a screening
    result), one thickness per layer, and optional t_threshold / n_features. Answers "where does this
    stack act as a filter -- where does it pass and where does it block" -- the stack-level complement
    of absorption_scan (one material) and stack_explain (per-band mean T / bottleneck)."""
    return tools.stack_absorption_scan(polymer_ids, thicknesses_mm, t_threshold, n_features)


@mcp.tool()
def robustness_screen(pass_bands_um: list[list[float]], stop_bands_um: list[list[float]] | None = None,
                      min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
                      light_source: str | None = None, spectral_weighting: bool = True,
                      thickness_grid_mm: list[float] | None = None, delta_fracs: list[float] | None = None,
                      top_k: int = 5) -> dict:
    """Whole-library fabrication-robustness screen: for EVERY library material, sweep the thickness
    grid and score each material by its worst-case score across +/- delta_frac thickness errors,
    keeping its most robust thickness. Give the bands (plus optional sensor / light source /
    thresholds / grid / errors) and it returns the most forgiving single sheets -- 'which sheet still
    meets spec if it comes out 5-20% off' -- the whole-library complement of robustness_scan."""
    return tools.robustness_screen(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                   light_source, spectral_weighting, thickness_grid_mm, delta_fracs, top_k)


@mcp.tool()
def compare_stacks(stack_a_ids: list[str], stack_a_thicknesses_mm: list[float],
                   stack_b_ids: list[str], stack_b_thicknesses_mm: list[float],
                   pass_bands_um: list[list[float]] | None = None,
                   stop_bands_um: list[list[float]] | None = None,
                   min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                   sensor: str | None = None, light_source: str | None = None,
                   spectral_weighting: bool = True) -> dict:
    """Side-by-side physics comparison of two stacks: both evaluated against the same spec, per-band
    mean T, delta (a - b) and winner (higher mean T wins a pass band, lower wins a stop band), plus
    scores, pass flags and total thicknesses. Give both stacks' layer ids and thicknesses (from
    find_polymers or a screening result) plus the bands; it says which stack fits the spec better,
    band by band -- the head-to-head complement of compare_materials and stack_explain."""
    return tools.compare_stacks(stack_a_ids, stack_a_thicknesses_mm, stack_b_ids, stack_b_thicknesses_mm,
                                pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                light_source, spectral_weighting)


@mcp.tool()
def min_thickness_screen(pass_bands_um: list[list[float]] | None = None,
                         stop_bands_um: list[list[float]] | None = None,
                         min_pass_T: float = 0.7, max_stop_T: float = 0.01,
                         sensor: str | None = None, light_source: str | None = None,
                         spectral_weighting: bool = True,
                         thickness_grid_mm: list[float] | None = None,
                         layers: int = 1, top_k: int = 5) -> dict:
    """Thinnest designs that meet spec: per material (layers=1) or pair/triple (layers=2/3), the
    minimum total thickness on the swept grid that passes every band; each design keeps its
    thinnest passing thickness and designs rank by (passes, thinner total, higher score)."""
    return tools.min_thickness_screen(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                      light_source, spectral_weighting, thickness_grid_mm, layers, top_k)


@mcp.tool()
def edge_steepness(polymer_ids: list[str], thicknesses_mm: list[float],
                   t_threshold: float | None = None, min_contrast: float = 0.25) -> dict:
    """How cleanly does this material or stack cut? For every major transmission transition
    (transparent window <-> absorption band) the edge wavelength, the 90-10% transition width
    and a sharp / moderate / gradual class, plus the steepest and shallowest edges."""
    return tools.edge_steepness(polymer_ids, thicknesses_mm, t_threshold, min_contrast)


@mcp.tool()
def thickness_quantise(polymer_ids: list[str], thicknesses_mm: list[float],
                       steps_mm: list[float] | None = None, pass_bands_um: list[list[float]] | None = None,
                       stop_bands_um: list[list[float]] | None = None, min_pass_T: float = 0.7,
                       max_stop_T: float = 0.01, sensor: str | None = None,
                       light_source: str | None = None, spectral_weighting: bool = True,
                       top_k: int = 3) -> dict:
    """Snap each layer's thickness to the nearest manufacturable sheet step, re-evaluate the snapped
    design against the spec, and report the per-layer snap deltas, the score cost and single-step
    recovery options."""
    return tools.thickness_quantise(polymer_ids, thicknesses_mm, steps_mm, pass_bands_um, stop_bands_um,
                                    min_pass_T, max_stop_T, sensor, light_source, spectral_weighting, top_k)


@mcp.tool()
def band_feasibility(pass_bands_um: list[list[float]] | None = None,
                     stop_bands_um: list[list[float]] | None = None, min_pass_T: float = 0.7,
                     max_stop_T: float = 0.01, sensor: str | None = None,
                     thicknesses_mm: list[float] | None = None, light_source: str | None = None,
                     spectral_weighting: bool = True, top_k: int = 3) -> dict:
    """Per spec band, the best mean T any single calibrated material reaches (with its best
    thickness), how many materials meet the band alone and the band's best margin; the
    hardest band (fewest meeting materials, then smallest margin) is flagged."""
    return tools.band_feasibility(pass_bands_um, stop_bands_um, min_pass_T, max_stop_T, sensor,
                                  thicknesses_mm, light_source, spectral_weighting, top_k)


@mcp.tool()
def layer_swap(polymer_ids: list[str], thicknesses_mm: list[float] | None = None,
               pass_bands_um: list[list[float]] | None = None, stop_bands_um: list[list[float]] | None = None,
               min_pass_T: float = 0.7, max_stop_T: float = 0.01, sensor: str | None = None,
               light_source: str | None = None, spectral_weighting: bool = True, top_k: int = 2) -> dict:
    """Is there a better sheet for this slot? With the thicknesses held fixed, sweeps each slot's
    material over the whole library (the other layers stay put) and reports the current score, the
    top alternatives with precomputed score deltas and per-band mean T, and the best swap across
    the stack."""
    return tools.layer_swap(polymer_ids, thicknesses_mm, pass_bands_um, stop_bands_um, min_pass_T,
                            max_stop_T, sensor, light_source, spectral_weighting, top_k)


@mcp.tool()
def match_spectrum(polymer_id: str, top_k: int = 5, min_coverage: float = 0.6,
                   feature_tol_um: float = 0.1) -> dict:
    """Which library material does my measured spectrum look like? Shape-matches the query's
    absorbance against every other library spectrum over their wavelength overlap: Pearson
    correlation (invariant to thickness and baseline offset), coverage, and top-3 peak
    agreement. The identification complement of find_polymers (name match)."""
    return tools.match_spectrum(polymer_id, top_k, min_coverage, feature_tol_um)


@mcp.tool()
def spectrum_qa(polymer_id: str) -> dict:
    """Is this spectrum clean enough to trust? Deterministic quality metrics on any stored
    spectrum: sampling evenness, noise, spikes, clipped plateaus, flatness -- a clean/caution
    verdict with advice and match_spectrum_ready. The quality gate before identification."""
    return tools.spectrum_qa(polymer_id)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
