# IR-Polymer Filter Finder

Deterministic polymer IR filter screening (`ir_filter.engine`, no LLM calls), exposed as one set of
tools (`ir_filter.tools`) through three front ends:

| Front end | Use | Run |
|---|---|---|
| **Web UI** | ask in plain English, fill in a spec, compare curves | `irff-ui` → opens http://127.0.0.1:8000 |
| MCP server | LM Studio chat, Claude Desktop/Code | `irff-mcp` |
| REST API | scripts, other apps | `uvicorn ir_filter.server_api:app --port 8000` → `/docs` |
| Agent loop | any OpenAI-compatible LLM (LM Studio, vLLM, OpenAI…) | `python -m ir_filter.agent "your request"` |

## Web UI
`.venv\Scripts\irff-ui` starts the server and opens the browser. One page with:
- **Ask in plain English** – runs the agent (LM Studio by default); its last search is loaded into the form and re-run.
- **Filter specification** – pass/stop bands in nm, µm or cm⁻¹, thresholds, detector, thickness range,
  single sheets or two-sheet stacks. Runs the engine directly, so it works with no LLM loaded.
- **Results** – per-band mean T, best thickness, verdict, data-basis tags (hover for detail); partial
  coverage is marked and ranked lower.
- **Transmission chart** – up to 3 curves on a log wavelength axis with pass/stop bands and the detector
  range; hover for values. Gaps mean no data, never zero.
- **Ask LLM** (under the spec form) - fill in the form, optionally add notes or a question, and press Ask LLM.
  The engine screens the spec first (single sheets + two-sheet stacks) and computes a fact sheet: per-option
  pass/fail margins, the comparison table, trade-offs and the verdict. The LLM only writes the explanation from
  those facts (`agent.analyse_spec`, `POST /api/ask_spec`), so a 9B local model gives an exact, consistent report.
- **Material browser** – plot any library polymer at any thickness.

## Setup
```powershell
python -m venv .venv; .venv\Scripts\pip install -e ".[all]"; .venv\Scripts\pytest -q
```

## Real polymer library
```powershell
.venv\Scripts\python scripts\fetch_refractiveindex.py   # ~1 MB of CC0 n,k data
.venv\Scripts\python scripts\build_library.py
```
19 spectra from the [refractiveindex.info database](https://github.com/polyanskiy/refractiveindex.info-database)
(CC0): PMMA (4), PC, PS (2), PET, PVC, PEI, PDMS (5), PE, Kapton polyimide (0.02-20 um; 0.43-0.48 um interpolated),
and two EVA encapsulants (EVASKY S87 UV-transmitting, S88 UV-blocking; 0.25-2.5 um). Transmission is computed from the measured
extinction coefficient k (alpha = 4*pi*k/lambda), so it is calibrated at **any** thickness, not just a
reference one. Most sets cover 0.4-20 um (Zhang et al., Appl. Opt. 59, 2337 (2020); JQSRT 252, 107063 (2020)).

Checked against datasheets at 3 mm in the visible: PMMA 91.6 % (~92 %), PC 88.4 % (~88-89 %), PS 86.8 %.

Checked: 50 um Kapton 53 % at 500 nm and 83 % in the NIR (amber film); EVA S88 blocks UV, S87 passes it.

### Ranking-only open FTIR data (optional, 39 more entries -> 58 total)
```powershell
.venv\Scripts\python -I scripts\fetch_ftir_datasets.py --only ftir_plastics penso   # ~266 MB
.venv\Scripts\python scripts\build_library.py
```
- **FTIR-Plastics** (Zenodo 10.5281/zenodo.10736650, CC-BY 4.0): consumer PET, HDPE, LDPE, PP, PS, PVC,
  2.5-25 um; robust median of up to 500 replicates per polymer. IDs `PP-FTIRPLASTICS` etc.
- **Penso FTIR_Spectra** (Zenodo 10.5281/zenodo.19355069, CC-BY 4.0): 21 PET/HDPE/PP consumer items,
  1.05-2.58 um NIR, with colour/opacity/product metadata. IDs `PP-PENSO-1` etc.

Sample thickness is unknown, so these are `relative_proxy`: they can rank candidates but never pass a
numeric spec. Use `find_polymers("polypropylene")` to look IDs up.

- **Kozloski, Cowger & Arienzo uFTIR** (Dryad 10.5061/dryad.f1vhhmh59, CC0): 12 synthetic polymers measured
  as microscope particles/fibres, 2.5-14.8 um. IDs `PP-KOZLOSKI` etc. Dryad blocks scripted downloads, so save
  `Test_spectra_library.zip` from the dataset page in a browser into `data/raw/kozloski_dryad/` and unzip it to
  `extracted/`. Natural materials are left out, and so are the PC and PTFE folders: in the published zip they
  are copies of the nylon-fragment and polystyrene files.

Not included: formula-only datasets (n without k), far-IR (>25 um) and thin-film resist data; Open Specy,
FLOPP/FLOPP-e, siMPle, PLoPP/BLoP and MIQALab (ATR or derivative-processed microplastic ID libraries,
mixed or unstated licences); NIST/SDBS/SpectraBase (terms forbid bulk download); PubChem (no IR spectra).

Limits: neat resins only (no pigments, UV stabilisers or fillers); Zhang IR data above 2 um is sampled at
~0.04 um, so narrow C-H peaks are smoothed; PE data stops at 12.26 um.

The tools load `data/processed/library` automatically. `IRFF_LIBRARY=<dir>` picks another store and
`IRFF_LIBRARY=demo` forces the synthetic test library. Other formats: `ingest.jcamp.read_jcamp`,
`ingest.csv_reader.read_csv`, `ingest.nk.read_refractiveindex`.

## LM Studio
- **MCP:** add to LM Studio's `mcp.json`:
  `"ir-filter": {"command": "C:/path/to/.venv/Scripts/irff-mcp.exe"}`
- **Agent / API:** load `qwen/qwen3.5-9b` and start LM Studio's server (port 1234); these are the
  defaults, so no env vars are needed. Override with `IRFF_MODEL`, or for a hosted API set
  `IRFF_BASE_URL`, `IRFF_API_KEY`, `IRFF_MODEL`.
- Tool arguments are deliberately flat (`pass_bands_um=[[0.85, 0.95]]`, ...): LM Studio rejects
  JSON schemas with `$ref`/`$defs`, and 9B-class models fill flat arguments reliably.
- **Shared filter spec:** while `irff-ui` is open, every change to the Filter specification form is saved to
  `logs/current_spec.json`. Any LLM client (LM Studio chat via MCP, the Ask box, the API) can read it with the
  `get_current_filter_spec` tool, so "search my filter specs" works without retyping the bands. The Ask box
  also sends the form with each question. Restart the MCP server in LM Studio after updating to see the tool.

## Physics model (engine/optics.py)
- Measured T includes two-surface Fresnel loss (n≈1.5 → ~8%); it is removed before Beer–Lambert
  thickness scaling and reapplied after.
- Absorbance ≥ 2.5 is treated as saturated: a safe bound for thicker sheets, `unknown` for thinner.
- ATR/uncalibrated spectra give `relative_proxy` results (ranking only, score halved).
- Spectra keep their native axis; bands are resampled on demand.

## Guardrail
`agent.unsupported_numbers` flags any number in the LLM's answer that does not appear in that
turn's tool output or the user's prompt. The agent then asks the model once to rewrite without them
(`repaired_numbers` in the log); every run is logged to `logs/agent.jsonl` for benchtop comparison.

## Not done yet
Compressed JCAMP (SQZ/DIF) and `.spa` parsing, real spectral data, the prompt regression eval suite,
haze/scattering model.
