# IR-Polymer Filter Finder

**Find plastic sheets that work as optical filters.** Tell it which wavelengths should get through (pass
bands) and which should be blocked (stop bands), and it screens a library of measured spectra to
find the best single sheet, two- or three-sheet stack, and the thickness to use.

It is built for cheap, quick filters for cameras and sensors: for example a piece of acrylic in front of a
thermal camera, or an amber film that blocks visible light but passes near-infrared to a modified webcam.

```
"Pass 850-950 nm, block 400-700 nm, full-spectrum silicon camera"
        │
        ▼
  ┌──────────────────────────┐   exact physics, no LLM   ┌──────────────────────────────┐
  │ Screening engine         │ ───────────────────────▶ │ Ranked sheets & stacks,       │
  │ (Beer–Lambert, Fresnel,  │                           │ best thickness, % transmitted │
  │  179 measured spectra)   │                           │ in every band, pass / fail    │
  └──────────────────────────┘                           └──────────────────────────────┘
        ▲                                                            │
        │ optional: a local LLM turns plain English into a spec      ▼
        │ and explains the results, but never calculates them    Web UI · MCP · REST API
```

**The key design rule: the LLM never does the optics.** All numbers come from a deterministic engine.
The language model (by default `qwen/qwen3.5-9b` running locally in LM Studio) only reads your request and
explains the engine's results. Any number it writes that is not in the engine's output is flagged.

---

## Contents
1. [What it can answer](#what-it-can-answer)
2. [Quick start](#quick-start)
3. [Using the web UI](#using-the-web-ui)
4. [Reading the results](#reading-the-results)
5. [Using it with LM Studio](#using-it-with-lm-studio)
6. [The material library](#the-material-library)
7. [Supported detectors](#supported-detectors)
8. [How the physics works](#how-the-physics-works)
9. [How the LLM is kept honest](#how-the-llm-is-kept-honest)
10. [REST API](#rest-api)
11. [Configuration](#configuration)
12. [Project layout](#project-layout)
13. [Limitations](#limitations)

---

## What it can answer

- *"Which plastic passes 8–14 µm for a microbolometer thermal camera?"*
- *"I want a film that blocks blue light below 500 nm but passes 850–950 nm for a full-spectrum camera."*
- *"How does polypropylene compare with PMMA for passing 1.5–1.65 µm to an InGaAs camera?"*
- *"No single sheet works: what about stacking two?"*

For each candidate you get the best thickness (chosen from the range you allow), the mean transmission in
each band, whether it meets your spec, and how trustworthy the data behind it is.

---

## Quick start

Requires Python 3.11+ on Windows, macOS or Linux. The commands below are for Windows PowerShell.

**1. Install**
```powershell
git clone https://github.com/mcrolfey/ir-polymer-filter-finder.git
cd ir-polymer-filter-finder
python -m venv .venv
.venv\Scripts\pip install -e ".[all]"
.venv\Scripts\pytest -q          # optional: check everything works
```

**2. Build the material library** (about 1 MB download)
```powershell
.venv\Scripts\python scripts\fetch_refractiveindex.py
.venv\Scripts\python scripts\build_library.py
```
This gives the 132 calibrated materials. Without it, the tool falls back to a small synthetic demo library.
See [The material library](#the-material-library) to add the 47 optional open-data spectra.

**3. Start the app**
```powershell
.venv\Scripts\irff-ui
```
Your browser opens at http://127.0.0.1:8000. Screening works straight away. The LLM features also need
LM Studio running (see [Using it with LM Studio](#using-it-with-lm-studio)).

---

## Using the web UI

The page has four parts, top to bottom.

### 1. Ask in plain English *(needs the LLM)*
Type a request such as *"Block visible light but pass 850–950 nm for a full-spectrum camera"* and press
**Ask**. The LLM turns it into a spec, runs the screening and answers. The spec it used is loaded into the form
below so you can check and adjust it.

### 2. Filter specification *(no LLM needed)*
Fill in the spec yourself:

| Field | Meaning |
|---|---|
| **Unit** | Enter wavelengths in nm, µm or cm⁻¹ |
| **Pass bands** | Ranges that must get through. Add as many as you need |
| **Stop bands** | Ranges that must be blocked |
| **Min mean T in pass (%)** | How much light the pass bands must transmit on average (default 70 %) |
| **Max mean T in stop (%)** | How much light the stop bands may leak on average (default 1 %) |
| **Detector** | Optional. Warns you if a band is outside what the camera can see, and weights band averages by its sensitivity |
| **Light source** | Optional. What lights the scene (sunlight, halogen, 850/940 nm LED, 1550 nm SLED, hot object, body heat); weights pass bands |
| **Weight band averages** | On by default. Untick for a plain flat average over each band |
| **Min / max thickness** | The range of sheet thicknesses to try (default 0.05–3 mm) |
| **Single sheets / Two-sheet / Three-sheet stacks** | Search single sheets, every pair, or every triple of materials (triples are slower; use them when two sheets cannot block enough) |

Then choose one of the following:
- **Run screening** shows the ranked results and transmission curves instantly.
- **Ask LLM** writes a short engineering report on this exact spec. You can add notes or a question first,
  such as *"It's for an outdoor camera. Which option is most practical?"*

  How the report is made: the engine screens the spec (single sheets and stacks) and computes every pass/fail
  margin and trade-off. The verdict and the comparison table are generated by code. The LLM writes only the
  explanation: why the leaders fall short, what you would have to accept to use each one, an answer to your
  question, and caveats. This keeps a small 9B model accurate.

### 3. Results and transmission chart
The results table ranks candidates. Every band cell shows how far it is from the requirement (*short by …* /
*leaks + …*), and each failing candidate gets a **"to use it"** line: the loosest thresholds that would make
it pass. Click a row to plot it. The chart shows up to 3 curves on a log wavelength axis, with your pass and
stop bands shaded and the detector range marked. Hover the chart to read values. **A gap in a curve means
"no data", never zero transmission.** **Export CSV** downloads the table; **SVG ↓** downloads the chart.

### 4. Material browser
Pick any material, set a thickness and press **Add to chart** to see its full transmission curve. The
dropdown separates **My measurements**, **Calibrated** materials and **Ranking only** ones (see below);
the filter box above it narrows the list by name, family or ID.

### 5. Add my spectrum
Upload your own measurement of a sheet, and it joins the library straight away: every screening, stack
search, chart and LLM answer includes it.

1. **Choose file**: CSV, TXT, TSV or JCAMP-DX (`.jdx`/`.dx`). Two columns, wavelength or wavenumber and
   signal; header lines, extra columns and European `1,23;4,56` decimals are handled.
2. **Check the units.** The tool guesses them from the numbers (e.g. 600–4000 → cm⁻¹, values up to 100 →
   % transmittance) and shows what it found. Correct them if needed.
3. **Enter the sample thickness** if you know it. A transmission measurement with a known thickness becomes
   **calibrated**: it is rescaled to any thickness with Beer–Lambert, after removing surface reflection
   using the refractive index you give (1.5 suits most plastics). Without a thickness, or for ATR or
   reflectance data, it is **ranking only**.
4. **Save to library.** It is plotted at once and appears under *My measurements*, with a **Delete** button.

Uploads are stored in `data/user/library` (git-ignored, kept separate, so rebuilding the public library
never touches them). The ID is `USER-` plus the name, e.g. `USER-ACRYLIC-SHEET-FROM-SUPPLIER-X`.

---

## Reading the results

| Term | What it means |
|---|---|
| **Mean T** | Average fraction of light transmitted across a band (0–100 %) |
| **Meets spec / passed** | Every pass band is at or above your minimum *and* every stop band is at or below your maximum |
| **Best thickness** | The best thickness: searched over the range you allow, then refined locally between grid points. Ties go to the thicker, stiffer sheet |
| **Score** | 0–1 ranking value that balances all bands. Used to order candidates |
| **PARTIAL** | The material's data covers only part of a band (50–95 %). It can be ranked, but never passes |
| **No data** | The data covers less than half the band, so it is not judged |
| **short by / leaks +** | How far a failing band is from the requirement (pass T 60 % with min 70 % → *short by 10 %*) |
| **to use it** | The loosest thresholds this candidate would satisfy: e.g. *accept pass ≥ 60 %, accept stop ≤ 3 %* |

**Confidence levels.** Every result says how far it can be trusted:

- **Calibrated** (`calibrated_transmission`): computed from measured optical constants (n, k) of the bulk
  polymer, so it is valid at any thickness. These are real transmission predictions.
- **Ranking only** (`relative_proxy`): measured spectra where the sample thickness is unknown. Good for
  comparing materials, but the % values are not real transmittance. These can **never** meet a spec, and their
  score is halved.

**Data tags** under each result summarise the data behind it (hover for the full text), for example
*from n,k*, *neat resin*, *coarse IR*, *mid-IR only*, *consumer product*, *uFTIR particles*.

---

## Using it with LM Studio

The LLM is optional; everything except the two Ask buttons works without it.

1. Install [LM Studio](https://lmstudio.ai), download **`qwen/qwen3.5-9b`** and load it.
2. Start LM Studio's local server (Developer tab, port 1234). These are the defaults, so no settings are needed.

### Chat with the tools inside LM Studio (MCP)
Add the server to LM Studio's `mcp.json` (Program → Install → Edit mcp.json), with the full path to your copy:
```json
{
  "mcpServers": {
    "ir-filter": { "command": "C:/path/to/ir-polymer-filter-finder/.venv/Scripts/irff-mcp.exe" }
  }
}
```
Enable **ir-filter** in a chat. The model can then use these tools:

| Tool | What it does |
|---|---|
| `get_current_filter_spec` | Reads the spec currently filled in in the web UI |
| `parse_filter_request` | Turns plain English into bands, detector and open questions |
| `check_sensor` | Checks whether the bands are inside a detector's range |
| `screen_single_polymers` | Ranks single sheets and picks the best thickness |
| `evaluate_stacked_filters` | Ranks two- or three-sheet stacks |
| `find_polymers` | Looks up materials by name (for example "polypropylene") |
| `inspect_polymer_spectrum` | Lists the absorption features of one material |
| `compare_materials` | Side-by-side explanation of why materials win: per-band margin, Fresnel reflection floor (1-R)², absorption headroom |
| `thickness_scan` | Sweep thicknesses for one material: per-band mean T, meets-spec, score, headroom below the reflection floor (which thickness works) |
| `absorption_scan` | Map where one material transmits vs absorbs at one thickness: transparent windows and absorption bands, each with range, centre and mean T, plus the reflection floor |
| `stack_explain` | Explain a specific stack layer by layer: each layer's per-band mean T and headroom below its reflection floor, the stack result, and the bottleneck per band (which layer drags the stack down) |
| `stack_scan` | Sweep thickness combinations for a chosen stack: top candidates ranked by score with per-band mean T and pass flags (which thicknesses should this stack be) |
| `thickness_robustness` | Sweep +/- relative thickness errors per layer and re-evaluate: score/pass flags per error, most fragile layer ranked (how tolerant is this design) |
| `robustness_scan` | Sweep the whole thickness grid AND +/- errors per layer for every combination: designs ranked by worst-case (robust) score (which thicknesses survive fabrication slip) |
| `stack_optimize` | Actively optimise a stack's thicknesses (coordinate ascent over the grid) to maximise the score: optimised per-layer thickness, final score, per-band results and the optimisation trace (what is the best thickness for this stack) |
| `stack_absorption_scan` | Coarse map of where a STACK transmits and absorbs: contiguous transparent windows and absorption bands (range, centre, mean and min T) at the given layer thicknesses (where does this stack act as a filter) |
| `robustness_screen` | Whole-library fabrication-robustness screen: every material swept over the thickness grid and scored at its worst-case +/- thickness error, most forgiving single sheets first (which sheet survives fabrication slip) |
| `compare_stacks` | Side-by-side physics comparison of two stacks: per-band mean T, delta and winner (higher T wins a pass band, lower a stop band), scores, pass flags and total thicknesses (stack A or stack B?) |
| `min_thickness_screen` | Thinnest designs that meet spec: per material (or pair/triple) the minimum total thickness on the swept grid that passes every band, thinnest-first (how thin can this spec get?) |
| `edge_steepness` | How cleanly a material or stack cuts: every major transmission transition with its edge wavelength, 90-10% transition width and a sharp / moderate / gradual class (how sharp is this cutoff?) |
| `thickness_quantise` | Snap a chosen design's thicknesses to manufacturable sheet stock: per-layer snap deltas, the score the snap costs, and single-step recovery fixes when the snapped design fails (what is the nearest stock design?) |
| `band_feasibility` | Per spec band, which single sheet can do it: sweeps the whole calibrated library and reports the best material for each band alone (with its best thickness), how many materials meet the band, the band's best margin, and flags the hardest band (which band is the bottleneck?) |
| `layer_swap` | Per slot of a chosen stack, is there a better sheet? With the thicknesses held fixed, sweeps each slot's material over the whole library (the other layers stay put) and reports the current score, the top alternatives with precomputed score deltas and per-band mean T, and the best swap across the stack (which layer drags the stack down, and what would replace it?) |
| `match_spectrum` | Which library material does my measured spectrum look like? Shape-matches the query's absorbance against every other spectrum over their wavelength overlap: Pearson correlation (invariant to thickness and baseline offset, so an uploaded ATR spectrum can still match a calibrated entry), coverage and top-3 peak agreement (what is this plastic?) |
| `spectrum_qa` | Is this spectrum clean enough to trust? Deterministic quality metrics on any stored spectrum: sampling evenness, noise (second-difference RMS), single-point spikes, clipped plateaus, baseline, dynamic range and feature count -- a clean/caution verdict with plain-English advice, and whether the spectrum has enough shape for match_spectrum (the quality gate before identification) |

**Tip:** keep the web UI open while you chat. Every change to the spec form is saved, so you can say
*"search my filter specs"* in LM Studio and the model reads the form instead of asking you to retype it.

After updating the code, start a new chat (or toggle ir-filter off and on) so LM Studio reloads the tools.

### From a script or the command line
```powershell
.venv\Scripts\python -m ir_filter.agent "Pass 8-14 um for a microbolometer thermal camera"
```

### Using another LLM
Any OpenAI-compatible endpoint works (vLLM, Ollama, OpenAI, ...). Set `IRFF_BASE_URL`, `IRFF_API_KEY` and
`IRFF_MODEL` (see [Configuration](#configuration)).

---

## The material library

### Calibrated materials (132), the core library
Built by `scripts/build_library.py` from the
[refractiveindex.info database](https://github.com/polyanskiy/refractiveindex.info-database) (CC0). Each
uses the measured extinction coefficient *k*, so transmission is correct at any thickness.

| Material | Entries | Range |
|---|---|---|
| PMMA (acrylic) | 4 (Mitsubishi, Tomson grades; 2 films) | mostly 0.4–20 µm |
| Polycarbonate (PC) | 1 | 0.4–20 µm |
| Polystyrene (PS) | 2 | 0.4–20 µm |
| PET, PVC, PEI (Ultem-type) | 1 each | 0.4–20 µm |
| Polyvinylpyrrolidone (PVP), visible only | 1 (Konig) | 0.375–1.0 µm |
| PDMS silicone | 5 (cure ratios) | 0.4–20 µm |
| Polyethylene (PE) | 1 | to 12.26 µm |
| Kapton polyimide (amber film) | 1 | 0.02–20 µm (0.43–0.48 µm interpolated) |
| EVA encapsulant | 2 (EVASKY S87 UV-transmitting, S88 UV-blocking) | 0.25–2.5 µm |
| **Far-IR / terahertz:** TPX (polymethylpentene), polyethylene, PCTFE (Kel-F), Surlyn ionomer | 1 each (Smith) | ~29–200 µm |
| **Far-IR / terahertz:** Kapton | 3 (Smith, Cunningham, Sahin) | 29 µm–3 mm |
| Kapton, mid-IR (Kawka) | 1 | 1.8–5 µm |
| **Organic semiconductor films:** MDMO-PPV, F8BT, PTB7, PDCBT, PBDB-T-2F (PM6), ZZ50 | 1 each (Kamptner) | 0.19–1.7 µm |
| **Inorganic bulk windows:** NaCl, KCl, CsI, CsBr, CaF2, BaF2, MgF2, ZnSe, ZnS, sapphire (e + o ray), fused silica, YAG, GaAs, Si, MgO | 1 each (Querry, Kaiser, Franta, Synowicki) | 0.02–400 µm |
| **Bulk semiconductors:** Ge, InSb, InAs, GaSb, InP, GaP, AlSb | 1 each (Amotchkina, Adachi) | 0.2–12.4 µm (Ge to 25) |
| **Layered chalcogenide (far IR / THz):** GaSe (e + o ray) | 1 each (Chen) | 3–1500 µm |
| **Chalcogenide glasses (mid IR):** As2S3, GeS2 | 1 each (Synowicki, Slavich) | 0.13–33 µm / 0.25–1.70 µm |
| **Nitride windows:** Si3N4, AlN | 1 each (Kischkat) | 1.54–14.29 µm |
| **High-index oxide coatings:** HfO2, Ta2O5, Nb2O5 | 1 each (Franta) | transparent ~0.3–10 µm |
| **Fluoride (thin films):** GdF3 | 1 (Franta) | 0.13–4.64 µm |
| **II-VI semiconductors:** CdTe, CdS (amber) | 1 each (Treharne) | 0.30–1.50 µm / 0.54–1.50 µm |
| **IV-VI semiconductors:** SnS2, SnSe | 1 each (Ermolaev, Guo) | 0.61–3.3 µm / 0.19–1.69 µm |
| **Oxide windows:** LaAlO3, ScAlMgO4, BiFeO3 | 1 each (Chernova, Stefaniuk, Kumar) | 0.22–1.68 / 0.19–1.69 / 0.57–1.67 µm |
| **Phase-change chalcogenide:** Ge2Sb2Te5 (amorphous) | 1 (Frantz) | 1.6–29.6 µm |
| **Garnet:** Tb3Ga5O12 (TGG) | 1 (Franta) | 0.29–7.28 µm |
| **Spinel:** MgAl2O4 | 1 (Chernova) | 0.18–1.68 µm |
| **Perovskite:** CsPbBr3 | 1 (Brennan) | 0.54–2.5 µm |
| **Glass:** soda-lime window glass | 1 (Kamptner) | 0.19–1.69 µm |
| **Oxide window:** ZrO2 | 1 (Synowicki) | 0.24–6.89 µm |
| **Oxide window:** GeO2 | 1 (Nunley) | 0.34–2.48 µm |
| **Fluoride:** SrF2 | 1 (Kaiser) | 0.19–12 µm |
| **Perovskite:** MAPbCl3 | 1 (Brennan) | 0.43–2.5 µm |
| **IV-VI TMD:** HfSe2 | 1 (Zotev) | 0.36–1.0 µm |
| **III-V semiconductor:** AlAs | 1 (Rakic) | 0.22–2.48 µm |
| **Carbonate:** dolomite (CaMg(CO3)2) | 1 (Querry) | 2.5–40 µm |
| **Perovskite:** CsPbI3 | 1 (Aftenieva) | 0.76–1.2 µm |
| **IV-VI TMD:** SnSe2 | 1 (Ermolaev) | 1.55–3.3 µm |
| **Oxide window:** Cu2O | 1 (Querry) | 2.5–55.56 µm |
| **Oxide window:** TiO2 (rutile) | 1 (Zhukovsky) | 0.46–1.69 µm |
| **II-VI semiconductor:** ZnO | 1 (Stelling) | 0.7–1.68 µm |
| **Oxide window:** Lu2O3 | 1 (Yao) | 0.22–1.69 µm |
| **Oxide window:** Fe2O3 (hematite) | 1 (Querry) | 47.6–90.9 µm |
| **Perovskite:** CH3NH3PbBr3 (MAPbBr3) | 1 (McCleese) | 0.56–2.5 µm |
| **Perovskite (lead-free):** Cs2AgBiBr6 | 1 (Jobsis) | 1.19–1.7 µm |
| **Element semiconductor:** Se (trigonal) | 1 (Ciesielski) | 0.67–2.0 µm |
| **Oxide window:** Sc2O3 | 1 (Belosludtsev) | 0.34–1.2 µm |
| **IV-VI TMD:** MoTe2 | 1 (Munkhbat) | 1.4–1.69 µm |
| **III-VI semiconductor:** GaS | 1 (Zotev) | 0.36–1.0 µm |
| **Perovskite (chloride):** CsPbCl3 | 1 (Zhang) | 0.19–1.69 µm |
| **Low-iron glass:** Pilkinson Optiwhite | 1 (Treharne) | 0.30–1.50 µm |
| **Transition-metal oxide:** WO3 | 1 (Kulikova) | 0.30–1.0 µm |
| **Sulfate:** CaSO4 | 1 (Querry) | 2.5–55.6 µm |
| **Metal thiophosphate:** NiPS3 | 1 (Zotev) | 0.36–1.0 µm |
| **IV-VI TMD:** ReS2 | 1 (Munkhbat) | 0.95–1.69 µm |
| **IV-VI TMD:** WS2 | 1 (Zotev) | 0.67–1.0 µm |
| **Transition-metal oxide:** MoO3 | 1 (Vos) | 0.42–0.58 µm |
| **Lead halide:** PbI2 | 1 (Frisenda) | 0.54–0.79 µm |
| **Mixed halide:** KRS-5 (TlBr0.42I0.58) | 1 (Crystran) | 0.56–24.6 µm |
| **II-VI semiconductor:** CdTe (LWIR window) | 1 (Crystran) | 16–38 µm |
| **Chalcogenide glasses (commercial IR):** AMTIR-1, BDNL-4 (NRL-4) | 1 each (AMI, Lightpath) | 1–14 µm / 1–15.5 µm |
| **Carbon crystal:** diamond | 1 (Crystran) | 0.24–24.8 µm |
| **Mixed halide:** KRS-6 (TlBr0.40Cl0.60) | 1 (Crystran) | 0.38–22.2 µm |
| **Chalcogenide glasses:** GLS (gallium lanthanum sulphide), AMTIR-6 | 1 each (Crystran, AMI) | 0.5–10.6 µm / 0.64–8 µm |
| **Carbonate:** calcite (CaCO3, o-ray) | 1 (Crystran) | 0.19–5.5 µm |
| **Fluoride crystal:** LaF3 (o-ray) | 1 (Crystran) | 0.26–15 µm |
| **Quartz crystal:** quartz (crystalline SiO2, o-ray) | 1 (Crystran) | 0.19–5 µm |
| **Chalcogenide glass:** BD-2 (Black Diamond-2, Ge28Sb12Se60) | 1 (Lightpath) | 3–14 µm |
| **Phase-change chalcogenide:** Ge2Sb2Te5 (crystalline, opaque twin of the amorphous window) | 1 (Frantz) | 0.35–32.4 µm |
| **V-VI semiconductor:** Bi2Te3, Bi2Se3 (strong absorbers) | 1 each (Ermolaev) | 0.45–1.5 µm / 0.29–3.3 µm |
| **IV-VI semiconductor:** PbSe (absorber) | 1 (Suzuki) | 0.23–1.08 µm |
| **IV-VI TMD:** MoS2 (monolayer), MoSe2, WSe2 | 1 each (Ermolaev, Munkhbat) | 0.69–3.3 µm / 1.08–1.69 µm / 0.93–1.69 µm |
| **IV-VI TMD:** ZrSe2 (e-ray, k = 0) | 1 (Zotev) | 0.36–1.0 µm |
| **Oxide:** Al-ZnO nanopillars, In2O3-SnO2 | 1 each (Shkondin, König) | 2.0–20 µm / 0.25–1.0 µm |
| **Fluoride:** CeF3 (absorption edge) | 1 (Rodríguez-de Marcos) | 0.03–2.02 µm |
| **Conjugated polymer:** PEDOT:PSS | 1 (Chen) | 0.30–1.10 µm |

The organic semiconductors are thin-film research materials with strong, sharp visible absorption. They are
physically valid, but you can't buy them as sheets, so they are tagged *thin-film semiconductor*. The
inorganic windows are the classic IR-window bulk crystals and glasses (not polymers): measured complex index
of the solid itself, tagged *inorganic window* — no pigments, fillers or UV stabilisers to speak of. Sapphire
uses the e-ray and o-ray Querry files; the database's plain Al2O3/Querry entry is an oxidised aluminium
mirror, not sapphire. The alkali halides (NaCl, KCl, CsI, CsBr) and fluoride crystals (BaF2, CaF2, MgF2) complete
the classic IR-window family — KCl and CsBr are hygroscopic, so use them in dry rooms. GaSe is the layered
far-IR/THz chalcogenide: transparent 3–15 µm, with a phonon resonance around 42–46 µm. As2S3 is the workhorse
mid-IR chalcogenide glass (transparent ~0.5–23 µm); GeS2 is its higher-index cousin (0.25–1.70 µm). The
nitride windows Si3N4 and AlN (transparent ~1.5–14 µm, n ≈ 2.0–2.4) are the low-reflection mid-IR window
materials for thermal cameras, and CdTe is the II-VI semiconductor window (0.30–1.50 µm). HfO2, Ta2O5 and
Nb2O5 are the classic high-index coating oxides (transparent ~0.3–10 µm), GdF3 is a fluoride window measured
on thin films (n ≈ 1.6), and CdS is the amber filter (transmits red, absorbs blue-green, 0.54–1.50 µm).
SnS2 (0.61–3.3 µm, n ≈ 2.7) and SnSe (0.19–1.69 µm, n ≈ 1.5) are the IV-VI semiconductor windows: SnS2
fills the mid-IR gap between the II-VI semiconductors and the nitrides, SnSe is transparent across its
whole range with very low reflection. LaAlO3, ScAlMgO4 and BiFeO3 are the perovskite/spinel oxide windows
(transparent 0.19–1.68 µm, n ≈ 1.8–2.8). Ge2Sb2Te5 is the phase-change memory alloy — the amorphous state
transmits 1.6–29.6 µm (n ≈ 3.9), far past any polymer. Tb3Ga5O12 (TGG) is the magneto-optic garnet
(0.29–7.28 µm, n ≈ 1.94); MgAl2O4 the spinel window (0.18–1.68 µm, n ≈ 1.76); CsPbBr3 the halide perovskite
(0.54–2.5 µm, n ≈ 1.99); soda-lime is ordinary window glass (0.19–1.69 µm, n ≈ 1.52). ZrO2 is the broad
high-index oxide window (0.24–6.89 µm, n ≈ 2.5) and GeO2 the oxide window (0.34–2.48 µm, n ≈ 1.6); SrF2 is
the transparent low-index fluoride (n ≈ 1.37, low reflection); MAPbCl3 is the methylammonium lead chloride
perovskite (0.43–2.5 µm); HfSe2 is the IV-VI transition-metal dichalcogenide (0.36–1.0 µm, n ≈ 4.1). AlAs is
the high-index III-V window (0.63–2.48 µm, n ≈ 2.9); dolomite CaMg(CO3)2 the broad mid/far-IR carbonate
window (2.5–40 µm, n ≈ 1.6); CsPbI3 the halide perovskite (0.76–1.2 µm, n ≈ 1.9); SnSe2 the IV-VI TMD
(1.55–3.3 µm, n ≈ 3.0); Cu2O the far-IR oxide window (27–55 µm, n ≈ 2.5). TiO2 is the high-index rutile
oxide (0.46–1.69 µm, n ≈ 2.3), ZnO the II-VI window (0.7–1.68 µm), Lu2O3 the rare-earth oxide (0.22–1.69 µm,
n ≈ 2.35), Fe2O3 hematite the far-IR oxide (47.6–90.9 µm, n ≈ 5.8) and CH3NH3PbBr3 the hybrid halide
perovskite (0.56–2.5 µm, n ≈ 2.2). Cs2AgBiBr6 is the lead-free double perovskite (1.19–1.7 µm, n ≈ 1.9),
Se the low-index element semiconductor (0.67–2.0 µm, n ≈ 1.4), Sc2O3 the sesquioxide oxide window
(0.34–1.2 µm, n ≈ 2.0), MoTe2 the high-index IV-VI TMD (1.4–1.69 µm, n ≈ 4.9) and GaS the III-VI layered
window (0.36–1.0 µm, n ≈ 3.1). CsPbCl3 completes the halide perovskite series (0.19–1.69 µm, n ≈ 1.74),
Optiwhite is the low-iron commercial glass (0.30–1.50 µm, n ≈ 1.50), WO3 the electrochromic transition-metal
oxide (0.30–1.0 µm, n ≈ 1.97), CaSO4 the mid-IR sulfate (transmission window 2.5–2.76 µm, coverage to
55.6 µm, n ≈ 1.52) and NiPS3 the metal thiophosphate (0.36–1.0 µm, n ≈ 3.01). PVP is the water-soluble
vinyl polymer (0.375–1.0 µm, n ≈ 1.52, transparent throughout — the last tabulated-nk organic in the
database); ReS2 and WS2 join the IV-VI TMD family (transparent 0.95–1.69 µm and 0.67–1.0 µm, n ≈ 3.7–3.9);
MoO3 is the ALD transition-metal oxide with a short-pass absorption edge near 0.6 µm (transparent
0.42–0.58 µm, n ≈ 2.23); PbI2 the layered lead halide (transparent 0.54–0.79 µm, n ≈ 3.04). KRS-5 is the mixed-halide LWIR window and ATR crystal (0.56–24.6 µm, n ≈ 2.4–2.7 —
transparent to 24.6 µm, its transmission set by reflection at n ≈ 2.6); CdTe (Crystran) the far-IR
window (16–38 µm, n ≈ 2.6, multiphonon absorption beyond 30 µm); AMTIR-1 and BDNL-4 the commercial
chalcogenide glasses (1–14 µm and 1–15.5 µm, n ≈ 2.51 and 2.64; BDNL-4 is the NRL-4 germanium
substitute, with a mild multiphonon rise beyond 10.5 µm); and diamond the carbon crystal (0.24–24.8 µm,
n ≈ 2.4), whose weak two-phonon band at 4.5–6.5 µm dips into an otherwise reflection-limited
transmission. KRS-6 (0.38–22.2 µm, n ≈ 2.3) is the chloride sibling of KRS-5 — the same mixed-halide
LWIR family, transparent to ~16 µm with a mild multiphonon rise beyond; GLS (0.5–10.6 µm, n ≈ 2.4–2.5) the arsenic-free
gallium-lanthanum-sulphide chalcogenide glass; AMTIR-6 (0.64–8 µm, n ≈ 2.4–2.6) another AMI
chalcogenide glass. The Crystran o-ray tables add three classic uniaxial crystals: calcite (0.19–5.5 µm,
n ≈ 1.66) the carbonate sibling of dolomite — transparent 0.25–1.9 µm, with CO3 overtone bands taking over
beyond ~2.3 µm; LaF3 (0.26–15 µm, n ≈ 1.64) the low-index far-IR fluoride (almost no absorption until
~11 µm); and quartz (0.19–5 µm, stored n ≈ 1.63 — a UV-weighted median, n ≈ 1.52 in the IR) crystalline
SiO2 beside fused silica, transparent to ~3 µm before the 3.5–5 µm lattice band cuts it off.
BD-2 (Lightpath "Black Diamond-2", Ge28Sb12Se60, 3–14 µm, n ≈ 2.6) is another moldable chalcogenide glass
with a tabulated nk table (BD-6 is formula-n only), transparent to 14 µm with a mild multiphonon rise past
12 µm. The Crystran handbook's separate n/k tables extend Ge to 25 µm at the LWIR end and give CaF2 its
transparent short end — the Kaiser table alone is the resonance-dominated, effectively opaque 10–80 µm phonon
table. CaF2's stored n (≈1.52) is now a UV-weighted median of the dense 0.12–0.25 µm cluster, as with the
quartz o-ray; its IR values run ≈1.32–1.42.
Round-16 completes the phase-change pair: crystalline Ge2Sb2Te5 (Frantz) is the opaque twin of the amorphous
window — no transmission anywhere on 0.35–32.4 µm, n ≈ 5.8, where the amorphous state transmits 1.6–29.6 µm —
the phase-change contrast the memory effect is made of. Bi2Te3 and Bi2Se3 (Ermolaev) are the strong-absorber
bismuth chalcogenides (new *V-VI semiconductor* family: 0.45–1.5 µm with k ≈ 2.9–5.1, and 0.29–3.3 µm with
k ≈ 0.14–4.3), and PbSe (Suzuki) the IV-VI absorber (0.23–1.08 µm, k ≈ 0.77–4.2). With these four the last
tabulated-nk materials in the database are carried; the remaining scouting candidates (AgGaS2, ZnGeP2,
SrTiO3, KTP, BiB3O6, the rare-earth oxides, KBr, CdSe, GaN, ZnTe, SiC) are all formula-n or n-only tables
and cannot give absorption.
Round-17 completes the transition-metal dichalcogenide shelf: MoS2 (Ermolaev, monolayer) is the widest TMD
window in the database — transparent 0.69–3.3 µm above the A/B exciton edge, n ~ 3.6 — with MoSe2 and WSe2
(Munkhbat, few-layer o-rays, transparent to 1.69 µm, n ~ 4.1–4.3) and ZrSe2 (Zotev e-ray, k = 0 across the
whole table: a pure 0.36–1.0 µm window, n ~ 2.25) joining. With SnSe2, MoTe2, ReS2 and WS2 already in the
library, every tabulated-nk TMD with a real window is now carried.
Round-18 takes the last real tabulated-nk materials outside the TMD shelf. The Al:ZnO nanopillar array
(Shkondin) is an effective-medium metamaterial -- n below 1 -- and the library's only absorber whose
range reaches past 3.3 um: opaque from 2 to 20 um, the mid/far-IR counterpart to the visible absorbers.
CeF3 (Rodríguez-de Marcos, the self-consistent MgF2/LaF3/CeF3 study) joins the fluoride shelf with a
visible-to-NIR absorption edge (k ~ 0.006 at 0.4 um down to 0.001 at 2 um). ITO-family In2O3-SnO2 (König)
brings the transparent-conducting-oxide family: a thin-film green window under a sharp UV edge. And
PEDOT:PSS (Chen, Clevios AI 4083) is the archetypal conducting polymer, parsed from split tabulated-n/k
blocks. CR-39, NOA-61, SU-8, Eukitt, NAS-21 and the Tl salts were profiled and turned out to be formula
or n-only tables.
The
bulk semiconductors (Ge, Si, GaAs, InSb, InAs, GaSb, InP, GaP, AlSb) are
single-crystal IR-window materials, tagged *bulk semiconductor*: measured complex index of the solid, opaque
below the band edge (visible and most of the NIR) and transparent across the mid/far-IR. Ge and the III-V
antimonides are the classic thermal-camera window materials.

Most IR data are from Zhang et al., *Appl. Opt.* 59, 2337 (2020) and *JQSRT* 252, 107063 (2020).

**Checked against manufacturer datasheets:** at 3 mm in the visible, PMMA 91.6 % (datasheet ~92 %), PC
88.4 % (~88–89 %), PS 86.8 %. A 50 µm Kapton film gives 53 % at 500 nm and 83 % in the NIR. EVA S88 blocks
UV and S87 passes it.

### Ranking-only materials (47), optional open FTIR data
Real-world plastics measured without a known thickness. Useful for comparing grades and products.

| Dataset | What's in it | Range | Licence |
|---|---|---|---|
| **FTIR-Plastics** ([Zenodo](https://doi.org/10.5281/zenodo.10736650)) | Consumer PET, HDPE, LDPE, PP, PS, PVC (median of up to 1000 scans each: the 4 cm⁻¹ and 8 cm⁻¹ resolution sets pooled) | 2.5–25 µm | CC-BY 4.0 |
| **Penso FTIR_Spectra** ([Zenodo](https://doi.org/10.5281/zenodo.19355069)) | 21 PET, HDPE and PP household items, with colour, opacity and product | 1.05–2.58 µm | CC-BY 4.0 |
| **Kozloski, Cowger & Arienzo µFTIR** ([Dryad](https://doi.org/10.5061/dryad.f1vhhmh59)) | 12 synthetic polymers measured as microscope particles and fibres, plus nylon, PP, PS and PVC after biofouling in river water (8 sets: wet and dry) | 2.5–14.8 µm | CC0 |

To add them:
```powershell
.venv\Scripts\python -I scripts\fetch_ftir_datasets.py --only ftir_plastics penso   # ~266 MB
```
Dryad blocks scripted downloads, so download **Test_spectra_library.zip** and **Biofouled_spectra_library.zip** from the
[dataset page](https://doi.org/10.5061/dryad.f1vhhmh59) in your browser. Save them in
`data/raw/kozloski_dryad/` and unzip both into `data/raw/kozloski_dryad/extracted/`.
Then rebuild:
```powershell
.venv\Scripts\python scripts\build_library.py
```
From the Kozloski data, natural materials (cotton, wool and so on) are left out. So are its "PC" and "PTFE"
folders, which in the published zip are copies of the nylon-fragment and polystyrene files. The biofouled zip's
"pristine" folders are skipped because they hold the same particles as the main set.

### Sources considered and not used
| Source | Why not |
|---|---|
| Open Specy, FLOPP/FLOPP-e, siMPle, PLoPP/BLoP, MIQALab | Microplastic ID libraries: ATR or processed spectra, mixed or unstated licences |
| NIST, SDBS, SpectraBase | Terms of use forbid bulk download |
| PubChem | No IR spectra |
| Formula-only n data (CR-39, Zeonex, PVA, PLA, cellulose, SU-8 and others) | Refractive index only, no absorption (k), so transmission can't be computed |
| Other inorganic n,k sets (SrF2, CdF2, KBr, LiF, TlBr, TiO2, Ta2O5, HfO2, SiC, ZnTe) and the glass folder | k-only, formula-only, phonon-region only, thin films, or no tabulated k in the useful window; the bulk windows and semiconductors above cover the useful IR range |
| Vendor-spec formula-n sets (Schott IRG2x, Vitron IGx, AMTIR-2/3, ZBLAN, BGG, BD-6, CaCO3/LaF3/quartz e-rays, soda-lime IR grades) | Sellmeier/Cooper n with no tabulated k (or k only), so absorption can't be computed — the parser needs tabulated n and k |
| Thin-film resists (ma-N, Nanoscribe IP) | Lithography resists, not filter materials |
| Polymer Tg/Tm IR dataset (Zenodo 16024594) | Labelled CC-BY, but its sample codes match SpectraBase IDs, whose terms forbid redistribution |
| Transparent-wood polymers (Zenodo 19233176) | Spreadsheet corrupted (numbers saved as times, columns mislabelled, %T above 100) |
| AWI/Primpke plate-reader database (Zenodo 10126851) | Non-commercial licence |

### Adding your own spectra
The easy way is the **Add my spectrum** panel in the web UI (see [Using the web UI](#using-the-web-ui)) or
`POST /api/upload`. For bulk additions to the built library, readers are included for JCAMP-DX (`ingest.jcamp.read_jcamp`), CSV (`ingest.csv_reader.read_csv`) and
refractiveindex.info YAML (`ingest.nk.read_refractiveindex`). Spectra with a known sample thickness are
treated as calibrated.

---

## Supported detectors

| Key | Detector | Range |
|---|---|---|
| `rgb_ir_cut` | Unmodified RGB camera (internal IR-cut filter) | 0.40–0.70 µm |
| `silicon_no_ir_cut` | Full-spectrum silicon CMOS/CCD | 0.35–1.05 µm |
| `ingaas` | InGaAs SWIR | 0.9–1.7 µm |
| `ingaas_extended` | Extended InGaAs SWIR (cooled) | 0.9–2.5 µm |
| `mwir_insb` | InSb / MWIR (cooled) | 3–5 µm |
| `lwir_microbolometer` | Microbolometer LWIR (thermal camera) | 7.5–14 µm |
| `thz` | Terahertz detector (Golay cell / bolometer) | 30–3000 µm (0.1–10 THz) |

### Detector and light-source weighting
A flat band average treats every wavelength equally; a real camera doesn't. A silicon sensor sees 850 nm
at about 60 % of its peak and 1000 nm at about 12 %, and an 850 nm LED puts almost all its light within
±40 nm. When a detector or light source is chosen, each band's mean transmittance is weighted by
**detector response × source spectrum**, so the number is *the share of usable signal the detector
receives*, not a plain average.

- **Pass bands** are weighted by detector × light source. **Stop bands** use the detector only, because
  what has to be blocked is usually ambient light, not your source.
- Photon detectors (silicon, InGaAs, InSb) count photons, so the source is weighted as photon flux;
  thermal detectors (microbolometer, Golay) respond to power.
- If the detector has no response anywhere in a band, that band falls back to a flat average and says so.
- The results table header reads **weighted T ⓘ**; hover a value to see the flat average next to it.
- Example: pass 700–1050 nm on a silicon camera with a 940 nm LED. PTB7 at 3 mm averages 50 % flat but
  delivers 83 % of the LED signal, because it absorbs at 700–800 nm where the LED is dark. PET drops from
  81 % to 70 % for the opposite reason.

The detector curves are **typical shapes for each detector class**, not a specific part's datasheet
(`engine/response.py`). Sunlight is a 5800 K blackbody without atmospheric absorption lines, and LEDs are
Gaussian. Untick *Weight band averages* (or pass `spectral_weighting: false`) for flat averages.

| Light source key | Source |
|---|---|
| `sun` | Sunlight (5800 K blackbody) |
| `halogen` | Halogen / incandescent lamp (3000 K) |
| `led_850` / `led_940` | 850 / 940 nm IR LED |
| `sled_1550` | 1550 nm SLED / LED |
| `hot_773k` | Hot object, 500 °C |
| `body_310k` | Human body / room-temperature scene |

---

## How the physics works

All of this lives in `src/ir_filter/engine/` and involves no LLM.

- **Beer–Lambert scaling.** Absorbance scales linearly with thickness, so a spectrum measured or computed
  at one thickness is rescaled to every thickness tested.
- **From optical constants.** For n,k data the absorption coefficient is α = 4πk/λ, so transmission is
  exact at any thickness.
- **Surface reflection (Fresnel).** Each sheet loses some light at its two surfaces (about 8 % in total for
  n ≈ 1.5). This is removed before thickness scaling and added back afterwards.
- **Saturation.** In a measured spectrum, absorbance of 2.5 or more counts as "too dark to measure". It is
  a safe bound for thicker sheets and "unknown" for thinner ones. This does not apply to n,k data.
- **Stacks.** The transmittances of the stacked sheets are multiplied. A stack blocks better than either
  sheet, but also passes less. Two grades of the same polymer are not stacked, because a thicker single sheet
  does the same job. Three-sheet stacks search every triple (the thickness grid is capped to keep it fast).
- **Thickness refinement.** After the sweep over your thickness range, the best thickness is refined locally
  between grid neighbours — the true optimum usually sits between two swept points, not on one.
- **Spectra keep their native wavelength axis.** Bands are resampled only when needed.
- **Spectral weighting.** Band means are weighted by detector response × light source when either is
  set (see [Supported detectors](#supported-detectors)).

---

## How the LLM is kept honest

- **It never calculates.** It can only call the engine's tools and read their results.
- **Number check.** Every number in the LLM's answer is compared with the tool outputs and your request.
  Anything that doesn't match is flagged. The model gets one chance to rewrite without those numbers, and any
  that remain are shown as a warning under the answer.
- **Fixed verdicts.** In **Ask LLM** reports the verdict and the table are generated by code, so the model
  cannot recommend the wrong option.
- **Strict instructions.** It must use the bands you gave (never add its own), use material IDs exactly as
  the tools return them, say when data is PARTIAL or ranking only, and not guess about cost, weathering or
  UV resistance.
- **Logging.** Every LLM run is logged to `logs/agent.jsonl`, so you can compare answers with bench
  measurements later.
- **Tested without an LLM.** The fact sheet, comparison table, verdict, number check and the tool loop are
  pinned by regression tests (`tests/test_agent.py`), so they cannot silently break.

---

## REST API

Start the server with `irff-ui`, or with `uvicorn ir_filter.server_api:app --port 8000`. Interactive docs are
at http://127.0.0.1:8000/docs.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/screen` | Screen a spec (`mode`: `single`, `stack` or `stack3`; `layers` 2–3 for stack modes) |
| `POST` | `/api/ask_spec` | Screen a spec and get the LLM's report |
| `POST` | `/chat` | Plain-English question to the LLM agent |
| `GET` | `/api/polymers` | List library materials |
| `POST` | `/api/curves` | Transmission curves for chosen materials and thicknesses |
| `POST` | `/api/compare` | Side-by-side explanation of why materials win: per-band margin, reflection floor (1-R)², absorption headroom |
| `POST` | `/api/thickness_scan` | Sweep thicknesses for one material: per-band mean T, meets-spec, score, headroom below the reflection floor |
| `POST` | `/api/absorption_scan` | Map where one material transmits vs absorbs at one thickness: transparent windows and absorption bands with mean T and the reflection floor |
| `POST` | `/api/stack_explain` | Explain a specific stack layer by layer: per-layer mean T and floor, stack result, bottleneck per band |
| `POST` | `/api/stack_scan` | Sweep stack thickness combinations: top candidates ranked by score with per-band mean T and pass flags |
| `POST` | `/api/thickness_robustness` | Sweep +/- thickness errors per layer: score/pass flags per error, most fragile layer ranked |
| `POST` | `/api/robustness_scan` | Sweep the thickness grid + +/- errors per layer: designs ranked by worst-case (robust) score |
| `POST` | `/api/stack_optimize` | Actively optimise a stack's thicknesses (coordinate ascent): optimised per-layer thickness, final score, per-band results and the optimisation trace |
| `POST` | `/api/stack_absorption_scan` | Coarse map of where a STACK transmits and absorbs: transparent windows and absorption bands (range, centre, mean and min T) at the given layer thicknesses |
| `POST` | `/api/robustness_screen` | Whole-library fabrication-robustness screen: every material scored at its worst-case +/- thickness error, most forgiving single sheets first |
| `POST` | `/api/compare_stacks` | Side-by-side comparison of two stacks: per-band mean T, delta and winner, scores, pass flags and total thicknesses |
| `POST` | `/api/min_thickness_screen` | Thinnest designs that meet spec: minimum total thickness passing every band, thinnest-first |
| `POST` | `/api/edge_steepness` | How cleanly the material or stack cuts: every major transmission transition with edge wavelength, 90-10% width and steepness class |
| `POST` | `/api/thickness_quantise` | Snap the design's thicknesses to stock steps, re-evaluate against the spec: per-layer deltas, score cost and single-step recovery options |
| `POST` | `/api/band_feasibility` | Per spec band, the best single material's mean T (with its best thickness), how many materials meet the band alone and the band's best margin; hardest band flagged |
| `POST` | `/api/layer_swap` | Per slot of a chosen stack, the best alternative materials at the given thicknesses: score deltas, per-band mean T and pass/fail flips; best swap flagged |
| `POST` | `/api/match_spectrum` | Rank the library by absorbance-shape similarity to the query spectrum: Pearson correlation over the wavelength overlap, coverage and top-3 peak agreement; the query's own id is excluded |
| `POST` | `/api/spectrum_qa` | Quality-check any stored spectrum: noise, spikes, clipped plateaus, sampling evenness, flatness -- clean/caution verdict with advice and match_spectrum_ready |
| `GET` / `PUT` | `/api/spec` | Read or save the shared filter spec |
| `POST` | `/api/upload/preview` | Read an uploaded file; returns points, ranges and unit guesses (saves nothing) |
| `POST` | `/api/upload` | Save an uploaded spectrum (form fields: `file`, `name`, `xunits`, `yunits`, `technique`, `thickness_mm`, `refractive_index`, `family`, `notes`) |
| `GET` | `/api/user_spectra` | List your uploads |
| `DELETE` | `/api/user_spectra/{id}` | Delete one of your uploads (`USER-` IDs only) |
| `GET` | `/api/meta` | Detectors, LLM model name and endpoint |

Example (PowerShell):
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/screen -ContentType "application/json" -Body '{"pass_bands_um": [[8, 14]], "sensor": "lwir_microbolometer", "mode": "single", "top_k": 3}'
```

Specs are always in micrometres (µm), with transmission as a fraction from 0 to 1. For example
`"min_pass_T": 0.7` means 70 %.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `IRFF_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible LLM endpoint (LM Studio) |
| `IRFF_MODEL` | `qwen/qwen3.5-9b` | Model name |
| `IRFF_API_KEY` | `lm-studio` | API key for hosted endpoints |
| `IRFF_LIBRARY` | `data/processed/library` | Library folder; `demo` forces the synthetic test library |
| `IRFF_USER_LIBRARY` | `data/user/library` | Where uploaded spectra are stored |
| `IRFF_SPEC_FILE` | `logs/current_spec.json` | Where the UI's current spec is shared |

---

## Project layout

```
src/ir_filter/
  engine/        physics and scoring (units, optics, sensors, scoring, models), no LLM
  ingest/        readers: JCAMP, CSV, refractiveindex.info n,k, open FTIR datasets
  tools.py       the tool functions shared by every front end
  agent.py       LLM loop, prompts, number check, Ask-LLM report builder
  server_api.py  FastAPI app (UI, REST API)
  server_mcp/    MCP server for LM Studio / Claude
  static/        the single-page web UI (no external dependencies)
scripts/         download data and build the library
tests/           pytest suite (runs against the synthetic demo library)
data/            raw downloads and the built library (not in git)
logs/            agent runs and the shared spec (not in git)
```

---

## Limitations

- **Neat resins only.** The calibrated data are pure polymers. Real sheets may contain pigments, UV
  stabilisers or fillers that change transmission.
- **No haze or scattering model.** Cloudy or textured sheets will transmit less than predicted.
- **Coarse IR sampling.** Most IR data above 2 µm are sampled every ~0.04 µm, so very narrow absorption
  peaks are smoothed.
- **Temperature and ageing are not modelled.**
- **Always measure a sample on a spectrometer before relying on a filter.**

Not done yet: compressed JCAMP (SQZ/DIF) and Thermo `.spa` files, and a haze model. The deterministic layer
of the LLM front end is regression-tested (`tests/test_agent.py`); a benchmark set for the LLM's *free-text
answers* still needs real runs against the logged `agent.jsonl`.
