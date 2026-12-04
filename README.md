# IR-Polymer Filter Finder

Deterministic polymer IR filter screening (`ir_filter.engine`, no LLM calls), exposed as one set of
tools (`ir_filter.tools`) through three front ends:

| Front end | Use | Run |
|---|---|---|
| MCP server | LM Studio chat, Claude Desktop/Code | `irff-mcp` |
| REST API | scripts, other apps | `uvicorn ir_filter.server_api:app --port 8000` → `/docs` |
| Agent loop | any OpenAI-compatible LLM (LM Studio, vLLM, OpenAI…) | `python -m ir_filter.agent "your request"` |

## Setup
```powershell
python -m venv .venv; .venv\Scripts\pip install -e ".[all]"; .venv\Scripts\pytest -q
```

With no `IRFF_LIBRARY` set, a **synthetic** demo library is used (entries flagged `synthetic`).
Build a real one with `ingest.jcamp.read_jcamp` / `ingest.csv_reader.read_csv` → `Library([...]).save("data/processed/lib")`
and set `IRFF_LIBRARY=data/processed/lib`.

## LM Studio
- **MCP:** add to LM Studio's `mcp.json`:
  `"ir-filter": {"command": "C:/path/to/.venv/Scripts/irff-mcp.exe"}`
- **Agent / API:** load `qwen/qwen3.5-9b` and start LM Studio's server (port 1234); these are the
  defaults, so no env vars are needed. Override with `IRFF_MODEL`, or for a hosted API set
  `IRFF_BASE_URL`, `IRFF_API_KEY`, `IRFF_MODEL`.
- Tool arguments are deliberately flat (`pass_bands_um=[[0.85, 0.95]]`, ...): LM Studio rejects
  JSON schemas with `$ref`/`$defs`, and 9B-class models fill flat arguments reliably.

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
