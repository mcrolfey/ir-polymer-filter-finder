"""Download polymer n,k datasets from the refractiveindex.info database (CC0-1.0).

    python scripts/fetch_refractiveindex.py

Files land in data/raw/refractiveindex/ (git-ignored). Re-running skips files already present.
Source: https://github.com/polyanskiy/refractiveindex.info-database
"""
from __future__ import annotations

import sys
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "refractiveindex"

# (local file name, path under database/data/)
DATASETS = [
    ("PMMA_Zhang-Mitsubishi.yml", "organic/(C5H8O2)n - poly(methyl methacrylate)/nk/Zhang-Mitsubishi.yml"),
    ("PMMA_Zhang-Tomson.yml", "organic/(C5H8O2)n - poly(methyl methacrylate)/nk/Zhang-Tomson.yml"),
    ("PMMA_Tsuda-BB.yml", "organic/(C5H8O2)n - poly(methyl methacrylate)/nk/Tsuda-BB.yml"),
    ("PMMA_Tsuda-LD.yml", "organic/(C5H8O2)n - poly(methyl methacrylate)/nk/Tsuda-LD.yml"),
    ("PC_Zhang.yml", "organic/(C16H14O3)n - polycarbonate/nk/Zhang.yml"),
    ("PS_Zhang.yml", "organic/(C8H8)n - polystyrene/nk/Zhang.yml"),
    ("PS_Myers.yml", "organic/(C8H8)n - polystyrene/nk/Myers.yml"),
    ("PET_Zhang.yml", "organic/(C10H8O4)n - polyethylene terephthalate/nk/Zhang.yml"),
    ("PVC_Zhang.yml", "organic/(C2H3Cl)n - polyvinyl chloride/nk/Zhang.yml"),
    ("PEI_Zhang.yml", "organic/(C37H24O6N2)n - polyetherimide/nk/Zhang.yml"),
    ("PDMS_Zhang-5-1.yml", "organic/(C2H6OSi)n - polydimethylsiloxane/nk/Zhang-5-1.yml"),
    ("PDMS_Zhang-10-1.yml", "organic/(C2H6OSi)n - polydimethylsiloxane/nk/Zhang-10-1.yml"),
    ("PDMS_Zhang-15-1.yml", "organic/(C2H6OSi)n - polydimethylsiloxane/nk/Zhang-15-1.yml"),
    ("PDMS_Zhang-20-1.yml", "organic/(C2H6OSi)n - polydimethylsiloxane/nk/Zhang-20-1.yml"),
    ("PDMS_Querry-NIR.yml", "organic/(C2H6OSi)n - polydimethylsiloxane/nk/Querry-NIR.yml"),
    ("PDMS_Querry-IR.yml", "organic/(C2H6OSi)n - polydimethylsiloxane/nk/Querry-IR.yml"),
    ("PE_David.yml", "organic/(C2H4)n - polyethylene/nk/David.yml"),
    ("Kapton_French.yml", "other/commercial polymers/Kapton/nk/French.yml"),
    ("Kapton_Zhang.yml", "other/commercial polymers/Kapton/nk/Zhang.yml"),
    ("Kapton_Arakawa.yml", "other/commercial polymers/Kapton/nk/Arakawa.yml"),
    ("EVA_EVASKY-S87_Vogt.yml", "other/commercial polymers/EVASKY S87/nk/Vogt.yml"),
    ("EVA_EVASKY-S88_Vogt.yml", "other/commercial polymers/EVASKY S88/nk/Vogt.yml"),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for local, remote in DATASETS:
        dest = OUT / local
        if dest.exists():
            print(f"skip  {local}")
            continue
        url = BASE + urllib.parse.quote(remote)
        with urllib.request.urlopen(url, timeout=60) as r:
            body = r.read()
        if not body.lstrip().startswith(b"#") and b"DATA" not in body:
            print(f"FAIL  {local}: unexpected content", file=sys.stderr)
            return 1
        dest.write_bytes(body)
        total += len(body)
        print(f"ok    {local} ({len(body) / 1024:.0f} KB)")
    print(f"downloaded {total / 1024:.0f} KB to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
