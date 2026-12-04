"""Build data/processed/library from downloaded raw data.

    python scripts/fetch_refractiveindex.py
    python scripts/build_library.py

The tools load data/processed/library automatically when it exists.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ir_filter.ingest.nk import read_refractiveindex  # noqa: E402
from ir_filter.store import Library  # noqa: E402

RAW = ROOT / "data" / "raw" / "refractiveindex"
OUT = ROOT / "data" / "processed" / "library"

# polymer_id, name, family, [files...], extra flags
CATALOGUE = [
    ("PMMA-ZHANG-MITSUBISHI", "PMMA (Mitsubishi grade)", "acrylic", ["PMMA_Zhang-Mitsubishi.yml"], []),
    ("PMMA-ZHANG-TOMSON", "PMMA (Tomson grade)", "acrylic", ["PMMA_Zhang-Tomson.yml"], []),
    ("PMMA-TSUDA-BB", "PMMA film (Tsuda, BB)", "acrylic", ["PMMA_Tsuda-BB.yml"], ["ir_only"]),
    ("PMMA-TSUDA-LD", "PMMA film (Tsuda, LD)", "acrylic", ["PMMA_Tsuda-LD.yml"], ["ir_only"]),
    ("PC-ZHANG", "Polycarbonate", "polycarbonate", ["PC_Zhang.yml"], []),
    ("PS-ZHANG", "Polystyrene", "styrenic", ["PS_Zhang.yml"], []),
    ("PS-MYERS", "Polystyrene (Myers)", "styrenic", ["PS_Myers.yml"], ["ir_only"]),
    ("PET-ZHANG", "Polyethylene terephthalate (PET)", "polyester", ["PET_Zhang.yml"], []),
    ("PVC-ZHANG", "Polyvinyl chloride (PVC)", "vinyl", ["PVC_Zhang.yml"], []),
    ("PEI-ZHANG", "Polyetherimide (PEI, Ultem-type)", "polyimide", ["PEI_Zhang.yml"], []),
    ("PDMS-ZHANG-5-1", "PDMS silicone, 5:1 cure", "silicone", ["PDMS_Zhang-5-1.yml"], []),
    ("PDMS-ZHANG-10-1", "PDMS silicone, 10:1 cure", "silicone", ["PDMS_Zhang-10-1.yml"], []),
    ("PDMS-ZHANG-15-1", "PDMS silicone, 15:1 cure", "silicone", ["PDMS_Zhang-15-1.yml"], []),
    ("PDMS-ZHANG-20-1", "PDMS silicone, 20:1 cure", "silicone", ["PDMS_Zhang-20-1.yml"], []),
    ("PDMS-QUERRY", "PDMS silicone (Querry)", "silicone", ["PDMS_Querry-NIR.yml", "PDMS_Querry-IR.yml"], []),
    ("PE-DAVID", "Polyethylene (PE)", "polyolefin", ["PE_David.yml"], ["ir_only"]),
    ("KAPTON", "Kapton polyimide film (amber)", "polyimide", ["Kapton_French.yml", "Kapton_Zhang.yml", "Kapton_Arakawa.yml"],
     ["interpolated_gap_0.43_0.48um"]),
    ("EVA-EVASKY-S87", "EVA encapsulant (EVASKY S87)", "polyolefin copolymer", ["EVA_EVASKY-S87_Vogt.yml"], ["nir_only"]),
    ("EVA-EVASKY-S88", "EVA encapsulant (EVASKY S88)", "polyolefin copolymer", ["EVA_EVASKY-S88_Vogt.yml"], ["nir_only"]),
]


def main() -> int:
    missing = [f for *_, files, _ in CATALOGUE for f in files if not (RAW / f).exists()]
    if missing:
        print("Missing raw files (run scripts/fetch_refractiveindex.py):", missing, file=sys.stderr)
        return 1
    lib = Library()
    for pid, name, family, files, flags in CATALOGUE:
        if any(f.endswith("_Zhang.yml") or "_Zhang-" in f for f in files):
            # Zhang et al. sample 2-20 µm at ~0.04 µm: narrow C-H peaks are smeared, so
            # strong-band blocking is underestimated there.
            flags = [*flags, "coarse_ir_sampling_above_2um"]
        s = read_refractiveindex([RAW / f for f in files], polymer_id=pid, name=name, family=family,
                                 extra_flags=flags)
        lib.add(s)
        lo, hi = s.coverage_um
        print(f"{pid:22s} {lo:6.3f}-{hi:6.2f} um  n={s.refractive_index}")
    OUT.mkdir(parents=True, exist_ok=True)
    lib.save(OUT)
    print(f"saved {len(lib)} spectra to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
