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
from ir_filter.ingest.open_ftir import read_ftir_plastics, read_kozloski, read_penso  # noqa: E402
from ir_filter.store import Library  # noqa: E402

RAW = ROOT / "data" / "raw" / "refractiveindex"
FTIR_PLASTICS = ROOT / "data" / "raw" / "ftir_plastics" / "extracted" / "FTIR-PLASTIC-c4" / "FTIR_PLASTIC_c4.csv"
PENSO = ROOT / "data" / "raw" / "penso_ftir" / "extracted"
KOZLOSKI = ROOT / "data" / "raw" / "kozloski_dryad" / "extracted" / "Test_spectra_library"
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
    # Optional uncalibrated sets (scripts/fetch_ftir_datasets.py): ranking-only entries.
    extra = []
    if FTIR_PLASTICS.exists():
        extra += read_ftir_plastics(FTIR_PLASTICS, "FTIR-Plastics, Zenodo doi:10.5281/zenodo.10736650 (CC-BY 4.0)")
    else:
        print("(FTIR-Plastics not downloaded: skipped)")
    penso_root = next(PENSO.glob("*FTIR_Spectra*"), None) if PENSO.exists() else None
    if penso_root:
        spectra, skipped = read_penso(penso_root, "M. Penso FTIR_Spectra, Zenodo doi:10.5281/zenodo.19355069 (CC-BY 4.0)")
        extra += spectra
        for msg in skipped:
            print(f"(Penso skipped {msg})")
    else:
        print("(Penso FTIR_Spectra not downloaded: skipped)")
    if KOZLOSKI.exists():
        spectra, skipped = read_kozloski(KOZLOSKI, "Kozloski, Cowger & Arienzo, uFTIR test spectra, Dryad doi:10.5061/dryad.f1vhhmh59 (CC0)")
        extra += spectra
        for msg in skipped:
            print(f"(Kozloski skipped {msg})")
    else:
        print("(Kozloski not downloaded: get Test_spectra_library.zip from Dryad in a browser, see README)")
    for s in extra:
        lib.add(s)
        lo, hi = s.coverage_um
        print(f"{s.polymer_id:22s} {lo:6.3f}-{hi:6.2f} um  ranking only")
    if (OUT / "index.sqlite").exists():
        (OUT / "index.sqlite").unlink()  # rebuild from scratch so removed entries don't linger
    OUT.mkdir(parents=True, exist_ok=True)
    lib.save(OUT)
    print(f"saved {len(lib)} spectra to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
