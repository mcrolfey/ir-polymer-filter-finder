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
from ir_filter.ingest.open_ftir import (read_ftir_plastics, read_kozloski,  # noqa: E402
                                          read_kozloski_biofouled, read_penso)  # noqa: E402
from ir_filter.store import Library  # noqa: E402

RAW = ROOT / "data" / "raw" / "refractiveindex"
FTIR_PLASTICS = [  # the same samples at two resolutions; read_ftir_plastics pools them into one median
    ROOT / "data" / "raw" / "ftir_plastics" / "extracted" / "FTIR-PLASTIC-c4" / "FTIR_PLASTIC_c4.csv",
    ROOT / "data" / "raw" / "ftir_plastics" / "extracted" / "FTIR-PLASTIC-c8" / "FTIR_PLASTIC_c8.csv",
]
PENSO = ROOT / "data" / "raw" / "penso_ftir" / "extracted"
KOZLOSKI = ROOT / "data" / "raw" / "kozloski_dryad" / "extracted" / "Test_spectra_library"
KOZLOSKI_BIO = ROOT / "data" / "raw" / "kozloski_dryad" / "extracted" / "Biofouled_spectra_library"
OUT = ROOT / "data" / "processed" / "library"

# polymer_id, name, family, [files...], extra flags, [neat_polymer]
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
    # Far-IR / terahertz
    ("TPX-SMITH", "TPX polymethylpentene (far-IR/THz)", "polyolefin", ["TPX_Smith.yml"], ["far_ir_only"]),
    ("PE-SMITH", "Polyethylene (far-IR/THz)", "polyolefin", ["PE_Smith.yml"], ["far_ir_only"]),
    ("PCTFE-SMITH", "PCTFE (Kel-F, far-IR/THz)", "fluoropolymer", ["PCTFE_Smith.yml"], ["far_ir_only"]),
    ("SURLYN-SMITH", "Surlyn A-1601 ionomer (far-IR/THz)", "ionomer", ["Surlyn_Smith.yml"], ["far_ir_only"]),
    ("KAPTON-SMITH", "Kapton polyimide (far-IR, Smith)", "polyimide", ["Kapton_Smith.yml"], ["far_ir_only"]),
    ("KAPTON-CUNNINGHAM", "Kapton polyimide (far-IR/THz, Cunningham)", "polyimide", ["Kapton_Cunningham.yml"],
     ["far_ir_only"]),
    ("KAPTON-SAHIN", "Kapton polyimide (THz/mm-wave, Sahin)", "polyimide", ["Kapton_Sahin.yml"], ["far_ir_only"]),
    ("KAPTON-KAWKA", "Kapton polyimide (1.8-5 um, Kawka)", "polyimide", ["Kapton_Kawka.yml"], ["ir_only"]),
    # Organic semiconductor films: real n,k but thin-film research materials, not sheet stock
    ("MDMO-PPV-KAMPTNER", "MDMO-PPV (organic semiconductor film)", "conjugated polymer", ["MDMO-PPV_Kamptner-o.yml"],
     ["thin_film_semiconductor"]),
    ("F8BT-KAMPTNER", "F8BT (organic semiconductor film)", "conjugated polymer", ["F8BT_Kamptner-o.yml"],
     ["thin_film_semiconductor"]),
    ("PTB7-KAMPTNER", "PTB7 (organic semiconductor film)", "conjugated polymer", ["PTB7_Kamptner-o.yml"],
     ["thin_film_semiconductor"]),
    ("PDCBT-KAMPTNER", "PDCBT (organic semiconductor film)", "conjugated polymer", ["PDCBT_Kamptner-o.yml"],
     ["thin_film_semiconductor"]),
    ("PBDB-T-2F-KAMPTNER", "PBDB-T-2F / PM6 (organic semiconductor film)", "conjugated polymer",
     ["PBDB-T-2F_Kamptner-o.yml"], ["thin_film_semiconductor"]),
    ("ZZ50-KAMPTNER", "ZZ50 (organic semiconductor film)", "conjugated polymer", ["ZZ50_Kamptner-o.yml"],
     ["thin_film_semiconductor"]),
    # Inorganic bulk window crystals/glasses: measured bulk n,k, transparent in a useful band.
    # Not polymers, so they drop the 'neat_polymer' flag (6th element = neat_polymer).
    ("NACL-QUERRY", "Sodium chloride (NaCl)", "alkali halide", ["NaCl_Querry.yml"],
     ["inorganic_window"], False),
    ("CSI-QUERRY", "Caesium iodide (CsI)", "alkali halide", ["CsI_Querry.yml"],
     ["inorganic_window"], False),
    ("ZNSE-QUERRY", "Zinc selenide (ZnSe)", "chalcogenide", ["ZnSe_Querry.yml"],
     ["inorganic_window"], False),
    ("ZNS-QUERRY", "Zinc sulfide (ZnS)", "chalcogenide", ["ZnS_Querry.yml"],
     ["inorganic_window"], False),
    ("BAF2-QUERRY", "Barium fluoride (BaF2)", "fluoride crystal", ["BaF2_Querry.yml"],
     ["inorganic_window"], False),
    ("SAPPHIRE-E-QUERRY", "Sapphire (α-Al2O3), e-ray", "oxide crystal", ["Sapphire-e_Querry.yml"],
     ["inorganic_window"], False),
    ("SAPPHIRE-O-QUERRY", "Sapphire (α-Al2O3), o-ray", "oxide crystal", ["Sapphire-o_Querry.yml"],
     ["inorganic_window"], False),
    ("FUSED-SILICA-FRANTA", "Fused silica (SiO2 glass)", "silica glass", ["FusedSilica_Franta.yml"],
     ["inorganic_window"], False),
    ("YAG-FRANTA", "Yttrium aluminium garnet (YAG)", "oxide crystal", ["YAG_Franta.yml"],
     ["inorganic_window"], False),
    ("GAAS-FRANTA-300K", "Gallium arsenide (GaAs)", "III-V semiconductor", ["GaAs_Franta-300K.yml"],
     ["inorganic_window"], False),
    ("SI-FRANTA-20C", "Silicon (Si)", "element semiconductor", ["Si_Franta-20C.yml"],
     ["inorganic_window"], False),
    ("MGO-SYNOWICKI", "Magnesium oxide (MgO)", "oxide crystal", ["MgO_Synowicki.yml"],
     ["inorganic_window"], False),
    # Bulk semiconductors: narrow-gap single crystals. IR windows (Ge, Si, GaAs, InSb are the classic
    # thermal-camera materials), opaque below the band edge. Not polymers -> neat=False.
    ("GE-AMOTCHKINA", "Germanium (Ge)", "element semiconductor", ["Ge_Amotchkina.yml", "Ge_Crystran.yml"],
     ["bulk_semiconductor"], False),
    ("INSB-ADACHI", "Indium antimonide (InSb)", "III-V semiconductor", ["InSb_Adachi.yml"],
     ["bulk_semiconductor"], False),
    ("INAS-ADACHI", "Indium arsenide (InAs)", "III-V semiconductor", ["InAs_Adachi.yml"],
     ["bulk_semiconductor"], False),
    ("GASB-ADACHI", "Gallium antimonide (GaSb)", "III-V semiconductor", ["GaSb_Adachi.yml"],
     ["bulk_semiconductor"], False),
    ("INP-ADACHI", "Indium phosphide (InP)", "III-V semiconductor", ["InP_Adachi.yml"],
     ["bulk_semiconductor"], False),
    ("GAP-ADACHI", "Gallium phosphide (GaP)", "III-V semiconductor", ["GaP_Adachi.yml"],
     ["bulk_semiconductor"], False),
    ("ALSB-ADACHI", "Aluminium antimonide (AlSb)", "III-V semiconductor", ["AlSb_Adachi.yml"],
     ["bulk_semiconductor"], False),
    # More IR-window crystals: alkali-halide windows complete the NaCl/CsI family; CaF2 is the
    # fluoride far-IR window beside BaF2; GaSe is the layered far-IR/THz chalcogenide (e and o ray).
    ("KCL-QUERRY", "Potassium chloride (KCl)", "alkali halide", ["KCl_Querry.yml"],
     ["inorganic_window"], False),
    ("CSBR-QUERRY", "Caesium bromide (CsBr)", "alkali halide", ["CsBr_Querry.yml"],
     ["inorganic_window"], False),
    ("CAF2-KAISER", "Calcium fluoride (CaF2)", "fluoride crystal", ["CaF2_Kaiser.yml", "CaF2_Crystran.yml"],
     ["inorganic_window"], False),
    ("GASE-E-CHEN", "Gallium selenide (GaSe), e-ray", "chalcogenide", ["GaSe-e_Chen.yml"],
     ["inorganic_window"], False),
    ("GASE-O-CHEN", "Gallium selenide (GaSe), o-ray", "chalcogenide", ["GaSe-o_Chen.yml"],
     ["inorganic_window"], False),
    # Chalcogenide glass + fluoride window: As2S3 is the workhorse mid-IR chalcogenide glass
    # (transparent ~0.5-23 um); MgF2 (helenite) is the UV/short-IR fluoride window beside CaF2/BaF2.
    # Not polymers -> neat=False.
    ("AS2S3-SYNOWICKI", "Arsenic trisulfide (As2S3) chalcogenide glass", "chalcogenide glass",
      ["As2S3_Synowicki.yml"], ["inorganic_window"], False),
    ("MGF2-FRANTA", "Magnesium fluoride (MgF2, helenite)", "fluoride crystal",
      ["MgF2_Franta.yml"], ["inorganic_window"], False),
    # Nitride mid-IR windows + chalcogenide glass + II-VI semiconductor. Si3N4 and AlN are the
    # low-index nitride windows (transparent ~1.5-5 um); GeS2 is a chalcogenide glass beside As2S3;
    # CdTe is the II-VI semiconductor window. Not polymers -> neat=False.
    ("SIN3N4-KISCHKAT", "Silicon nitride (Si3N4)", "nitride insulator", ["SIN3N4_Kischkat.yml"],
      ["inorganic_window"], False),
    ("ALN-KISCHKAT", "Aluminium nitride (AlN)", "nitride semiconductor", ["ALN_Kischkat.yml"],
      ["inorganic_window"], False),
    ("GES2-SLAVICH", "Germanium disulfide (GeS2) chalcogenide glass", "chalcogenide glass",
      ["GES2_Slavich.yml"], ["inorganic_window"], False),
    ("CDTE-TREHARNE", "Cadmium telluride (CdTe)", "II-VI semiconductor", ["CDTE_Treharne.yml"],
      ["inorganic_window"], False),
    # High-index oxide coating windows + fluoride + amber II-VI filter. HfO2 is the workhorse
    # high-index coating oxide; Ta2O5/Nb2O5 the other classic high-index oxides; GdF3 a fluoride
    # window; CdS the amber filter (transmits red, absorbs blue-green). Not polymers -> neat=False.
    ("HFO2-FRANTA", "Hafnium oxide (HfO2)", "oxide crystal", ["HfO2_Franta.yml"],
      ["inorganic_window"], False),
    ("TA2O5-FRANTA-2025", "Tantalum oxide (Ta2O5)", "oxide crystal", ["Ta2O5_Franta-2025.yml"],
      ["inorganic_window"], False),
    ("NB2O5-FRANTA", "Niobium oxide (Nb2O5)", "oxide crystal", ["Nb2O5_Franta.yml"],
      ["inorganic_window"], False),
    ("GDF3-FRANTA", "Gadolinium fluoride (GdF3)", "fluoride crystal", ["GdF3_Franta.yml"],
      ["inorganic_window"], False),
    ("CDS-TREHARNE", "Cadmium sulfide (CdS, amber)", "II-VI semiconductor", ["CdS_Treharne.yml"],
      ["inorganic_window"], False),
    # IV-VI semiconductor windows + perovskite/spinel oxide windows. Not polymers -> neat=False.
    ("SNSS2-ERMOLAEV", "Tin(IV) sulfide (SnS2)", "IV-VI semiconductor", ["SNSS2_Ermolaev.yml"],
      ["inorganic_window"], False),
    ("SNSE-GUO-ALPHA", "Tin selenide (SnSe)", "IV-VI semiconductor", ["SNSE_Guo-alph.yml"],
      ["inorganic_window"], False),
    ("SCALMGO4-STEFANIUK", "Scandium magnesium aluminate (ScAlMgO4)", "oxide crystal",
      ["SCALMGO4_Stefaniuk-e.yml"], ["inorganic_window"], False),
    ("LAALO3-CHERNOVA", "Lanthanum aluminate (LaAlO3)", "oxide crystal", ["LAALO3_Chernova.yml"],
      ["inorganic_window"], False),
    ("BIFE03-KUMAR", "Bismuth ferrite (BiFeO3)", "oxide crystal", ["BIFE03_Kumar.yml"],
      ["inorganic_window"], False),
    # Phase-change chalcogenide + garnet + spinel + perovskite + glass windows. Ge2Sb2Te5 is the
    # phase-change memory alloy (amorphous state transmits 1.6-29.6 um -- far past any polymer);
    # Tb3Ga5O12 (TGG) the magneto-optic garnet; MgAl2O4 the spinel window; CsPbBr3 the halide
    # perovskite; soda-lime ordinary window glass. Not polymers -> neat=False.
    ("GE2SB2TE5-FRANTZ-AMORPH", "Germanium antimony telluride (Ge2Sb2Te5, amorphous)",
       "phase-change chalcogenide", ["Ge2Sb2Te5_Frantz-amorphous.yml"], ["inorganic_window"], False),
    ("TB3GA5O12-FRANTA", "Terbium gallium garnet (Tb3Ga5O12, TGG)", "garnet crystal",
       ["Tb3Ga5O12_Franta.yml"], ["inorganic_window"], False),
    ("MGAL2O4-CHERNOVA", "Magnesium aluminate spinel (MgAl2O4)", "spinel crystal",
       ["MgAl2O4_Chernova.yml"], ["inorganic_window"], False),
    ("CSPBBR3-BRENNAN", "Caesium lead bromide perovskite (CsPbBr3)", "halide perovskite",
       ["CsPbBr3_Brennan.yml"], ["inorganic_window"], False),
    ("SODALIME-KAMPTNER", "Soda-lime window glass", "glass",
       ["SodaLime_Kamptner.yml"], ["inorganic_window"], False),
    # High-index oxide window + transparent low-index fluoride + perovskite + IV-VI TMD. ZrO2 is the
    # broad high-index oxide window (0.24-6.89 um, n~2.5); GeO2 the oxide window (0.34-2.48 um, n~1.6);
    # SrF2 the transparent low-index fluoride (n~1.37); MAPbCl3 the methylammonium lead chloride
    # perovskite (0.43-2.5 um); HfSe2 the IV-VI transition-metal dichalcogenide (0.36-1.0 um, n~4.1).
    # Not polymers -> neat=False.
    ("ZRO2-SYNOWICKI", "Zirconium oxide (ZrO2)", "oxide crystal",
        ["ZrO2_Synowicki.yml"], ["inorganic_window"], False),
    ("GEO2-NUNLEY", "Germanium dioxide (GeO2)", "oxide crystal",
        ["GeO2_Nunley.yml"], ["inorganic_window"], False),
    ("SRF2-KAISER", "Strontium fluoride (SrF2)", "fluoride crystal",
        ["SrF2_Kaiser.yml"], ["inorganic_window"], False),
    ("MAPBCL3-BRENNAN", "Methylammonium lead chloride perovskite (CH3NH3PbCl3, MAPbCl3)",
        "halide perovskite", ["MAPbCl3_Brennan.yml"], ["inorganic_window"], False),
    ("HFSE2-ZOTEV-E", "Hafnium diselenide (HfSe2)", "IV-VI semiconductor",
        ["HfSe2_Zotev-e.yml"], ["inorganic_window"], False),
    # III-V semiconductor + carbonate window + halide perovskite + IV-VI TMD + oxide far-IR window.
    # AlAs the high-index III-V window (0.63-2.48 um, n~2.9); dolomite CaMg(CO3)2 the broad
    # mid/far-IR carbonate window (2.5-40 um, n~1.6); CsPbI3 the halide perovskite (0.76-1.2 um);
    # SnSe2 the IV-VI TMD (1.55-3.3 um, n~3.0); Cu2O the far-IR oxide window (27-55 um, n~2.5).
    # Not polymers -> neat=False.
    ("ALAS-RAKIC", "Aluminium arsenide (AlAs)", "III-V semiconductor",
        ["AlAs_Rakic.yml"], ["inorganic_window"], False),
    ("DOLOMITE-QUERRY-O", "Dolomite (CaMg(CO3)2)", "carbonate",
        ["DOLOMITE_Querry-o.yml"], ["inorganic_window"], False),
    ("CSPBI3-AFTENIEVA", "Caesium lead iodide perovskite (CsPbI3)", "halide perovskite",
        ["CsPbI3_Aftenieva.yml"], ["inorganic_window"], False),
    ("SNSE2-ERMOLAEV", "Tin diselenide (SnSe2)", "IV-VI semiconductor",
        ["SnSe2_Ermolaev.yml"], ["inorganic_window"], False),
    ("CU2O-QUERRY", "Copper(I) oxide (Cu2O)", "oxide crystal",
        ["Cu2O_Querry.yml"], ["inorganic_window"], False),
    # High-index rutile + II-VI window + rare-earth oxide + hematite far-IR + hybrid perovskite.
    # TiO2 the rutile oxide (0.46-1.69 um, n~2.3); ZnO the II-VI window (0.7-1.68 um); Lu2O3 the
    # rare-earth oxide (0.22-1.69 um, n~2.35); Fe2O3 hematite the far-IR window (47.6-90.9 um,
    # n~5.8); CH3NH3PbBr3 the hybrid perovskite (0.56-2.5 um, n~2.2). Not polymers -> neat=False.
    ("TIO2-ZHUKOVSKY", "Titanium dioxide, rutile (TiO2)", "oxide crystal",
        ["TiO2_Zhukovsky.yml"], ["inorganic_window"], False),
    ("ZNO-STELLING", "Zinc oxide (ZnO)", "II-VI semiconductor",
        ["ZnO_Stelling.yml"], ["inorganic_window"], False),
    ("LU2O3-YAO", "Lutetium oxide (Lu2O3)", "oxide crystal",
        ["Lu2O3_Yao.yml"], ["inorganic_window"], False),
    ("FE2O3-QUERRY-O", "Hematite (Fe2O3)", "oxide crystal",
        ["Fe2O3_Querry-o.yml"], ["inorganic_window"], False),
    ("MAPBBR3-MCCLEESE", "Methylammonium lead bromide perovskite (CH3NH3PbBr3)", "halide perovskite",
        ["CH3NH3PbBr3_McCleese.yml"], ["inorganic_window"], False),
    # Lead-free double perovskite + low-index element + sesquioxide + high-index TMD + III-VI layer.
    # Cs2AgBiBr6 the lead-free perovskite (1.19-1.7 um, n~1.9); Se the low-index element
    # semiconductor (0.67-2.0 um, n~1.4); Sc2O3 the sesquioxide (0.34-1.2 um, n~2.0); MoTe2 the
    # high-index IV-VI TMD (1.4-1.69 um, n~4.9); GaS the III-VI layered window (0.36-1.0 um,
    # n~3.1). Not polymers -> neat=False.
    ("CS2AGBIBR6-JOBESIS", "Caesium silver bismuth bromide (Cs2AgBiBr6)", "halide perovskite",
        ["Cs2AgBiBr6_Jobsis.yml"], ["inorganic_window"], False),
    ("SE-CIESIELSKI", "Trigonal selenium (Se)", "element semiconductor",
        ["Se_Ciesielski.yml"], ["inorganic_window"], False),
    ("SC2O3-BELOSLUDTSEV", "Scandium(III) oxide (Sc2O3)", "oxide crystal",
        ["Sc2O3_Belosludtsev.yml"], ["inorganic_window"], False),
    ("MOTE2-MUNKHBAT-O", "Molybdenum ditelluride (MoTe2)", "IV-VI semiconductor",
        ["MoTe2_Munkhbat-o.yml"], ["inorganic_window"], False),
    ("GAS-ZOTEV-O", "Gallium sulfide (GaS)", "III-VI semiconductor",
        ["GaS_Zotev-o.yml"], ["inorganic_window"], False),
    # Chloride perovskite + low-iron glass + electrochromic oxide + mid-IR sulfate + thiophosphate.
    # CsPbCl3 (Zhang, 0.52-1.69 um, n~1.8) completes the halide perovskite series; Optiwhite the
    # low-iron commercial glass (Treharne, 0.3-1.5 um, n~1.52); WO3 (Kulikova, 0.37-1.0 um, n~2.1)
    # the electrochromic oxide; CaSO4 (Querry gamma-ray, 2.5-2.76 um, n~1.5) the mid-IR sulfate;
    # NiPS3 (Zotev, 0.78-1.0 um, n~3.1) the metal thiophosphate. Not polymers -> neat=False.
    ("CSPBCL3-ZHANG", "Caesium lead chloride perovskite (CsPbCl3)", "halide perovskite",
        ["CsPbCl3_Zhang.yml"], ["inorganic_window"], False),
    ("OPTIWHITE-TREHARNE", "Pilkington Optiwhite low-iron glass", "low-iron glass",
        ["Optiwhite_Treharne.yml"], ["inorganic_window"], False),
    ("WO3-KULIKOVA", "Tungsten trioxide (WO3)", "transition-metal oxide",
        ["WO3_Kulikova.yml"], ["inorganic_window"], False),
    ("CASO4-QUERRY-G", "Calcium sulfate (CaSO4)", "sulfate",
        ["CaSO4_Querry-gamma.yml"], ["inorganic_window"], False),
    ("NIPS3-ZOTEV", "Nickel thiophosphate (NiPS3)", "metal thiophosphate",
        ["NiPS3_Zotev.yml"], ["inorganic_window"], False),
    # Round-12: PVP (Konig, 0.375-1.0 um, n~1.52-1.56, transparent throughout) the water-soluble
    # vinyl polymer -- the last tabulated-nk organic left in the database; ReS2 (Munkhbat-beta,
    # 0.95-1.69 um, n~3.8) and WS2 (Zotev-o, 0.67-1.0 um, n~4.2) the IV-VI TMDs; MoO3 (Vos,
    # 0.42-0.58 um, n~2.2) the ALD transition-metal oxide with a short-pass edge near 0.6 um;
    # PbI2 (Frisenda, 0.54-0.79 um, n~3.2) the layered lead halide. PVP is a polymer (neat,
    # visible-only data); the rest are not -> neat=False.
    ("PVP-KONIG", "Polyvinylpyrrolidone (PVP)", "vinyl", ["PVP_Konig.yml"], ["visible_only"]),
    ("RES2-MUNKHBAT-BETA", "Rhenium disulfide (ReS2)", "IV-VI semiconductor",
        ["ReS2_Munkhbat-beta.yml"], ["inorganic_window"], False),
    ("WS2-ZOTEV-O", "Tungsten disulfide (WS2)", "IV-VI semiconductor",
        ["WS2_Zotev-o.yml"], ["inorganic_window"], False),
    ("MOO3-VOS", "Molybdenum trioxide (MoO3)", "transition-metal oxide",
        ["MoO3_Vos.yml"], ["inorganic_window"], False),
    ("PBI2-FRISENDA", "Lead(II) iodide (PbI2)", "lead halide",
        ["PbI2_Frisenda.yml"], ["inorganic_window"], False),
    # Round-13: the vendor-spec shelf (specs/) -- KRS-5 (Crystran, TlBr0.42I0.58, 0.56-24.6 um,
    # n~2.4-2.7) the mixed-halide LWIR window/ATR crystal (new "mixed halide" family); CdTe
    # (Crystran, 16-38 um, n~2.6) the far-IR window; AMTIR-1 (AMI, 1-14 um, n~2.51) and BDNL-4
    # (Lightpath/NRL, 1-15.5 um, n~2.64, multiphonon edge near 12-13 um) two commercial
    # chalcogenide glasses; diamond (Crystran, 0.24-24.8 um, n~2.4, two-phonon band at 4.5-6.5 um)
    # the broadband carbon crystal (new "carbon crystal" family). None are polymers -> neat=False.
    ("KRS5-CRYSTRAN", "KRS-5 (thallium bromo-iodide)", "mixed halide",
        ["KRS5_Crystran.yml"], ["inorganic_window"], False),
    ("CDTE-CRYSTRAN", "Cadmium telluride (CdTe, LWIR window)", "II-VI semiconductor",
        ["CdTe_Crystran.yml"], ["inorganic_window"], False),
    ("AMTIR1-AMI", "AMTIR-1 chalcogenide glass", "chalcogenide glass",
        ["AMTIR1_AMI.yml"], ["inorganic_window"], False),
    ("BDNL4-LIGHTPATH", "BDNL-4 (NRL-4) chalcogenide glass", "chalcogenide glass",
        ["BDNL4_Lightpath.yml"], ["inorganic_window"], False),
    ("DIAMOND-CRYSTRAN", "Diamond", "carbon crystal",
        ["Diamond_Crystran.yml"], ["inorganic_window"], False),
    # Round-14: more vendor-spec materials with full tabulated n AND k tables. KRS-6 (Crystran,
    # TlBr0.40Cl0.60, 0.38-22.2 um, n~2.33) the KRS-5 sibling mixed-halide LWIR window; GLS
    # (Crystran, gallium lanthanum sulphide, 0.5-10.6 um, n~2.52) the arsenic-free chalcogenide
    # glass; AMTIR-6 (AMI, 0.64-8 um, n~2.4) another AMI chalcogenide glass; and the classic
    # uniaxial o-rays from the Crystran handbook: calcite (CaCO3, 0.19-5.5 um, stored n~1.65),
    # LaF3 (0.26-15 um, n~1.64, the low-index far-IR fluoride) and quartz (crystalline SiO2,
    # 0.19-5 um, stored n~1.63 -- a UV-weighted median; the IR values run ~1.52). The Schott
    # IRG2x, Vitron IGx, AMTIR-2/3, ZBLAN, BGG and BD-6 specs are formula-n
    # only (no tabulated k) and cannot give absorption -- left out. None are polymers -> neat=False.
    ("KRS6-CRYSTRAN", "KRS-6 (thallium bromo-chloride)", "mixed halide",
        ["KRS6_Crystran.yml"], ["inorganic_window"], False),
    ("GLS-CRYSTRAN", "GLS gallium lanthanum sulphide glass", "chalcogenide glass",
        ["GLS_Crystran.yml"], ["inorganic_window"], False),
    ("AMTIR6-AMI", "AMTIR-6 chalcogenide glass", "chalcogenide glass",
        ["AMTIR6_AMI.yml"], ["inorganic_window"], False),
    ("CALCITE-O-CRYSTRAN", "Calcite (CaCO3), o-ray", "carbonate",
        ["Calcite-o_Crystran.yml"], ["inorganic_window"], False),
    ("LAF3-O-CRYSTRAN", "Lanthanum fluoride (LaF3), o-ray", "fluoride crystal",
        ["LaF3-o_Crystran.yml"], ["inorganic_window"], False),
    ("QUARTZ-O-CRYSTRAN", "Quartz (crystalline SiO2), o-ray", "quartz crystal",
        ["Quartz-o_Crystran.yml"], ["inorganic_window"], False),
    # Round-15: BD-2 (Lightpath "Black Diamond-2", Ge28Sb12Se60, 3-14 um, n~2.6) the second
    # Lightpath BD glass with a full nk table -- the BD-6 spec is formula-n only.
    # The Crystran n/k tables for Ge and CaF2 are merged into their existing entries above:
    # Ge extends to 25 um, and CaF2 (whose Kaiser table is the resonance-dominated 10-80 um)
    # gains its transparent 0.12-10 um end. BaF2 was left out: Querry already spans
    # 0.22-166.67 um, so the Crystran table would add only a 0.12-0.22 um edge sliver.
    ("BD2-LIGHTPATH", "BD-2 (Black Diamond-2) chalcogenide glass", "chalcogenide glass",
        ["BD2_Lightpath.yml"], ["inorganic_window"], False),
    # Round-16: the last tabulated-nk absorbers in the database -- the crystalline phase of the
    # phase-change alloy (Ge2Sb2Te5, Frantz: opaque 0.35-32.4 um beside the amorphous window
    # above -- the phase-change contrast the memory effect is made of), the two bismuth
    # chalcogenides (Bi2Te3 and Bi2Se3, Ermolaev, strong absorbers -- new "V-VI semiconductor"
    # family) and PbSe (Suzuki, the IV-VI absorber). Not polymers -> neat=False.
    ("GE2SB2TE5-FRANTZ-CRYSTAL", "Germanium antimony telluride (Ge2Sb2Te5, crystalline)",
        "phase-change chalcogenide", ["Ge2Sb2Te5_Frantz-crystal.yml"], ["inorganic_window"], False),
    ("BI2TE3-ERMOLAEV", "Bismuth telluride (Bi2Te3)", "V-VI semiconductor",
        ["Bi2Te3_Ermolaev.yml"], ["inorganic_window"], False),
    ("BI2SE3-ERMOLAEV", "Bismuth selenide (Bi2Se3)", "V-VI semiconductor",
        ["Bi2Se3_Ermolaev.yml"], ["inorganic_window"], False),
    ("PBSE-SUZUKI", "Lead selenide (PbSe)", "IV-VI semiconductor",
        ["PbSe_Suzuki.yml"], ["inorganic_window"], False),
    # Round-17: the last tabulated-nk transition-metal dichalcogenides with real windows -- MoS2
    # (Ermolaev monolayer: transparent 0.69-3.3 um, the widest TMD window in the database; below
    # 0.69 um the A/B excitons absorb), MoSe2 and WSe2 (Munkhbat few-layer o-rays, transparent to
    # 1.69 um) and ZrSe2 (Zotev e-ray: k=0 across the table, a pure 0.36-1.0 um window, n~2.25).
    # With the existing SnSe2, MoTe2, ReS2 and WS2 entries the TMD shelf is now complete.
    # Not polymers -> neat=False.
    ("MOS2-ERMOLAEV-1L", "Molybdenum disulfide (MoS2, monolayer)", "IV-VI semiconductor",
        ["MoS2_Ermolaev-1L.yml"], ["inorganic_window"], False),
    ("MOSE2-MUNKHBAT-O", "Molybdenum diselenide (MoSe2)", "IV-VI semiconductor",
        ["MoSe2_Munkhbat-o.yml"], ["inorganic_window"], False),
    ("WSE2-MUNKHBAT-O", "Tungsten diselenide (WSe2)", "IV-VI semiconductor",
        ["WSe2_Munkhbat-o.yml"], ["inorganic_window"], False),
    ("ZRSE2-ZOTEV-E", "Zirconium diselenide (ZrSe2), e-ray", "IV-VI semiconductor",
        ["ZrSe2_Zotev-e.yml"], ["inorganic_window"], False),
    # Round-18: the last real tabulated-nk materials outside the TMD shelf. Al:ZnO is a
    # nanopillar-array metamaterial (Shkondin) and the library's only mid/far-IR absorber past
    # 3.3 um (k ~ 1-10 across 2-20 um); CeF3 joins the fluoride shelf with a visible-to-NIR
    # absorption edge (Rodriguez-de Marcos); ITO-family In2O3-SnO2 nanocrystals (Konig) bring
    # the transparent-conducting-oxide family; PEDOT:PSS (Chen) is the archetypal conducting
    # polymer, parsed from split tabulated-n/k blocks like the Kamptner films. Not polymers
    # except PEDOT:PSS -> neat=False on the first three.
    ("AL-ZNO-SHKONDIN", "Aluminium-doped ZnO nanopillar array (Al:ZnO metamaterial)", "oxide crystal",
        ["Al-ZnO_Shkondin.yml"], ["inorganic_window"], False),
    ("CEF3-RODRIGUEZ-DE-MARCOS", "Cerium fluoride (CeF3)", "fluoride crystal",
        ["CeF3_Rodriguez-de Marcos.yml"], ["inorganic_window"], False),
    ("IN2O3-SNO2-KONIG", "Indium oxide-tin oxide (In2O3-SnO2, ITO family)", "oxide crystal",
        ["In2O3-SnO2_Konig.yml"], ["inorganic_window"], False),
    ("PEDOT-PSS-CHEN", "PEDOT:PSS (conducting polymer film, Clevios AI 4083)", "conjugated polymer",
        ["PEDOT-PSS_Chen.yml"], ["thin_film_semiconductor"]),
]


def main() -> int:
    missing = [f for _pid, _name, _family, files, _flags, *_rest in CATALOGUE
               for f in files if not (RAW / f).exists()]
    if missing:
        print("Missing raw files (run scripts/fetch_refractiveindex.py):", missing, file=sys.stderr)
        return 1
    lib = Library()
    for pid, name, family, files, flags, *extra in CATALOGUE:
        neat = extra[0] if extra else True
        s = read_refractiveindex([RAW / f for f in files], polymer_id=pid, name=name, family=family,
                                 extra_flags=flags, neat_polymer=neat)
        if (s.coverage_um[1] > 2.0
                and any(f.endswith("_Zhang.yml") or "_Zhang-" in f for f in files)):
            # Zhang et al. sample 2-20 µm at ~0.04 µm: narrow C-H peaks are smeared, so
            # strong-band blocking is underestimated there. Coverage-aware on purpose: only
            # spectra that actually reach above 2 µm carry the note (CsPbCl3_Zhang.yml is a
            # different Zhang -- perovskites, 0.52-1.69 µm, dense sampling).
            s.flags = [*s.flags, "coarse_ir_sampling_above_2um"]
        lib.add(s)
        lo, hi = s.coverage_um
        print(f"{pid:22s} {lo:6.3f}-{hi:6.2f} um  n={s.refractive_index}")
    # Optional uncalibrated sets (scripts/fetch_ftir_datasets.py): ranking-only entries.
    extra = []
    present = [p for p in FTIR_PLASTICS if p.exists()]
    if present:
        extra += read_ftir_plastics(present, "FTIR-Plastics, Zenodo doi:10.5281/zenodo.10736650 (CC-BY 4.0)")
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
    if KOZLOSKI_BIO.exists():
        spectra, skipped = read_kozloski_biofouled(
            KOZLOSKI_BIO, "Kozloski, Cowger & Arienzo, uFTIR biofouled spectra, Dryad doi:10.5061/dryad.f1vhhmh59 (CC0)")
        extra += spectra
        for msg in skipped:
            print(f"(Kozloski biofouled skipped {msg})")
    else:
        print("(Kozloski biofouled not downloaded: get Biofouled_spectra_library.zip from Dryad in a browser)")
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
