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
    # Far-IR / terahertz (window materials for THz optics)
    ("TPX_Smith.yml", "organic/(C6H12)n - polymethylpentene/nk/Smith.yml"),
    ("PE_Smith.yml", "organic/(C2H4)n - polyethylene/nk/Smith.yml"),
    ("PCTFE_Smith.yml", "organic/(C2ClF3)n - polychlorotrifluoroethylene/nk/Smith.yml"),
    ("Surlyn_Smith.yml", "other/commercial polymers/Surlyn A-1601/nk/Smith.yml"),
    ("Kapton_Smith.yml", "other/commercial polymers/Kapton/nk/Smith.yml"),
    ("Kapton_Cunningham.yml", "other/commercial polymers/Kapton/nk/Cunningham.yml"),
    ("Kapton_Sahin.yml", "other/commercial polymers/Kapton/nk/Sahin.yml"),
    ("Kapton_Kawka.yml", "other/commercial polymers/Kapton/nk/Kawka.yml"),
    # Organic semiconductor films (in-plane 'o' constants), strong visible absorbers
    ("MDMO-PPV_Kamptner-o.yml", "organic/(C19H28O2)n - MDMO-PPV/nk/Kamptner-o.yml"),
    ("F8BT_Kamptner-o.yml", "organic/(C35H42N2S)n - F8BT/nk/Kamptner-o.yml"),
    ("PTB7_Kamptner-o.yml", "organic/(C41H53FO4S4)n - PTB7/nk/Kamptner-o.yml"),
    ("PDCBT_Kamptner-o.yml", "organic/(C42H56O4S2)n - PDCBT/nk/Kamptner-o.yml"),
    ("PBDB-T-2F_Kamptner-o.yml", "organic/(C68H76F2O2S8)n - PBDB-T-2F/nk/Kamptner-o.yml"),
    ("ZZ50_Kamptner-o.yml", "organic/(C31H38N2S3)n - ZZ50/nk/Kamptner-o.yml"),
    # Inorganic bulk window crystals/glasses: classic IR-window materials, measured bulk n,k
    ("NaCl_Querry.yml", "main/NaCl/nk/Querry.yml"),
    ("CsI_Querry.yml", "main/CsI/nk/Querry.yml"),
    ("ZnSe_Querry.yml", "main/ZnSe/nk/Querry.yml"),
    ("ZnS_Querry.yml", "main/ZnS/nk/Querry.yml"),
    ("BaF2_Querry.yml", "main/BaF2/nk/Querry.yml"),
    ("Sapphire-e_Querry.yml", "main/Al2O3/nk/Querry-e.yml"),
    ("Sapphire-o_Querry.yml", "main/Al2O3/nk/Querry-o.yml"),
    ("FusedSilica_Franta.yml", "main/SiO2/nk/Franta.yml"),
    ("YAG_Franta.yml", "main/Y3Al5O12/nk/Franta.yml"),
    ("GaAs_Franta-300K.yml", "main/GaAs/nk/Franta-300K.yml"),
    ("Si_Franta-20C.yml", "main/Si/nk/Franta-20C.yml"),
    ("MgO_Synowicki.yml", "main/MgO/nk/Synowicki.yml"),
    # Bulk semiconductors: measured n,k of the single crystal; IR-window materials, opaque below the band edge.
    # Ge is the LWIR thermal-camera window; the III-V set (Adachi) spans 0.2-12.4 um.
    ("Ge_Amotchkina.yml", "main/Ge/nk/Amotchkina.yml"),
    ("InSb_Adachi.yml", "main/InSb/nk/Adachi.yml"),
    ("InAs_Adachi.yml", "main/InAs/nk/Adachi.yml"),
    ("GaSb_Adachi.yml", "main/GaSb/nk/Adachi.yml"),
    ("InP_Adachi.yml", "main/InP/nk/Adachi.yml"),
    ("GaP_Adachi.yml", "main/GaP/nk/Adachi.yml"),
    ("AlSb_Adachi.yml", "main/AlSb/nk/Adachi.yml"),
    # More IR-window crystals: complete the alkali-halide family (NaCl, CsI already in), add the
    # fluoride far-IR window CaF2 and the layered far-IR/THz chalcogenide GaSe (e and o rays).
    ("KCl_Querry.yml", "main/KCl/nk/Querry.yml"),
    ("CsBr_Querry.yml", "main/CsBr/nk/Querry.yml"),
    ("CaF2_Kaiser.yml", "main/CaF2/nk/Kaiser.yml"),
    ("GaSe-e_Chen.yml", "main/GaSe/nk/Chen-nk-e.yml"),
    ("GaSe-o_Chen.yml", "main/GaSe/nk/Chen-nk-o.yml"),
    # Chalcogenide glass + fluoride window: As2S3 is the workhorse mid-IR chalcogenide glass
    # (transparent ~0.5-23 um); MgF2 (helenite) is the UV/short-IR fluoride window beside CaF2/BaF2.
    ("As2S3_Synowicki.yml", "main/As2S3/nk/Synowicki.yml"),
    ("MgF2_Franta.yml", "main/MgF2/nk/Franta.yml"),
    # Nitride mid-IR windows + chalcogenide glass + II-VI semiconductor: Si3N4 and AlN are the
    # low-index nitride windows (transparent ~1.5-5 um); GeS2 is a chalcogenide glass beside As2S3;
    # CdTe is the II-VI semiconductor window. Not polymers -> neat=False.
    ("SIN3N4_Kischkat.yml", "main/Si3N4/nk/Kischkat.yml"),
    ("ALN_Kischkat.yml", "main/AlN/nk/Kischkat.yml"),
    ("GES2_Slavich.yml", "main/GeS2/nk/Slavich-alpha.yml"),
    ("CDTE_Treharne.yml", "main/CdTe/nk/Treharne.yml"),
    # High-index oxide coating windows + fluoride + amber II-VI filter. HfO2 is the workhorse
    # high-index coating oxide (transparent ~0.35-10.3 um); Ta2O5 and Nb2O5 are the other classic
    # high-index oxides; GdF3 is a fluoride window; CdS is the amber (red-transmitting) II-VI
    # filter. Not polymers -> neat=False.
    ("HfO2_Franta.yml", "main/HfO2/nk/Franta.yml"),
    ("Ta2O5_Franta-2025.yml", "main/Ta2O5/nk/Franta-2025.yml"),
    ("Nb2O5_Franta.yml", "main/Nb2O5/nk/Franta.yml"),
    ("GdF3_Franta.yml", "main/GdF3/nk/Franta.yml"),
    ("CdS_Treharne.yml", "main/CdS/nk/Treharne.yml"),
    # IV-VI semiconductor windows + perovskite/spinel oxide windows. SnS2 transmits 0.61-3.3 um
    # (fills the mid-IR gap between CdTe and the nitrides); SnSe is transparent everywhere
    # (n~1.5, low reflection); ScAlMgO4 (spinel) and LaAlO3 (perovskite) are high-index oxide
    # windows; BiFeO3 is the multiferroic oxide. Not polymers -> neat=False.
    ("SNSS2_Ermolaev.yml", "main/SnS2/nk/Ermolaev.yml"),
    ("SNSE_Guo-alph.yml", "main/SnSe/nk/Guo-alpha.yml"),
    ("SCALMGO4_Stefaniuk-e.yml", "main/ScAlMgO4/nk/Stefaniuk-e.yml"),
    ("LAALO3_Chernova.yml", "main/LaAlO3/nk/Chernova.yml"),
    ("BIFE03_Kumar.yml", "main/BiFeO3/nk/Kumar.yml"),
    # Phase-change chalcogenide + garnet + spinel + perovskite + glass windows. Ge2Sb2Te5 is the
    # phase-change memory alloy (amorphous state transmits 1.6-29.6 um, far past any polymer);
    # Tb3Ga5O12 (TGG) the magneto-optic garnet (0.29-7.28 um); MgAl2O4 the spinel window
    # (0.18-1.68 um); CsPbBr3 the halide perovskite (0.54-2.5 um); soda-lime ordinary window glass.
    # Not polymers -> neat=False.
    ("Ge2Sb2Te5_Frantz-amorphous.yml", "main/Ge2Sb2Te5/nk/Frantz-amorphous.yml"),
    ("Tb3Ga5O12_Franta.yml", "main/Tb3Ga5O12/nk/Franta.yml"),
    ("MgAl2O4_Chernova.yml", "main/MgAl2O4/nk/Chernova.yml"),
    ("CsPbBr3_Brennan.yml", "other/perovskite/CsPbBr3/nk/Brennan.yml"),
    ("SodaLime_Kamptner.yml", "glass/misc/soda-lime/nk/Kamptner.yml"),
    # High-index oxide window + transparent low-index fluoride + perovskite + IV-VI TMD. ZrO2 is the
    # broad high-index oxide window (transparent 0.24-6.89 um, n~2.5); GeO2 the oxide window
    # (0.34-2.48 um, n~1.6); SrF2 the transparent low-index fluoride (n~1.37, low reflection);
    # MAPbCl3 the methylammonium lead chloride perovskite (0.43-2.5 um); HfSe2 the IV-VI
    # transition-metal dichalcogenide (0.36-1.0 um, n~4.1). Not polymers -> neat=False.
    ("ZrO2_Synowicki.yml", "main/ZrO2/nk/Synowicki.yml"),
    ("GeO2_Nunley.yml", "main/GeO2/nk/Nunley.yml"),
    ("SrF2_Kaiser.yml", "main/SrF2/nk/Kaiser.yml"),
    ("MAPbCl3_Brennan.yml", "other/perovskite/CH3NH3PbCl3/nk/Brennan.yml"),
    ("HfSe2_Zotev-e.yml", "main/HfSe2/nk/Zotev-e.yml"),
    # III-V semiconductor + carbonate window + halide perovskite + IV-VI TMD + oxide far-IR window.
    # AlAs (0.63-2.48 um, n~2.9) the high-index III-V window; dolomite CaMg(CO3)2 (2.5-40 um,
    # n~1.6) the broad mid/far-IR carbonate window; CsPbI3 (0.76-1.2 um, n~1.9) the halide
    # perovskite; SnSe2 (1.55-3.3 um, n~3.0) the IV-VI TMD; Cu2O (27-55 um, n~2.5) the far-IR
    # oxide window. Not polymers -> neat=False.
    ("AlAs_Rakic.yml", "main/AlAs/nk/Rakic.yml"),
    ("DOLOMITE_Querry-o.yml", "main/CaMg(CO3)2/nk/Querry-o.yml"),
    ("CsPbI3_Aftenieva.yml", "other/perovskite/CsPbI3/nk/Aftenieva.yml"),
    ("SnSe2_Ermolaev.yml", "main/SnSe2/nk/Ermolaev.yml"),
    ("Cu2O_Querry.yml", "main/Cu2O/nk/Querry.yml"),
    # Round-9 windows: TiO2 (0.46-1.69 um, n~2.3) the high-index rutile oxide; ZnO (0.7-1.68 um)
    # the II-VI window; Lu2O3 (0.22-1.69 um, n~2.35) the rare-earth oxide; Fe2O3 hematite
    # (47.6-90.9 um, n~5.8) the far-IR window; CH3NH3PbBr3 (0.56-2.5 um, n~2.2) the hybrid
    # perovskite. Not polymers -> neat=False.
    ("TiO2_Zhukovsky.yml", "main/TiO2/nk/Zhukovsky.yml"),
    ("ZnO_Stelling.yml", "main/ZnO/nk/Stelling.yml"),
    ("Lu2O3_Yao.yml", "main/Lu2O3/nk/Yao.yml"),
    ("Fe2O3_Querry-o.yml", "main/Fe2O3/nk/Querry-o.yml"),
    ("CH3NH3PbBr3_McCleese.yml", "other/perovskite/CH3NH3PbBr3/nk/McCleese.yml"),
    # Round-10 windows: Cs2AgBiBr6 (1.19-1.7 um, n~1.9) the lead-free double perovskite; Se
    # (0.67-2.0 um, n~1.4) the low-index element semiconductor; Sc2O3 (0.34-1.2 um, n~2.0) the
    # sesquioxide; MoTe2 (1.4-1.69 um, n~4.9) the high-index IV-VI TMD; GaS (0.36-1.0 um, n~3.1)
    # the III-VI layered window. Not polymers -> neat=False.
    ("Cs2AgBiBr6_Jobsis.yml", "other/perovskite/Cs2AgBiBr6/nk/Jobsis.yml"),
    ("Se_Ciesielski.yml", "main/Se/nk/Ciesielski.yml"),
    ("Sc2O3_Belosludtsev.yml", "main/Sc2O3/nk/Belosludtsev.yml"),
    ("MoTe2_Munkhbat-o.yml", "main/MoTe2/nk/Munkhbat-o.yml"),
    ("GaS_Zotev-o.yml", "main/GaS/nk/Zotev-o.yml"),
    # Round-11 windows: CsPbCl3 (0.52-1.69 um, n~1.8) the chloride perovskite; Optiwhite
    # low-iron glass (0.3-1.5 um, n~1.52); WO3 (0.37-1.0 um, n~2.1) the electrochromic oxide;
    # CaSO4 (2.5-2.76 um, n~1.5) the mid-IR sulfate; NiPS3 (0.78-1.0 um, n~3.1) the
    # thiophosphate. Not polymers -> neat=False.
    ("CsPbCl3_Zhang.yml", "other/perovskite/CsPbCl3/nk/Zhang.yml"),
    ("Optiwhite_Treharne.yml", "glass/misc/Pilkington-Optiwhite/nk/Treharne.yml"),
    ("WO3_Kulikova.yml", "main/WO3/nk/Kulikova.yml"),
    ("CaSO4_Querry-gamma.yml", "main/CaSO4/nk/Querry-gamma.yml"),
    ("NiPS3_Zotev.yml", "main/NiPS3/nk/Zotev.yml"),
    # Round-12: PVP (Konig, 0.375-1.0 um, n~1.52-1.56, transparent throughout) the water-soluble
    # vinyl polymer -- the last tabulated-nk organic left in the database; ReS2 (Munkhbat-beta,
    # 0.95-1.69 um, n~3.8) and WS2 (Zotev-o, 0.67-1.0 um, n~4.2) the IV-VI TMDs; MoO3 (Vos,
    # 0.42-0.58 um, n~2.2) the ALD transition-metal oxide with a short-pass edge near 0.6 um;
    # PbI2 (Frisenda, 0.54-0.79 um, n~3.2) the layered lead halide. PVP is a polymer (neat);
    # the rest are not -> neat=False.
    ("PVP_Konig.yml", "organic/(C6H9NO)n - polyvinylpyrrolidone/nk/Konig.yml"),
    ("ReS2_Munkhbat-beta.yml", "main/ReS2/nk/Munkhbat-beta.yml"),
    ("WS2_Zotev-o.yml", "main/WS2/nk/Zotev-o.yml"),
    ("MoO3_Vos.yml", "main/MoO3/nk/Vos.yml"),
    ("PbI2_Frisenda.yml", "main/PbI2/nk/Frisenda.yml"),
    # Round-13: the vendor-spec shelf (specs/) -- the classic IR window materials with measured
    # n and k tables. KRS-5 (Crystran, TlBr0.42I0.58, 0.56-24.6 um, n~2.4-2.7) the mixed-halide
    # LWIR window/ATR crystal; CdTe (Crystran, 16-38 um, n~2.6) the far-IR window; AMTIR-1 (AMI,
    # 1-14 um, n~2.51) and BDNL-4 (Lightpath, NRL-4, 1-15.5 um, n~2.64, multiphonon edge near
    # 12-13 um) two commercial chalcogenide glasses; diamond (Crystran, 0.24-24.8 um, n~2.4) the
    # broadband carbon crystal with its weak two-phonon band at 4.5-6.5 um. None are polymers.
    ("KRS5_Crystran.yml", "specs/crystran/optical/KRS5.yml"),
    ("CdTe_Crystran.yml", "specs/crystran/optical/CdTe.yml"),
    ("AMTIR1_AMI.yml", "specs/ami/infrared/AMTIR-1.yml"),
    ("BDNL4_Lightpath.yml", "specs/lightpath/infrared/BDNL4.yml"),
    ("Diamond_Crystran.yml", "specs/crystran/optical/diamond.yml"),
    # Round-14: more of the vendor-spec shelf, where tabulated n AND k tables exist (the Schott
    # IRG2x, Vitron IGx, AMTIR-2/3 and ZBLAN entries are formula-n only and cannot be parsed).
    # KRS-6 (Crystran, TlBr0.40Cl0.60, 0.38-22.2 um, n~2.33) the KRS-5 sibling LWIR window;
    # GLS (Crystran, gallium lanthanum sulphide, 0.5-10.6 um, n~2.52) the arsenic-free
    # chalcogenide glass; AMTIR-6 (AMI, 0.64-8 um, n~2.4) the third AMI glass with a full nk
    # table; calcite, LaF3 and quartz (Crystran, o-rays: 0.19-5.5, 0.26-15, 0.19-5 um, stored
    # n~1.65, ~1.64, ~1.63 -- the quartz median is UV-weighted, its IR values run ~1.52) the
    # classic uniaxial crystals -- low-index carbonate, fluoride and silica
    # windows. None are polymers -> neat=False.
    ("KRS6_Crystran.yml", "specs/crystran/optical/KRS6.yml"),
    ("GLS_Crystran.yml", "specs/crystran/optical/GLS.yml"),
    ("AMTIR6_AMI.yml", "specs/ami/infrared/AMTIR-6.yml"),
    ("Calcite-o_Crystran.yml", "specs/crystran/optical/CaCO3-o.yml"),
    ("LaF3-o_Crystran.yml", "specs/crystran/optical/LaF3-o.yml"),
    ("Quartz-o_Crystran.yml", "specs/crystran/optical/quartz-o.yml"),
    # Round-15: BD-2 (Lightpath "Black Diamond-2", Ge28Sb12Se60, 3-14 um, n~2.6, multiphonon
    # edge past 12 um) the second Lightpath BD glass with a full nk table (BD-6 is
    # formula-n only), and the Crystran handbook's separate n/k tables for two windows we
    # already carry -- merged into their existing entries to extend coverage: Ge (k 1.7-25 um,
    # extending the LWIR end) and CaF2 (0.12-15 um, supplying the transparent short end the
    # Kaiser table lacks). None are polymers -> neat=False.
    ("BD2_Lightpath.yml", "specs/lightpath/infrared/BD-2.yml"),
    ("Ge_Crystran.yml", "specs/crystran/optical/Ge.yml"),
    ("CaF2_Crystran.yml", "specs/crystran/optical/CaF2.yml"),
    # Round-16: the last tabulated-nk absorbers left in the database -- Ge2Sb2Te5 crystal
    # (Frantz, the crystalline twin of the amorphous phase-change entry: opaque 0.35-32.4 um,
    # k 0.06-3.5, where the amorphous state transmits 1.6-29.6 um); Bi2Te3 and Bi2Se3
    # (Ermolaev, strong absorbers: 0.45-1.5 um with k 2.9-5.1, and 0.29-3.3 um with k
    # 0.14-4.3); and PbSe (Suzuki, the IV-VI absorber, 0.23-1.08 um, k 0.77-4.2). Everything
    # else tabulated is already carried; the remaining candidates (AgGaS2, ZnGeP2, SrTiO3,
    # KTP, BiBO, the rare-earth oxides, KBr, CdSe, GaN, ZnTe, SiC, the Hoya specs) are
    # formula-n or n-only and cannot give absorption. None are polymers -> neat=False.
    ("Ge2Sb2Te5_Frantz-crystal.yml", "main/Ge2Sb2Te5/nk/Frantz-crystal.yml"),
    ("Bi2Te3_Ermolaev.yml", "main/Bi2Te3/nk/Ermolaev.yml"),
    ("Bi2Se3_Ermolaev.yml", "main/Bi2Se3/nk/Ermolaev.yml"),
    ("PbSe_Suzuki.yml", "main/PbSe/nk/Suzuki.yml"),
    # Round-17: the last four tabulated-nk transition-metal dichalcogenides with real windows --
    # MoS2 (Ermolaev, monolayer: transparent 0.69-3.3 um, the widest TMD window in the database),
    # MoSe2 and WSe2 (Munkhbat, few-layer o-rays: transparent to 1.69 um) and ZrSe2 (Zotev e-ray:
    # k=0 everywhere, a pure 0.36-1.0 um window). Together with the existing SnSe2, MoTe2, ReS2
    # and WS2 entries they complete the TMD shelf. None are polymers -> neat=False.
    ("MoS2_Ermolaev-1L.yml", "main/MoS2/nk/Ermolaev-1L.yml"),
    ("MoSe2_Munkhbat-o.yml", "main/MoSe2/nk/Munkhbat-o.yml"),
    ("WSe2_Munkhbat-o.yml", "main/WSe2/nk/Munkhbat-o.yml"),
    ("ZrSe2_Zotev-e.yml", "main/ZrSe2/nk/Zotev-e.yml"),
    # Round-18: the last real tabulated-nk materials outside the TMD shelf -- Al:ZnO nanopillar
    # metamaterial (Shkondin: a 2-20 um mid/far-IR absorber, k ~ 1-10), CeF3 films (Rodriguez-de
    # Marcos, the self-consistent MgF2/LaF3/CeF3 study: an absorption edge from k ~ 0.006 at
    # 0.4 um down to 0.001 at 2 um), ITO-family In2O3-SnO2 nanocrystals (Konig: 0.25-1.0 um,
    # k 0.003-0.58) and PEDOT:PSS (Chen, Clevios AI 4083: the library's conducting polymer,
    # split tabulated-n/k blocks, 0.30-1.10 um). CR-39/NOA-61/SU-8/Eukitt/NAS-21/Tl salts turned
    # out to be formula or n-only on profiling. The first three are not polymers -> neat=False.
    ("Al-ZnO_Shkondin.yml", "other/doped crystals/Al-ZnO/nk/Shkondin.yml"),
    ("CeF3_Rodriguez-de Marcos.yml", "main/CeF3/nk/Rodriguez-de Marcos.yml"),
    ("In2O3-SnO2_Konig.yml", "other/mixed crystals/In2O3-SnO2/nk/Konig.yml"),
    ("PEDOT-PSS_Chen.yml", "other/mixed organic/PEDOT-PSS/nk/Chen.yml"),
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
